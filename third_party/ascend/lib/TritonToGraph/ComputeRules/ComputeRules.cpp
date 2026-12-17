// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "ComputeRules.h"
#include "ValueFacts.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <cstdlib>

namespace mlir::triton::cfg {
namespace {

// Topologically ordered expressions. Repeated indices require identical SSA
// values on the left and reuse the original value on the right.
struct Node {
  StringRef op;
  unsigned width;
  int64_t data;
  // Operations store child indices. Inputs use z for guards. x and y
  // store signed bounds, or x names the positive bound's node.
  int x = -1, y = -1, z = -1;
};

enum class Group { Width = 1, Count = 2, Optional = 4, Coordinate = 8, Dot = 16 };
struct Rule {
  StringRef name;
  Group group;
  ArrayRef<Node> nodes;
  unsigned lhs, rhs;
};

#include "Rules.inc"

bool reporting() {
  const char *value = std::getenv("TRITON_ASCEND_RULE_REPORT");
  return value && StringRef(value) == "1";
}

struct RuleTimer {
  using Clock = std::chrono::steady_clock;
  bool enabled = reporting();
  Clock::time_point start = enabled ? Clock::now() : Clock::time_point();
  StringRef name;
  explicit RuleTimer(StringRef name) : name(name) {}
  ~RuleTimer() {
    if (enabled)
      llvm::errs() << "[compute-rule] " << name << "-ns "
                   << std::chrono::duration_cast<std::chrono::nanoseconds>(
                          Clock::now() - start)
                          .count()
                   << "\n";
  }
};

std::optional<uint64_t> literal(Value value) {
  APInt bits;
  if (matchPattern(value, m_ConstantInt(&bits)) && bits.getBitWidth() <= 64)
    return bits.getZExtValue();
  return {};
}

bool acceptsInput(const Node &node, Value value, ArrayRef<int32_t> grid) {
  if ((node.z & 1) && !hasStableUses(value))
    return false;
  if ((node.z & 4) &&
      !isa_and_nonnull<MakeRangeOp, GetProgramIdOp, GetNumProgramsOp>(
          value.getDefiningOp()) &&
      !literal(value))
    return false;
  if ((node.z & 2) && !fitsSignedInterval(value, node.x, node.y, grid))
    return false;
  if (node.op == "$scalar")
    return isa<IntegerType>(value.getType());
  if (node.op == "$bool")
    return true; // arith.select also accepts a uniform predicate.
  if (!isa<RankedTensorType>(value.getType()))
    return false;
  if (node.op == "$tensor" || node.op == "$int")
    return true;
  if (node.op == "$u32")
    if (auto ext = value.getDefiningOp<arith::ExtUIOp>())
      return getElementTypeOrSelf(ext.getIn()).isInteger(32);
  auto c = literal(value);
  if (node.op == "$positive" || node.op == "$power2")
    return c && *c > 0 && *c <= INT32_MAX &&
           (node.op == "$positive" || llvm::isPowerOf2_64(*c));
  return c && *c <= (node.op == "$shift32" ? 31 : UINT32_MAX);
}

bool movableUnary(Operation *op) {
  if (op->getNumOperands() != 1 || op->getNumResults() != 1 ||
      op->getNumRegions() || !isMemoryEffectFree(op))
    return false;
  auto in = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto out = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  return in && out && in.hasStaticShape() && in.getShape() == out.getShape() &&
         in.getEncoding() == out.getEncoding() &&
         (isa<arith::TruncFOp, arith::ExtFOp, arith::BitcastOp>(op) ||
          (op->hasTrait<OpTrait::Elementwise>() && in == out));
}

RankedTensorType permute(RankedTensorType type, TransOp trans) {
  auto order = trans.getOrder();
  if (!type.hasStaticShape() || order.empty() ||
      order.size() != static_cast<size_t>(type.getRank()))
    return {};
  SmallVector<int64_t> shape;
  SmallVector<bool> seen(order.size());
  for (int32_t dim : order) {
    if (dim < 0 || static_cast<size_t>(dim) >= order.size() || seen[dim])
      return {};
    seen[dim] = true;
    shape.push_back(type.getDimSize(dim));
  }
  Attribute layout;
  if (Attribute enc = type.getEncoding()) {
    auto *iface =
        enc.getDialect().getRegisteredInterface<DialectInferLayoutInterface>();
    if (!iface || failed(iface->inferTransOpEncoding(
                      enc, type.getShape(), order, layout, trans.getLoc())))
      return {};
  }
  return RankedTensorType::get(shape, type.getElementType(), layout);
}

bool matchesName(StringRef name, Operation *op) {
  if (name == "eq" || name == "ule") {
    auto cmp = dyn_cast<arith::CmpIOp>(op);
    return cmp &&
           cmp.getPredicate() == (name == "eq" ? arith::CmpIPredicate::eq
                                               : arith::CmpIPredicate::ule);
  }
  return name == op->getName().getStringRef();
}

// Each match belongs to one root and one epoch. The rule contains all graph
// edges. Operation semantics below never inspect the rule's name.
struct Match {
  const Rule &rule;
  Operation *root;
  SmallVector<Value> values;
  SmallVector<Operation *> chain;
  TransOp trans;
  HistogramOp histogram;

  ArrayRef<int32_t> grid;

  Match(const Rule &rule, Operation *root, ArrayRef<int32_t> grid = {})
      : rule(rule), root(root), values(rule.nodes.size()), grid(grid) {}

  // A bound may refer to an input visited later in the pattern.
  bool checkRelations() const {
    for (auto [id, node] : llvm::enumerate(rule.nodes)) {
      if (!node.op.starts_with("$") || !(node.z & 8))
        continue;
      auto bound = literal(values[node.x]);
      if (!bound || !*bound || *bound > INT32_MAX)
        return false;
      int32_t limit = static_cast<int32_t>(*bound) - 1;
      if (!fitsSignedInterval(values[id], -limit, limit, grid))
        return false;
    }
    return true;
  }

  bool bind(unsigned id, Value value) {
    if (values[id])
      return values[id] == value;
    const Node &n = rule.nodes[id];
    Type type = value.getType();
    auto tensor = dyn_cast<RankedTensorType>(type);
    if (n.width && !getElementTypeOrSelf(type).isSignlessInteger(n.width))
      return false;
    values[id] = value;
    if (n.op.starts_with("$"))
      return acceptsInput(n, value, grid);
    if (n.op == "literal")
      return literal(value) == APInt(n.width, n.data).getZExtValue();

    Operation *op = value.getDefiningOp();
    if (n.op == "chain") {
      while (op && movableUnary(op)) {
        if (!value.hasOneUse() || op->getBlock() != root->getBlock())
          return false;
        chain.push_back(op);
        value = op->getOperand(0);
        op = value.getDefiningOp();
      }
      return !chain.empty() && bind(n.x, value);
    }
    if (n.op == "reshape?") {
      if (auto reshape = dyn_cast_or_null<ReshapeOp>(op))
        value = reshape.getSrc();
      return bind(n.x, value);
    }
    if (!op || op->getNumResults() != 1)
      return false;
    if (n.op == "sum")
      return isa<ReduceOp>(op) && cast<ReduceOp>(op).getAxis() == 0 &&
             isWrappingSum(op) && bind(n.x, op->getOperand(0));
    if (!matchesName(n.op, op))
      return false;
    if (auto t = dyn_cast<TransOp>(op)) {
      auto src = dyn_cast<RankedTensorType>(t.getSrc().getType());
      if (!src || !tensor || !t.getOrderAttr() || permute(src, t) != tensor ||
          (rule.group == Group::Dot &&
           (!value.hasOneUse() || op->getBlock() != root->getBlock())))
        return false;
      trans = t;
    } else if (auto hist = dyn_cast<HistogramOp>(op)) {
      auto input = dyn_cast<RankedTensorType>(hist.getSrc().getType());
      if (!value.hasOneUse() || op->getNumOperands() != 1 || !input ||
          input.getRank() != 1 || !tensor || tensor.getRank() != 1 ||
          tensor.getDimSize(0) <= 0)
        return false;
      histogram = hist;
    } else if (auto range = dyn_cast<MakeRangeOp>(op)) {
      return tensor && tensor.getRank() == 1 && range.getStart() == 0 &&
             range.getEnd() == tensor.getDimSize(0);
    } else if (!plainIntegerOp(op)) {
      return false;
    }

    // Orient a commutative pair by its constant. Never exchange two holes
    // of an ordered comparison, even if both have the same type.
    Value a = op->getOperand(0);
    if (n.y == -1)
      return bind(n.x, a);
    Value b = op->getOperand(1);
    auto rhs = rule.nodes[n.y].op;
    if ((rhs == "literal" || rhs == "$mask32" || rhs == "$positive" ||
         rhs == "$power2") &&
        (op->hasTrait<OpTrait::IsCommutative>() || n.op == "eq") &&
        !literal(b) && literal(a))
      std::swap(a, b);
    return bind(n.x, a) && bind(n.y, b) &&
           (n.z == -1 || bind(n.z, op->getOperand(2)));
  }
};

Type withWidth(Type type, unsigned width) {
  auto element = IntegerType::get(type.getContext(), width);
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return tensor.clone(element);
  return element;
}

struct Materializer {
  RewriterBase &builder;
  Match &match;
  Location loc;
  SmallVector<Operation *> created;

  Value remember(Operation *op) {
    created.push_back(op);
    return op->getResult(0);
  }

  Value constant(Type type, uint64_t bits) {
    auto attr = builder.getIntegerAttr(getElementTypeOrSelf(type), bits);
    if (auto tensor = dyn_cast<RankedTensorType>(type)) {
      if (!tensor.hasStaticShape())
        return {};
      return remember(builder.create<arith::ConstantOp>(
          loc, type, DenseElementsAttr::get(tensor, attr)));
    }
    return remember(builder.create<arith::ConstantOp>(loc, attr));
  }

  Value cloneUnary(Operation *op, Value arg, Type type) {
    IRMapping mapping;
    mapping.map(op->getOperand(0), arg);
    Operation *copy = builder.clone(*op, mapping);
    copy->getResult(0).setType(type);
    return remember(copy);
  }

  // A local lowering of truncation. Commute it through private bitwise
  // nodes only. A shared producer stays wide and is truncated at the use.
  Value truncate(Value v, unsigned depth) {
    llvm::SaveAndRestore<Location> restore(loc, v.getLoc());
    Type type = withWidth(v.getType(), 32);
    Operation *op = v.getDefiningOp();
    if (isa_and_nonnull<arith::ExtUIOp, arith::ExtSIOp>(op) &&
        op->getOperand(0).getType() == type)
      return op->getOperand(0);
    if (auto bits = literal(v))
      return constant(type, *bits);
    if (op && depth < 8 && v.hasOneUse() && plainIntegerOp(op)) {
      if (isa<SplatOp>(op))
        return remember(builder.create<SplatOp>(
            loc, type, truncate(op->getOperand(0), depth + 1)));
      if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op)) {
        Value a = truncate(op->getOperand(0), depth + 1);
        Value b = truncate(op->getOperand(1), depth + 1);
        OperationState state(loc, op->getName());
        state.addOperands({a, b});
        state.addTypes(type);
        return remember(builder.create(state));
      }
    }
    return remember(builder.create<arith::TruncIOp>(loc, type, v));
  }

  Value emit(unsigned id, Type shape) {
    Value &slot = match.values[id];
    if (slot)
      return slot;
    auto &n = match.rule.nodes[id];
    if (n.op == "literal")
      return slot = constant(withWidth(shape, n.width), n.data);
    if (n.op == "arith.subi" && match.values[n.x] &&
        match.rule.nodes[n.y].op == "literal") {
      if (auto x = literal(match.values[n.x]))
        return slot = constant(match.values[n.x].getType(),
                               *x - match.rule.nodes[n.y].data);
    }
    if (n.op == "log2") {
      auto divisor = literal(match.values[n.x]);
      if (!divisor || !llvm::isPowerOf2_64(*divisor))
        return {};
      return slot = constant(shape, llvm::Log2_64(*divisor));
    }
    if (n.op == "arith.trunci" && match.values[n.x])
      return slot = truncate(
                 match.values[n.x],
                 match.rule.nodes[match.rule.lhs].op == "arith.select" ? 0 : 1);
    SmallVector<Value, 3> args;
    for (int child : {n.x, n.y, n.z}) {
      if (child < 0)
        break;
      Type operandShape = shape;
      if (n.op == "tt.histogram")
        operandShape = match.histogram.getSrc().getType();
      else if (n.op == "tt.splat")
        operandShape = getElementTypeOrSelf(shape);
      else if (!args.empty() && n.op != "arith.select")
        operandShape = args.front().getType();
      Value arg = emit(child, operandShape);
      if (!arg)
        return {};
      args.push_back(arg);
    }
    Value a = args.front();
    if (n.op == "chain") {
      for (Operation *op : llvm::reverse(match.chain)) {
        auto result = cast<RankedTensorType>(a.getType())
                          .clone(getElementTypeOrSelf(op->getResult(0)));
        a = cloneUnary(op, a, result);
      }
      return slot = a;
    }
    if (n.op == "tt.trans") {
      auto in = cast<RankedTensorType>(a.getType());
      auto result = permute(in, match.trans);
      if (!result)
        return {};
      if (match.rule.group == Group::Dot)
        return slot = cloneUnary(match.trans, a, result);
      // A permutation is a reshape exactly when the non-unit dimensions
      // retain their order. Avoid introducing a new physical transpose.
      if (in.getEncoding())
        return {};
      int32_t last = -1;
      for (int32_t dim : match.trans.getOrder())
        if (in.getDimSize(dim) != 1) {
          if (dim <= last)
            return {};
          last = dim;
        }
      if (result == in)
        return slot = a;
      // Relocate an inserted singleton directly when all other axes
      // already have the desired shape. This avoids a dynamic reshape
      // shape operand in the tensor lowering.
      if (auto expand = a.getDefiningOp<ExpandDimsOp>()) {
        auto src = cast<RankedTensorType>(expand.getSrc().getType());
        auto axis = llvm::find(match.trans.getOrder(), expand.getAxis()) -
                    match.trans.getOrder().begin();
        SmallVector<int64_t> shape(result.getShape());
        shape.erase(shape.begin() + axis);
        if (src.getShape() == ArrayRef<int64_t>(shape) && !src.getEncoding())
          return slot = remember(
                     builder.create<ExpandDimsOp>(loc, expand.getSrc(), axis));
      }
      return slot = remember(builder.create<ReshapeOp>(loc, result, a, false));
    }
    if (n.op == "tt.histogram")
      return slot = cloneUnary(match.histogram, a, match.histogram.getType());
    if (n.op == "tt.broadcast") {
      auto input = dyn_cast<RankedTensorType>(a.getType());
      auto output = dyn_cast<RankedTensorType>(shape);
      if (!input || !output || input.getRank() != output.getRank() ||
          input.getEncoding() || output.getEncoding())
        return {};
      for (auto [in, out] : llvm::zip(input.getShape(), output.getShape()))
        if (in != 1 && in != out)
          return {};
      return slot = remember(builder.create<BroadcastOp>(loc, shape, a));
    }
    if (n.op == "eq" || n.op == "ule")
      return slot = remember(builder.create<arith::CmpIOp>(
                 loc,
                 n.op == "eq" ? arith::CmpIPredicate::eq
                              : arith::CmpIPredicate::ule,
                 a, args[1]));
    Type type = n.op == "tt.splat" ? shape : args.back().getType();
    OperationState state(loc, n.op);
    state.addOperands(args);
    state.addTypes(n.width ? withWidth(type, n.width) : type);
    return slot = remember(builder.create(state));
  }
};

// Restrict cleanup to the operands disconnected by this rewrite. A producer
// can be reached from several paths and must never be queued twice.
void eraseUnused(RewriterBase &builder, ArrayRef<Operation *> seeds) {
  llvm::SmallSetVector<Operation *, 8> pending;
  pending.insert(seeds.begin(), seeds.end());
  while (!pending.empty()) {
    Operation *op = pending.pop_back_val();
    if (!isOpTriviallyDead(op))
      continue;
    for (Value input : op->getOperands())
      if (Operation *parent = input.getDefiningOp())
        pending.insert(parent);
    builder.eraseOp(op);
  }
}

// Charge only operations actually made dead. Newly built consumers already
// appear in the use lists, so retained boundary values cannot earn credit.
unsigned weight(Operation *op) {
  if (isa<arith::ConstantOp>(op))
    return 0;
  if (isa<arith::DivSIOp, arith::RemSIOp>(op))
    return isa<RankedTensorType>(op->getResult(0).getType()) ? 12 : 3;
  if (isa<TransOp, ReduceOp, HistogramOp>(op))
    return 8;
  return 1;
}

bool savesWork(const Match &match, ArrayRef<Operation *> created,
               Value result) {
  Operation *root = match.root;
  llvm::SmallDenseSet<Operation *, 16> matched;
  for (unsigned i = 0; i <= match.rule.lhs; ++i)
    if (!match.rule.nodes[i].op.starts_with("$"))
      matched.insert(match.values[i].getDefiningOp());
  // A tie may still remove a dependency on a shared producer. Count only
  // live nonconstant edges and require strict lexicographic progress.
  auto edges = [](Operation *op) {
    return llvm::count_if(op->getOperands(),
                          [](Value v) { return !literal(v); });
  };
  int64_t balance = weight(root), dependencies = edges(root);
  for (auto *op : created) {
    balance -= weight(op);
    dependencies -= edges(op);
  }
  llvm::SmallSetVector<Operation *, 16> removed;
  removed.insert(root);
  for (unsigned i = 0; i < removed.size(); ++i)
    for (Value v : removed[i]->getOperands()) {
      Operation *op = v.getDefiningOp();
      if (op && v != result && matched.contains(op) && !removed.contains(op) &&
          isMemoryEffectFree(op) && op->getNumResults() == 1 &&
          !op->getNumRegions() && llvm::all_of(v.getUsers(), [&](Operation *u) {
            return removed.contains(u);
          })) {
        if (removed.size() >= 128)
          return false;
        removed.insert(op);
        balance += weight(op);
        dependencies += edges(op);
      }
    }
  return balance > 0 || (balance == 0 && dependencies > 0 &&
                         match.rule.group == Group::Coordinate);
}

LogicalResult commit(Match &m, RewriterBase &builder) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(m.rule.group == Group::Dot ? m.trans.getOperation()
                                                       : m.root);
  auto type = m.root->getResult(0).getType();
  Materializer emitter{builder, m, m.root->getLoc(), {}};
  // Compute uniform terms before materializing any per-lane consumer.
  for (const Node &n : m.rule.nodes.drop_front(m.rule.lhs + 1))
    if (n.op == "tt.splat")
      emitter.emit(n.x, getElementTypeOrSelf(type));
  Value result = emitter.emit(m.rule.rhs, type);
  auto &created = emitter.created;
  if (!result || result.getType() != type ||
      ((m.rule.group == Group::Optional || m.rule.group == Group::Coordinate) &&
       !savesWork(m, created, result)) ||
      llvm::any_of(created, [](Operation *op) { return failed(verify(op)); })) {
    for (Operation *op : llvm::reverse(created))
      builder.eraseOp(op);
    return failure();
  }
  SmallVector<Operation *> seeds;
  if (m.rule.group == Group::Count || m.rule.group == Group::Optional ||
      m.rule.group == Group::Coordinate)
    for (Value operand : m.root->getOperands())
      if (Operation *producer = operand.getDefiningOp())
        seeds.push_back(producer);
  builder.replaceOp(m.root, result);
  if (m.rule.group == Group::Dot) {
    for (Operation *op : ArrayRef(m.chain).drop_front())
      builder.eraseOp(op);
    builder.eraseOp(m.trans);
  }
  eraseUnused(builder, seeds);
  if (reporting())
    llvm::errs() << "[compute-rule] applied " << m.rule.name << "\n";
  return success();
}

// Scope the greedy driver before it has a chance to fold unrelated IR.
// Pre-layout width rules inspect the data operand, not a select predicate.
bool candidate(const Rule &rule, Operation *op, unsigned mask) {
  if (!(static_cast<unsigned>(rule.group) & mask) || op->getNumResults() != 1)
    return false;
  const Node &root = rule.nodes[rule.lhs];
  if (!matchesName(root.op, op))
    return false;
  if (rule.group == Group::Count)
    return op->getNumOperands() &&
           isa_and_nonnull<HistogramOp>(op->getOperand(0).getDefiningOp());
  if (rule.group == Group::Width) {
    auto type = dyn_cast<RankedTensorType>(isa<arith::SelectOp>(op)
                                               ? op->getResult(0).getType()
                                               : op->getOperand(0).getType());
    return type && type.getElementType().isInteger(64);
  }
  return isa<RankedTensorType>(op->getResult(0).getType());
}

struct LocalPattern final : RewritePattern {
  unsigned mask;
  LocalPattern(MLIRContext *ctx, unsigned mask)
      : RewritePattern(MatchAnyOpTypeTag(), 1, ctx), mask(mask) {}
  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &builder) const override {
    for (const Rule &rule : rules) {
      if (!candidate(rule, op, mask))
        continue;
      Match m(rule, op);
      if (m.bind(rule.lhs, op->getResult(0)) && succeeded(commit(m, builder)))
        return success();
    }
    return failure();
  }
};

struct OperandPlan final : RewritePlan {
  GraphOptimizationRuleId id;
  Operation *anchor;
  unsigned operand;
  unsigned epoch;
  Match original;

  OperandPlan(GraphOptimizationRuleId id, Operation *anchor, unsigned operand,
              unsigned epoch, Match match)
      : id(id), anchor(anchor), operand(operand), epoch(epoch),
        original(std::move(match)) {}

  GraphOptimizationRuleId getRuleId() const override { return id; }
  unsigned getBenefit() const override { return original.chain.size(); }
  Operation *getAnchor() const override { return anchor; }
  unsigned getCreationEpoch() const override { return epoch; }

  bool refresh(Match &m) const {
    Value v = anchor->getOperand(operand);
    return v.getDefiningOp() == original.root && m.bind(m.rule.lhs, v) &&
           m.values == original.values && m.chain == original.chain;
  }
  LogicalResult revalidate(GraphOptimizationContext &ctx) const override {
    RuleTimer timer("dot");
    if (ctx.getEpoch() != epoch ||
        anchor->getParentOfType<FuncOp>() != ctx.getFunction())
      return failure();
    Match m(original.rule, original.root);
    return success(refresh(m));
  }
  LogicalResult apply(IRRewriter &builder) override {
    RuleTimer timer("dot");
    Match m(original.rule, original.root);
    if (!refresh(m))
      return failure();
    return commit(m, builder);
  }
};

struct OperandRule final : GraphOptimizationRule {
  GraphOptimizationRuleId id;
  explicit OperandRule(GraphOptimizationRuleId id) : id(id) {}
  GraphOptimizationRuleId getId() const override { return id; }
  AnalysisRequirement getAnalysisRequirements() const override {
    return AnalysisRequirement::None;
  }
  LogicalResult findCandidates(
      GraphOptimizationContext &ctx,
      SmallVectorImpl<std::unique_ptr<RewritePlan>> &plans) override {
    RuleTimer timer("dot");
    ctx.getFunction().walk([&](DotOp dot) {
      for (unsigned operand : {0u, 1u}) {
        Value v = dot->getOperand(operand);
        auto *root = v.getDefiningOp();
        if (!root || root->getBlock() != dot->getBlock())
          continue;
        for (const Rule &rule : rules) {
          if (rule.group != Group::Dot)
            continue;
          Match m(rule, root);
          if (m.bind(rule.lhs, v))
            plans.push_back(std::make_unique<OperandPlan>(
                id, dot, operand, ctx.getEpoch(), std::move(m)));
        }
      }
    });
    return success();
  }
};
} // namespace

std::unique_ptr<GraphOptimizationRule>
createComputeRule(GraphOptimizationRuleId id) {
  return std::make_unique<OperandRule>(id);
}

LogicalResult applyComputeRules(ModuleOp module,
                                const GraphOptimizationOptions &options) {
  unsigned mask = options.computeRuleMask;
  constexpr unsigned optionalGroups = static_cast<unsigned>(Group::Optional) |
                                      static_cast<unsigned>(Group::Coordinate);
  if (!options.compileOn91095)
    mask &= optionalGroups;
  if (!mask)
    return success();
  RuleTimer timer("local");
  unsigned optional = mask & optionalGroups;
  mask &= ~optional;
  SmallVector<Operation *> roots;
  module.walk([&](Operation *op) {
    if (mask && llvm::any_of(rules, [&](const Rule &r) {
          return candidate(r, op, mask);
        }))
      roots.push_back(op);
  });
  if (!roots.empty()) {
    RewritePatternSet patterns(module.getContext());
    patterns.add<LocalPattern>(module.getContext(), mask);
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    if (failed(applyOpPatternsGreedily(
            roots, FrozenRewritePatternSet(std::move(patterns)), config)))
      return failure();
  }
  // Keep the opt-in rule group separate from the greedy folder: merely
  // considering an unmatched root must not canonicalize any of its users.
  if (optional) {
    for (auto func : module.getOps<FuncOp>()) {
      unsigned remaining = options.maxRewritesPerFunction;
      unsigned attempts = 0;
      IRRewriter builder(module.getContext());
      // Preserve quotient/remainder pairs until their consumers have had
      // a chance to reconstruct the original index. Share the same budget.
      auto visit = [&](Operation *op, bool reductions) -> WalkResult {
        if (!remaining || attempts >= 4096) {
          if (reporting())
            llvm::errs() << "[compute-rule] budget exhausted\n";
          return WalkResult::interrupt();
        }
        for (const Rule &rule : rules) {
          if (!candidate(rule, op, optional))
            continue;
          const Node &root = rule.nodes[rule.lhs];
          bool reduce = rule.group == Group::Coordinate &&
                        (root.op == "arith.divsi" || root.op == "arith.remsi");
          if (reduce != reductions)
            continue;
          ++attempts;
          Match match(rule, op, options.computeRuleGrid);
          // Match and commit are adjacent. No plan survives an IR change.
          if (match.bind(rule.lhs, op->getResult(0)) &&
              match.checkRelations() && succeeded(commit(match, builder))) {
            --remaining;
            break;
          }
        }
        return WalkResult::advance();
      };
      if (func.walk<WalkOrder::PostOrder>(
              [&](Operation *op) { return visit(op, false); }).wasInterrupted())
        continue;
      if (optional & static_cast<unsigned>(Group::Coordinate))
        func.walk<WalkOrder::PostOrder>(
            [&](Operation *op) { return visit(op, true); });
    }
  }
  return success();
}
} // namespace mlir::triton::cfg
