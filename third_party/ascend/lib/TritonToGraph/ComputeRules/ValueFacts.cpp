// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "ValueFacts.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/Utils/InferIntRangeCommon.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"

namespace mlir::triton::cfg {
bool plainIntegerOp(Operation *op) {
  for (NamedAttribute attr : op->getAttrs()) {
    if (attr.getName() == "predicate" && isa<arith::CmpIOp>(op))
      continue;
    auto flags = dyn_cast<arith::IntegerOverflowFlagsAttr>(attr.getValue());
    if (attr.getName() != "overflowFlags" || !flags ||
        flags.getValue() != arith::IntegerOverflowFlags::none)
      return false;
  }
  return true;
}

// The region must represent exactly a wrapping sum of both arguments.
bool isWrappingSum(Operation *op) {
  if (!isa_and_nonnull<ReduceOp, ScanOp>(op) || op->getNumOperands() != 1 ||
      op->getNumResults() != 1 || !llvm::hasSingleElement(op->getRegion(0)))
    return false;
  Block &body = op->getRegion(0).front();
  if (body.getNumArguments() != 2 ||
      !llvm::hasSingleElement(body.without_terminator()))
    return false;
  auto add = dyn_cast<arith::AddIOp>(body.front());
  auto *ret = body.getTerminator();
  return add && plainIntegerOp(add) && isa<ReduceReturnOp, ScanReturnOp>(ret) &&
         ret->getNumOperands() == 1 && ret->getOperand(0) == add.getResult() &&
         ((add.getLhs() == body.getArgument(0) &&
           add.getRhs() == body.getArgument(1)) ||
          (add.getLhs() == body.getArgument(1) &&
           add.getRhs() == body.getArgument(0)));
}

namespace {
// Keep both traversals bounded, even for an arbitrarily large loop body.
constexpr unsigned maxTerms = 256, maxDepth = 96;

std::optional<APInt> integer(Value v) {
  APInt result;
  if (matchPattern(v, m_ConstantInt(&result)))
    return result;
  return {};
}

bool isEntry(BlockArgument arg) {
  auto func = dyn_cast<FuncOp>(arg.getOwner()->getParentOp());
  if (!func || arg.getOwner() != &func.getBody().front() || !func.isPublic())
    return false;
  auto module = func->getParentOfType<ModuleOp>();
  unsigned visits = 0;
  return module && !module
                        .walk([&](Operation *op) -> WalkResult {
                          auto callee =
                              op->getAttrOfType<FlatSymbolRefAttr>("callee");
                          if (++visits > 4096 ||
                              (callee && callee.getValue() == func.getName()))
                            return WalkResult::interrupt();
                          return WalkResult::advance();
                        })
                        .wasInterrupted();
}

bool stable(Value v, llvm::DenseSet<Value> &seen, unsigned depth) {
  if (!seen.insert(v).second)
    return true;
  if (seen.size() > maxTerms || depth > maxDepth)
    return false;
  if (auto arg = dyn_cast<BlockArgument>(v))
    return isEntry(arg);
  Operation *op = v.getDefiningOp();
  if (isa<arith::ConstantOp, MakeRangeOp, GetProgramIdOp, GetNumProgramsOp>(op))
    return true;
  if (auto load = dyn_cast<LoadOp>(op)) {
    if ((load.getMask() && !load.getOther()) ||
        (!load.getBoundaryCheck().empty() && !load.getPadding().has_value()))
      return false;
  } else if (isa<ReduceOp, ScanOp>(op)) {
    // Subsequent radix rounds derive their predicate from prior totals.
    // Only look through a closed, deterministic integer combine region.
    return isWrappingSum(op) && stable(op->getOperand(0), seen, depth + 1);
  } else if (!isa<AddPtrOp, SplatOp, ExpandDimsOp, BroadcastOp, ReshapeOp, math::AbsIOp,
                  HistogramOp>(op) &&
             op->getName().getDialectNamespace() != "arith") {
    return false;
  }
  return !op->getNumRegions() &&
         llvm::all_of(op->getOperands(), [&](Value input) {
           return stable(input, seen, depth + 1);
         });
}

// Facts on entered iterations of a signed scf.for. Check the last increment
// in a wider type. A positive step alone does not exclude wrapping.
struct Ranges {
  explicit Ranges(ArrayRef<int32_t> grid) : grid(grid) {}

  ArrayRef<int32_t> grid;
  DenseMap<Value, ConstantIntRanges> memo;
  unsigned visits = 0;

  ConstantIntRanges lookup(Value value, unsigned depth = 0) {
    auto it = memo.find(value);
    if (it != memo.end())
      return it->second;
    auto unknown = ConstantIntRanges::maxRange(32);
    if (++visits > maxTerms || depth > maxDepth ||
        !getElementTypeOrSelf(value).isSignlessInteger(32))
      return unknown;
    auto result = infer(value, depth + 1);
    memo.try_emplace(value, result);
    return result;
  }

  ConstantIntRanges infer(Value value, unsigned depth) {
    auto unknown = ConstantIntRanges::maxRange(32);
    if (auto c = integer(value))
      return ConstantIntRanges::constant(*c);
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      if (!loop || loop.getUnsignedCmp() || loop.getInductionVar() != arg)
        return unknown;
      auto step = integer(loop.getStep());
      if (!step || !step->isStrictlyPositive())
        return unknown;
      auto lower = lookup(loop.getLowerBound(), depth).smin();
      auto last = lookup(loop.getUpperBound(), depth).smax().sext(34) - 1;
      if (last.slt(lower.sext(34)) || !(last + step->sext(34)).isSignedIntN(32))
        return unknown;
      return ConstantIntRanges::fromSigned(lower, last.trunc(32));
    }
    Operation *op = value.getDefiningOp();
    if (auto pid = dyn_cast<GetProgramIdOp>(op)) {
      unsigned axis = static_cast<unsigned>(pid.getAxis());
      APInt max = axis < grid.size() && grid[axis] > 0
                      ? APInt(32, grid[axis] - 1)
                      : APInt::getSignedMaxValue(32);
      return ConstantIntRanges::fromSigned(APInt(32, 0), max);
    }
    if (isa<math::AbsIOp>(op)) {
      auto in = lookup(op->getOperand(0), depth);
      if (in.smin().isMinSignedValue())
        return unknown;
      return ConstantIntRanges::fromSigned(
          APInt(32, 0), llvm::APIntOps::smax(-in.smin(), in.smax()));
    }
    if (auto range = dyn_cast<MakeRangeOp>(op))
      return ConstantIntRanges::fromSigned(range.getStartAttr().getValue(),
                                           range.getEndAttr().getValue() - 1);
    if (isa<SplatOp, ExpandDimsOp, BroadcastOp>(op))
      return lookup(op->getOperand(0), depth);
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::RemSIOp, arith::AndIOp, arith::ShRUIOp>(op))
      return unknown;
    SmallVector<ConstantIntRanges, 2> operands;
    for (Value input : op->getOperands())
      operands.push_back(lookup(input, depth));
    if (isa<arith::AddIOp>(op))
      return intrange::inferAdd(operands);
    if (isa<arith::SubIOp>(op))
      return intrange::inferSub(operands);
    if (isa<arith::MulIOp>(op))
      return intrange::inferMul(operands);
    if (isa<arith::AndIOp>(op))
      return intrange::inferAnd(operands);
    if (isa<arith::ShRUIOp>(op))
      return operands[1].umax().ult(32) ? intrange::inferShrU(operands)
                                        : unknown;
    if (!operands[1].smin().isStrictlyPositive())
      return unknown;
    if (isa<arith::DivSIOp>(op))
      return intrange::inferDivS(operands);
    return intrange::inferRemS(operands);
  }
};
} // namespace

bool hasStableUses(Value value) {
  llvm::DenseSet<Value> seen;
  return stable(value, seen, 0);
}

bool fitsSignedInterval(Value value, int32_t lower, int32_t upper,
                        ArrayRef<int32_t> grid) {
  auto range = Ranges(grid).lookup(value);
  return range.smin().getSExtValue() >= lower &&
         range.smax().getSExtValue() <= upper;
}
} // namespace mlir::triton::cfg
