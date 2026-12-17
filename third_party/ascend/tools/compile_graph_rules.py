# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Certify a version of the graph rule library and emit immutable C++ tables.

The solver runs only at publication. Each input denotes a value and an
independent definedness bit. A rule must preserve both, including lazy select.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import z3

BINARY = {"arith." + op for op in ("addi", "subi", "muli", "andi", "ori", "xori", "shrsi", "shrui")}
SIGNED_DIV = {"arith.divsi", "arith.remsi"}
BINARY |= SIGNED_DIV
ARITY = {**dict.fromkeys(BINARY | {"eq", "ule"}, 2),
         **dict.fromkeys(("arith.trunci", "arith.extui", "tt.splat", "tt.histogram", "sum", "reshape?",
                          "tt.trans", "tt.broadcast", "chain"), 1),
         "arith.select": 3, "tt.make_range": 0, "log2": 1}
GROUPS = {"width", "count", "dot", "optional", "coordinate"}
MAX_NODES = 64
DEFAULT = Path(__file__).resolve().parents[1] / "lib/TritonToGraph/ComputeRules"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def evaluate(op, args, index):
    vals = [v for v, _ in args]
    ok = z3.And(*[d for _, d in args])
    if op == "tt.make_range":
        return index, z3.BoolVal(True)
    x = vals[0]
    if op == "arith.extui":
        require(x.size() in (1, 32), "unsupported extension")
        return z3.ZeroExt((32 if x.size() == 1 else 64) - x.size(), x), ok
    if op == "arith.trunci":
        require(x.size() == 64, "trunci expects i64")
        return z3.Extract(31, 0, x), ok
    if op in ("tt.splat", "reshape?", "sum"):
        return x, ok
    if op == "tt.histogram":
        require(x.size() == 32, "histogram expects i32")
        return z3.If(x == index, z3.BitVecVal(1, 32), z3.BitVecVal(0, 32)), ok
    if op == "arith.select":
        require(x.size() == 1 and vals[1].size() == vals[2].size(), "select type mismatch")
        return (z3.If(x == 1, vals[1], vals[2]), z3.And(args[0][1], z3.If(x == 1, args[1][1], args[2][1])))
    y = vals[1]
    require(x.size() == y.size(), "binary type mismatch")
    if op in SIGNED_DIV:
        # Positive defined divisors exclude immediate UB. Signed remainder
        # uses the quotient rounded toward zero, including negative inputs.
        if op == "arith.divsi":
            return x / y, ok
        return (z3.SRem(x, y) if z3.is_bv_value(y) else x - (x / y) * y), ok
    if op in ("eq", "ule"):
        pred = x == y if op == "eq" else z3.ULE(x, y)
        return z3.If(pred, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1)), ok
    if op in ("arith.shrsi", "arith.shrui"):
        require(x.size() > 1, "invalid shift type")
        return (x >> y if op == "arith.shrsi" else z3.LShR(x, y)), z3.And(ok, z3.ULT(y, x.size()))
    return {"arith.addi": x + y, "arith.subi": x - y, "arith.muli": x * y,
            "arith.andi": x & y, "arith.ori": x | y, "arith.xori": x ^ y}[op], ok


def prove_permutation(lhs, rhs):
    # Push the single permutation symbol through pointwise operations.
    # broadcast(P(x)) is interpreted at the permuted target shape. The
    # online binder checks shapes, encodings and the captured chain.
    def normalize(expr, permuted=False):
        if isinstance(expr, str):
            return expr, permuted
        op, *args = expr
        if op == "tt.trans":
            require(not permuted, "nested permutations")
            return normalize(args[0], True)
        require(op in (BINARY - SIGNED_DIV) | {"chain", "tt.broadcast"}, "not pointwise")
        return op, tuple(normalize(arg, permuted) for arg in args)
    require(normalize(lhs) == normalize(rhs), "permutation mismatch")


def operations(expr, depth=0):
    require(depth <= 16, "expression too deep")
    if isinstance(expr, list):
        require(expr and isinstance(expr[0], str) and expr[0] in ARITY, "unknown operation")
        require(len(expr) == 1 + ARITY[expr[0]], "wrong arity")
        yield expr[0]
        for child in expr[1:]:
            yield from operations(child, depth + 1)


def domain(op, args):
    # Literals adopt the surrounding type. Scalars become tensors only
    # through an explicit splat. Bin and lane axes are independent.
    if op == "tt.make_range":
        return "bin"
    if op in ("tt.histogram", "sum"):
        require(args == ["lane"], "expected lane input")
        return "bin" if op == "tt.histogram" else "total"
    if op == "tt.splat":
        require(args[0] in ("scalar", "total"), "splat expects scalar")
        return "bin" if args == ["total"] else "lane"
    kinds = set(args) - {None}
    require(len(kinds) == 1, "inconsistent operand domains")
    return kinds.pop()


def check_linear(expr):
    # A bin result must be additive in input lanes. Thus it suffices to
    # prove both value and poison equivalence for one lane and arbitrary
    # bin i >= 0. No select on, or product of, aggregate values is legal.
    if type(expr) is int and expr == 0:
        return
    require(isinstance(expr, list), "nonlinear aggregate")
    op, *args = expr
    if op == "tt.histogram" or (op == "tt.splat" and isinstance(args[0], list) and args[0][0] == "sum"):
        lane = args[0] if op == "tt.histogram" else args[0][1]
        if isinstance(lane, list) and lane[0] == "reshape?":
            require(op == "tt.splat", "reshape only inside a sum")
            lane = lane[1]
        require(not set(operations(lane)) & {"tt.make_range", "tt.histogram", "tt.splat", "sum", "reshape?"}, "nested aggregate")
        return
    if op == "arith.select":
        require(args.pop(0) == ["eq", ["tt.make_range"], 0], "selector must depend only on the bin")
    else:
        require(op in ("arith.addi", "arith.subi"), "nonlinear aggregate")
    for child in args:
        check_linear(child)


def compile_rule(rule, width):
    require(not set(rule) - {"id", "origin", "group", "inputs", "lhs", "rhs", "widths", "ranges", "defined", "magnitude_lt"}, "unknown rule field")
    group = rule.get("group", "optional")
    require(isinstance(group, str) and group in GROUPS and type(width) is int and width in (32, 64),
            "invalid group or width")
    inputs = rule["inputs"]
    require(isinstance(inputs, dict) and 1 <= len(inputs) <= 16 and
            all(isinstance(kind, str) for kind in inputs.values()), "invalid inputs")
    coordinate = group == "coordinate"
    require(not coordinate or width == 32, "coordinates require i32")
    magnitude = rule.get("magnitude_lt", {})
    require(isinstance(magnitude, dict) and all(
        coordinate and inputs.get(x) == "int" and isinstance(d, str) and inputs.get(d) in ("positive", "power2")
        for x, d in magnitude.items()), "invalid magnitude guard")
    lhs, rhs = rule["lhs"], rule["rhs"]
    require(isinstance(lhs, list) and lhs and lhs != rhs, "expected nontrivial operation root")
    nodes, bound, constraints = [], {}, []
    bin_id = z3.BitVec("bin", 32)
    left_ops, right_ops = list(operations(lhs)), list(operations(rhs))
    require(len(left_ops) + len(right_ops) <= MAX_NODES, "expression budget exceeded")
    require(lhs[0] in BINARY | {"eq", "ule", "arith.select", "chain", "tt.trans"}, "invalid root")
    ranges = rule.get("ranges", {})
    require(isinstance(ranges, dict) and set(ranges) <= set(inputs), "unknown guard")
    defined = rule.get("defined", [])
    require(isinstance(defined, list) and all(isinstance(name, str) for name in defined) and
            set(defined) <= set(inputs) and
            len(defined) == len(set(defined)), "unknown or duplicate defined guard")
    shape = "tt.trans" in left_ops
    domains = {}
    require(not set(magnitude).intersection(ranges), "overlapping range guards")
    if shape:
        require(group in ("optional", "dot"), "layout group mismatch")
    if group == "count":
        require(width == 32 and lhs[0] == "arith.subi" and isinstance(lhs[1], list)
                and lhs[1][0] == "tt.histogram" and isinstance(rhs, list) and rhs[0] == "tt.histogram",
                "expected one corrected i32 histogram")
        require(set(inputs.values()) <= {"bool", "int"}, "invalid lane domain")
        constraints.append(bin_id >= 0)
    if group == "width":
        require(width == 64 and lhs[0] in {"arith.select", "arith.andi", "arith.ori", "arith.xori",
                                         "arith.shrsi", "arith.shrui", "eq"}, "invalid narrowing root")
    if group == "dot":
        require(left_ops == ["chain", "tt.trans"] and right_ops == ["tt.trans", "chain"],
                "must shorten the chain at dot")
    variables, shifts = {}, {}
    for i, (name, kind) in enumerate(inputs.items()):
        require(re.fullmatch(r"[a-zA-Z_]\w*", name), "invalid variable")
        require(kind in ("bool", "int", "tensor", "scalar", "u32", "mask32", "shift32", "positive", "power2"), "unknown input type")
        require(kind != "tensor" or shape, "untyped integer")
        require(kind not in ("u32", "mask32", "shift32") or width == 64, "guard needs i64")
        w = 1 if kind == "bool" else width
        x, d = z3.BitVec(f"x{i}", w), z3.Bool(f"d{i}")
        if kind in ("u32", "mask32", "shift32"):
            constraints.append(z3.ULE(x, 31 if kind == "shift32" else 0xffffffff))
        if kind in ("positive", "power2"):
            require(coordinate, "constant binding requires coordinate group")
            constraints.extend([d, x > 0])
            if kind == "power2":
                shift = shifts[name] = z3.BitVec(f"shift{i}", width)
                constraints.extend([z3.ULT(shift, width - 1), x == 1 << shift])
        if name in defined:
            constraints.append(d)
        if name in ranges:
            bounds = ranges[name]
            require(group in ("optional", "coordinate") and kind in ("int", "scalar") and width == 32 and
                    isinstance(bounds, list) and len(bounds) == 2 and all(type(v) is int for v in bounds)
                    and -(1 << 31) <= bounds[0] <= bounds[1] < (1 << 31), "invalid signed interval")
            constraints.extend([x >= bounds[0], x <= bounds[1]])
        variables[name] = x, d

    for name, divisor in magnitude.items():
        x, d = variables[name][0], variables[divisor][0]
        constraints.extend([x > -d, x < d])

    def visit(expr, matching, depth=0):
        require(depth <= 16 and len(nodes) < MAX_NODES, "rule budget exceeded")
        if isinstance(expr, str):
            require(expr in inputs and (matching or expr in bound), "unbound input")
            if expr in bound:
                return bound[expr], variables[expr]
            op, args, value, attr = "$" + inputs[expr], [], variables[expr], len(bound)
            bound[expr] = len(nodes)
            kind = "scalar" if inputs[expr] == "scalar" else "lane"
        elif type(expr) in (int, bool):
            require(not shape and -(1 << (width - 1)) <= expr < 1 << (width - 1), "invalid literal")
            op, args, attr = "literal", [], int(expr)
            kind = None
            value = z3.BitVecVal(attr, 1 if type(expr) is bool else width), z3.BoolVal(True)
            # Match keys use zero-extended APInt bits. Keep builder immediates
            # and full-width values signed to fit the int64_t table field.
            if matching and width < 64:
                attr = value[0].as_long()
        else:
            require(isinstance(expr, list), "invalid expression")
            op, *children = expr
            if op in SIGNED_DIV:
                divisor = children[1]
                require((type(divisor) is int and divisor > 0) or
                        (isinstance(divisor, str) and inputs.get(divisor) in ("positive", "power2")),
                        "positive immediate divisor required")
            if op == "log2":
                require(not matching and isinstance(children[0], str) and children[0] in shifts,
                        "log2 requires a captured power of two")
            require(op not in ("tt.histogram", "sum", "reshape?", "tt.make_range") or group == "count",
                    "missing target semantics")
            require(matching or op not in ("sum", "reshape?", "tt.make_range"), "match-only operation")
            require(shape or op not in ("tt.trans", "chain", "tt.broadcast"), "missing permutation")
            require(op != "chain" or group == "dot", "chain needs a dot consumer")
            terms = [visit(child, matching, depth + 1) for child in children]
            args, attr = [n for n, _ in terms], 0
            kind = domain(op, [domains[i] for i in args])
            require(not (op in SIGNED_DIV and shape), "ordered division needs scalar proof")
            if op == "log2":
                value = shifts[children[0]], z3.BoolVal(True)
            else:
                value = None if shape else evaluate(op, [v for _, v in terms], bin_id)
            if group == "width" and not matching and kind == "lane" and op in BINARY | {"eq", "arith.select"}:
                require(terms[-1][1][0].size() < 64, "wide calculation on replacement side")
        bits = (0 if group == "dot" else width) if shape else value[0].size()
        node = (op, bits, attr, *args)
        if node not in nodes or op == "literal":
            nodes.append(node)
        index = len(nodes) - 1 if op == "literal" else nodes.index(node)
        domains[index] = kind
        return index, value

    left, a = visit(lhs, True)
    require(set(bound) == set(inputs), "unused input")
    right, b = visit(rhs, False)
    require(len(nodes) <= MAX_NODES and left != right, "invalid rule size or identity")
    require(domains[left] == domains[right] == ("bin" if group == "count" else "lane"),
            "expected equal tensor domains")
    if shape:
        require(all(k == "tensor" for k in inputs.values()), "shape rules bind tensors")
        require(group == "dot" or (lhs[0] == "tt.trans" and right_ops.count("tt.trans") > 0),
                "permutation must move toward input operands")
        require(left_ops.count("tt.trans") == 1 and left_ops.count("chain") <= 1, "ambiguous capture")
        prove_permutation(lhs, rhs)
    else:
        if group == "count":
            check_linear(lhs)
            check_linear(rhs)
            require(left_ops.count("tt.histogram") == 1 and right_ops.count("tt.histogram") == 1,
                    "need one captured histogram")
        require(a[0].size() == b[0].size(), "result width changed")
        solver = z3.SolverFor("QF_BV")
        solver.set(timeout=5000)
        solver.add(*constraints, z3.Or(a[1] != b[1], z3.And(a[1], a[0] != b[0])))
        status = solver.check()
        if status != z3.unsat:
            details = solver.reason_unknown() if status == z3.unknown else solver.model()
            raise ValueError(f"value or definedness not proved ({details})")
    # A repeated hole is a correlation assumption. Its SSA value must
    # not be allowed to vary across uses (e.g. a masked load w/o other).
    def count(expr, name):
        if isinstance(expr, list):
            return sum(count(arg, name) for arg in expr[1:])
        return int(expr == name)

    for name, i in bound.items():
        repeated = max(count(lhs, name), count(rhs, name)) > 1
        flags = int(repeated) | (2 if name in ranges else 0) | (4 if name in defined else 0)
        bounds = ranges.get(name, [0, 0])
        if name in magnitude:
            bounds = [bound[magnitude[name]], 0]
            flags |= 8
        nodes[i] = (*nodes[i][:3], *bounds, flags)
    return group, left, right, nodes


def publish(source):
    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
        return dict(pairs)

    require(len(source) <= 1024 * 1024, "oversized library")
    library = json.loads(source, object_pairs_hook=unique)
    require(isinstance(library, dict) and set(library) == {"schema_version", "rules"} and
            type(library["schema_version"]) is int and library["schema_version"] == 1, "expected schema 1")
    require(isinstance(library["rules"], list) and 1 <= len(library["rules"]) <= 128, "invalid library size")
    result = ["// Generated by compile_graph_rules.py. Do not edit.",
              "// schema 1, source SHA256 " + hashlib.sha256(source).hexdigest()]
    ids, seen, entries = set(), set(), []
    for index, rule in enumerate(library["rules"]):
        require(isinstance(rule, dict) and {"id", "inputs", "lhs", "rhs", "widths"} <= rule.keys(),
                f"rule {index} requires id, inputs, lhs, rhs and widths")
        name = rule["id"]
        require(isinstance(name, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,62}", name) and name not in ids,
                f"invalid or duplicate id at rule {index}")
        ids.add(name)
        require(isinstance(rule.get("origin", ""), str), "invalid origin")
        require(isinstance(rule["widths"], list) and 1 <= len(rule["widths"]) <= 2, "invalid widths")
        for width in rule["widths"]:
            try:
                group, lhs, rhs, nodes = compile_rule(rule, width)
            except ValueError as exc:
                raise ValueError(f"{name} [i{width}] {exc}") from exc
            key = repr((group, lhs, rhs, nodes))
            require(key not in seen, "duplicate rule")
            seen.add(key)
            table = f"{name}_{width}"
            result.append(f"static constexpr Node {table}[] = {{")
            for op, bits, attr, *args in nodes:
                # Decimal 2**63 is out of range before C++ applies unary minus.
                data = "INT64_MIN" if attr == -(1 << 63) else attr
                fields = ", ".join(map(str, [bits, data, *args]))
                result.append(f'    {{"{op}", {fields}}},')
            result.append("};")
            entries.append(f'    {{"{name}", Group::{group.capitalize()}, {table}, {lhs}, {rhs}}},')
    return "\n".join(result + ["static constexpr Rule rules[] = {", *entries, "};", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=DEFAULT / "rules.json")
    parser.add_argument("-o", type=Path, default=DEFAULT / "Rules.inc")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        output = publish(args.source.read_bytes())
        if args.check:
            require(output == args.o.read_text(), "stale generated library")
        else:
            args.o.write_text(output)
    except (ValueError, RecursionError, OSError) as exc:
        parser.error(str(exc))
