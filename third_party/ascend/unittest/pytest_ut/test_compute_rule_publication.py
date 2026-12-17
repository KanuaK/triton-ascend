# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Offline rule authoring checks. Normal builds use the checked-in table."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.backend("none")
pytest.importorskip("z3")
TOOLS = Path(__file__).resolve().parents[2] / "tools"
SPEC = importlib.util.spec_from_file_location("rule_publisher", TOOLS / "compile_graph_rules.py")
compiler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compiler)
SOURCE = (compiler.DEFAULT / "rules.json").read_bytes()
RULES = {r["id"]: r for r in json.loads(SOURCE)["rules"]}


def publish(*rules):
    return compiler.publish(json.dumps({"schema_version": 1, "rules": rules}).encode())


def test_library_is_current():
    assert compiler.publish(SOURCE) == (compiler.DEFAULT / "Rules.inc").read_text()


@pytest.mark.parametrize("name", RULES)
def test_independent_publication(name):
    assert f'"{name}", Group::' in publish(RULES[name])


@pytest.mark.parametrize("record", [None, {}, {"id": "missing_fields"}, dict(RULES["page_number"], id=1)])
def test_bad_record(record):
    with pytest.raises(ValueError, match="rule 0"):
        publish(record)


def test_negative_match_literal():
    table = publish(dict(id="identity", group="optional", widths=[32, 64], inputs={"x": "int"},
                         lhs=["arith.andi", "x", -1], rhs="x"))
    assert '{"literal", 32, 4294967295}' in table
    assert '{"literal", 64, -1}' in table


def test_sign_bit_literal():
    sign = -(1 << 63)
    rule = dict(id="cancel_sign_bit", widths=[64], inputs={"x": "int"},
                lhs=["arith.xori", ["arith.xori", "x", sign], sign], rhs="x")
    assert publish(rule).count('{"literal", 64, INT64_MIN}') == 2
    with pytest.raises(ValueError, match="invalid literal"):
        publish(dict(rule, lhs=["arith.xori", "x", sign - 1]))


def test_duplicate_ids_and_duplicate_programs():
    rule = RULES["eq_u32"]
    with pytest.raises(ValueError, match="duplicate id"):
        publish(rule, rule)
    with pytest.raises(ValueError, match="duplicate rule"):
        publish(rule, dict(rule, id="other_id"))
    with pytest.raises(ValueError, match="duplicate JSON key"):
        compiler.publish(b'{"schema_version":1,"schema_version":2,"rules":[]}')


def test_wrong_semantics():
    with pytest.raises(ValueError, match="not proved"):
        publish(dict(RULES["and_u32"], rhs=RULES["or_u32"]["rhs"]))
    with pytest.raises(ValueError, match="not proved"):
        publish(dict(RULES["signed_shift_u32"], inputs={"x": "int", "s": "shift32"}))
    with pytest.raises(ValueError, match="not proved"):
        publish(dict(RULES["page_number"], defined=[]))
    with pytest.raises(ValueError, match="not proved"):
        publish(dict(RULES["page_offset"], ranges={"tile": [0, 67108864], "lane": [0, 31]}))


def test_select_is_lazy():
    # Replacing select(p,x,x) by x loses a poison condition.
    with pytest.raises(ValueError, match="not proved"):
        publish(dict(id="unsafe", inputs={"p": "bool", "x": "int"}, widths=[32],
                     lhs=["arith.select", "p", "x", "x"], rhs="x"))


@pytest.mark.parametrize("divisor", [0, -1, "tile", True])
def test_immediate_ub(divisor):
    with pytest.raises(ValueError, match="positive immediate"):
        publish(dict(RULES["page_number"], rhs=["tt.splat", ["arith.divsi", "tile", divisor]]))


@pytest.mark.parametrize("updates", [
    {"group": []}, {"inputs": {"a": {}}}, {"defined": [{}]},
    {"widths": [16]}, {"widths": [32, 32]}, {"group": "dot"}, {"group": "count"},
    {"ranges": {"tile": [3, 1]}}, {"ranges": {"missing": [0, 1]}}, {"defined": ["missing"]},
    {"origin_id": 1}, {"rhs": ["tt.splat", "lane"]}, {"rhs": ["tt.load", "lane"]},
    {"rhs": ["arith.addi", "tile", "lane"]}, {"rhs": ["arith.addi", "lane"]},
    {"rhs": ["arith.extui", "lane"]}, {"rhs": "new_input"}, {"rhs": []},
])
def test_schema_and_types(updates):
    with pytest.raises(ValueError):
        publish(dict(RULES["page_number"], **updates))


def test_budget():
    expr = "lane"
    for _ in range(20):
        expr = ["arith.addi", expr, 0]
    with pytest.raises(ValueError, match="deep"):
        publish(dict(RULES["page_number"], rhs=expr))


def test_permutation_and_aggregate():
    with pytest.raises(ValueError, match="permutation mismatch"):
        rule = copy.deepcopy(RULES["permute_broadcast_add"])
        rule["rhs"][1] = ["tt.broadcast", "a"]
        publish(rule)
    with pytest.raises(ValueError):
        publish(dict(RULES["dot_unary"], lhs=["chain", "x"]))
    with pytest.raises(ValueError, match="not proved"):
        rule = copy.deepcopy(RULES["ignore_invalid_bins"])
        rule["rhs"][1][-1] = 0
        publish(rule)
    with pytest.raises(ValueError, match="nonlinear"):
        rule = copy.deepcopy(RULES["ignore_invalid_bins"])
        rule["lhs"][2] = ["arith.muli", rule["lhs"][2], rule["lhs"][2]]
        publish(rule)


def test_enumerator_recertification():
    spec = importlib.util.spec_from_file_location("rule_importer", TOOLS / "import_graph_rules.py")
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)

    def graph(key, op, *args, attrs="{}"):
        return dict(graph_hash=key, operation_name=op, attributes=attrs, result_type="tensor<8xi32>",
                    operand_hashes=list(args), effect_kind=0)

    lhs = graph("pair", "arith.andi", "x", "x")
    db = dict(graphs=[graph("x", "ags.input", attrs="{ags.symbol_id = 0 : i64}"), lhs],
              entries=[dict(lhs_graph_hash="pair", candidates=[dict(root_graph_hash="x")])])

    def candidate():
        return importer.import_entry(db, "digest", "pair", [32, 64])

    assert "enum_pair_64" in publish(candidate())
    lhs["operation_name"] = "arith.xori"
    with pytest.raises(ValueError, match="enum_pair .*not proved"):
        publish(candidate())
    lhs["effect_kind"] = 1
    with pytest.raises(ValueError, match="effectful"):
        candidate()
    lhs.update(effect_kind=0, operand_hashes=["x", "pair"])
    with pytest.raises(ValueError, match="cycle"):
        candidate()


@pytest.mark.parametrize("name,updates", [
    ("bounded_remainder", {"magnitude_lt": {}}),
    ("bounded_remainder", {"magnitude_lt": {"x": "x"}}),
    ("bounded_remainder", {"ranges": {"x": [0, 10]}}),
    ("pow2_divide", {"inputs": {"x": "int", "d": "positive"}}),
    ("pow2_remainder", {"ranges": {}}),
    ("low_digit", {"ranges": {"x": [-1, 2147483647]}}),
    ("join_digits", {"inputs": {"x": "int", "d": "int"}}),
    ("join_digits", {"widths": [64]}),
    ("join_digits", {"group": "optional"}),
])
def test_coordinate_preconditions(name, updates):
    with pytest.raises(ValueError):
        publish(dict(RULES[name], **updates))


def test_reversed_join_uses_existing_schema():
    src = RULES["join_digits"]
    op, high, low = src["lhs"]
    table = publish(dict(src, id="reversed_join", lhs=[op, low, high]))
    assert '"reversed_join", Group::Coordinate' in table


def test_symbolic_signed_remainder_definition():
    # Exercise the publisher against native SRem for every positive i8
    # divisor and all dividends, including the most negative value.
    z3 = compiler.z3
    x, d = z3.BitVecs("x d", 8)
    actual, defined = compiler.evaluate("arith.remsi", [(x, True), (d, True)], None)
    solver = z3.SolverFor("QF_BV")
    solver.add(d > 0, z3.Or(z3.Not(defined), actual != z3.SRem(x, d)))
    assert solver.check() == z3.unsat
