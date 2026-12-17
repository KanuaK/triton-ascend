# Authoring TTIR compute rules

Use a rule for a pure computation whose inputs, result and preconditions
fit the operations below. Keep memory dependence, scheduling and program
mapping in the existing graph analyses. A developer, an agent and the
[enumerator importer](../../../tools/import_graph_rules.py) all submit
[schema 1 source](rules.json) to the same
[offline publisher](../../../tools/compile_graph_rules.py).

## Add a rule

Consider an unencoded tensor expression with a common summand. Append this
object to the `rules` array to factor a common **left** operand. The library
already contains the right-operand variant from the enumerator.

```json
{
  "id": "factor_left_add",
  "group": "optional",
  "widths": [32],
  "inputs": {"m": "bool", "c": "int", "x": "int", "y": "int"},
  "lhs": ["arith.select", "m", ["arith.addi", "c", "x"], ["arith.addi", "c", "y"]],
  "rhs": ["arith.addi", "c", ["arith.select", "m", "x", "y"]]
}
```

The two occurrences of `c` must bind to the same stable SSA value. A
masked load without an `other` is insufficient. A select only observes
its chosen arm, so this transformation preserves poison even when the
unselected add is poisoned. With both adds private, three operations
become two. An external user of one add removes the net saving.

Adapt the `factor`, `zero_savings`, `flagged` and `masked_undef` examples
in [the optional rule tests](../../../unittest/Conversion/General/TritonToGraph/graph-rules-optional.mlir).
Use a mask to cover the disabled path. Check a second invocation and an
unrelated user. Validate the example with the normal JIT before claiming
a device benefit.

From the repository root, use an existing Ascend build and a Python
environment with Z3 for publication. The tested solver is z3-solver
4.13.4.0. Set `BUILD` to the build directory.

```bash
cd third_party/ascend
python3 tools/compile_graph_rules.py
python3 tools/compile_graph_rules.py --check
python3 -m pytest --noconftest -q unittest/pytest_ut/test_compute_rule_publication.py
ninja -C "$BUILD" triton-opt triton
TRITON_ASCEND_RULE_REPORT=1 "$BUILD/bin/triton-opt" \
  unittest/Conversion/General/TritonToGraph/graph-rules-optional.mlir \
  --graph-optimize='rule-mask=0 compute-rule-mask=4' --verify-each
```

Review and commit the source, generated [table](Rules.inc) and tests
together. CMake detects a stale source digest. CI or a reviewer can run
`--check` to regenerate the entire table in memory and compare it. The
table is a trusted build input. Changing the proof language requires
reviewing the publisher and runtime together and recertifying the source.
Keep a different schema version separate until it is explicitly imported.

To experiment with an enumeration result, select the desired graph hashes
from a v7/v8 database. This step only extracts source. It discards cost
and proof claims. For example, the right-operand rule was imported with

```bash
python3 tools/import_graph_rules.py --from-db "$DB" --lhs 09c3519f9d6e1356 -o /tmp/candidates.json
python3 tools/compile_graph_rules.py /tmp/candidates.json -o /tmp/Candidates.inc
```

Choose the desired entries and merge them into the reviewed source.
A repeated ID or program is rejected. Publication covers all requested
widths, including candidates from hand-edited JSON. No discovery, parser
or solver runs in JIT.

## Expression and proof contract

Each record has a unique lowercase identifier, input types, widths, a
left pattern and a right expression. Strings name inputs. Arrays begin
with an operation. Integers use the chosen width and booleans use i1.
An optional `origin` captures provenance. The source limit is 1 MiB, 128
records, 16 inputs per record, expression depth 16 and 64 DAG nodes per
specialization. Current library order resolves overlapping local rules.

| Input or condition | Meaning at the root |
| --- | --- |
| `int`, `scalar` | Signless integer tensor or scalar of the selected width |
| `bool` | i1 predicate, including a scalar condition accepted by select |
| `u32` | i64 tensor from i32 zero extension or a constant in [0, 2³²−1] |
| `mask32`, `shift32` | i64 splat constant in [0, 2³²−1] or [0, 31] |
| `positive`, `power2` | A captured strictly positive i32 splat constant, optionally a power of two, in a coordinate rule |
| `magnitude_lt` | A map from `int` inputs to positive captured divisors, with strict signed bounds `-d < x < d` |
| `tensor` | A tensor in a permutation proof. The dot chain carries its actual element types |
| `ranges` | Map from named i32 inputs to inclusive signed bounds. Require a conservative proof on the bound SSA value |
| `defined` | Inputs whose definedness the proof assumes. Only known literals, range values and program coordinates or counts qualify |

Use `arith.addi/subi/muli/andi/ori/xori` (write the full dialect prefix
on each operation), `arith.shrsi`, `arith.shrui`, `arith.divsi`,
`arith.remsi`, `eq`, `ule`, `arith.select`, `tt.splat`,
`arith.trunci` (64 to 32) and `arith.extui` (1 to 32 or 32 to 64).
Signed division and remainder require a positive literal or a binding
that guarantees a positive constant. Both exclude zero and MIN/-1.
Remainder with a symbolic positive divisor is modeled by subtracting
the product of the divisor and the quotient rounded toward zero. The solver checks equal values on defined executions and
equal definedness, including overshifts and lazy selection. A five
second timeout or any outcome other than unsatisfiability rejects
the proposed equivalence. Arithmetic flags outside the modeled subset
prevent matching. A repeated input also requires
[use stability](ValueFacts.cpp).

Two other proof forms have additional obligations.

* **Permutation.** Normalize the captured permutation through pointwise
  operators and broadcast, giving the same expression with the same
  permuted leaves. The runtime validates rank, order, shape and encoding.
  Optional replacements can move singleton axes when the order of the
  remaining axes is unchanged. For dot operands the captured `chain`
  is a nonempty private run of same-shape, side-effect-free unary ops.
  Element type changes are limited to truncf, extf and bitcast. Cloning
  preserves attributes. Moving the chain decreases its distance from
  the input side of the transpose and makes the transpose adjacent to dot.
* **Counting.** For every nonnegative bin, express the result as a sum
  of independent per-lane contributions. `tt.histogram` contributes one
  exactly for the selected bin. `sum` accepts a single wrapping integer
  add region and optional `reshape?`. Bin selection uses the full
  zero-based `tt.make_range`. Only linear combinations are allowed.
  The proof works modulo 2³². A single unmasked, single-use histogram
  can be replaced while other users of the count remain. This requires
  a target where out-of-range indices, including −1, contribute nothing.

For example, the attention quotient drops `lane`. The bound [0, 31]
proves the quotient stays in the same page. Its `defined` guard prevents
discarding a poisoned lane. The upper tile bound rules out signed
overflow of `tile * 32 + lane`. The loop range analysis checks a positive
step and the last increment in a wider type. An unknown bound fails a
guard.

## Grid and scalar specialization

When the divisor is dynamic, a graph rule cannot assume its value.
For a flat JIT signature with a small set of recurring shapes, specialize
only the named i32 inputs needed by the rule. Example for a function with
arguments `out`, `tile: tl.constexpr`, `divisor` and `bias`.

```python
from triton.backends.ascend.compute_rules import specialize_indices

digits_fast = specialize_indices(digits, "divisor", "bias")
digits_fast[(2, )](out, 16, 32, 3, block_batching_factor=1)
```

The [device test](../../../unittest/pytest_ut/test_compute_rule_device.py)
uses this signature. If `i` spans 0 through 31, `i - 3` is in [-3, 28].
The following rule can remove the signed remainder. A third program
takes the upper limit to 44 and the same rule must decline.

```json
{
  "id": "bounded_remainder", "group": "coordinate", "widths": [32],
  "inputs": {"x": "int", "d": "positive"},
  "magnitude_lt": {"x": "d"},
  "lhs": ["arith.remsi", "x", "d"],
  "rhs": "x"
}
```

Use either a static interval or a magnitude check on a given input.
The range analysis covers every lane, including padded lanes. It tracks
signed arithmetic through multiplication, division, masks, shifts and
absolute value. An interval containing INT_MIN cannot establish
nonnegative absolute value. A power-of-two input admits a replacement
term such as `["log2", "d"]`. Converting signed division to a logical
shift also requires a nonnegative dividend. The new patterns currently
match tensor roots. For a reversed sum, spell out the other orientation
as a separate rule and test it.

The helper binds the ordinary JIT arguments, resolves the grid once and
adds the padded grid and selected runtime values to the option key.
Each distinct tuple can compile a separate binary. Use the original
entry for shapes with little reuse. Arguments already treated as
constexpr have no TTIR slot. For runtime scalars the compiler replaces
uses at the public entry while keeping the original signature. The NPU
launcher checks the same grid and constrained argument positions before
dispatch, including direct calls on a cached compiled kernel. Exporting
the unchecked AOT launcher stub is disabled for these kernels.

An unsupported scalar type, a nonflat signature or an explicitly
requested automatic or non-unit batching factor uses the ordinary JIT
path. When the factor is omitted, the backend may select batching.
Only the unbatched pass receives program-ID upper bounds. Use an
explicit factor of 1 on both sides to isolate the graph transformation.
The specialization tuple is internal. Do not construct it by hand.

## Scheduling, deployment and rollback

| Switch | Default and scope |
| --- | --- |
| `compute_rule_mask & 1` | On for 910_95 lowering. Width reduction, including a scalar high-bit test for thresholds |
| `compute_rule_mask & 2` | On for 910_95 lowering. Bin correction elimination |
| `compute_rule_mask & 4` | Off. Opt-in rules including permutation, common additions and integer page arithmetic |
| `compute_rule_mask & 8` | Off. Opt-in i32 coordinate rules. The specialization helper defaults to mask 11 |
| `rule_mask & 2` | Existing transpose rule bit. Only dot operands A and B enter the graph scheduler |
| `enable_graph_optimize` | Existing switch for the whole graph pass |

Set `compute_rule_mask=7` on a kernel launch to enable the optional group.
Use `3` for the established set, `2` to disable narrowing alone and `1`
to disable the histogram rule alone. Use `11` for coordinates and the
established set, `15` for both opt-in groups and `0` to disable all
local groups. Mask `3` on the helper still specializes inputs. To remove
specialization as well, restore the original JIT function. Disable dot reordering separately by clearing bit 2 of the
caller's existing `rule_mask`. The CLI uses hyphens, for example
`--graph-optimize='compile-on-910-95=true compute-rule-mask=3'`.

The pre-graph greedy driver only starts at possible width or count
roots. Low-bit materialization pushes truncations through at most eight
levels of private bitwise operations and splats. A shared producer stays
wide. The optional group checks a strictly positive weighted saving
after accounting for retained uses. Coordinate rules can also break
a tie by strictly decreasing the number of nonconstant operand edges.
Compound patterns run first, followed by a second postorder walk for
coordinate division and remainder only. The two walks share the
per-function rewrite and attempt budgets. Dot plans use the existing graph epoch
and rebind before mutation. New operations must verify and the final
type must be exact before replacing the root. A failed attempt removes
its temporary operations. A weight is an estimate. Measure end-to-end
cold compilation and actual device time separately.

Install the rebuilt Python backend and native binding together. Restart
long-lived JIT workers. The cache key includes the options and the native
library digest. Set `TRITON_ASCEND_RULE_REPORT=1` for a fresh compilation
to see applied IDs and local and dot-stage times on stderr. A cache hit
does not rerun these stages. Turn off diagnostics for performance tests.
Rollback of an individual group takes effect on the next compilation.
To restore the old implementation, redeploy the previous matched Python
and native artifacts, remove new launch options, and restart workers.
