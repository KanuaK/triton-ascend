# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""The executable guard also applies to direct calls bypassing JIT lookup."""
import pytest

from triton.backends.ascend.compute_rules import checked_launcher, specialize_indices, validate_launch

pytestmark = pytest.mark.backend("none")


@pytest.mark.parametrize("launch", [
    (), (1, 2), (2, 0, 1), (None, 1, 1), (1, 2**31, 3), (True, 1, 1),
    (1, 1, 1, 1.5), (1, 1, 1, False), (2, 1, 1, 2**31), (1, 1, 1, -(2**31) - 1)
])
def test_invalid_launch(launch):
    with pytest.raises(ValueError):
        validate_launch(launch)


def test_guard_original_indices():
    seen = []
    sig = {0: "*fp32", 1: "constexpr", 2: "i32", 3: "i32"}
    run = checked_launcher(lambda *a: seen.append(a), [5, 1, 1, None, 7], sig, {(2, )})
    args = [5, 1, 1, None, None, None, None, None, None, object(), 1, 16, 7]
    run(*args)
    for pos, val in ((0, 6), (1, True), (2, 0), (12, 7.0), (12, 8)):
        bad = args.copy()
        bad[pos] = val
        with pytest.raises(ValueError):
            run(*bad)
    with pytest.raises(ValueError):
        run(*args[:-1])
    assert seen == [tuple(args)]


@pytest.mark.parametrize("sig", ["i64", "u32", "*i32", "tensordesc", ("i32", ), "constexpr"])
def test_signature_guard(sig):
    with pytest.raises(ValueError):
        checked_launcher(None, (4, 1, 1, 8), {0: sig}, ())


def test_runtime_contract(monkeypatch):
    from triton.runtime import driver
    from types import SimpleNamespace
    monkeypatch.setattr(driver, "_active", SimpleNamespace(get_current_device=lambda: 0))

    def binder(x, n, **kwargs):
        dtype = "i32" if type(n) is int else "fp32"
        return {"x": x, "n": n}, [("*fp32", None), (dtype, None)], {}

    fn = SimpleNamespace(arg_names=["x", "n"], device_caches={0: [None] * 4 + [binder]},
                         run=lambda *a, **kw: kw)
    with pytest.raises(ValueError):
        specialize_indices(fn, "missing")
    k = specialize_indices(fn, "n")
    assert k[lambda b: (b["n"] // 4, )](None, 8)["compute_rule_launch"] == (2, 1, 1, None, 8)
    assert k[(2, )](None, 9)["compute_rule_launch"] == (2, 1, 1, None, 9)
    assert k[(3, )](None, 8)["compute_rule_launch"] == (3, 1, 1, None, 8)
    assert "compute_rule_launch" not in k[(0, )](None, 8)
    assert "compute_rule_launch" not in k[(2, )](None, 8.0)
    assert "compute_rule_launch" not in k[(2, )](None, 8, enable_graph_optimize=False)
    assert "compute_rule_launch" not in k[(2, )](None, 8, block_batching_factor="auto")
    with pytest.raises(ValueError):
        k[(2, )](None, 8, compute_rule_launch=(1, 1, 1))
