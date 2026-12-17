# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Keep the dynamic ABI and reject a stale grid or scalar before launching."""
import pytest
import torch
import triton
import triton.language as tl
from triton.backends.ascend.compute_rules import specialize_indices


@triton.jit
def _digits(out, tile: tl.constexpr, divisor, bias):
    i = tl.program_id(0) * tile + tl.arange(0, tile)
    tl.store(out + i, (i - bias) % divisor)


def test_compute_input_cache_and_launch():
    out = torch.empty(64, device="npu", dtype=torch.int32)
    fn = specialize_indices(_digits, "divisor", "bias")

    def run(grid, divisor, bias):
        k = fn[(grid, )](out, 16, divisor, bias, block_batching_factor=1)
        x = torch.arange(16 * grid, dtype=torch.int32) - bias
        assert torch.equal(out[:16 * grid].cpu(), torch.fmod(x, divisor))
        return k

    # Grid 2 fits abs(i-3) < 32. Grid 3 has lanes outside that range.
    k = run(2, 32, 3)
    assert "arith.remsi" not in k.asm["ttir"]
    assert k.hash == run(2, 32, 3).hash
    assert k.hash != run(3, 32, 3).hash
    assert k.hash != run(2, 16, 3).hash
    assert k.hash != run(2, 32, 1).hash  # 1 is normally specialized to constexpr.
    args = (out, 16, 32, 3)
    k[(2, 1, 1)](*args)
    for grid, values in [((3, 1, 1), args), ((2, 1, 1), (out, 16, 16, 3)), ((2, 1, 1), (out, 16, 32, 4))]:
        with pytest.raises(ValueError, match="specialized compute"):
            k[grid](*values)
    plain = _digits[(2, )](*args, block_batching_factor=1)
    assert plain.metadata.compute_rule_launch is None
    assert plain.hash != k.hash
    assert torch.equal(out[:32].cpu(), torch.fmod(torch.arange(32, dtype=torch.int32) - 3, 32))
