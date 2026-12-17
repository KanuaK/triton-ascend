# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Opt-in specialization for flat, ordinary Ascend JIT launches."""

from triton.runtime.jit import KernelInterface


def _i32(value):
    return type(value) is int and -(1 << 31) <= value < (1 << 31)


def validate_launch(launch):
    # JSON metadata round trips through a list. Options and cache keys use tuples.
    if (type(launch) not in (tuple, list) or len(launch) < 3
            or not all(_i32(x) and x > 0 for x in launch[:3])
            or not all(x is None or _i32(x) for x in launch[3:])):
        raise ValueError("expected a positive i32 grid and optional i32 compute inputs")
    return tuple(launch)


def _flat(sig):
    return isinstance(sig, str) and not sig.startswith("tensordesc")


def checked_launcher(native, launch, signature, constants):
    """Map TTIR argument slots back to the unflattened launcher ABI exactly once."""
    launch = validate_launch(launch)
    guards = list(enumerate(launch[:3]))
    slot = 3
    for i, sig in signature.items():
        if sig == "constexpr" or i in constants or (i, ) in constants:
            continue
        if not _flat(sig) or slot >= len(launch):
            raise ValueError("unsupported compute input layout")
        value = launch[slot]
        if value is not None:
            if sig != "i32":
                raise ValueError("expected i32 compute input")
            # Three dimensions, stream, function, two metadata objects and two hooks.
            guards.append((9 + i, value))
        slot += 1
    if slot != len(launch):
        raise ValueError("compute input count does not match kernel signature")

    def run(*args, **kwargs):
        for i, wanted in guards:
            if i >= len(args) or type(args[i]) is not int or args[i] != wanted:
                raise ValueError("launch does not match specialized compute inputs")
        return native(*args, **kwargs)

    return run


class _IndexKernel(KernelInterface):

    def __init__(self, fn, names):
        self.fn = fn
        self.names = frozenset(names)
        if not self.names.issubset(fn.arg_names):
            raise ValueError("unknown compute input name")

    def run(self, *args, grid, warmup, **kwargs):
        from triton.runtime import driver
        if "compute_rule_launch" in kwargs:
            raise ValueError("compute_rule_launch is derived from the JIT arguments")
        if kwargs.get("block_batching_factor", 1) == 1 and kwargs.get("enable_graph_optimize", True):
            # Use the ordinary binder. In particular 1 and None may be constexpr
            # even without an annotation and do not occupy TTIR argument slots.
            binder = self.fn.device_caches[driver.active.get_current_device()][4]
            bound, specs, _ = binder(*args, **kwargs)
            grid = tuple(grid(bound) if callable(grid) else grid)
            inputs = []
            for (name, value), (sig, _) in zip(bound.items(), specs):
                if sig == "constexpr":
                    continue
                if not _flat(sig) or (name in self.names and (sig != "i32" or not _i32(value))):
                    break
                inputs.append(value if name in self.names else None)
            else:
                if 1 <= len(grid) <= 3 and all(_i32(n) and n > 0 for n in grid):
                    kwargs["compute_rule_launch"] = (*grid, *((1, ) * (3 - len(grid))), *inputs)
                    kwargs.setdefault("compute_rule_mask", 11)
        return self.fn.run(*args, grid=grid, warmup=warmup, **kwargs)


def specialize_indices(fn, *scalar_names):
    """Specialize an Ascend JIT function on grid and named i32 arguments.

    Use only for a bounded set of recurring shapes. Each distinct tuple can
    compile another binary. Unsupported signatures use the original kernel.
    """
    return _IndexKernel(fn, scalar_names)
