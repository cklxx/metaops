"""Triton ``@triton.jit`` kernel interceptor (``kernel[grid](*args, **kwargs)``).

Allows unmodified SGLang / vLLM / Megatron code calling Triton kernels to run on pure CPU:
  - Metadata/index kernels (e.g. ``create_flashinfer_kv_indices_triton``) run exact CPU logic.
  - Compute kernels (e.g. ``extend_attention_fwd``, ``decode_attention_fwd``, ``fused_moe_kernel``)
    execute Meta I/O semantics and record roofline GPU compute costs without LLVM/PTX compilation.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any

import torch

from ..config import is_meta_paused
from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from .modes import get_active_clock, record_op_cost, suppress_aten_cost

_TRITON_HOOK_INSTALLED = False
_TRITON_REGISTRY: dict[str, Callable[..., Any]] = {}
_TRITON_INTERCEPT_ALWAYS = False


def register_triton_meta(
    kernel_name: str,
    fn: Callable[..., Any] | None = None,
) -> Any:
    """Register a CPU/Meta handler for a ``@triton.jit`` kernel by short or qualified name.

    Handler signature: ``fn(grid, *args, **kwargs) -> Any``.
    """

    def _decorator(impl: Callable[..., Any]) -> Callable[..., Any]:
        _TRITON_REGISTRY[kernel_name] = impl
        return impl

    if fn is not None:
        return _decorator(fn)
    return _decorator


def get_registered_triton_kernels() -> dict[str, Callable[..., Any]]:
    return dict(_TRITON_REGISTRY)


def _should_intercept_triton() -> bool:
    if is_meta_paused():
        return False
    if _TRITON_INTERCEPT_ALWAYS:
        return True
    if get_active_clock() is not None:
        return True
    return torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None


def _estimate_generic_triton_cost(
    kernel_name: str,
    grid: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> OpCost:
    """Heuristic fallback cost for unregistered Triton compute kernels."""
    tensors = [a for a in args if isinstance(a, torch.Tensor)] + [
        v for v in kwargs.values() if isinstance(v, torch.Tensor)
    ]
    total_bytes = sum(tensor_nbytes(t) for t in tensors)
    first = tensors[0] if tensors else None
    # Rough grid scale
    if callable(grid):
        grid_elems = 1
    elif isinstance(grid, (tuple, list)):
        grid_elems = math.prod(max(1, int(x)) for x in grid)
    else:
        grid_elems = max(1, int(grid)) if isinstance(grid, int) else 1

    lname = kernel_name.lower()
    if "moe" in lname or "gemm" in lname or "matmul" in lname:
        cat = "moe_gemm" if "moe" in lname else "gemm"
        flops = float(max(total_bytes * 8, grid_elems * 4096))
    elif "decode" in lname and "att" in lname:
        cat = "attention_decode"
        flops = float(total_bytes * 4)
    elif "extend" in lname or "prefill" in lname or "flash" in lname:
        cat = "attention_prefill"
        flops = float(max(total_bytes * 16, grid_elems * 8192))
    elif "norm" in lname:
        cat = "norm"
        flops = float(total_bytes * 2)
    elif "kv" in lname or "cache" in lname:
        cat = "kv_cache"
        flops = float(total_bytes)
    else:
        cat = "elementwise"
        flops = float(total_bytes * 2)

    return OpCost(
        op_name=f"triton::{kernel_name}",
        category=cat,
        dtype=dtype_name(first),
        flops=flops,
        hbm_read_bytes=float(total_bytes),
        hbm_write_bytes=float(total_bytes) * 0.25,
    )


def _lookup_handler(kernel_fn: Any) -> tuple[str, Callable[..., Any] | None]:
    short_name = getattr(kernel_fn, "__name__", str(kernel_fn))
    mod_name = getattr(kernel_fn, "__module__", "")
    qual = f"{mod_name}.{short_name}" if mod_name else short_name
    if qual in _TRITON_REGISTRY:
        return qual, _TRITON_REGISTRY[qual]
    if short_name in _TRITON_REGISTRY:
        return short_name, _TRITON_REGISTRY[short_name]
    return short_name, None


def install_triton_interceptor(*, always: bool = False) -> bool:
    """Idempotently hook ``triton.runtime.jit.JITFunction.__getitem__`` (and Autotuner)."""
    global _TRITON_HOOK_INSTALLED, _TRITON_INTERCEPT_ALWAYS
    if always:
        _TRITON_INTERCEPT_ALWAYS = True
    if _TRITON_HOOK_INSTALLED:
        return True

    try:
        from triton.runtime.jit import JITFunction
    except ImportError:
        return False

    _TRITON_HOOK_INSTALLED = True
    orig_getitem = JITFunction.__getitem__

    @functools.wraps(orig_getitem)
    def _meta_triton_getitem(self: Any, grid: Any) -> Any:
        if not _should_intercept_triton():
            return orig_getitem(self, grid)

        inner_fn = getattr(self, "fn", self)
        kname, handler = _lookup_handler(inner_fn)

        def _launcher(*args: Any, **kwargs: Any) -> Any:
            if handler is not None:
                with suppress_aten_cost():
                    return handler(grid, *args, **kwargs)
            cost = _estimate_generic_triton_cost(kname, grid, args, kwargs)
            record_op_cost(cost)
            return None

        return _launcher

    JITFunction.__getitem__ = _meta_triton_getitem  # type: ignore[method-assign]

    # Also intercept triton.runtime.autotuner.Autotuner.__getitem__ if present
    try:
        from triton.runtime.autotuner import Autotuner

        orig_auto_getitem = Autotuner.__getitem__

        @functools.wraps(orig_auto_getitem)
        def _meta_autotuner_getitem(self: Any, grid: Any) -> Any:
            if not _should_intercept_triton():
                return orig_auto_getitem(self, grid)
            base_fn = getattr(getattr(self, "fn", self), "fn", getattr(self, "fn", self))
            kname, handler = _lookup_handler(base_fn)

            def _launcher(*args: Any, **kwargs: Any) -> Any:
                if handler is not None:
                    with suppress_aten_cost():
                        return handler(grid, *args, **kwargs)
                cost = _estimate_generic_triton_cost(kname, grid, args, kwargs)
                record_op_cost(cost)
                return None

            return _launcher

        Autotuner.__getitem__ = _meta_autotuner_getitem  # type: ignore[method-assign]
    except Exception:
        pass

    return True
