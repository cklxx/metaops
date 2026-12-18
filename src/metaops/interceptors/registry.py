"""Custom Meta-operator registry supporting torch.library ops and standalone GPU kernels."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from ..cost_model.roofline import OpCost
from .modes import record_op_cost, suppress_aten_cost


@dataclass
class MetaOpSpec:
    """Registered Meta-operator definition binding I/O semantics and GPU cost model."""

    op_name: str
    meta_fn: Callable[..., Any]
    cost_fn: Callable[..., OpCost | None] | None = None
    torch_library_registered: bool = False


_REGISTERED_OPS: dict[str, MetaOpSpec] = {}


def wrap_meta_kernel(
    op_name: str,
    meta_fn: Callable[..., Any],
    cost_fn: Callable[..., OpCost | None] | None = None,
) -> Callable[..., Any]:
    """Wrap a Meta kernel so inner tensor helpers do not double-count and GPU cost is recorded."""

    @functools.wraps(meta_fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        with suppress_aten_cost():
            out = meta_fn(*args, **kwargs)
        if cost_fn is not None:
            cost = cost_fn(*args, **kwargs, _out=out) if _accepts_out(cost_fn) else cost_fn(*args, **kwargs)
            if cost is not None:
                record_op_cost(cost)
        return out

    _wrapped.__metaops_name__ = op_name  # type: ignore[attr-defined]
    return _wrapped


def _accepts_out(fn: Callable[..., Any]) -> bool:
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "_out" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def register_meta_op(
    op_name: str,
    meta_fn: Callable[..., Any],
    *,
    cost_fn: Callable[..., OpCost | None] | None = None,
    register_torch_library: bool = True,
) -> bool:
    """Register a Meta/Fake implementation (plus optional GPU cost model) under ``op_name``."""
    wrapped = wrap_meta_kernel(op_name, meta_fn, cost_fn=cost_fn)
    lib_ok = False
    if register_torch_library and "::" in op_name:
        try:
            torch.library.register_fake(op_name, wrapped, allow_override=True)
            lib_ok = True
        except TypeError:
            try:
                torch.library.register_fake(op_name, wrapped)
                lib_ok = True
            except Exception:
                lib_ok = False
        except Exception:
            lib_ok = False

    _REGISTERED_OPS[op_name] = MetaOpSpec(
        op_name=op_name,
        meta_fn=wrapped,
        cost_fn=cost_fn,
        torch_library_registered=lib_ok,
    )
    return lib_ok


def meta_op(
    op_name: str,
    *,
    cost_fn: Callable[..., OpCost | None] | None = None,
    register_torch_library: bool = True,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to register a custom Meta kernel under ``op_name``."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        register_meta_op(
            op_name,
            fn,
            cost_fn=cost_fn,
            register_torch_library=register_torch_library,
        )
        return _REGISTERED_OPS[op_name].meta_fn

    return _decorator


def get_registered_meta_ops() -> dict[str, Callable[..., Any]]:
    """Return a map of registered operator names to their wrapped Meta kernels."""
    return {k: v.meta_fn for k, v in _REGISTERED_OPS.items()}


def get_registered_meta_op_specs() -> dict[str, MetaOpSpec]:
    """Return full ``MetaOpSpec`` records for all registered operators."""
    return dict(_REGISTERED_OPS)
