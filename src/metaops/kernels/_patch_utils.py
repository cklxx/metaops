"""Shared helpers for building and patching Meta kernel libraries."""

from __future__ import annotations

import functools
import sys
import types
from collections.abc import Callable
from typing import Any

import torch

from ..config import is_meta_paused
from ..interceptors.modes import get_active_clock


def ensure_module_path(dotted: str) -> types.ModuleType:
    """Ensure a module hierarchy exists in ``sys.modules`` and return the leaf module."""
    parts = dotted.split(".")
    cur_name = ""
    parent: types.ModuleType | None = None
    mod: types.ModuleType | None = None
    for part in parts:
        cur_name = f"{cur_name}.{part}" if cur_name else part
        mod = sys.modules.get(cur_name)
        if mod is None:
            mod = types.ModuleType(cur_name)
            sys.modules[cur_name] = mod
        if parent is not None and not hasattr(parent, part):
            setattr(parent, part, mod)
        parent = mod
    assert mod is not None
    return mod


def is_meta_dispatch_active() -> bool:
    """Return True if MetaOps should intercept a non-native kernel call right now."""
    if is_meta_paused():
        return False
    if get_active_clock() is not None:
        return True
    return torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None


def make_dispatch_proxy(
    orig_fn: Callable[..., Any] | None,
    meta_fn: Callable[..., Any],
    *,
    always_meta: bool = False,
) -> Callable[..., Any]:
    """Dispatch to ``meta_fn`` when MetaOps is active (or ``orig_fn`` is absent), else ``orig_fn``."""
    if orig_fn is None or always_meta:
        return meta_fn

    @functools.wraps(orig_fn)
    def _proxy(*args: Any, **kwargs: Any) -> Any:
        if is_meta_dispatch_active():
            return meta_fn(*args, **kwargs)
        return orig_fn(*args, **kwargs)

    return _proxy


def patch_module_attrs(
    module: types.ModuleType,
    mapping: dict[str, Any],
    *,
    always_meta: bool = False,
) -> None:
    """Patch functions/classes on ``module`` with Meta proxies (preserving originals when present)."""
    for attr, replacement in mapping.items():
        orig = getattr(module, attr, None)
        if isinstance(replacement, type):
            if orig is None or always_meta:
                setattr(module, attr, replacement)
            else:
                setattr(module, attr, replacement)
        elif callable(replacement):
            setattr(
                module,
                attr,
                make_dispatch_proxy(
                    orig if callable(orig) else None,
                    replacement,
                    always_meta=always_meta,
                ),
            )
        else:
            setattr(module, attr, replacement)
