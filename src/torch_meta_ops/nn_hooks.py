"""Module, Parameter, and Optimizer lifecycle guards for FakeTensor execution."""

from __future__ import annotations

import functools
import threading
from collections.abc import Callable
from typing import Any

import torch
import torch._subclasses.fake_tensor as _ft_mod
from torch._subclasses.fake_tensor import FakeTensor

_NN_HOOKS_INSTALLED = False


def has_fake_tensor(t: Any) -> bool:
    """Return True if ``t`` or its underlying ``.data`` is a ``FakeTensor``."""
    return (
        isinstance(t, FakeTensor)
        or _ft_mod.is_fake(t)
        or (
            isinstance(t, torch.Tensor)
            and (isinstance(t.data, FakeTensor) or _ft_mod.is_fake(t.data))
        )
    )


def install_nn_hooks() -> None:
    """Idempotently install shared-weight preservation, safe swap_tensors, and fused-optimizer guards."""
    global _NN_HOOKS_INSTALLED
    if _NN_HOOKS_INSTALLED:
        return
    _NN_HOOKS_INSTALLED = True

    # 1. Preserve shared Parameter identity (e.g. tie_word_embeddings) across Module._apply.
    orig_module_apply = torch.nn.Module._apply
    apply_state = threading.local()

    def _tie_preserving_apply(self: torch.nn.Module, fn: Callable[..., Any], recurse: bool = True):
        depth = getattr(apply_state, "depth", 0)
        is_top = depth == 0
        shared_groups: list[list[tuple[torch.nn.Module, str]]] = []
        if is_top and recurse:
            by_id: dict[int, list[tuple[torch.nn.Module, str]]] = {}
            for m in self.modules():
                for k, p in m._parameters.items():
                    if p is not None:
                        by_id.setdefault(id(p), []).append((m, k))
            shared_groups = [locs for locs in by_id.values() if len(locs) > 1]
        apply_state.depth = depth + 1
        try:
            res = orig_module_apply(self, fn, recurse=recurse)
        finally:
            apply_state.depth = depth
        if shared_groups:
            for locs in shared_groups:
                m0, k0 = locs[0]
                canonical = m0._parameters.get(k0)
                if canonical is not None:
                    for m_other, k_other in locs[1:]:
                        m_other._parameters[k_other] = canonical
        return res

    torch.nn.Module._apply = _tie_preserving_apply  # type: ignore[method-assign]

    # 2. Safe swap_tensors when FakeTensor parameters are swapped by FSDP2 / HF wrappers.
    orig_swap = torch.utils.swap_tensors

    def _safe_swap(t1: Any, t2: Any) -> Any:
        if has_fake_tensor(t1) or has_fake_tensor(t2):
            if isinstance(t1, torch.nn.Parameter):
                t1.data = t2.data
                return None
        try:
            return orig_swap(t1, t2)
        except RuntimeError as exc:
            if "weakref" in str(exc) and isinstance(t1, torch.Tensor):
                t1.data = t2.data
                return None
            raise

    torch.utils.swap_tensors = _safe_swap

    # 3. Guard CUDA-only fused=True on Adam / AdamW so unmodified GPU training scripts run on CPU.
    for opt_cls in (torch.optim.Adam, torch.optim.AdamW):
        orig_init = opt_cls.__init__

        @functools.wraps(orig_init)
        def _meta_opt_init(self: Any, *a: Any, _orig: Any = orig_init, **kw: Any) -> Any:
            if kw.get("fused") is True:
                kw = {**kw, "fused": False}
            return _orig(self, *a, **kw)

        opt_cls.__init__ = _meta_opt_init  # type: ignore[method-assign]
