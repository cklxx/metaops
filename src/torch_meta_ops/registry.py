"""Custom Meta-operator registry and built-in GPU-kernel meta implementations.

Provides:
  1. ``register_meta_op`` / ``@meta_op(...)`` for ``torch.library.register_fake`` custom ops.
  2. Autograd-preserving shape/dtype meta kernels for common GPU-only LLM/RL operators:
     - FlashAttention (``flash_attn_func``, ``flash_attn_varlen_func``, ``flash_attn_qkvpacked_func``,
       ``flash_attn_kvpacked_func``, ``flash_attn_with_kvcache``)
     - Fused RMSNorm, SwiGLU, Rotary Embedding, and Fused Cross-Entropy
  3. Optional module shim installer (``install_builtin_custom_op_shims``) allowing unmodified code
     importing ``flash_attn``, ``liger_kernel``, ``apex.normalization``, or ``transformer_engine``
     to run cleanly on CPU-only nodes.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

_REGISTERED_META_OPS: dict[str, Callable[..., Any]] = {}
_INSTALLED_MODULE_SHIMS: set[str] = set()


def register_meta_op(op_name: str, fake_fn: Callable[..., Any]) -> bool:
    """Register a fake/meta kernel for a custom ``torch.library`` operator."""
    _REGISTERED_META_OPS[op_name] = fake_fn
    try:
        torch.library.register_fake(op_name, fake_fn, allow_override=True)
        return True
    except TypeError:
        try:
            torch.library.register_fake(op_name, fake_fn)
            return True
        except Exception:
            return False
    except Exception:
        return False


def meta_op(op_name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to register a custom Meta/Fake kernel under ``op_name``."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        register_meta_op(op_name, fn)
        return fn

    return _decorator


def get_registered_meta_ops() -> dict[str, Callable[..., Any]]:
    """Return a copy of all custom meta ops registered via ``register_meta_op`` / ``@meta_op``."""
    return dict(_REGISTERED_META_OPS)


def get_installed_module_shims() -> set[str]:
    """Return the set of GPU-kernel module namespaces shimmed by ``torch-meta-ops``."""
    return set(_INSTALLED_MODULE_SHIMS)


# ---------------------------------------------------------------------------
# Autograd-preserving Meta kernels for common GPU-only LLM/RL operators
# ---------------------------------------------------------------------------


class _MetaFlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_attn_probs: bool = False,
    ) -> Any:
        ctx.save_for_backward(q, k, v)
        out = torch.empty_like(q)
        if not return_attn_probs:
            return out
        # q: (B, S_q, H, D) -> softmax_lse: (B, H, S_q), S_dmask: (B, H, S_q, S_k)
        b, sq, h, _ = q.shape
        sk = k.shape[1]
        lse = torch.empty((b, h, sq), dtype=torch.float32, device=q.device)
        s_dmask = torch.empty((b, h, sq, sk), dtype=q.dtype, device=q.device)
        return out, lse, s_dmask

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        q, k, v = ctx.saved_tensors
        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        dk = torch.empty_like(k) if ctx.needs_input_grad[1] else None
        dv = torch.empty_like(v) if ctx.needs_input_grad[2] else None
        return dq, dk, dv, None


def meta_flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> Any:
    """Shape/dtype/autograd-preserving Meta kernel for ``flash_attn.flash_attn_func``."""
    _ = (dropout_p, softmax_scale, causal, window_size, softcap, alibi_slopes, deterministic)
    return _MetaFlashAttnFunc.apply(q, k, v, bool(return_attn_probs))


class _MetaFlashAttnVarlenFunc(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        return_attn_probs: bool = False,
    ) -> Any:
        ctx.save_for_backward(q, k, v)
        out = torch.empty_like(q)
        if not return_attn_probs:
            return out
        # q: (total_q, H, D)
        batch = max(1, int(cu_seqlens_q.shape[0]) - 1)
        h = int(q.shape[1])
        lse = torch.empty((batch, h, int(max_seqlen_q)), dtype=torch.float32, device=q.device)
        s_dmask = torch.empty(
            (batch, h, int(max_seqlen_q), int(max_seqlen_k)), dtype=q.dtype, device=q.device
        )
        return out, lse, s_dmask

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        q, k, v = ctx.saved_tensors
        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        dk = torch.empty_like(k) if ctx.needs_input_grad[1] else None
        dv = torch.empty_like(v) if ctx.needs_input_grad[2] else None
        return dq, dk, dv, None, None, None, None


def meta_flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: torch.Tensor | None = None,
) -> Any:
    """Shape/dtype/autograd-preserving Meta kernel for ``flash_attn.flash_attn_varlen_func``."""
    _ = (
        cu_seqlens_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        deterministic,
        block_table,
    )
    return _MetaFlashAttnVarlenFunc.apply(
        q, k, v, cu_seqlens_q, int(max_seqlen_q), int(max_seqlen_k), bool(return_attn_probs)
    )


def meta_flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    *args: Any,
    return_attn_probs: bool = False,
    **kwargs: Any,
) -> Any:
    """Meta kernel for ``flash_attn_qkvpacked_func`` where ``qkv`` has shape ``(B, S, 3, H, D)``."""
    _ = (args, kwargs)
    q, k, v = qkv.unbind(dim=2)
    return _MetaFlashAttnFunc.apply(q, k, v, bool(return_attn_probs))


def meta_flash_attn_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    *args: Any,
    return_attn_probs: bool = False,
    **kwargs: Any,
) -> Any:
    """Meta kernel for ``flash_attn_kvpacked_func`` where ``kv`` has shape ``(B, S_k, 2, H_k, D)``."""
    _ = (args, kwargs)
    k, v = kv.unbind(dim=2)
    return _MetaFlashAttnFunc.apply(q, k, v, bool(return_attn_probs))


def meta_flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *args: Any,
    return_softmax_lse: bool = False,
    **kwargs: Any,
) -> Any:
    """Meta kernel for ``flash_attn_with_kvcache`` (inference decode/prefill)."""
    _ = (k_cache, v_cache, args, kwargs)
    out = torch.empty_like(q)
    if not return_softmax_lse:
        return out
    b, sq, h, _ = q.shape
    lse = torch.empty((b, h, sq), dtype=torch.float32, device=q.device)
    return out, lse


class _MetaRmsNormFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:  # type: ignore[override]
        _ = eps
        ctx.save_for_backward(x, weight)
        return torch.empty_like(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, Any, None]:  # type: ignore[override]
        x, weight = ctx.saved_tensors
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def meta_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Autograd-preserving Meta kernel for fused RMSNorm."""
    return _MetaRmsNormFunc.apply(x, weight, float(eps))


class _MetaSwiGLUFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(gate, up)
        return torch.empty_like(gate)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, Any]:  # type: ignore[override]
        gate, up = ctx.saved_tensors
        dg = torch.empty_like(gate) if ctx.needs_input_grad[0] else None
        du = torch.empty_like(up) if ctx.needs_input_grad[1] else None
        return dg, du


def meta_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Autograd-preserving Meta kernel for fused SwiGLU."""
    return _MetaSwiGLUFunc.apply(gate, up)


class _MetaRotaryEmbFunc(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(q, k)
        return torch.empty_like(q), torch.empty_like(k)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_q: torch.Tensor, grad_k: torch.Tensor
    ) -> tuple[Any, Any, None, None]:
        q, k = ctx.saved_tensors
        dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
        dk = torch.empty_like(k) if ctx.needs_input_grad[1] else None
        return dq, dk, None, None


def meta_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *_args: Any,
    **_kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Autograd-preserving Meta kernel for fused Rotary Position Embedding."""
    return _MetaRotaryEmbFunc.apply(q, k, cos, sin)


class _MetaFusedCrossEntropyFunc(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        logits: torch.Tensor,
        targets: torch.Tensor,
        reduction: str = "mean",
    ) -> torch.Tensor:
        ctx.save_for_backward(logits)
        if reduction == "none":
            return torch.empty(tuple(targets.shape), dtype=torch.float32, device=logits.device)
        return torch.empty((), dtype=torch.float32, device=logits.device)

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor) -> tuple[Any, None, None]:  # type: ignore[override]
        (logits,) = ctx.saved_tensors
        dlogits = torch.empty_like(logits) if ctx.needs_input_grad[0] else None
        return dlogits, None, None


def meta_fused_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    reduction: str = "mean",
    **_kwargs: Any,
) -> torch.Tensor:
    """Autograd-preserving Meta kernel for fused linear / vocab cross-entropy."""
    return _MetaFusedCrossEntropyFunc.apply(logits, targets, str(reduction))


class MetaRMSNorm(nn.Module):
    """Drop-in ``nn.Module`` replacement for GPU-only ``FusedRMSNorm`` / ``LigerRMSNorm``."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, **_kwargs: Any) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return meta_rms_norm(hidden_states, self.weight, self.eps)


# ---------------------------------------------------------------------------
# Optional GPU-only library shims (flash_attn, liger_kernel, apex, TE)
# ---------------------------------------------------------------------------


def _ensure_module_path(dotted: str) -> types.ModuleType:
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


def install_builtin_custom_op_shims(
    *,
    modules: tuple[str, ...] = ("flash_attn", "liger_kernel", "apex", "transformer_engine"),
    force_override: bool = False,
) -> list[str]:
    """Install Meta-kernel shims for common GPU-only operator packages.

    By default only fills modules that are not already imported/installed, unless
    ``force_override=True`` is specified.
    """
    installed: list[str] = []

    if "flash_attn" in modules:
        should_patch = force_override
        if not should_patch:
            try:
                import flash_attn  # type: ignore[import-not-found] # noqa: F401
            except Exception:
                should_patch = True
        if should_patch:
            fa_pkg = _ensure_module_path("flash_attn")
            fa_if = _ensure_module_path("flash_attn.flash_attn_interface")
            for target_mod in (fa_pkg, fa_if):
                target_mod.flash_attn_func = meta_flash_attn_func
                target_mod.flash_attn_varlen_func = meta_flash_attn_varlen_func
                target_mod.flash_attn_qkvpacked_func = meta_flash_attn_qkvpacked_func
                target_mod.flash_attn_kvpacked_func = meta_flash_attn_kvpacked_func
                target_mod.flash_attn_with_kvcache = meta_flash_attn_with_kvcache
            _INSTALLED_MODULE_SHIMS.add("flash_attn")
            installed.append("flash_attn")

    if "liger_kernel" in modules:
        should_patch = force_override
        if not should_patch:
            try:
                import liger_kernel  # type: ignore[import-not-found] # noqa: F401
            except Exception:
                should_patch = True
        if should_patch:
            lk_ops = _ensure_module_path("liger_kernel.ops")
            lk_tr = _ensure_module_path("liger_kernel.transformers")
            lk_ops.LigerRMSNorm = MetaRMSNorm
            lk_tr.LigerRMSNorm = MetaRMSNorm
            lk_ops.liger_rotary_pos_emb = meta_rotary_emb
            lk_tr.liger_rotary_pos_emb = meta_rotary_emb
            lk_ops.LigerSwiGLUMLP = meta_swiglu
            lk_tr.LigerCrossEntropyLoss = lambda reduction="mean", **kw: (
                lambda logits, targets: meta_fused_cross_entropy(logits, targets, reduction=reduction)
            )
            _INSTALLED_MODULE_SHIMS.add("liger_kernel")
            installed.append("liger_kernel")

    if "apex" in modules:
        should_patch = force_override
        if not should_patch:
            try:
                import apex.normalization  # type: ignore[import-not-found] # noqa: F401
            except Exception:
                should_patch = True
        if should_patch:
            apex_norm = _ensure_module_path("apex.normalization")
            apex_norm.FusedRMSNorm = MetaRMSNorm
            apex_norm.FusedLayerNorm = nn.LayerNorm
            _INSTALLED_MODULE_SHIMS.add("apex")
            installed.append("apex")

    if "transformer_engine" in modules:
        should_patch = force_override
        if not should_patch:
            try:
                import transformer_engine.pytorch  # type: ignore[import-not-found] # noqa: F401
            except Exception:
                should_patch = True
        if should_patch:
            te_pt = _ensure_module_path("transformer_engine.pytorch")
            te_pt.Linear = nn.Linear
            te_pt.LayerNorm = nn.LayerNorm
            te_pt.RMSNorm = MetaRMSNorm
            _INSTALLED_MODULE_SHIMS.add("transformer_engine")
            installed.append("transformer_engine")

    return installed
