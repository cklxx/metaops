"""Autograd-preserving Meta kernels for FlashAttention (forward + backward + GPU roofline)."""

from __future__ import annotations

from typing import Any

import torch

from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from ..interceptors.modes import record_op_cost, suppress_aten_cost
from ._patch_utils import ensure_module_path, patch_module_attrs


class _MetaFlashAttnFunc(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool = False,
        return_attn_probs: bool = False,
    ) -> Any:
        ctx.save_for_backward(q, k, v)
        ctx.causal = bool(causal)
        with suppress_aten_cost():
            out = torch.empty_like(q)
            b, sq, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
            sk = int(k.shape[1])
            lse = torch.empty((b, hq, sq), dtype=torch.float32, device=q.device) if return_attn_probs else None
            s_dmask = torch.empty((b, hq, sq, sk), dtype=q.dtype, device=q.device) if return_attn_probs else None

        causal_factor = 0.5 if (causal and sq > 1) else 1.0
        cat = "attention_decode" if sq <= 2 else "attention_prefill"
        record_op_cost(
            OpCost(
                op_name="flash_attn::fwd",
                category=cat,
                dtype=dtype_name(q),
                flops=4.0 * b * hq * sq * sk * d * causal_factor,
                hbm_read_bytes=float(tensor_nbytes(q) + tensor_nbytes(k) + tensor_nbytes(v)),
                hbm_write_bytes=float(tensor_nbytes(out)),
                lut_key=f"attn_prefill_{dtype_name(q)}" if cat == "attention_prefill" else f"attn_decode_{dtype_name(q)}",
                lut_features=(float(b), float(sq), float(sk), float(hq), float(d)),
            )
        )
        return (out, lse, s_dmask) if return_attn_probs else out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        q, k, v = ctx.saved_tensors
        b, sq, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        sk = int(k.shape[1])
        causal_factor = 0.5 if (ctx.causal and sq > 1) else 1.0
        with suppress_aten_cost():
            dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
            dk = torch.empty_like(k) if ctx.needs_input_grad[1] else None
            dv = torch.empty_like(v) if ctx.needs_input_grad[2] else None
        record_op_cost(
            OpCost(
                op_name="flash_attn::bwd",
                category="attention_prefill",
                dtype=dtype_name(q),
                flops=10.0 * b * hq * sq * sk * d * causal_factor,
                hbm_read_bytes=float(2 * tensor_nbytes(q) + tensor_nbytes(k) + tensor_nbytes(v)),
                hbm_write_bytes=float(tensor_nbytes(q) + tensor_nbytes(k) + tensor_nbytes(v)),
            )
        )
        return dq, dk, dv, None, None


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
    _ = (dropout_p, softmax_scale, window_size, softcap, alibi_slopes, deterministic)
    return _MetaFlashAttnFunc.apply(q, k, v, bool(causal), bool(return_attn_probs))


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
        causal: bool = False,
        return_attn_probs: bool = False,
    ) -> Any:
        ctx.save_for_backward(q, k, v)
        ctx.max_seqlen_q = int(max_seqlen_q)
        ctx.max_seqlen_k = int(max_seqlen_k)
        ctx.causal = bool(causal)
        with suppress_aten_cost():
            out = torch.empty_like(q)
            batch = max(1, int(cu_seqlens_q.shape[0]) - 1)
            hq, d = int(q.shape[1]), int(q.shape[2])
            lse = torch.empty((batch, hq, int(max_seqlen_q)), dtype=torch.float32, device=q.device) if return_attn_probs else None
            s_dmask = torch.empty((batch, hq, int(max_seqlen_q), int(max_seqlen_k)), dtype=q.dtype, device=q.device) if return_attn_probs else None

        causal_factor = 0.5 if (causal and max_seqlen_q > 1) else 1.0
        total_q = int(q.shape[0])
        record_op_cost(
            OpCost(
                op_name="flash_attn::varlen_fwd",
                category="attention_decode" if max_seqlen_q <= 2 else "attention_prefill",
                dtype=dtype_name(q),
                flops=4.0 * total_q * hq * max_seqlen_k * d * causal_factor,
                hbm_read_bytes=float(tensor_nbytes(q) + tensor_nbytes(k) + tensor_nbytes(v)),
                hbm_write_bytes=float(tensor_nbytes(out)),
            )
        )
        return (out, lse, s_dmask) if return_attn_probs else out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        q, k, v = ctx.saved_tensors
        with suppress_aten_cost():
            dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
            dk = torch.empty_like(k) if ctx.needs_input_grad[1] else None
            dv = torch.empty_like(v) if ctx.needs_input_grad[2] else None
        total_q, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
        causal_factor = 0.5 if (ctx.causal and ctx.max_seqlen_q > 1) else 1.0
        record_op_cost(
            OpCost(
                op_name="flash_attn::varlen_bwd",
                category="attention_prefill",
                dtype=dtype_name(q),
                flops=10.0 * total_q * hq * ctx.max_seqlen_k * d * causal_factor,
                hbm_read_bytes=float(2 * tensor_nbytes(q) + tensor_nbytes(k) + tensor_nbytes(v)),
                hbm_write_bytes=float(tensor_nbytes(q) + tensor_nbytes(k) + tensor_nbytes(v)),
            )
        )
        return dq, dk, dv, None, None, None, None, None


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
    _ = (cu_seqlens_k, dropout_p, softmax_scale, window_size, softcap, alibi_slopes, deterministic, block_table)
    return _MetaFlashAttnVarlenFunc.apply(
        q, k, v, cu_seqlens_q, int(max_seqlen_q), int(max_seqlen_k), bool(causal), bool(return_attn_probs)
    )


def meta_flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    *args: Any,
    causal: bool = False,
    return_attn_probs: bool = False,
    **kwargs: Any,
) -> Any:
    _ = (args, kwargs)
    q, k, v = qkv.unbind(dim=2)
    return _MetaFlashAttnFunc.apply(q, k, v, bool(causal), bool(return_attn_probs))


def meta_flash_attn_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    *args: Any,
    causal: bool = False,
    return_attn_probs: bool = False,
    **kwargs: Any,
) -> Any:
    _ = (args, kwargs)
    k, v = kv.unbind(dim=2)
    return _MetaFlashAttnFunc.apply(q, k, v, bool(causal), bool(return_attn_probs))


def meta_flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *args: Any,
    causal: bool = False,
    return_softmax_lse: bool = False,
    **kwargs: Any,
) -> Any:
    _ = (args, kwargs)
    with suppress_aten_cost():
        out = torch.empty_like(q)
        b, sq, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3])
        lse = torch.empty((b, hq, sq), dtype=torch.float32, device=q.device) if return_softmax_lse else None
    sk = int(k_cache.shape[1]) if k_cache.ndim >= 2 else sq
    causal_factor = 0.5 if (causal and sq > 1) else 1.0
    record_op_cost(
        OpCost(
            op_name="flash_attn::with_kvcache",
            category="attention_decode" if sq <= 2 else "attention_prefill",
            dtype=dtype_name(q),
            flops=4.0 * b * hq * sq * sk * d * causal_factor,
            hbm_read_bytes=float(tensor_nbytes(q) + tensor_nbytes(k_cache) + tensor_nbytes(v_cache)),
            hbm_write_bytes=float(tensor_nbytes(out)),
        )
    )
    return (out, lse) if return_softmax_lse else out


def patch_flash_attn(*, always_meta: bool = False) -> list[str]:
    try:
        import flash_attn as fa  # type: ignore[import-not-found]
        if getattr(fa, "__file__", None) is None:
            always_meta = True
    except Exception:
        fa = ensure_module_path("flash_attn")
        always_meta = True

    fa_if = ensure_module_path("flash_attn.flash_attn_interface")
    mapping = {
        "flash_attn_func": meta_flash_attn_func,
        "flash_attn_varlen_func": meta_flash_attn_varlen_func,
        "flash_attn_qkvpacked_func": meta_flash_attn_qkvpacked_func,
        "flash_attn_kvpacked_func": meta_flash_attn_kvpacked_func,
        "flash_attn_with_kvcache": meta_flash_attn_with_kvcache,
    }
    patch_module_attrs(fa, mapping, always_meta=always_meta)
    patch_module_attrs(fa_if, mapping, always_meta=always_meta)
    return sorted(mapping.keys())
