"""Meta-ized vLLM ``vllm._custom_ops`` / ``torch.ops._C`` operators with exact I/O & GPU cost."""

from __future__ import annotations

from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ..config import pause_meta_modes
from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from ..interceptors.distributed import record_collective_cost
from ..interceptors.modes import record_op_cost, suppress_aten_cost
from ._patch_utils import ensure_module_path, patch_module_attrs
from .sgl_kernel_ops import (
    meta_awq_dequantize,
    meta_fp8_scaled_mm,
    meta_fused_add_rmsnorm,
    meta_gelu_and_mul,
    meta_gptq_gemm,
    meta_moe_align_block_size,
    meta_moe_sum,
    meta_rotary_embedding,
    meta_silu_and_mul,
    meta_topk_softmax,
)


def _is_real_cpu(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and not isinstance(t, FakeTensor) and t.device.type == "cpu"


def vllm_rms_norm(
    out: torch.Tensor,
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> None:
    """vLLM signature: ``rms_norm(out, input, weight, epsilon) -> None`` (mutates ``out`` in-place)."""
    _ = epsilon
    tokens = int(input.numel() // max(1, int(input.shape[-1])))
    hidden = int(input.shape[-1])
    record_op_cost(
        OpCost(
            op_name="vllm._C::rms_norm",
            category="norm",
            dtype=dtype_name(input),
            flops=float(4 * input.numel()),
            hbm_read_bytes=float(tensor_nbytes(input) + tensor_nbytes(weight)),
            hbm_write_bytes=float(tensor_nbytes(out)),
            lut_key=f"rmsnorm_{dtype_name(input)}",
            lut_features=(float(tokens), float(hidden)),
        )
    )
    return None


def vllm_fused_add_rms_norm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> None:
    return meta_fused_add_rmsnorm(input, residual, weight, eps=epsilon)


def vllm_silu_and_mul(out: torch.Tensor, input: torch.Tensor) -> None:
    """vLLM signature: ``silu_and_mul(out, input) -> None`` (in-place on ``out``)."""
    meta_silu_and_mul(input, out=out)
    return None


def vllm_gelu_and_mul(out: torch.Tensor, input: torch.Tensor) -> None:
    meta_gelu_and_mul(input, out=out)
    return None


def vllm_reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_cache_dtype: str = "auto",
    k_scale: torch.Tensor | float = 1.0,
    v_scale: torch.Tensor | float = 1.0,
) -> None:
    _ = (key_cache, value_cache, kv_cache_dtype, k_scale, v_scale)
    kb, vb = float(tensor_nbytes(key)), float(tensor_nbytes(value))
    sb = float(tensor_nbytes(slot_mapping))
    record_op_cost(
        OpCost(
            op_name="vllm._C::reshape_and_cache",
            category="kv_cache",
            dtype=dtype_name(key),
            flops=0.0,
            hbm_read_bytes=kb + vb + sb,
            hbm_write_bytes=kb + vb,
        )
    )
    return None


def vllm_paged_attention_v1(
    out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    scale: float,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    max_seq_len: int,
    alibi_slopes: torch.Tensor | None = None,
    kv_cache_dtype: str = "auto",
    k_scale: torch.Tensor | float = 1.0,
    v_scale: torch.Tensor | float = 1.0,
    tp_rank: int = 0,
    blocksparse_local_blocks: int = 0,
    blocksparse_vert_stride: int = 0,
    blocksparse_block_size: int = 64,
    blocksparse_head_sliding_step: int = 0,
) -> None:
    _ = (
        scale, block_tables, block_size, alibi_slopes, kv_cache_dtype, k_scale, v_scale,
        tp_rank, blocksparse_local_blocks, blocksparse_vert_stride, blocksparse_block_size,
        blocksparse_head_sliding_step,
    )
    num_seqs, num_q_heads, head_dim = int(query.shape[0]), int(query.shape[1]), int(query.shape[2])
    if _is_real_cpu(seq_lens):
        with pause_meta_modes():
            total_kv_tokens = int(seq_lens.sum().item())
    else:
        total_kv_tokens = num_seqs * max(1, int(max_seq_len))
    kv_elem_b = max(1, key_cache.element_size())
    kv_bytes = float(2 * total_kv_tokens * int(num_kv_heads) * head_dim * kv_elem_b)
    record_op_cost(
        OpCost(
            op_name="vllm._C::paged_attention_v1",
            category="attention_decode",
            dtype=dtype_name(query),
            flops=float(4 * total_kv_tokens * num_q_heads * head_dim),
            hbm_read_bytes=float(tensor_nbytes(query)) + kv_bytes,
            hbm_write_bytes=float(tensor_nbytes(out)),
            lut_key=f"attn_decode_{dtype_name(query)}",
            lut_features=(float(num_seqs), float(total_kv_tokens / max(1, num_seqs)), float(num_q_heads), float(num_kv_heads), float(head_dim)),
        )
    )
    return None


def vllm_paged_attention_v2(
    out: torch.Tensor,
    exp_sums: torch.Tensor,
    max_logits: torch.Tensor,
    tmp_out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    num_kv_heads: int,
    scale: float,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    max_seq_len: int,
    *args: Any,
    **kwargs: Any,
) -> None:
    _ = (exp_sums, max_logits, tmp_out)
    return vllm_paged_attention_v1(
        out, query, key_cache, value_cache, num_kv_heads, scale, block_tables, seq_lens, block_size, max_seq_len, *args, **kwargs
    )


def vllm_scaled_fp8_quant(
    input: torch.Tensor,
    scale: torch.Tensor | None = None,
    num_token_padding: int | None = None,
    scale_ub: torch.Tensor | None = None,
    use_per_token_if_dynamic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ = (scale_ub, use_per_token_if_dynamic)
    fp8_dt = getattr(torch, "float8_e4m3fn", torch.uint8)
    shape = list(input.shape)
    if num_token_padding is not None and len(shape) >= 2:
        shape[0] = max(shape[0], int(num_token_padding))
    with suppress_aten_cost():
        out = torch.empty(tuple(shape), dtype=fp8_dt, device=input.device)
        if scale is not None:
            out_scale = scale
        elif use_per_token_if_dynamic:
            out_scale = torch.empty((shape[0], 1), dtype=torch.float32, device=input.device)
        else:
            out_scale = torch.empty((1,), dtype=torch.float32, device=input.device)
    record_op_cost(
        OpCost(
            op_name="vllm._C::scaled_fp8_quant",
            category="quant",
            dtype=dtype_name(input),
            flops=float(3 * input.numel()),
            hbm_read_bytes=float(tensor_nbytes(input)),
            hbm_write_bytes=float(tensor_nbytes(out) + tensor_nbytes(out_scale)),
        )
    )
    return out, out_scale


def vllm_cutlass_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return meta_fp8_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=bias)


def vllm_custom_all_reduce(
    inp: torch.Tensor,
    *,
    world_size: int | None = None,
) -> torch.Tensor:
    record_collective_cost("all_reduce", inp, world_size=world_size, op_name="vllm._C::custom_all_reduce")
    return inp


def patch_vllm_custom_ops(*, always_meta: bool = False) -> list[str]:
    """Patch installed ``vllm._custom_ops`` (or inject a drop-in module on nodes without vLLM)."""
    try:
        import vllm._custom_ops as ops  # type: ignore[import-not-found]
    except Exception:
        ops = ensure_module_path("vllm._custom_ops")
        ensure_module_path("vllm._C")
        always_meta = True

    mapping: dict[str, Any] = {
        "rms_norm": vllm_rms_norm,
        "fused_add_rms_norm": vllm_fused_add_rms_norm,
        "rotary_embedding": meta_rotary_embedding,
        "silu_and_mul": vllm_silu_and_mul,
        "gelu_and_mul": vllm_gelu_and_mul,
        "reshape_and_cache": vllm_reshape_and_cache,
        "reshape_and_cache_flash": vllm_reshape_and_cache,
        "paged_attention_v1": vllm_paged_attention_v1,
        "paged_attention_v2": vllm_paged_attention_v2,
        "cutlass_scaled_mm": vllm_cutlass_scaled_mm,
        "scaled_fp8_quant": vllm_scaled_fp8_quant,
        "awq_dequantize": meta_awq_dequantize,
        "gptq_gemm": meta_gptq_gemm,
        "moe_align_block_size": meta_moe_align_block_size,
        "topk_softmax": meta_topk_softmax,
        "moe_sum": meta_moe_sum,
        "custom_all_reduce": vllm_custom_all_reduce,
    }
    patch_module_attrs(ops, mapping, always_meta=always_meta)
    return sorted(mapping.keys())
