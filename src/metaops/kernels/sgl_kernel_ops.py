"""Meta-ized SGLang ``sgl_kernel`` operators with exact I/O semantics and GPU cost modeling.

Covers SGLang's non-native CUDA extensions across:
  - Elementwise & Norm: ``rmsnorm``, ``fused_add_rmsnorm``, ``gemma_rmsnorm``,
    ``gemma_fused_add_rmsnorm``, ``silu_and_mul``, ``gelu_and_mul``, ``gelu_tanh_and_mul``,
    ``rotary_embedding``, ``fused_qk_norm_rope``, ``concat_mla_k``, ``concat_mla_absorb_q``
  - Quantized GEMM & Quantization: ``fp8_scaled_mm``, ``fp8_blockwise_scaled_mm``,
    ``int8_scaled_mm``, ``bmm_fp8``, ``awq_dequantize``, ``gptq_gemm``,
    ``sgl_per_token_quant_fp8``, ``sgl_per_token_group_quant_fp8``, ``sgl_per_token_group_quant_int8``
  - MoE Routing & Compute (with REAL CPU metadata execution for alignment/routing):
    ``topk_softmax``, ``topk_sigmoid``, ``moe_fused_gate``, ``moe_align_block_size``,
    ``moe_sum``, ``moe_sum_reduce``, ``fp8_blockwise_scaled_grouped_mm``, ``fused_experts``
  - Attention / MLA / Sampling / KV Transfer:
    ``merge_state_v2``, ``cutlass_mla_decode``, ``flash_mla_with_kvcache``,
    ``top_k_renorm_probs``, ``top_p_renorm_probs``, ``fast_topk``,
    ``transfer_kv_per_layer``, ``transfer_kv_all_layer``, ``transfer_kv_per_layer_mla``,
    ``transfer_kv_all_layer_mla``
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ..config import pause_meta_modes
from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from ..interceptors.modes import record_op_cost, suppress_aten_cost
from ._patch_utils import ensure_module_path, patch_module_attrs


def _is_real_cpu_tensor(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and not isinstance(t, FakeTensor) and t.device.type == "cpu"


# ---------------------------------------------------------------------------
# 1. Elementwise, Norm, Activation, RoPE
# ---------------------------------------------------------------------------


def meta_rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
    enable_pdl: bool | None = None,
) -> torch.Tensor:
    _ = (eps, enable_pdl)
    with suppress_aten_cost():
        res = out if out is not None else torch.empty_like(input)
    tokens = int(input.numel() // max(1, int(input.shape[-1])))
    hidden = int(input.shape[-1])
    in_b = float(tensor_nbytes(input) + tensor_nbytes(weight))
    out_b = float(tensor_nbytes(res))
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::rmsnorm",
            category="norm",
            dtype=dtype_name(input),
            flops=float(4 * input.numel()),
            hbm_read_bytes=in_b,
            hbm_write_bytes=out_b,
            lut_key=f"rmsnorm_{dtype_name(input)}",
            lut_features=(float(tokens), float(hidden)),
        )
    )
    return res


def meta_fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    enable_pdl: bool | None = None,
) -> None:
    _ = (eps, enable_pdl)
    tokens = int(input.numel() // max(1, int(input.shape[-1])))
    hidden = int(input.shape[-1])
    # Reads input + residual + weight; writes updated residual + normalized input in-place.
    in_b = float(tensor_nbytes(input) + tensor_nbytes(residual) + tensor_nbytes(weight))
    out_b = float(tensor_nbytes(input) + tensor_nbytes(residual))
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::fused_add_rmsnorm",
            category="norm",
            dtype=dtype_name(input),
            flops=float(5 * input.numel()),
            hbm_read_bytes=in_b,
            hbm_write_bytes=out_b,
            lut_key=f"fused_add_rmsnorm_{dtype_name(input)}",
            lut_features=(float(tokens), float(hidden)),
        )
    )
    return None


def _meta_gated_act_and_mul(
    op_name: str,
    input: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    with suppress_aten_cost():
        if out is not None:
            res = out
        else:
            out_shape = tuple(input.shape[:-1]) + (int(input.shape[-1]) // 2,)
            res = torch.empty(out_shape, dtype=input.dtype, device=input.device)
    tokens = int(input.numel() // max(1, int(input.shape[-1])))
    inter = int(res.shape[-1])
    record_op_cost(
        OpCost(
            op_name=op_name,
            category="elementwise",
            dtype=dtype_name(input),
            flops=float(5 * res.numel()),
            hbm_read_bytes=float(tensor_nbytes(input)),
            hbm_write_bytes=float(tensor_nbytes(res)),
            lut_key=f"silu_and_mul_{dtype_name(input)}",
            lut_features=(float(tokens), float(inter)),
        )
    )
    return res


def meta_silu_and_mul(input: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _meta_gated_act_and_mul("sgl_kernel::silu_and_mul", input, out=out)


def meta_gelu_and_mul(input: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _meta_gated_act_and_mul("sgl_kernel::gelu_and_mul", input, out=out)


def meta_gelu_tanh_and_mul(input: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _meta_gated_act_and_mul("sgl_kernel::gelu_tanh_and_mul", input, out=out)


def meta_rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
) -> None:
    _ = (head_size, is_neox)
    q_b = float(tensor_nbytes(query))
    k_b = float(tensor_nbytes(key)) if isinstance(key, torch.Tensor) else 0.0
    pos_b = float(tensor_nbytes(positions))
    cs_b = float(min(tensor_nbytes(cos_sin_cache), int(positions.numel()) * int(head_size) * 4))
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::rotary_embedding",
            category="elementwise",
            dtype=dtype_name(query),
            flops=float(6 * (query.numel() + (key.numel() if isinstance(key, torch.Tensor) else 0))),
            hbm_read_bytes=q_b + k_b + pos_b + cs_b,
            hbm_write_bytes=q_b + k_b,
            lut_key=f"rotary_embedding_{dtype_name(query)}",
            lut_features=(float(positions.numel()), float(head_size)),
        )
    )
    return None


def meta_fused_qk_norm_rope(
    qkv: torch.Tensor,
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    base: float,
    is_neox: bool,
    position_ids: torch.Tensor,
    *_args: Any,
    **_kwargs: Any,
) -> None:
    _ = (num_heads_q, num_heads_k, num_heads_v, head_dim, eps, base, is_neox)
    total_b = float(tensor_nbytes(qkv) + tensor_nbytes(q_weight) + tensor_nbytes(k_weight) + tensor_nbytes(position_ids))
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::fused_qk_norm_rope",
            category="norm",
            dtype=dtype_name(qkv),
            flops=float(8 * qkv.numel()),
            hbm_read_bytes=total_b,
            hbm_write_bytes=float(tensor_nbytes(qkv)),
        )
    )
    return None


def meta_concat_mla_k(k: torch.Tensor, k_nope: torch.Tensor, k_rope: torch.Tensor) -> None:
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::concat_mla_k",
            category="elementwise",
            dtype=dtype_name(k),
            flops=0.0,
            hbm_read_bytes=float(tensor_nbytes(k_nope) + tensor_nbytes(k_rope)),
            hbm_write_bytes=float(tensor_nbytes(k)),
        )
    )
    return None


def meta_concat_mla_absorb_q(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    with suppress_aten_cost():
        out_shape = tuple(a.shape[:-1]) + (int(a.shape[-1]) + int(b.shape[-1]),)
        res = torch.empty(out_shape, dtype=a.dtype, device=a.device)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::concat_mla_absorb_q",
            category="elementwise",
            dtype=dtype_name(a),
            flops=0.0,
            hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b)),
            hbm_write_bytes=float(tensor_nbytes(res)),
        )
    )
    return res


# ---------------------------------------------------------------------------
# 2. Quantized GEMM & Per-Token/Group Quantization
# ---------------------------------------------------------------------------


def meta_fp8_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k = int(mat_a.shape[0]), int(mat_a.shape[1])
    n = int(mat_b.shape[1])
    with suppress_aten_cost():
        res = torch.empty((m, n), dtype=out_dtype, device=mat_a.device)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::fp8_scaled_mm",
            category="gemm_fp8",
            dtype="float8_e4m3fn",
            flops=2.0 * m * n * k,
            hbm_read_bytes=float(
                tensor_nbytes(mat_a)
                + tensor_nbytes(mat_b)
                + tensor_nbytes(scales_a)
                + tensor_nbytes(scales_b)
                + tensor_nbytes(bias)
            ),
            hbm_write_bytes=float(tensor_nbytes(res)),
            lut_key="gemm_fp8",
            lut_features=(float(m), float(n), float(k)),
        )
    )
    return res


def meta_fp8_blockwise_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return meta_fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype)


def meta_int8_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k = int(mat_a.shape[0]), int(mat_a.shape[1])
    n = int(mat_b.shape[1])
    with suppress_aten_cost():
        res = torch.empty((m, n), dtype=out_dtype, device=mat_a.device)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::int8_scaled_mm",
            category="gemm_fp8",
            dtype="int8",
            flops=2.0 * m * n * k,
            hbm_read_bytes=float(
                tensor_nbytes(mat_a)
                + tensor_nbytes(mat_b)
                + tensor_nbytes(scales_a)
                + tensor_nbytes(scales_b)
                + tensor_nbytes(bias)
            ),
            hbm_write_bytes=float(tensor_nbytes(res)),
            lut_key="gemm_int8",
            lut_features=(float(m), float(n), float(k)),
        )
    )
    return res


def meta_bmm_fp8(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    bs, m, k = int(A.shape[0]), int(A.shape[1]), int(A.shape[2])
    n = int(B.shape[2])
    with suppress_aten_cost():
        res = out if out is not None else torch.empty((bs, m, n), dtype=dtype, device=A.device)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::bmm_fp8",
            category="gemm_fp8",
            dtype="float8_e4m3fn",
            flops=2.0 * bs * m * n * k,
            hbm_read_bytes=float(tensor_nbytes(A) + tensor_nbytes(B) + tensor_nbytes(A_scale) + tensor_nbytes(B_scale)),
            hbm_write_bytes=float(tensor_nbytes(res)),
            lut_key="gemm_fp8",
            lut_features=(float(bs * m), float(n), float(k)),
        )
    )
    return res


def meta_awq_dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    *_args: Any,
    **_kwargs: Any,
) -> torch.Tensor:
    # AWQ packs 8 x int4 per int32 along dim=1
    k, n_packed = int(qweight.shape[0]), int(qweight.shape[1])
    out_n = n_packed * 8
    with suppress_aten_cost():
        res = torch.empty((k, out_n), dtype=scales.dtype, device=qweight.device)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::awq_dequantize",
            category="quant",
            dtype=dtype_name(scales),
            flops=float(2 * k * out_n),
            hbm_read_bytes=float(tensor_nbytes(qweight) + tensor_nbytes(scales) + tensor_nbytes(qzeros)),
            hbm_write_bytes=float(tensor_nbytes(res)),
        )
    )
    return res


def meta_gptq_gemm(
    a: torch.Tensor,
    b_q_weight: torch.Tensor,
    b_gptq_qzeros: torch.Tensor,
    b_gptq_scales: torch.Tensor,
    b_g_idx: torch.Tensor,
    use_exllama: bool,
    bit: int = 4,
    *_args: Any,
    **_kwargs: Any,
) -> torch.Tensor:
    _ = (b_g_idx, use_exllama, bit)
    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(b_gptq_scales.shape[-1])
    with suppress_aten_cost():
        res = torch.empty((m, n), dtype=a.dtype, device=a.device)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::gptq_gemm",
            category="gemm",
            dtype=dtype_name(a),
            flops=2.0 * m * n * k,
            hbm_read_bytes=float(
                tensor_nbytes(a)
                + tensor_nbytes(b_q_weight)
                + tensor_nbytes(b_gptq_qzeros)
                + tensor_nbytes(b_gptq_scales)
            ),
            hbm_write_bytes=float(tensor_nbytes(res)),
        )
    )
    return res


def meta_sgl_per_token_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor | None = None,
    output_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    fp8_dt = getattr(torch, "float8_e4m3fn", torch.uint8)
    with suppress_aten_cost():
        q = output_q if output_q is not None else torch.empty(input.shape, dtype=fp8_dt, device=input.device)
        s = (
            output_s
            if output_s is not None
            else torch.empty(tuple(input.shape[:-1]) + (1,), dtype=torch.float32, device=input.device)
        )
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::sgl_per_token_quant_fp8",
            category="quant",
            dtype=dtype_name(input),
            flops=float(3 * input.numel()),
            hbm_read_bytes=float(tensor_nbytes(input)),
            hbm_write_bytes=float(tensor_nbytes(q) + tensor_nbytes(s)),
        )
    )
    if output_q is not None and output_s is not None:
        return None
    return q, s


def meta_sgl_per_token_group_quant_8bit(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    fp8_min: float = -448.0,
    fp8_max: float = 448.0,
    scale_ue8m0: bool = False,
) -> None:
    _ = (group_size, eps, fp8_min, fp8_max, scale_ue8m0)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::sgl_per_token_group_quant_8bit",
            category="quant",
            dtype=dtype_name(input),
            flops=float(3 * input.numel()),
            hbm_read_bytes=float(tensor_nbytes(input)),
            hbm_write_bytes=float(tensor_nbytes(output_q) + tensor_nbytes(output_s)),
        )
    )
    return None


# ---------------------------------------------------------------------------
# 3. MoE Routing & Alignment (Real CPU Metadata Semantics!) + Grouped GEMM
# ---------------------------------------------------------------------------


def meta_topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    moe_softcapping: float = 0.0,
    correction_bias: torch.Tensor | None = None,
) -> None:
    """Populate valid deterministic expert IDs when ``topk_ids`` is real CPU memory + record cost."""
    _ = (renormalize, moe_softcapping, correction_bias)
    num_tokens, num_experts = int(gating_output.shape[0]), int(gating_output.shape[-1])
    topk = int(topk_ids.shape[-1])
    if _is_real_cpu_tensor(topk_ids) and num_experts > 0:
        with pause_meta_modes():
            tok = torch.arange(num_tokens, dtype=topk_ids.dtype).unsqueeze(1)
            offs = torch.arange(topk, dtype=topk_ids.dtype).unsqueeze(0)
            topk_ids.copy_((tok + offs) % num_experts)
    if _is_real_cpu_tensor(topk_weights) and topk > 0:
        with pause_meta_modes():
            topk_weights.fill_(1.0 / float(topk))

    record_op_cost(
        OpCost(
            op_name="sgl_kernel::topk_softmax",
            category="elementwise",
            dtype=dtype_name(gating_output),
            flops=float(num_tokens * num_experts * 4),
            hbm_read_bytes=float(tensor_nbytes(gating_output)),
            hbm_write_bytes=float(tensor_nbytes(topk_weights) + tensor_nbytes(topk_ids)),
        )
    )
    return None


def meta_topk_sigmoid(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    correction_bias: torch.Tensor | None = None,
) -> None:
    return meta_topk_softmax(
        topk_weights, topk_ids, gating_output, renormalize=renormalize, correction_bias=correction_bias
    )


def meta_moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor | None = None,
    pad_sorted_token_ids: bool = False,
) -> None:
    """Execute exact CPU block alignment when metadata tensors are real so downstream MoE runs cleanly."""
    num_experts = int(num_experts)
    block_size = max(1, int(block_size))
    total_tokens = int(topk_ids.numel())

    if _is_real_cpu_tensor(topk_ids) and _is_real_cpu_tensor(sorted_token_ids) and _is_real_cpu_tensor(num_tokens_post_pad):
        with pause_meta_modes():
            flat = topk_ids.reshape(-1).to(torch.int64).tolist()
            buckets: list[list[int]] = [[] for _ in range(num_experts)]
            for idx, eid in enumerate(flat):
                if 0 <= eid < num_experts:
                    buckets[eid].append(idx)
            sorted_token_ids.fill_(total_tokens)
            pos = 0
            block_idx = 0
            cumsum: list[int] = [0]
            for eid, toks in enumerate(buckets):
                n_blocks = (len(toks) + block_size - 1) // block_size if toks else 0
                for j, tok_idx in enumerate(toks):
                    if pos + j < sorted_token_ids.numel():
                        sorted_token_ids[pos + j] = tok_idx
                for _b in range(n_blocks):
                    if _is_real_cpu_tensor(experts_ids) and block_idx < experts_ids.numel():
                        experts_ids[block_idx] = eid
                    block_idx += 1
                pos += n_blocks * block_size
                cumsum.append(pos)
            num_tokens_post_pad.fill_(pos)
            if _is_real_cpu_tensor(cumsum_buffer):
                n_copy = min(len(cumsum), cumsum_buffer.numel())
                cumsum_buffer[:n_copy] = torch.tensor(cumsum[:n_copy], dtype=cumsum_buffer.dtype)
    elif _is_real_cpu_tensor(num_tokens_post_pad):
        with pause_meta_modes():
            est_pad = ((total_tokens + num_experts * (block_size - 1)) // block_size) * block_size
            num_tokens_post_pad.fill_(min(est_pad, sorted_token_ids.numel()))

    _ = pad_sorted_token_ids
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::moe_align_block_size",
            category="elementwise",
            dtype="int32",
            flops=float(total_tokens * 2 + num_experts * 4),
            hbm_read_bytes=float(tensor_nbytes(topk_ids)),
            hbm_write_bytes=float(tensor_nbytes(sorted_token_ids) + tensor_nbytes(experts_ids)),
        )
    )
    return None


def meta_moe_sum(input: torch.Tensor, output: torch.Tensor) -> None:
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::moe_sum",
            category="elementwise",
            dtype=dtype_name(input),
            flops=float(input.numel()),
            hbm_read_bytes=float(tensor_nbytes(input)),
            hbm_write_bytes=float(tensor_nbytes(output)),
        )
    )
    return None


def meta_moe_sum_reduce(input: torch.Tensor, output: torch.Tensor, routed_scaling_factor: float = 1.0) -> None:
    _ = routed_scaling_factor
    return meta_moe_sum(input, output)


def meta_fp8_blockwise_scaled_grouped_mm(
    output: torch.Tensor,
    a_ptrs: torch.Tensor,
    b_ptrs: torch.Tensor,
    out_ptrs: torch.Tensor,
    a_scales_ptrs: torch.Tensor,
    b_scales_ptrs: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    stride_a: torch.Tensor,
    stride_b: torch.Tensor,
    stride_c: torch.Tensor,
    layout_sfa: torch.Tensor,
    layout_sfb: torch.Tensor,
    problem_sizes: torch.Tensor,
    expert_offsets: torch.Tensor,
    workspace: torch.Tensor,
) -> None:
    _ = (a_ptrs, b_ptrs, out_ptrs, a_scales_ptrs, b_scales_ptrs, stride_a, stride_b, stride_c, layout_sfa, layout_sfb, problem_sizes, expert_offsets, workspace)
    total_m = int(a.shape[0])
    k = int(a.shape[1])
    n = int(output.shape[-1])
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::fp8_blockwise_scaled_grouped_mm",
            category="moe_gemm",
            dtype="float8_e4m3fn",
            flops=2.0 * total_m * n * k,
            hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b) + tensor_nbytes(scales_a) + tensor_nbytes(scales_b)),
            hbm_write_bytes=float(tensor_nbytes(output)),
            lut_key="moe_gemm_fp8",
            lut_features=(float(total_m), float(n), float(k)),
        )
    )
    return None


# ---------------------------------------------------------------------------
# 4. Attention / MLA / Sampling / KV Cache PCIe Transfer
# ---------------------------------------------------------------------------


def meta_merge_state_v2(
    v_a: torch.Tensor,
    s_a: torch.Tensor,
    v_b: torch.Tensor,
    s_b: torch.Tensor,
    v_merged: torch.Tensor | None = None,
    s_merged: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    with suppress_aten_cost():
        vm = v_merged if v_merged is not None else torch.empty_like(v_a)
        sm = s_merged if s_merged is not None else torch.empty_like(s_a)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::merge_state_v2",
            category="elementwise",
            dtype=dtype_name(v_a),
            flops=float(6 * v_a.numel()),
            hbm_read_bytes=float(tensor_nbytes(v_a) + tensor_nbytes(v_b) + tensor_nbytes(s_a) + tensor_nbytes(s_b)),
            hbm_write_bytes=float(tensor_nbytes(vm) + tensor_nbytes(sm)),
        )
    )
    return vm, sm


def meta_cutlass_mla_decode(
    q_nope_and_q_pe: torch.Tensor,
    kv_c_and_k_pe_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    workspace: torch.Tensor,
    sm_scale: float | None = None,
    num_kv_splits: int = 1,
) -> torch.Tensor:
    _ = (page_table, workspace, sm_scale, num_kv_splits)
    # q: (B, H, D_nope + D_pe), kv_cache: (num_pages, page_size, D_c + D_pe)
    bs, heads = int(q_nope_and_q_pe.shape[0]), int(q_nope_and_q_pe.shape[1])
    d_total = int(q_nope_and_q_pe.shape[-1])
    d_nope = max(1, d_total - 64)
    with suppress_aten_cost():
        out = torch.empty((bs, heads, d_nope), dtype=q_nope_and_q_pe.dtype, device=q_nope_and_q_pe.device)
    if _is_real_cpu_tensor(seq_lens):
        with pause_meta_modes():
            total_kv_toks = int(seq_lens.sum().item())
    else:
        total_kv_toks = bs * 1024
    kv_elem_b = max(1, kv_c_and_k_pe_cache.element_size())
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::cutlass_mla_decode",
            category="mla_decode",
            dtype=dtype_name(q_nope_and_q_pe),
            flops=float(4 * total_kv_toks * heads * d_total),
            hbm_read_bytes=float(tensor_nbytes(q_nope_and_q_pe) + total_kv_toks * d_total * kv_elem_b),
            hbm_write_bytes=float(tensor_nbytes(out)),
        )
    )
    return out


def meta_top_k_renorm_probs(probs: torch.Tensor, top_k: Any) -> torch.Tensor:
    _ = top_k
    with suppress_aten_cost():
        out = torch.empty_like(probs)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::top_k_renorm_probs",
            category="sampling",
            dtype=dtype_name(probs),
            flops=float(probs.numel() * math.log2(max(2, int(probs.shape[-1])))),
            hbm_read_bytes=float(tensor_nbytes(probs)),
            hbm_write_bytes=float(tensor_nbytes(out)),
        )
    )
    return out


def meta_top_p_renorm_probs(probs: torch.Tensor, top_p: Any) -> torch.Tensor:
    _ = top_p
    with suppress_aten_cost():
        out = torch.empty_like(probs)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::top_p_renorm_probs",
            category="sampling",
            dtype=dtype_name(probs),
            flops=float(probs.numel() * math.log2(max(2, int(probs.shape[-1])))),
            hbm_read_bytes=float(tensor_nbytes(probs)),
            hbm_write_bytes=float(tensor_nbytes(out)),
        )
    )
    return out


def meta_fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk_indices_offset: torch.Tensor | None = None,
    topk: int = 2048,
    row_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    _ = (lengths, topk_indices_offset, row_starts)
    rows = int(score.shape[0])
    with suppress_aten_cost():
        out = torch.empty((rows, int(topk)), dtype=torch.int32, device=score.device)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::fast_topk",
            category="sampling",
            dtype=dtype_name(score),
            flops=float(score.numel() * 4),
            hbm_read_bytes=float(tensor_nbytes(score)),
            hbm_write_bytes=float(tensor_nbytes(out)),
        )
    )
    return out


def _meta_transfer_kv(op_name: str, src: torch.Tensor, dst: torch.Tensor, src_indices: torch.Tensor, *_args: Any, **_kwargs: Any) -> None:
    _ = dst
    num_tokens = int(src_indices.numel()) if isinstance(src_indices, torch.Tensor) else 1
    row_bytes = int(src.numel() // max(1, int(src.shape[0]))) * src.element_size() if isinstance(src, torch.Tensor) else 0
    xfer_bytes = float(num_tokens * row_bytes)
    record_op_cost(
        OpCost(
            op_name=op_name,
            category="kv_cache",
            dtype=dtype_name(src),
            pcie_bytes=xfer_bytes,
            hbm_read_bytes=xfer_bytes,
        )
    )
    return None


def meta_transfer_kv_per_layer(
    src_k: torch.Tensor, dst_k: torch.Tensor, src_v: torch.Tensor, dst_v: torch.Tensor,
    src_indices: torch.Tensor, dst_indices: torch.Tensor, *_args: Any, **_kwargs: Any
) -> None:
    _ = (dst_k, dst_v, dst_indices)
    num_tokens = int(src_indices.numel()) if isinstance(src_indices, torch.Tensor) else 1
    k_row = int(src_k.numel() // max(1, int(src_k.shape[0]))) * src_k.element_size()
    v_row = int(src_v.numel() // max(1, int(src_v.shape[0]))) * src_v.element_size()
    xfer = float(num_tokens * (k_row + v_row))
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::transfer_kv_per_layer",
            category="kv_cache",
            dtype=dtype_name(src_k),
            pcie_bytes=xfer,
            hbm_read_bytes=xfer,
        )
    )
    return None


def meta_transfer_kv_all_layer(
    src_k_layers: torch.Tensor, dst_k_layers: torch.Tensor, src_v_layers: torch.Tensor, dst_v_layers: torch.Tensor,
    src_indices: torch.Tensor, dst_indices: torch.Tensor, item_size: int = 0, *_args: Any, **_kwargs: Any
) -> None:
    _ = (dst_k_layers, dst_v_layers, dst_indices)
    num_tokens = int(src_indices.numel()) if isinstance(src_indices, torch.Tensor) else 1
    num_layers = int(src_k_layers.shape[0]) if isinstance(src_k_layers, torch.Tensor) else 1
    xfer = float(num_tokens * num_layers * max(1, int(item_size)) * 2)
    record_op_cost(
        OpCost(
            op_name="sgl_kernel::transfer_kv_all_layer",
            category="kv_cache",
            dtype=dtype_name(src_k_layers),
            pcie_bytes=xfer,
            hbm_read_bytes=xfer,
        )
    )
    return None


def patch_sgl_kernel(*, always_meta: bool = False) -> list[str]:
    """Patch installed ``sgl_kernel`` (or create a drop-in module on CPU-only nodes)."""
    try:
        import sgl_kernel as pkg  # type: ignore[import-not-found]
    except Exception:
        pkg = ensure_module_path("sgl_kernel")
        always_meta = True

    mapping: dict[str, Any] = {
        "rmsnorm": meta_rmsnorm,
        "gemma_rmsnorm": meta_rmsnorm,
        "fused_add_rmsnorm": meta_fused_add_rmsnorm,
        "gemma_fused_add_rmsnorm": meta_fused_add_rmsnorm,
        "silu_and_mul": meta_silu_and_mul,
        "gelu_and_mul": meta_gelu_and_mul,
        "gelu_tanh_and_mul": meta_gelu_tanh_and_mul,
        "rotary_embedding": meta_rotary_embedding,
        "fused_qk_norm_rope": meta_fused_qk_norm_rope,
        "concat_mla_k": meta_concat_mla_k,
        "concat_mla_absorb_q": meta_concat_mla_absorb_q,
        "fp8_scaled_mm": meta_fp8_scaled_mm,
        "fp8_blockwise_scaled_mm": meta_fp8_blockwise_scaled_mm,
        "int8_scaled_mm": meta_int8_scaled_mm,
        "bmm_fp8": meta_bmm_fp8,
        "awq_dequantize": meta_awq_dequantize,
        "gptq_gemm": meta_gptq_gemm,
        "sgl_per_token_quant_fp8": meta_sgl_per_token_quant_fp8,
        "sgl_per_token_group_quant_8bit": meta_sgl_per_token_group_quant_8bit,
        "sgl_per_token_group_quant_fp8": meta_sgl_per_token_group_quant_8bit,
        "sgl_per_token_group_quant_int8": meta_sgl_per_token_group_quant_8bit,
        "topk_softmax": meta_topk_softmax,
        "topk_sigmoid": meta_topk_sigmoid,
        "moe_align_block_size": meta_moe_align_block_size,
        "moe_sum": meta_moe_sum,
        "moe_sum_reduce": meta_moe_sum_reduce,
        "fp8_blockwise_scaled_grouped_mm": meta_fp8_blockwise_scaled_grouped_mm,
        "merge_state_v2": meta_merge_state_v2,
        "cutlass_mla_decode": meta_cutlass_mla_decode,
        "top_k_renorm_prob": meta_top_k_renorm_probs,
        "top_k_renorm_probs": meta_top_k_renorm_probs,
        "top_p_renorm_prob": meta_top_p_renorm_probs,
        "top_p_renorm_probs": meta_top_p_renorm_probs,
        "fast_topk": meta_fast_topk,
        "transfer_kv_per_layer": meta_transfer_kv_per_layer,
        "transfer_kv_all_layer": meta_transfer_kv_all_layer,
        "transfer_kv_per_layer_mla": lambda src, dst, src_i, dst_i, *a, **kw: _meta_transfer_kv(
            "sgl_kernel::transfer_kv_per_layer_mla", src, dst, src_i, *a, **kw
        ),
        "transfer_kv_all_layer_mla": lambda src, dst, src_i, dst_i, *a, **kw: _meta_transfer_kv(
            "sgl_kernel::transfer_kv_all_layer_mla", src, dst, src_i, *a, **kw
        ),
    }
    patch_module_attrs(pkg, mapping, always_meta=always_meta)

    for sub_name, keys in (
        ("sgl_kernel.elementwise", ("rmsnorm", "gemma_rmsnorm", "fused_add_rmsnorm", "gemma_fused_add_rmsnorm", "silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul", "rotary_embedding", "concat_mla_k", "concat_mla_absorb_q")),
        ("sgl_kernel.gemm", ("fp8_scaled_mm", "fp8_blockwise_scaled_mm", "int8_scaled_mm", "bmm_fp8", "awq_dequantize", "gptq_gemm", "sgl_per_token_quant_fp8", "sgl_per_token_group_quant_8bit")),
        ("sgl_kernel.moe", ("topk_softmax", "topk_sigmoid", "moe_align_block_size", "moe_sum", "moe_sum_reduce", "fp8_blockwise_scaled_grouped_mm", "fused_qk_norm_rope")),
        ("sgl_kernel.sampling", ("top_k_renorm_probs", "top_p_renorm_probs")),
        ("sgl_kernel.attention", ("merge_state_v2", "cutlass_mla_decode")),
        ("sgl_kernel.kvcacheio", ("transfer_kv_per_layer", "transfer_kv_all_layer", "transfer_kv_per_layer_mla", "transfer_kv_all_layer_mla")),
    ):
        sub_mod = ensure_module_path(sub_name)
        patch_module_attrs(sub_mod, {k: mapping[k] for k in keys}, always_meta=always_meta)

    return sorted(mapping.keys())
