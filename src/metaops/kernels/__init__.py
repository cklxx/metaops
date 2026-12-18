"""Meta-ized non-native operator libraries for SGLang, vLLM, FlashInfer, FlashAttn, Triton, DeepGEMM/EP."""

from __future__ import annotations

from .flash_attn_ops import (
    meta_flash_attn_func,
    meta_flash_attn_kvpacked_func,
    meta_flash_attn_qkvpacked_func,
    meta_flash_attn_varlen_func,
    meta_flash_attn_with_kvcache,
    patch_flash_attn,
)
from .flashinfer_ops import (
    MetaBatchDecodeWithPagedKVCacheWrapper,
    MetaBatchMLAPagedAttentionWrapper,
    MetaBatchPrefillWithPagedKVCacheWrapper,
    MetaBatchPrefillWithRaggedKVCacheWrapper,
    meta_append_paged_kv_cache,
    meta_top_k_top_p_sampling_from_probs,
    patch_flashinfer,
)
from .gpudirect_kv_ops import (
    MFlashKVStats,
    MetaCuFile,
    MetaIOFuture,
    MetaMFlashKVClient,
    MetaNIXLAgent,
    patch_gpudirect_kv,
)
from .moe_comm_ops import (
    MetaDeepEPBuffer,
    meta_deep_gemm_fp8_gemm_nt,
    meta_deep_gemm_grouped_contiguous,
    patch_deep_gemm_and_ep,
)
from .sgl_kernel_ops import (
    meta_awq_dequantize,
    meta_bmm_fp8,
    meta_concat_mla_absorb_q,
    meta_concat_mla_k,
    meta_cutlass_mla_decode,
    meta_fast_topk,
    meta_fp8_blockwise_scaled_grouped_mm,
    meta_fp8_blockwise_scaled_mm,
    meta_fp8_scaled_mm,
    meta_fused_add_rmsnorm,
    meta_fused_qk_norm_rope,
    meta_gelu_and_mul,
    meta_gelu_tanh_and_mul,
    meta_gptq_gemm,
    meta_int8_scaled_mm,
    meta_merge_state_v2,
    meta_moe_align_block_size,
    meta_moe_sum,
    meta_moe_sum_reduce,
    meta_rmsnorm,
    meta_rotary_embedding,
    meta_sgl_per_token_group_quant_8bit,
    meta_sgl_per_token_quant_fp8,
    meta_silu_and_mul,
    meta_top_k_renorm_probs,
    meta_top_p_renorm_probs,
    meta_topk_sigmoid,
    meta_topk_softmax,
    meta_transfer_kv_all_layer,
    meta_transfer_kv_per_layer,
    patch_sgl_kernel,
)
from .training_ops import (
    MetaRMSNorm,
    meta_fused_cross_entropy,
    meta_rms_norm,
    meta_rotary_emb,
    meta_swiglu,
    patch_training_kernels,
)
from .triton_ops import register_builtin_triton_meta_kernels
from .vllm_ops import (
    patch_vllm_custom_ops,
    vllm_custom_all_reduce,
    vllm_cutlass_scaled_mm,
    vllm_fused_add_rms_norm,
    vllm_gelu_and_mul,
    vllm_paged_attention_v1,
    vllm_paged_attention_v2,
    vllm_reshape_and_cache,
    vllm_rms_norm,
    vllm_scaled_fp8_quant,
    vllm_silu_and_mul,
)

ALL_KERNEL_LIBRARIES = (
    "sgl_kernel",
    "vllm",
    "flashinfer",
    "flash_attn",
    "deep_gemm",
    "gpudirect_kv",
    "triton",
    "liger_kernel",
    "apex",
    "transformer_engine",
)


def patch_libraries(
    libraries: tuple[str, ...] | list[str] = ALL_KERNEL_LIBRARIES,
    *,
    always_meta: bool = False,
) -> dict[str, list[str]]:
    """Patch (or shim when absent) the selected non-native GPU operator libraries."""
    results: dict[str, list[str]] = {}
    libs = tuple(libraries)
    if "sgl_kernel" in libs:
        results["sgl_kernel"] = patch_sgl_kernel(always_meta=always_meta)
    if "vllm" in libs:
        results["vllm"] = patch_vllm_custom_ops(always_meta=always_meta)
    if "flashinfer" in libs:
        results["flashinfer"] = patch_flashinfer(always_meta=always_meta)
    if "flash_attn" in libs:
        results["flash_attn"] = patch_flash_attn(always_meta=always_meta)
    if "deep_gemm" in libs or "deep_ep" in libs:
        results["deep_gemm_ep"] = patch_deep_gemm_and_ep(always_meta=always_meta)
    if "gpudirect_kv" in libs or "kvikio" in libs or "nixl" in libs or "mflashkv" in libs:
        results["gpudirect_kv"] = patch_gpudirect_kv(always_meta=always_meta)
    if "triton" in libs:
        from ..interceptors.triton_hook import install_triton_interceptor

        install_triton_interceptor(always=always_meta)
        results["triton"] = register_builtin_triton_meta_kernels()
    train_mods = tuple(m for m in ("liger_kernel", "apex", "transformer_engine") if m in libs)
    if train_mods:
        results["training"] = patch_training_kernels(modules=train_mods, always_meta=always_meta)
    return results


__all__ = [
    "ALL_KERNEL_LIBRARIES",
    "MFlashKVStats",
    "MetaBatchDecodeWithPagedKVCacheWrapper",
    "MetaBatchMLAPagedAttentionWrapper",
    "MetaBatchPrefillWithPagedKVCacheWrapper",
    "MetaBatchPrefillWithRaggedKVCacheWrapper",
    "MetaCuFile",
    "MetaDeepEPBuffer",
    "MetaIOFuture",
    "MetaMFlashKVClient",
    "MetaNIXLAgent",
    "MetaRMSNorm",
    "meta_append_paged_kv_cache",
    "meta_awq_dequantize",
    "meta_bmm_fp8",
    "meta_concat_mla_absorb_q",
    "meta_concat_mla_k",
    "meta_cutlass_mla_decode",
    "meta_deep_gemm_fp8_gemm_nt",
    "meta_deep_gemm_grouped_contiguous",
    "meta_fast_topk",
    "meta_flash_attn_func",
    "meta_flash_attn_kvpacked_func",
    "meta_flash_attn_qkvpacked_func",
    "meta_flash_attn_varlen_func",
    "meta_flash_attn_with_kvcache",
    "meta_fp8_blockwise_scaled_grouped_mm",
    "meta_fp8_blockwise_scaled_mm",
    "meta_fp8_scaled_mm",
    "meta_fused_add_rmsnorm",
    "meta_fused_cross_entropy",
    "meta_fused_qk_norm_rope",
    "meta_gelu_and_mul",
    "meta_gelu_tanh_and_mul",
    "meta_gptq_gemm",
    "meta_int8_scaled_mm",
    "meta_merge_state_v2",
    "meta_moe_align_block_size",
    "meta_moe_sum",
    "meta_moe_sum_reduce",
    "meta_rms_norm",
    "meta_rmsnorm",
    "meta_rotary_emb",
    "meta_rotary_embedding",
    "meta_sgl_per_token_group_quant_8bit",
    "meta_sgl_per_token_quant_fp8",
    "meta_silu_and_mul",
    "meta_swiglu",
    "meta_top_k_renorm_probs",
    "meta_top_k_top_p_sampling_from_probs",
    "meta_top_p_renorm_probs",
    "meta_topk_sigmoid",
    "meta_topk_softmax",
    "meta_transfer_kv_all_layer",
    "meta_transfer_kv_per_layer",
    "patch_deep_gemm_and_ep",
    "patch_flash_attn",
    "patch_flashinfer",
    "patch_gpudirect_kv",
    "patch_libraries",
    "patch_sgl_kernel",
    "patch_training_kernels",
    "patch_vllm_custom_ops",
    "register_builtin_triton_meta_kernels",
    "vllm_custom_all_reduce",
    "vllm_cutlass_scaled_mm",
    "vllm_fused_add_rms_norm",
    "vllm_gelu_and_mul",
    "vllm_paged_attention_v1",
    "vllm_paged_attention_v2",
    "vllm_reshape_and_cache",
    "vllm_rms_norm",
    "vllm_scaled_fp8_quant",
    "vllm_silu_and_mul",
]
