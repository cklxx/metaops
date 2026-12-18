"""Meta-ized FlashInfer stateful attention wrappers and kernels with exact FLOPs/KV-bytes."""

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
from .sgl_kernel_ops import meta_bmm_fp8, meta_fused_add_rmsnorm, meta_merge_state_v2, meta_rmsnorm


def _to_int_list(t: Any) -> list[int] | None:
    if isinstance(t, torch.Tensor) and not isinstance(t, FakeTensor):
        with pause_meta_modes():
            return [int(x) for x in t.detach().cpu().reshape(-1).tolist()]
    if isinstance(t, (list, tuple)):
        return [int(x) for x in t]
    return None


class MetaBatchPrefillWithPagedKVCacheWrapper:
    """Drop-in Meta replacement for ``flashinfer.BatchPrefillWithPagedKVCacheWrapper``.

    Captures exact per-request query and KV lengths during ``plan(...)`` so ``run(...)``
    returns exact output/LSE shapes and computes exact Prefill FLOPs & KV HBM traffic.
    """

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        qo_indptr_buf: torch.Tensor | None = None,
        paged_kv_indptr_buf: torch.Tensor | None = None,
        paged_kv_indices_buf: torch.Tensor | None = None,
        paged_kv_last_page_len_buf: torch.Tensor | None = None,
        custom_mask_buf: torch.Tensor | None = None,
        mask_indptr_buf: torch.Tensor | None = None,
        backend: str = "auto",
        *_args: Any,
        **_kwargs: Any,
    ) -> None:
        self.workspace_buffer = float_workspace_buffer
        self.kv_layout = kv_layout
        self.use_cuda_graph = use_cuda_graph
        self.backend = backend
        self._plan: dict[str, Any] = {}

    def plan(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        page_size: int,
        head_dim_vo: int | None = None,
        causal: bool = False,
        q_data_type: torch.dtype | None = None,
        kv_data_type: torch.dtype | None = None,
        *_args: Any,
        **kwargs: Any,
    ) -> None:
        _ = (paged_kv_indices, kwargs)
        qo_l = _to_int_list(qo_indptr)
        kv_l = _to_int_list(paged_kv_indptr)
        lp_l = _to_int_list(paged_kv_last_page_len)
        batch = max(1, (len(qo_l) - 1) if qo_l else (int(qo_indptr.numel()) - 1))
        q_lens: list[int] = []
        kv_lens: list[int] = []
        if qo_l and kv_l:
            for i in range(batch):
                ql = max(1, qo_l[i + 1] - qo_l[i])
                pages = max(0, kv_l[i + 1] - kv_l[i])
                last = lp_l[i] if (lp_l and i < len(lp_l)) else page_size
                kvl = max(ql, (max(0, pages - 1) * int(page_size)) + int(last)) if pages > 0 else ql
                q_lens.append(ql)
                kv_lens.append(kvl)
        else:
            q_lens = [128] * batch
            kv_lens = [128] * batch

        self._plan = {
            "batch": batch,
            "q_lens": q_lens,
            "kv_lens": kv_lens,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim_qk": int(head_dim_qk),
            "head_dim_vo": int(head_dim_vo or head_dim_qk),
            "page_size": int(page_size),
            "causal": bool(causal),
            "q_dtype": q_data_type,
            "kv_dtype": kv_data_type,
        }

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Any,
        *args: Any,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = (args, kwargs)
        p = self._plan
        total_q = int(q.shape[0])
        h_q = int(p.get("num_qo_heads", q.shape[1] if q.ndim >= 2 else 1))
        h_kv = int(p.get("num_kv_heads", h_q))
        d_qk = int(p.get("head_dim_qk", q.shape[-1]))
        d_vo = int(p.get("head_dim_vo", d_qk))
        causal = bool(p.get("causal", True))

        with suppress_aten_cost():
            res = out if out is not None else torch.empty((total_q, h_q, d_vo), dtype=q.dtype, device=q.device)
            lse = torch.empty((total_q, h_q), dtype=torch.float32, device=q.device) if return_lse else None

        q_lens: list[int] = p.get("q_lens") or [total_q]
        kv_lens: list[int] = p.get("kv_lens") or [total_q]
        # Exact per-request attention FLOPs (accounts for causal prefix vs extend triangle)
        total_flops = 0.0
        total_kv_toks = 0
        for ql, kvl in zip(q_lens, kv_lens):
            total_kv_toks += kvl
            if causal and ql > 1:
                # Active pairs: prefix * ql + ql * (ql + 1) / 2
                prefix = max(0, kvl - ql)
                active_pairs = prefix * ql + 0.5 * ql * (ql + 1)
            else:
                active_pairs = ql * kvl
            total_flops += 2.0 * active_pairs * h_q * (d_qk + d_vo)

        kv_sample = paged_kv_cache[0] if isinstance(paged_kv_cache, (tuple, list)) and paged_kv_cache else paged_kv_cache
        kv_elem_b = kv_sample.element_size() if isinstance(kv_sample, torch.Tensor) else q.element_size()
        kv_bytes = float(total_kv_toks * h_kv * (d_qk + d_vo) * kv_elem_b)

        avg_q = sum(q_lens) / max(1, len(q_lens))
        avg_kv = sum(kv_lens) / max(1, len(kv_lens))
        cat = "attention_decode" if avg_q <= 2.0 else "attention_prefill"
        record_op_cost(
            OpCost(
                op_name="flashinfer::batch_prefill_paged",
                category=cat,
                dtype=dtype_name(q),
                flops=total_flops,
                hbm_read_bytes=float(tensor_nbytes(q)) + kv_bytes,
                hbm_write_bytes=float(tensor_nbytes(res)),
                lut_key=f"attn_prefill_{dtype_name(q)}" if cat == "attention_prefill" else f"attn_decode_{dtype_name(q)}",
                lut_features=(float(len(q_lens)), float(avg_q), float(avg_kv), float(h_q), float(d_qk)),
            )
        )
        return (res, lse) if return_lse else res

    forward = run

    def forward_return_lse(self, q: torch.Tensor, paged_kv_cache: Any, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.run(q, paged_kv_cache, *args, return_lse=True, **kwargs)


class MetaBatchPrefillWithRaggedKVCacheWrapper(MetaBatchPrefillWithPagedKVCacheWrapper):
    """Drop-in Meta replacement for ``flashinfer.BatchPrefillWithRaggedKVCacheWrapper``."""

    def plan(  # type: ignore[override]
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: int | None = None,
        causal: bool = False,
        *_args: Any,
        **kwargs: Any,
    ) -> None:
        _ = kwargs
        qo_l = _to_int_list(qo_indptr)
        kv_l = _to_int_list(kv_indptr)
        batch = max(1, (len(qo_l) - 1) if qo_l else (int(qo_indptr.numel()) - 1))
        q_lens = [max(1, qo_l[i + 1] - qo_l[i]) for i in range(batch)] if qo_l else [128] * batch
        kv_lens = [max(1, kv_l[i + 1] - kv_l[i]) for i in range(batch)] if kv_l else list(q_lens)
        self._plan = {
            "batch": batch,
            "q_lens": q_lens,
            "kv_lens": kv_lens,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim_qk": int(head_dim_qk),
            "head_dim_vo": int(head_dim_vo or head_dim_qk),
            "causal": bool(causal),
        }

    def run(  # type: ignore[override]
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *args: Any,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        return super().run(q, (k, v), *args, return_lse=return_lse, out=out, **kwargs)

    forward = run


class MetaBatchDecodeWithPagedKVCacheWrapper:
    """Drop-in Meta replacement for ``flashinfer.BatchDecodeWithPagedKVCacheWrapper``."""

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        *_args: Any,
        **_kwargs: Any,
    ) -> None:
        self.workspace_buffer = float_workspace_buffer
        self.kv_layout = kv_layout
        self.use_cuda_graph = use_cuda_graph
        self._plan: dict[str, Any] = {}

    def plan(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *_args: Any,
        **kwargs: Any,
    ) -> None:
        _ = (indices, kwargs)
        ip = _to_int_list(indptr)
        lp = _to_int_list(last_page_len)
        batch = max(1, (len(ip) - 1) if ip else (int(indptr.numel()) - 1))
        kv_lens: list[int] = []
        if ip:
            for i in range(batch):
                pages = max(0, ip[i + 1] - ip[i])
                last = lp[i] if (lp and i < len(lp)) else page_size
                kv_lens.append(max(1, max(0, pages - 1) * int(page_size) + int(last)))
        else:
            kv_lens = [512] * batch
        self._plan = {
            "batch": batch,
            "kv_lens": kv_lens,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim": int(head_dim),
            "page_size": int(page_size),
        }

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Any,
        *args: Any,
        return_lse: bool = False,
        out: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = (args, kwargs)
        p = self._plan
        bs = int(q.shape[0])
        h_q = int(p.get("num_qo_heads", q.shape[1] if q.ndim >= 2 else 1))
        h_kv = int(p.get("num_kv_heads", h_q))
        d = int(p.get("head_dim", q.shape[-1]))
        kv_lens: list[int] = p.get("kv_lens") or [512] * bs
        total_kv = sum(kv_lens)

        with suppress_aten_cost():
            res = out if out is not None else torch.empty_like(q)
            lse = torch.empty((bs, h_q), dtype=torch.float32, device=q.device) if return_lse else None

        kv_sample = paged_kv_cache[0] if isinstance(paged_kv_cache, (tuple, list)) and paged_kv_cache else paged_kv_cache
        kv_elem_b = kv_sample.element_size() if isinstance(kv_sample, torch.Tensor) else q.element_size()
        kv_bytes = float(2 * total_kv * h_kv * d * kv_elem_b)
        record_op_cost(
            OpCost(
                op_name="flashinfer::batch_decode_paged",
                category="attention_decode",
                dtype=dtype_name(q),
                flops=float(4 * total_kv * h_q * d),
                hbm_read_bytes=float(tensor_nbytes(q)) + kv_bytes,
                hbm_write_bytes=float(tensor_nbytes(res)),
                lut_key=f"attn_decode_{dtype_name(q)}",
                lut_features=(float(bs), float(total_kv / max(1, bs)), float(h_q), float(h_kv), float(d)),
            )
        )
        return (res, lse) if return_lse else res

    forward = run

    def forward_return_lse(self, q: torch.Tensor, paged_kv_cache: Any, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        return self.run(q, paged_kv_cache, *args, return_lse=True, **kwargs)


class MetaBatchMLAPagedAttentionWrapper(MetaBatchDecodeWithPagedKVCacheWrapper):
    """Drop-in Meta replacement for ``flashinfer.BatchMLAPagedAttentionWrapper`` (DeepSeek MLA)."""

    def plan(  # type: ignore[override]
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_len_arr: torch.Tensor,
        num_heads: int,
        head_dim_ckv: int,
        head_dim_kpe: int,
        page_size: int,
        causal: bool = True,
        *_args: Any,
        **kwargs: Any,
    ) -> None:
        _ = (qo_indptr, kv_indptr, kv_indices, kwargs)
        kl = _to_int_list(kv_len_arr)
        batch = len(kl) if kl else max(1, int(kv_len_arr.numel()))
        self._plan = {
            "batch": batch,
            "kv_lens": kl or [1024] * batch,
            "num_heads": int(num_heads),
            "head_dim_ckv": int(head_dim_ckv),
            "head_dim_kpe": int(head_dim_kpe),
            "page_size": int(page_size),
            "causal": bool(causal),
        }

    def run(  # type: ignore[override]
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        ckv_cache: torch.Tensor,
        kpe_cache: torch.Tensor,
        *args: Any,
        return_lse: bool = False,
        **kwargs: Any,
    ) -> Any:
        _ = (args, kwargs)
        p = self._plan
        total_q = int(q_nope.shape[0])
        heads = int(p.get("num_heads", q_nope.shape[1]))
        d_ckv = int(p.get("head_dim_ckv", q_nope.shape[-1]))
        d_kpe = int(p.get("head_dim_kpe", q_pe.shape[-1]))
        total_kv = sum(p.get("kv_lens") or [1024] * total_q)

        with suppress_aten_cost():
            res = torch.empty((total_q, heads, d_ckv), dtype=q_nope.dtype, device=q_nope.device)
            lse = torch.empty((total_q, heads), dtype=torch.float32, device=q_nope.device) if return_lse else None

        kv_bytes = float(total_kv * (d_ckv * ckv_cache.element_size() + d_kpe * kpe_cache.element_size()))
        record_op_cost(
            OpCost(
                op_name="flashinfer::batch_mla_paged",
                category="mla_decode",
                dtype=dtype_name(q_nope),
                flops=float(2 * total_kv * heads * (2 * d_ckv + d_kpe)),
                hbm_read_bytes=float(tensor_nbytes(q_nope) + tensor_nbytes(q_pe)) + kv_bytes,
                hbm_write_bytes=float(tensor_nbytes(res)),
            )
        )
        return (res, lse) if return_lse else res


def meta_append_paged_kv_cache(
    append_key: torch.Tensor,
    append_value: torch.Tensor,
    batch_indices: torch.Tensor,
    positions: torch.Tensor,
    paged_kv_cache: Any,
    kv_indices: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_last_page_len: torch.Tensor,
    kv_layout: str = "NHD",
) -> None:
    _ = (batch_indices, positions, paged_kv_cache, kv_indices, kv_indptr, kv_last_page_len, kv_layout)
    kb, vb = float(tensor_nbytes(append_key)), float(tensor_nbytes(append_value))
    record_op_cost(
        OpCost(
            op_name="flashinfer::append_paged_kv_cache",
            category="kv_cache",
            dtype=dtype_name(append_key),
            hbm_read_bytes=kb + vb,
            hbm_write_bytes=kb + vb,
        )
    )
    return None


def meta_top_k_top_p_sampling_from_probs(
    probs: torch.Tensor,
    top_k: Any,
    top_p: Any,
    filter_apply_order: str = "top_k_first",
    deterministic: bool = True,
    *_args: Any,
    **_kwargs: Any,
) -> torch.Tensor:
    _ = (top_k, top_p, filter_apply_order, deterministic)
    bs, vocab = int(probs.shape[0]), int(probs.shape[-1])
    with suppress_aten_cost():
        # Return valid deterministic token IDs in [0, vocab)
        out = torch.arange(bs, dtype=torch.int32, device=probs.device) % max(1, vocab)
    record_op_cost(
        OpCost(
            op_name="flashinfer::top_k_top_p_sampling",
            category="sampling",
            dtype=dtype_name(probs),
            flops=float(probs.numel() * math.log2(max(2, vocab))),
            hbm_read_bytes=float(tensor_nbytes(probs)),
            hbm_write_bytes=float(tensor_nbytes(out)),
        )
    )
    return out


def patch_flashinfer(*, always_meta: bool = False) -> list[str]:
    """Patch installed ``flashinfer`` (or inject a drop-in module on CPU-only nodes)."""
    try:
        import flashinfer as fi  # type: ignore[import-not-found]
    except Exception:
        fi = ensure_module_path("flashinfer")
        always_meta = True

    mapping: dict[str, Any] = {
        "BatchPrefillWithPagedKVCacheWrapper": MetaBatchPrefillWithPagedKVCacheWrapper,
        "BatchPrefillWithRaggedKVCacheWrapper": MetaBatchPrefillWithRaggedKVCacheWrapper,
        "BatchDecodeWithPagedKVCacheWrapper": MetaBatchDecodeWithPagedKVCacheWrapper,
        "CUDAGraphBatchDecodeWithPagedKVCacheWrapper": MetaBatchDecodeWithPagedKVCacheWrapper,
        "BatchMLAPagedAttentionWrapper": MetaBatchMLAPagedAttentionWrapper,
        "BatchDecodeMlaWithPagedKVCacheWrapper": MetaBatchMLAPagedAttentionWrapper,
        "append_paged_kv_cache": meta_append_paged_kv_cache,
        "rmsnorm": meta_rmsnorm,
        "fused_add_rmsnorm": meta_fused_add_rmsnorm,
        "bmm_fp8": meta_bmm_fp8,
    }
    patch_module_attrs(fi, mapping, always_meta=always_meta)

    fi_cascade = ensure_module_path("flashinfer.cascade")
    patch_module_attrs(fi_cascade, {"merge_state": meta_merge_state_v2}, always_meta=always_meta)

    fi_norm = ensure_module_path("flashinfer.norm")
    patch_module_attrs(
        fi_norm,
        {"rmsnorm": meta_rmsnorm, "fused_add_rmsnorm": meta_fused_add_rmsnorm},
        always_meta=always_meta,
    )

    fi_sampling = ensure_module_path("flashinfer.sampling")
    patch_module_attrs(
        fi_sampling,
        {
            "top_k_top_p_sampling_from_probs": meta_top_k_top_p_sampling_from_probs,
            "min_p_sampling_from_probs": meta_top_k_top_p_sampling_from_probs,
        },
        always_meta=always_meta,
    )
    return sorted(mapping.keys()) + ["cascade.merge_state", "sampling.top_k_top_p_sampling_from_probs"]
