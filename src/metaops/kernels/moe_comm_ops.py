"""Meta-ized DeepGEMM (FP8 GEMM / Grouped GEMM) and DeepEP (MoE All-to-All) kernels."""

from __future__ import annotations

from typing import Any

import torch

from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from ..interceptors.distributed import record_collective_cost
from ..interceptors.modes import record_op_cost, suppress_aten_cost
from ._patch_utils import ensure_module_path, patch_module_attrs


def meta_deep_gemm_fp8_gemm_nt(
    lhs: tuple[torch.Tensor, torch.Tensor],
    rhs: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
) -> None:
    a, sa = lhs
    b, sb = rhs
    m, k = int(a.shape[0]), int(a.shape[1])
    n = int(out.shape[-1])
    record_op_cost(
        OpCost(
            op_name="deep_gemm::fp8_gemm_nt",
            category="gemm_fp8",
            dtype="float8_e4m3fn",
            flops=2.0 * m * n * k,
            hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b) + tensor_nbytes(sa) + tensor_nbytes(sb)),
            hbm_write_bytes=float(tensor_nbytes(out)),
            lut_key="gemm_fp8",
            lut_features=(float(m), float(n), float(k)),
        )
    )


def meta_deep_gemm_grouped_contiguous(
    lhs: tuple[torch.Tensor, torch.Tensor],
    rhs: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    m_indices: torch.Tensor,
) -> None:
    _ = m_indices
    a, sa = lhs
    b, sb = rhs
    total_m, k = int(a.shape[0]), int(a.shape[1])
    n = int(out.shape[-1])
    record_op_cost(
        OpCost(
            op_name="deep_gemm::m_grouped_fp8_gemm_nt_contiguous",
            category="moe_gemm",
            dtype="float8_e4m3fn",
            flops=2.0 * total_m * n * k,
            hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b) + tensor_nbytes(sa) + tensor_nbytes(sb)),
            hbm_write_bytes=float(tensor_nbytes(out)),
            lut_key="moe_gemm_fp8",
            lut_features=(float(total_m), float(n), float(k)),
        )
    )


class MetaDeepEPBuffer:
    """Drop-in Meta replacement for ``deep_ep.Buffer`` simulating MoE All-to-All dispatch/combine."""

    def __init__(self, group: Any = None, num_nvl_bytes: int = 0, num_rdma_bytes: int = 0, *_a: Any, **_kw: Any) -> None:
        self.group = group
        self.num_nvl_bytes = num_nvl_bytes
        self.num_rdma_bytes = num_rdma_bytes
        self.group_size = group.size() if (group is not None and hasattr(group, "size")) else 1

    def get_dispatch_layout(
        self,
        topk_idx: torch.Tensor,
        num_experts: int,
        *_args: Any,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, None, torch.Tensor, torch.Tensor, None]:
        with suppress_aten_cost():
            num_tokens_per_rank = torch.full((max(1, self.group_size),), max(1, topk_idx.shape[0] // max(1, self.group_size)), dtype=torch.int32)
            num_tokens_per_expert = torch.full((int(num_experts),), max(1, topk_idx.numel() // max(1, int(num_experts))), dtype=torch.int32)
            is_token_in_rank = torch.ones((topk_idx.shape[0], max(1, self.group_size)), dtype=torch.bool)
        return num_tokens_per_rank, None, num_tokens_per_expert, is_token_in_rank, None

    def dispatch(
        self,
        x: Any,
        *,
        topk_idx: torch.Tensor | None = None,
        topk_weights: torch.Tensor | None = None,
        **_kwargs: Any,
    ) -> tuple[Any, ...]:
        base = x[0] if isinstance(x, tuple) else x
        record_collective_cost("all_to_all", base, world_size=max(2, self.group_size), op_name="deep_ep::dispatch")
        with suppress_aten_cost():
            recv_x = torch.empty_like(base)
            recv_topk_idx = torch.empty_like(topk_idx) if topk_idx is not None else None
            recv_topk_weights = torch.empty_like(topk_weights) if topk_weights is not None else None
        return recv_x, recv_topk_idx, recv_topk_weights, None, {}, None

    def combine(self, x: torch.Tensor, handle: Any = None, **_kwargs: Any) -> tuple[torch.Tensor, None, None]:
        _ = handle
        record_collective_cost("all_to_all", x, world_size=max(2, self.group_size), op_name="deep_ep::combine")
        with suppress_aten_cost():
            out = torch.empty_like(x)
        return out, None, None


def patch_deep_gemm_and_ep(*, always_meta: bool = False) -> list[str]:
    patched: list[str] = []
    try:
        import deep_gemm as dg  # type: ignore[import-not-found]
    except Exception:
        dg = ensure_module_path("deep_gemm")
        always_meta = True
    dg_map = {
        "fp8_gemm_nt": meta_deep_gemm_fp8_gemm_nt,
        "gemm_fp8_fp8_bf16_nt": meta_deep_gemm_fp8_gemm_nt,
        "m_grouped_fp8_gemm_nt_contiguous": meta_deep_gemm_grouped_contiguous,
        "m_grouped_gemm_fp8_fp8_bf16_nt_contiguous": meta_deep_gemm_grouped_contiguous,
    }
    patch_module_attrs(dg, dg_map, always_meta=always_meta)
    patched.extend(f"deep_gemm.{k}" for k in sorted(dg_map))

    try:
        import deep_ep as dep  # type: ignore[import-not-found]
    except Exception:
        dep = ensure_module_path("deep_ep")
        always_meta = True
    patch_module_attrs(dep, {"Buffer": MetaDeepEPBuffer}, always_meta=always_meta)
    patched.append("deep_ep.Buffer")
    return patched
