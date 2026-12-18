"""Built-in Triton Meta kernels for SGLang & vLLM (real CPU metadata + compute roofline)."""

from __future__ import annotations

from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ..config import pause_meta_modes
from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from ..interceptors.modes import record_op_cost
from ..interceptors.triton_hook import register_triton_meta


def _is_real_cpu(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and not isinstance(t, FakeTensor) and t.device.type == "cpu"


def _meta_create_flashinfer_kv_indices(
    grid: Any,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    page_kernel_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_start_idx: torch.Tensor | None,
    kv_indices: torch.Tensor,
    req_to_token_stride: int,
    *_args: Any,
    **_kwargs: Any,
) -> None:
    """EXACT CPU execution of SGLang's ``create_flashinfer_kv_indices_triton`` metadata kernel."""
    _ = (grid, req_to_token_stride)
    if (
        _is_real_cpu(req_to_token)
        and _is_real_cpu(req_pool_indices)
        and _is_real_cpu(page_kernel_lens)
        and _is_real_cpu(kv_indptr)
        and _is_real_cpu(kv_indices)
    ):
        with pause_meta_modes():
            bs = int(req_pool_indices.numel())
            for i in range(bs):
                req_idx = int(req_pool_indices[i].item())
                length = int(page_kernel_lens[i].item())
                start = int(kv_start_idx[i].item()) if _is_real_cpu(kv_start_idx) else 0
                out_off = int(kv_indptr[i].item())
                if length > 0:
                    kv_indices[out_off : out_off + length].copy_(
                        req_to_token[req_idx, start : start + length].to(kv_indices.dtype)
                    )

    record_op_cost(
        OpCost(
            op_name="triton::create_flashinfer_kv_indices",
            category="kv_cache",
            dtype="int32",
            hbm_read_bytes=float(tensor_nbytes(kv_indices)),
            hbm_write_bytes=float(tensor_nbytes(kv_indices)),
        )
    )


def _meta_get_num_kv_splits(
    grid: Any,
    num_kv_splits_ptr: torch.Tensor,
    seq_lens_ptr: torch.Tensor,
    num_seq: int,
    num_group: int,
    num_head: int,
    num_kv_head: int,
    max_kv_splits: int,
    device_core_count: int,
    *_args: Any,
    **_kwargs: Any,
) -> None:
    _ = (grid, seq_lens_ptr, num_seq, num_group, num_head, num_kv_head, device_core_count)
    if _is_real_cpu(num_kv_splits_ptr):
        with pause_meta_modes():
            num_kv_splits_ptr.fill_(max(1, min(4, int(max_kv_splits))))
    record_op_cost(
        OpCost(
            op_name="triton::get_num_kv_splits",
            category="kv_cache",
            dtype="int32",
            hbm_read_bytes=float(tensor_nbytes(seq_lens_ptr)),
            hbm_write_bytes=float(tensor_nbytes(num_kv_splits_ptr)),
        )
    )


def _meta_fused_moe_triton_kernel(grid: Any, *args: Any, **kwargs: Any) -> None:
    # First 3 tensor args in SGLang/vLLM fused_moe_kernel are (a_ptr, b_ptr, c_ptr)
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    a = tensors[0] if len(tensors) > 0 else None
    b = tensors[1] if len(tensors) > 1 else None
    c = tensors[2] if len(tensors) > 2 else None
    m = int(kwargs.get("EM", a.shape[0] if a is not None and a.ndim >= 2 else 1))
    n = int(kwargs.get("N", c.shape[-1] if c is not None else 1))
    k = int(kwargs.get("K", a.shape[-1] if a is not None else 1))
    _ = grid
    record_op_cost(
        OpCost(
            op_name="triton::fused_moe_kernel",
            category="moe_gemm",
            dtype=dtype_name(a),
            flops=2.0 * m * n * k,
            hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b)),
            hbm_write_bytes=float(tensor_nbytes(c)),
            lut_key=f"moe_gemm_{dtype_name(a)}",
            lut_features=(float(m), float(n), float(k)),
        )
    )


def _meta_triton_kv_buffer_op(op_name: str, grid: Any, *args: Any, **kwargs: Any) -> None:
    _ = (grid, kwargs)
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    # Usually (kv_buffer, loc, k_nope, k_rope)
    payload_bytes = float(sum(tensor_nbytes(t) for t in tensors[2:])) if len(tensors) > 2 else float(sum(tensor_nbytes(t) for t in tensors))
    record_op_cost(
        OpCost(
            op_name=op_name,
            category="kv_cache",
            dtype=dtype_name(tensors[0] if tensors else None),
            hbm_read_bytes=payload_bytes,
            hbm_write_bytes=payload_bytes,
        )
    )


def register_builtin_triton_meta_kernels() -> list[str]:
    """Register built-in SGLang/vLLM Triton metadata & compute handlers."""
    handlers = {
        "create_flashinfer_kv_indices_triton": _meta_create_flashinfer_kv_indices,
        "get_num_kv_splits_triton": _meta_get_num_kv_splits,
        "fused_moe_kernel": _meta_fused_moe_triton_kernel,
        "fused_moe_kernel_gptq_awq": _meta_fused_moe_triton_kernel,
        "set_mla_kv_buffer_triton": lambda g, *a, **kw: _meta_triton_kv_buffer_op("triton::set_mla_kv_buffer", g, *a, **kw),
        "get_mla_kv_buffer_triton": lambda g, *a, **kw: _meta_triton_kv_buffer_op("triton::get_mla_kv_buffer", g, *a, **kw),
    }
    for name, fn in handlers.items():
        register_triton_meta(name, fn)
    return sorted(handlers.keys())
