"""Automatic FLOPs and HBM byte accounting for native PyTorch ATen operators."""

from __future__ import annotations

from typing import Any

import torch

from .roofline import OpCost

_DTYPE_BYTES = {
    torch.bool: 1,
    torch.uint8: 1,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.int64: 8,
    torch.float16: 2,
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float64: 8,
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_BYTES[torch.float8_e4m3fn] = 1
if hasattr(torch, "float8_e5m2"):
    _DTYPE_BYTES[torch.float8_e5m2] = 1


def tensor_nbytes(t: Any) -> int:
    if not isinstance(t, torch.Tensor):
        return 0
    return int(t.numel()) * int(_DTYPE_BYTES.get(t.dtype, 2))


def dtype_name(t: Any) -> str:
    if isinstance(t, torch.Tensor):
        return str(t.dtype).replace("torch.", "")
    if isinstance(t, torch.dtype):
        return str(t).replace("torch.", "")
    return "bfloat16"


def _iter_tensors(obj: Any):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_tensors(item)


# Metadata-only / zero-compute view ops that should not incur a GPU kernel launch
_VIEW_OPS = frozenset(
    {
        "aten.view.default",
        "aten._unsafe_view.default",
        "aten.reshape.default",
        "aten.transpose.int",
        "aten.t.default",
        "aten.permute.default",
        "aten.slice.Tensor",
        "aten.select.int",
        "aten.unsqueeze.default",
        "aten.squeeze.default",
        "aten.squeeze.dim",
        "aten.squeeze.dims",
        "aten.expand.default",
        "aten.as_strided.default",
        "aten.detach.default",
        "aten.alias.default",
        "aten.split.Tensor",
        "aten.split_with_sizes.default",
        "aten.unbind.int",
        "aten.chunk.default",
        "aten.empty.memory_format",
        "aten.empty_strided.default",
        "aten.empty_like.default",
        "aten.new_empty.default",
        "aten.new_empty_strided.default",
        "aten._to_copy.default",
        "aten.lift_fresh_copy.default",
    }
)


def compute_aten_op_cost(func: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any) -> OpCost | None:
    """Compute structured ``OpCost`` for a dispatched PyTorch ATen operator, or ``None`` for views."""
    name = str(func)
    if name in _VIEW_OPS:
        return None

    # 1. GEMM: aten.mm / aten.addmm
    if name == "aten.mm.default" and len(args) >= 2:
        a, b = args[0], args[1]
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 2 and b.ndim == 2:
            m, k = int(a.shape[0]), int(a.shape[1])
            n = int(b.shape[1])
            dt = dtype_name(a)
            return OpCost(
                op_name=name,
                category="gemm_fp8" if "float8" in dt else "gemm",
                dtype=dt,
                flops=2.0 * m * n * k,
                hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b)),
                hbm_write_bytes=float(tensor_nbytes(out)),
                lut_key=f"gemm_{dt}",
                lut_features=(float(m), float(n), float(k)),
            )

    if name == "aten.addmm.default" and len(args) >= 3:
        bias, a, b = args[0], args[1], args[2]
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 2 and b.ndim == 2:
            m, k = int(a.shape[0]), int(a.shape[1])
            n = int(b.shape[1])
            dt = dtype_name(a)
            return OpCost(
                op_name=name,
                category="gemm",
                dtype=dt,
                flops=2.0 * m * n * k + m * n,
                hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b) + tensor_nbytes(bias)),
                hbm_write_bytes=float(tensor_nbytes(out)),
                lut_key=f"gemm_{dt}",
                lut_features=(float(m), float(n), float(k)),
            )

    if name == "aten.bmm.default" and len(args) >= 2:
        a, b = args[0], args[1]
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 3 and b.ndim == 3:
            bs, m, k = int(a.shape[0]), int(a.shape[1]), int(a.shape[2])
            n = int(b.shape[2])
            dt = dtype_name(a)
            return OpCost(
                op_name=name,
                category="gemm",
                dtype=dt,
                flops=2.0 * bs * m * n * k,
                hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b)),
                hbm_write_bytes=float(tensor_nbytes(out)),
                lut_key=f"gemm_{dt}",
                lut_features=(float(bs * m), float(n), float(k)),
            )

    if name == "aten._scaled_mm.default" and len(args) >= 2:
        a, b = args[0], args[1]
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim == 2 and b.ndim == 2:
            m, k = int(a.shape[0]), int(a.shape[1])
            n = int(b.shape[1])
            return OpCost(
                op_name=name,
                category="gemm_fp8",
                dtype="float8_e4m3fn",
                flops=2.0 * m * n * k,
                hbm_read_bytes=float(tensor_nbytes(a) + tensor_nbytes(b)),
                hbm_write_bytes=float(tensor_nbytes(out)),
                lut_key="gemm_fp8",
                lut_features=(float(m), float(n), float(k)),
            )

    # 2. Flash / Efficient SDPA
    if "scaled_dot_product" in name and len(args) >= 3:
        q, k, v = args[0], args[1], args[2]
        if isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and q.ndim >= 3:
            b = int(q.shape[0]) if q.ndim == 4 else 1
            hq = int(q.shape[-3])
            sq = int(q.shape[-2])
            d = int(q.shape[-1])
            sk = int(k.shape[-2])
            is_causal = bool(kwargs.get("is_causal", False))
            causal_factor = 0.5 if (is_causal and sq > 1) else 1.0
            flops = 4.0 * b * hq * sq * sk * d * causal_factor
            if "backward" in name:
                flops *= 2.5
            cat = "attention_decode" if sq <= 2 else "attention_prefill"
            return OpCost(
                op_name=name,
                category=cat,
                dtype=dtype_name(q),
                flops=flops,
                hbm_read_bytes=float(tensor_nbytes(q) + tensor_nbytes(k) + tensor_nbytes(v)),
                hbm_write_bytes=float(sum(tensor_nbytes(t) for t in _iter_tensors(out))),
            )

    # 3. Norms & Softmax
    if "layer_norm" in name or "rms_norm" in name:
        in_b = sum(tensor_nbytes(t) for t in _iter_tensors(args))
        out_b = sum(tensor_nbytes(t) for t in _iter_tensors(out))
        first = args[0] if args and isinstance(args[0], torch.Tensor) else None
        numel = int(first.numel()) if first is not None else 0
        return OpCost(
            op_name=name,
            category="norm",
            dtype=dtype_name(first),
            flops=float(5 * numel),
            hbm_read_bytes=float(in_b),
            hbm_write_bytes=float(out_b),
        )

    # 4. Foreach optimizer / general memory-bound elementwise ATen ops
    in_b = sum(tensor_nbytes(t) for t in _iter_tensors(args))
    out_b = sum(tensor_nbytes(t) for t in _iter_tensors(out))
    if in_b == 0 and out_b == 0:
        return None

    first = next(_iter_tensors(args), None)
    cat = "optimizer" if "_foreach" in name else "elementwise"
    numel = int(first.numel()) if first is not None else 0
    return OpCost(
        op_name=name,
        category=cat,
        dtype=dtype_name(first),
        flops=float(numel * 2),
        hbm_read_bytes=float(in_b),
        hbm_write_bytes=float(out_b),
    )
