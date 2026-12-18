"""Autograd-preserving Meta kernels for training libraries (Liger-Kernel, Apex, TransformerEngine)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from ..interceptors.modes import record_op_cost, suppress_aten_cost
from ._patch_utils import ensure_module_path, patch_module_attrs


class _MetaRmsNormFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:  # type: ignore[override]
        _ = eps
        ctx.save_for_backward(x, weight)
        with suppress_aten_cost():
            out = torch.empty_like(x)
        record_op_cost(
            OpCost(
                op_name="metaops::rms_norm_fwd",
                category="norm",
                dtype=dtype_name(x),
                flops=float(4 * x.numel()),
                hbm_read_bytes=float(tensor_nbytes(x) + tensor_nbytes(weight)),
                hbm_write_bytes=float(tensor_nbytes(out)),
            )
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, Any, None]:  # type: ignore[override]
        x, weight = ctx.saved_tensors
        with suppress_aten_cost():
            dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
            dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        record_op_cost(
            OpCost(
                op_name="metaops::rms_norm_bwd",
                category="norm",
                dtype=dtype_name(x),
                flops=float(8 * x.numel()),
                hbm_read_bytes=float(2 * tensor_nbytes(x) + tensor_nbytes(weight)),
                hbm_write_bytes=float(tensor_nbytes(x) + tensor_nbytes(weight)),
            )
        )
        return dx, dw, None


def meta_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _MetaRmsNormFunc.apply(x, weight, float(eps))


class _MetaSwiGLUFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(gate, up)
        with suppress_aten_cost():
            out = torch.empty_like(gate)
        record_op_cost(
            OpCost(
                op_name="metaops::swiglu_fwd",
                category="elementwise",
                dtype=dtype_name(gate),
                flops=float(5 * gate.numel()),
                hbm_read_bytes=float(tensor_nbytes(gate) + tensor_nbytes(up)),
                hbm_write_bytes=float(tensor_nbytes(out)),
            )
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, Any]:  # type: ignore[override]
        gate, up = ctx.saved_tensors
        with suppress_aten_cost():
            dg = torch.empty_like(gate) if ctx.needs_input_grad[0] else None
            du = torch.empty_like(up) if ctx.needs_input_grad[1] else None
        record_op_cost(
            OpCost(
                op_name="metaops::swiglu_bwd",
                category="elementwise",
                dtype=dtype_name(gate),
                flops=float(8 * gate.numel()),
                hbm_read_bytes=float(3 * tensor_nbytes(gate)),
                hbm_write_bytes=float(2 * tensor_nbytes(gate)),
            )
        )
        return dg, du


def meta_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _MetaSwiGLUFunc.apply(gate, up)


class _MetaRotaryEmbFunc(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(q, k)
        with suppress_aten_cost():
            rq, rk = torch.empty_like(q), torch.empty_like(k)
        record_op_cost(
            OpCost(
                op_name="metaops::rotary_emb_fwd",
                category="elementwise",
                dtype=dtype_name(q),
                flops=float(6 * (q.numel() + k.numel())),
                hbm_read_bytes=float(tensor_nbytes(q) + tensor_nbytes(k) + tensor_nbytes(cos) + tensor_nbytes(sin)),
                hbm_write_bytes=float(tensor_nbytes(rq) + tensor_nbytes(rk)),
            )
        )
        return rq, rk

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_q: torch.Tensor, grad_k: torch.Tensor
    ) -> tuple[Any, Any, None, None]:
        q, k = ctx.saved_tensors
        with suppress_aten_cost():
            dq = torch.empty_like(q) if ctx.needs_input_grad[0] else None
            dk = torch.empty_like(k) if ctx.needs_input_grad[1] else None
        record_op_cost(
            OpCost(
                op_name="metaops::rotary_emb_bwd",
                category="elementwise",
                dtype=dtype_name(q),
                flops=float(6 * (q.numel() + k.numel())),
                hbm_read_bytes=float(tensor_nbytes(q) + tensor_nbytes(k)),
                hbm_write_bytes=float(tensor_nbytes(q) + tensor_nbytes(k)),
            )
        )
        return dq, dk, None, None


def meta_rotary_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *_a: Any, **_kw: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    return _MetaRotaryEmbFunc.apply(q, k, cos, sin)


class _MetaFusedCrossEntropyFunc(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean"
    ) -> torch.Tensor:
        ctx.save_for_backward(logits)
        with suppress_aten_cost():
            out = (
                torch.empty(tuple(targets.shape), dtype=torch.float32, device=logits.device)
                if reduction == "none"
                else torch.empty((), dtype=torch.float32, device=logits.device)
            )
        record_op_cost(
            OpCost(
                op_name="metaops::fused_cross_entropy_fwd",
                category="elementwise",
                dtype=dtype_name(logits),
                flops=float(6 * logits.numel()),
                hbm_read_bytes=float(tensor_nbytes(logits) + tensor_nbytes(targets)),
                hbm_write_bytes=float(tensor_nbytes(out)),
            )
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor) -> tuple[Any, None, None]:  # type: ignore[override]
        (logits,) = ctx.saved_tensors
        with suppress_aten_cost():
            dlogits = torch.empty_like(logits) if ctx.needs_input_grad[0] else None
        record_op_cost(
            OpCost(
                op_name="metaops::fused_cross_entropy_bwd",
                category="elementwise",
                dtype=dtype_name(logits),
                flops=float(6 * logits.numel()),
                hbm_read_bytes=float(tensor_nbytes(logits)),
                hbm_write_bytes=float(tensor_nbytes(logits)),
            )
        )
        return dlogits, None, None


def meta_fused_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, *, reduction: str = "mean", **_kw: Any
) -> torch.Tensor:
    return _MetaFusedCrossEntropyFunc.apply(logits, targets, str(reduction))


class MetaRMSNorm(nn.Module):
    """Drop-in ``nn.Module`` replacement for GPU-only ``FusedRMSNorm`` / ``LigerRMSNorm`` / TE ``RMSNorm``."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, **_kwargs: Any) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return meta_rms_norm(hidden_states, self.weight, self.eps)


def patch_training_kernels(
    *,
    modules: tuple[str, ...] = ("liger_kernel", "apex", "transformer_engine"),
    always_meta: bool = False,
) -> list[str]:
    patched: list[str] = []
    if "liger_kernel" in modules:
        lk_ops = ensure_module_path("liger_kernel.ops")
        lk_tr = ensure_module_path("liger_kernel.transformers")
        m = {
            "LigerRMSNorm": MetaRMSNorm,
            "liger_rotary_pos_emb": meta_rotary_emb,
            "LigerSwiGLUMLP": meta_swiglu,
            "LigerCrossEntropyLoss": lambda reduction="mean", **kw: (
                lambda logits, targets: meta_fused_cross_entropy(logits, targets, reduction=reduction)
            ),
        }
        patch_module_attrs(lk_ops, m, always_meta=always_meta)
        patch_module_attrs(lk_tr, m, always_meta=always_meta)
        patched.append("liger_kernel")

    if "apex" in modules:
        apex_norm = ensure_module_path("apex.normalization")
        patch_module_attrs(apex_norm, {"FusedRMSNorm": MetaRMSNorm, "FusedLayerNorm": nn.LayerNorm}, always_meta=always_meta)
        patched.append("apex")

    if "transformer_engine" in modules:
        te_pt = ensure_module_path("transformer_engine.pytorch")
        patch_module_attrs(
            te_pt,
            {"Linear": nn.Linear, "LayerNorm": nn.LayerNorm, "RMSNorm": MetaRMSNorm},
            always_meta=always_meta,
        )
        patched.append("transformer_engine")

    return patched
