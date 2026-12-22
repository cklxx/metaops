"""Lightweight control-plane CPU fallback for tiny CUDA tensors under `libmetaops_cuda.so`.

Why this exists:
    In pure C `LD_PRELOAD` blackbox mode (`libmetaops_cuda.so`), 95%+ of operations (all GEMMs,
    Attention, Norms, Activations, FSDP2 large collectives, GDCP/DCP, cuFile) run natively through
    C++/CUDA libraries without executing GPU PTX instructions. However, PyTorch and distributed
    frameworks occasionally run tiny control-plane kernels on small GPU tensors (<= 64 KiB), such as:
      - `torch.distributed.broadcast_object_list` (`torch.cat`, `torch.sum` over NCCL)
      - `torch.arange(..., device="cuda")` (FlashInfer `qo_indptr`, `kv_indptr`)
      - `transformers` causal/packed sequence masks (`(position_diff != 1).cumsum(-1)`)
      - `clip_grad_norm_` scalar checks

    Because `libmetaops_cuda.so` already backs all small allocations (<= 4 MiB) in real host RAM,
    executing only tiny control-plane ATen ops on CPU and copying the exact bytes back into the
    CUDA tensor makes unmodified `ProcessGroupNCCL`, `FSDP2`, `transformers`, and `FlashInfer`
    work end-to-end with ZERO modifications to framework source code.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map

_DEFAULT_MAX_BYTES = 65536  # 64 KiB control-plane threshold

# Control-plane ATen op base names (everything else, especially GEMM/Attention/c10d/custom ops,
# goes directly through native C++ -> libmetaops_cuda.so!)
_CONTROL_PLANE_OPS = frozenset(
    {
        "arange",
        "linspace",
        "full",
        "fill_",
        "zero_",
        "ones",
        "zeros",
        "cat",
        "stack",
        "sum",
        "cumsum",
        "prod",
        "mean",
        "any",
        "all",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "logical_and",
        "logical_or",
        "logical_not",
        "logical_xor",
        "bitwise_and",
        "bitwise_or",
        "bitwise_not",
        "bitwise_xor",
        "where",
        "nonzero",
        "masked_select",
        "masked_fill",
        "masked_fill_",
        "index",
        "index_select",
        "index_put",
        "index_put_",
        "gather",
        "scatter",
        "scatter_",
        "argmax",
        "argmin",
        "max",
        "min",
        "maximum",
        "minimum",
        "clamp",
        "clamp_min",
        "clamp_max",
        "add",
        "add_",
        "sub",
        "sub_",
        "mul",
        "mul_",
        "div",
        "div_",
        "floor_divide",
        "remainder",
        "neg",
        "abs",
        "sqrt",
        "rsqrt",
        "pow",
        "isnan",
        "isinf",
        "isfinite",
        "sort",
        "topk",
        "bincount",
        "_to_copy",
        "copy_",
        "tril",
        "triu",
        "triu_indices",
        "tril_indices",
    }
)

_INTEGER_OR_BOOL_DTYPES = frozenset(
    {
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
)

_tls = threading.local()
_installed_mode: SmallControlPlaneMode | None = None


def _is_small_cuda_tensor(x: Any, max_bytes: int) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cuda"
        and (x.numel() * x.element_size()) <= max_bytes
    )


def _tensor_nbytes(x: torch.Tensor) -> int:
    return int(x.numel() * x.element_size())


class SmallControlPlaneMode(TorchDispatchMode):
    """Run tiny CUDA control-plane ops on CPU so small RAM-backed CUDA buffers hold real values."""

    def __init__(self, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        super().__init__()
        self.max_bytes = max_bytes

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        if getattr(_tls, "in_cp", False):
            return func(*args, **(kwargs or {}))

        kwargs = kwargs or {}
        packet = getattr(func, "overloadpacket", None)
        if packet is None:
            return func(*args, **kwargs)

        op_name = getattr(packet, "_qualified_op_name", "")
        if "::" not in op_name:
            return func(*args, **kwargs)
        ns, base_name = op_name.split("::", 1)
        if ns != "aten" or base_name not in _CONTROL_PLANE_OPS:
            return func(*args, **kwargs)

        # Inspect tensor inputs and device kwarg
        flat_args, _ = tree_flatten((args, kwargs))
        cuda_tensors: list[torch.Tensor] = []
        total_cuda_bytes = 0
        for item in flat_args:
            if isinstance(item, torch.Tensor):
                nb = _tensor_nbytes(item)
                if nb > self.max_bytes:
                    return func(*args, **kwargs)
                if item.device.type == "cuda":
                    cuda_tensors.append(item)
                    total_cuda_bytes += nb
        if total_cuda_bytes > self.max_bytes:
            return func(*args, **kwargs)

        target_dev: torch.device | None = None
        dev_kw = kwargs.get("device")
        if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
            target_dev = dev_kw
        elif isinstance(dev_kw, str) and dev_kw.startswith("cuda"):
            target_dev = torch.device(dev_kw)
        elif cuda_tensors:
            target_dev = cuda_tensors[0].device

        if target_dev is None:
            return func(*args, **kwargs)

        # Strictly restrict CPU fallback to integer/bool control-plane tensors (shapes, lengths,
        # offsets, masks, c10d object_sizes_tensor) plus scalar finiteness checks (<= 8 elems).
        # Keeping regular float activations/grads 100% on native C++/CUDA avoids spurious tiny
        # cudaMemcpyAsync roundtrips and preserves exact kernel launch & memcpy fidelity.
        if cuda_tensors:
            all_int_or_bool = all(t.dtype in _INTEGER_OR_BOOL_DTYPES for t in cuda_tensors)
            if not all_int_or_bool:
                is_tiny_finite_check = (
                    base_name in {"isnan", "isinf", "isfinite"}
                    and all(t.numel() <= 8 for t in cuda_tensors)
                )
                if not is_tiny_finite_check:
                    return func(*args, **kwargs)
        elif base_name in {"arange", "linspace", "full", "zeros", "ones"}:
            # Only intercept factory ops producing integer/bool control-plane tensors!
            req_dtype = kwargs.get("dtype")
            if req_dtype is not None and req_dtype not in _INTEGER_OR_BOOL_DTYPES:
                return func(*args, **kwargs)
            if req_dtype is None and base_name in {"linspace", "zeros", "ones"}:
                # Default dtype for zeros/ones/linspace is float32 -> keep native on CUDA
                return func(*args, **kwargs)
            if req_dtype is None and base_name == "full" and len(args) >= 2 and isinstance(args[1], float):
                return func(*args, **kwargs)

        # Check factory size estimate for arange/full/zeros/ones/linspace
        if not cuda_tensors and base_name in {"arange", "linspace", "full", "zeros", "ones"}:
            # Conservative check: if creating a large tensor on CUDA, let native C++ handle it
            if base_name in {"full", "zeros", "ones"} and args:
                size_arg = args[0]
                if isinstance(size_arg, (tuple, list)):
                    numel = 1
                    for d in size_arg:
                        if isinstance(d, int):
                            numel *= max(d, 0)
                    if numel * 8 > self.max_bytes:
                        return func(*args, **kwargs)
            elif base_name == "arange":
                if len(args) == 1 and isinstance(args[0], (int, float)) and args[0] * 8 > self.max_bytes:
                    return func(*args, **kwargs)

        # Never intercept explicit D2H (.cpu()) transfers — native cudaMemcpyAsync already handles them!
        if base_name == "_to_copy":
            req_dev = kwargs.get("device")
            if (isinstance(req_dev, torch.device) and req_dev.type == "cpu") or (
                isinstance(req_dev, str) and req_dev == "cpu"
            ):
                return func(*args, **kwargs)
            # Also let pure H2D (CPU -> CUDA) without dtype change run natively
            if not cuda_tensors:
                return func(*args, **kwargs)

        # For pure H2D/D2H copy_ between CPU and CUDA, native cudaMemcpyAsync already works
        if base_name == "copy_" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            if args[0].device.type != args[1].device.type:
                return func(*args, **kwargs)

        is_inplace = base_name.endswith("_") and not base_name.startswith("__")

        _tls.in_cp = True
        try:
            def _to_cpu(obj: Any) -> Any:
                if isinstance(obj, torch.Tensor) and obj.device.type == "cuda":
                    return obj.detach().to("cpu")
                return obj

            cpu_args = tree_map(_to_cpu, args)
            cpu_kwargs = tree_map(_to_cpu, kwargs)
            if "device" in cpu_kwargs and cpu_kwargs["device"] is not None:
                d = cpu_kwargs["device"]
                if (isinstance(d, torch.device) and d.type == "cuda") or (isinstance(d, str) and d.startswith("cuda")):
                    cpu_kwargs["device"] = torch.device("cpu")

            res_cpu = func(*cpu_args, **cpu_kwargs)

            if is_inplace and args and isinstance(args[0], torch.Tensor) and args[0].device.type == "cuda":
                if isinstance(res_cpu, torch.Tensor):
                    # Copy computed CPU bytes back into original RAM-backed CUDA tensor
                    args[0].detach().copy_(res_cpu)
                return args[0]

            def _to_cuda(obj: Any) -> Any:
                if isinstance(obj, torch.Tensor) and obj.device.type == "cpu":
                    if _tensor_nbytes(obj) <= self.max_bytes:
                        return obj.to(target_dev)
                    return torch.empty(obj.shape, dtype=obj.dtype, device=target_dev)
                return obj

            return tree_map(_to_cuda, res_cpu)
        except Exception:
            # Never break native execution if an exotic overload/signature fails on CPU
            return func(*args, **kwargs)
        finally:
            _tls.in_cp = False


def install_control_plane_fallback(max_bytes: int | None = None) -> SmallControlPlaneMode:
    """Permanently enable `SmallControlPlaneMode` for the current process."""
    global _installed_mode
    if _installed_mode is not None:
        return _installed_mode
    limit = max_bytes
    if limit is None:
        env_lim = os.environ.get("METAOPS_CUDA_CONTROL_PLANE_MAX_BYTES")
        limit = int(env_lim) if env_lim and env_lim.isdigit() else _DEFAULT_MAX_BYTES
    mode = SmallControlPlaneMode(max_bytes=limit)
    mode.__enter__()
    _installed_mode = mode
    return mode
