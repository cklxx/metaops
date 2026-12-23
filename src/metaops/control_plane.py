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

import ctypes
import os
import threading
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map

_DEFAULT_MAX_BYTES = 65536  # 64 KiB control-plane threshold
_DIRECT_VIEW_MAX_SPAN = 262144  # 256 KiB span cap for strided direct host views

_host_check_fn: Any = None
_host_check_initialized = False


def _get_host_check_fn() -> Any:
    global _host_check_fn, _host_check_initialized
    if not _host_check_initialized:
        _host_check_initialized = True
        try:
            proc_lib = ctypes.CDLL(None)
            fn = getattr(proc_lib, "metaops_cuda_is_host_accessible", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _host_check_fn = fn
        except Exception:
            _host_check_fn = None
    return _host_check_fn


def _is_host_accessible(ptr: int, nbytes: int) -> bool:
    if ptr == 0 or nbytes <= 0:
        return False
    fn = _get_host_check_fn()
    if fn is None:
        return False
    return bool(fn(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes)))


def _direct_cpu_view(cuda_t: torch.Tensor) -> torch.Tensor | None:
    """Build a zero-copy writable CPU view directly over a RAM-backed `libmetaops_cuda.so` buffer.

    Avoids calling `cudaMemcpyAsync` and `cudaStreamSynchronize` for small control-plane tensors
    whose backing memory already lives in host RAM inside the same process.
    """
    if cuda_t.numel() == 0:
        return torch.empty(cuda_t.shape, dtype=cuda_t.dtype, device="cpu")
    elem_sz = cuda_t.element_size()
    ptr = int(cuda_t.data_ptr())
    if cuda_t.is_contiguous():
        nbytes = int(cuda_t.numel() * elem_sz)
        if not _is_host_accessible(ptr, nbytes):
            return None
        buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
        return torch.frombuffer(buf, dtype=torch.uint8).view(cuda_t.dtype).view(cuda_t.shape)

    shape = cuda_t.shape
    strides = cuda_t.stride()
    min_off = 0
    max_off = 0
    for dim, st in zip(shape, strides):
        delta = (dim - 1) * st
        if delta < 0:
            min_off += delta
        else:
            max_off += delta
    span_bytes = (max_off - min_off + 1) * elem_sz
    if span_bytes > _DIRECT_VIEW_MAX_SPAN:
        return None
    base_ptr = ptr + min_off * elem_sz
    if not _is_host_accessible(base_ptr, span_bytes):
        return None
    buf = (ctypes.c_uint8 * span_bytes).from_address(base_ptr)
    return torch.frombuffer(buf, dtype=torch.uint8).view(cuda_t.dtype).as_strided(shape, strides, -min_off)


def _cuda_to_cpu_direct(cuda_t: torch.Tensor) -> torch.Tensor:
    if cuda_t.numel() == 0:
        return torch.empty(cuda_t.shape, dtype=cuda_t.dtype, device="cpu")
    if cuda_t.is_contiguous():
        nbytes = int(cuda_t.numel() * cuda_t.element_size())
        ptr = int(cuda_t.data_ptr())
        if _is_host_accessible(ptr, nbytes):
            out = torch.empty(cuda_t.shape, dtype=cuda_t.dtype, device="cpu")
            ctypes.memmove(out.data_ptr(), ptr, nbytes)
            return out
    view = _direct_cpu_view(cuda_t)
    if view is not None:
        return view.clone()
    return cuda_t.detach().to("cpu")


def _cpu_to_cuda_direct(cpu_t: torch.Tensor, target_dev: torch.device) -> torch.Tensor:
    out = torch.empty(cpu_t.shape, dtype=cpu_t.dtype, device=target_dev)
    if cpu_t.numel() == 0:
        return out
    src = cpu_t.detach().contiguous()
    nbytes = int(src.numel() * src.element_size())
    dst_ptr = int(out.data_ptr())
    if _is_host_accessible(dst_ptr, nbytes):
        ctypes.memmove(dst_ptr, src.data_ptr(), nbytes)
        return out
    return out.copy_(src)


def _copy_cpu_into_cuda_direct(dst_cuda: torch.Tensor, src_cpu: torch.Tensor) -> None:
    if dst_cuda.numel() == 0:
        return
    if dst_cuda.is_contiguous():
        src = src_cpu.detach().to(dtype=dst_cuda.dtype).contiguous()
        nbytes = int(dst_cuda.numel() * dst_cuda.element_size())
        dst_ptr = int(dst_cuda.data_ptr())
        if _is_host_accessible(dst_ptr, nbytes):
            ctypes.memmove(dst_ptr, src.data_ptr(), nbytes)
            return
    view = _direct_cpu_view(dst_cuda)
    if view is not None:
        view.copy_(src_cpu.detach())
        return
    dst_cuda.detach().copy_(src_cpu)

# Control-plane ATen op base names (everything else, especially GEMM/Attention/c10d/custom ops,
# goes directly through native C++ -> libmetaops_cuda.so!)
_CONTROL_PLANE_OPS = frozenset(
    {
        "arange",
        "linspace",
        "full",
        "fill_",
        "ones",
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

_DATA_DEPENDENT_SHAPE_OPS = frozenset({"nonzero", "masked_select", "bincount"})


def _has_bool_tensor_index(base_name: str, args: tuple[Any, ...]) -> bool:
    """Only `aten::index` with a boolean mask has a data-dependent output shape.

    `index_put` / `index_put_` preserve `self.shape` and can execute PyTorch's
    native CUDA kernel dispatch 1-to-1 before host-RAM materialization.
    """
    if base_name != "index" or len(args) < 2:
        return False
    idx_arg = args[1]
    if isinstance(idx_arg, (list, tuple)):
        return any(isinstance(t, torch.Tensor) and t.dtype == torch.bool for t in idx_arg)
    return isinstance(idx_arg, torch.Tensor) and idx_arg.dtype == torch.bool


def _materialize_into_native(native_out: Any, res_cpu: Any, max_bytes: int) -> bool:
    """Copy exact CPU ground-truth values into PyTorch's native CUDA output buffers in-place."""
    if isinstance(native_out, torch.Tensor) and isinstance(res_cpu, torch.Tensor):
        if native_out.device.type != "cuda" or native_out.shape != res_cpu.shape:
            return False
        if _tensor_nbytes(native_out) <= max_bytes:
            _copy_cpu_into_cuda_direct(native_out.detach(), res_cpu)
        return True
    if isinstance(native_out, (tuple, list)) and isinstance(res_cpu, (tuple, list)) and len(native_out) == len(res_cpu):
        for n_item, c_item in zip(native_out, res_cpu):
            if isinstance(n_item, torch.Tensor) and isinstance(c_item, torch.Tensor):
                if not _materialize_into_native(n_item, c_item, max_bytes):
                    return False
        return True
    return False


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

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        """Allow `torch.compile` / TorchInductor to compile and launch fused Triton kernels normally."""
        return True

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
            # Same-dtype contiguous CUDA -> CUDA clone uses native cudaMemcpyAsync(D2D)
            if len(args) >= 1 and isinstance(args[0], torch.Tensor) and args[0].device.type == "cuda":
                src_t = args[0]
                req_dtype = kwargs.get("dtype")
                if (req_dtype is None or req_dtype == src_t.dtype) and src_t.is_contiguous():
                    return func(*args, **kwargs)

        # For H2D/D2H copy_ OR same-dtype contiguous D2D copy_, native cudaMemcpyAsync already copies real bytes
        if base_name == "copy_" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
            dst_t, src_t = args[0], args[1]
            if dst_t.device.type != src_t.device.type:
                return func(*args, **kwargs)
            if (
                dst_t.dtype == src_t.dtype
                and dst_t.is_contiguous()
                and src_t.is_contiguous()
                and dst_t.shape == src_t.shape
            ):
                return func(*args, **kwargs)

        is_inplace = base_name.endswith("_") and not base_name.startswith("__")
        is_data_dep = (base_name in _DATA_DEPENDENT_SHAPE_OPS) or _has_bool_tensor_index(base_name, args)

        _tls.in_cp = True
        try:
            def _to_cpu(obj: Any) -> Any:
                if isinstance(obj, torch.Tensor) and obj.device.type == "cuda":
                    return _cuda_to_cpu_direct(obj.detach())
                return obj

            # Snapshot small CUDA inputs directly from host-backed RAM before native dispatch
            cpu_args = tree_map(_to_cpu, args)
            cpu_kwargs = tree_map(_to_cpu, kwargs)
            if "device" in cpu_kwargs and cpu_kwargs["device"] is not None:
                d = cpu_kwargs["device"]
                if (isinstance(d, torch.device) and d.type == "cuda") or (isinstance(d, str) and d.startswith("cuda")):
                    cpu_kwargs["device"] = torch.device("cpu")

            # Run PyTorch's real native CUDA C++ implementation so real CUDACachingAllocator,
            # cudaLaunchKernel, cudaMemsetAsync, and cudaMemcpyAsync paths execute 1-to-1!
            native_out: Any = None
            has_native = False
            if not is_data_dep:
                try:
                    native_out = func(*args, **kwargs)
                    has_native = True
                except Exception:
                    has_native = False

            res_cpu = func(*cpu_args, **cpu_kwargs)

            if is_inplace and args and isinstance(args[0], torch.Tensor) and args[0].device.type == "cuda":
                if isinstance(res_cpu, torch.Tensor):
                    _copy_cpu_into_cuda_direct(args[0].detach(), res_cpu)
                return native_out if has_native else args[0]

            if has_native and _materialize_into_native(native_out, res_cpu, self.max_bytes):
                return native_out

            def _to_cuda(obj: Any) -> Any:
                if isinstance(obj, torch.Tensor) and obj.device.type == "cpu":
                    if _tensor_nbytes(obj) <= self.max_bytes:
                        return _cpu_to_cuda_direct(obj, target_dev)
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
