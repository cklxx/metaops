"""Lightweight control-plane CPU fallback for tiny CUDA tensors under `libmetaops_cuda.so`.

Why this exists:
    In pure C `LD_PRELOAD` blackbox mode (`libmetaops_cuda.so`), 95%+ of operations (all GEMMs,
    Attention, Norms, Activations, FSDP2 large collectives, GDCP/DCP, cuFile) run natively through
    C++/CUDA libraries without executing GPU PTX instructions. However, PyTorch and distributed
    frameworks occasionally run tiny control-plane kernels on small integer/bool GPU tensors
    (<= 64 KiB), such as:
      - `torch.distributed.broadcast_object_list` (`torch.cat`, `torch.sum` over NCCL)
      - `torch.arange(..., device="cuda")` (FlashInfer `qo_indptr`, `kv_indptr`)
      - `transformers` causal/packed sequence masks (`(position_diff != 1).cumsum(-1)`)
      - `clip_grad_norm_` scalar finiteness checks

    Because `libmetaops_cuda.so` already backs all small allocations (<= 4 MiB) in real host RAM,
    materializing only tiny integer/bool control-plane ops directly into the RAM-backed CUDA
    buffers makes unmodified `ProcessGroupNCCL`, `FSDP2`, `transformers`, `Megatron-Core`,
    `SGLang`, and `FlashInfer` work end-to-end with ZERO modifications to framework source code.

Design (targeted Python wrappers, NO global `TorchDispatchMode` by default):
    A global `TorchDispatchMode` intercepts *every* PyTorch operator across all namespaces
    (including custom ops such as `torch.ops.flashinfer.*` and `torch.ops.sgl_kernel.*`),
    inserting extra Python dispatch frames into custom-op call stacks and injecting C++->Python
    re-entry frames into CPython's interpreter frame chain. By default,
    `install_control_plane_fallback()` instead wraps only the targeted control-plane `torch.*`
    functions and `torch.Tensor.*` methods/operators in Python:
      - Non-CUDA, floating-point, and large (> 64 KiB) tensors normally go straight to
        the original implementation. For floating row argmax, only the small index output
        gets a deterministic placeholder after the native launch.
      - Custom namespaces (`flashinfer`, `sgl_kernel`, `vllm`, `megatron`, etc.) are never
        intercepted.
      - Legacy global `TorchDispatchMode` (`SmallControlPlaneMode`) remains available via
        `METAOPS_CUDA_CONTROL_PLANE_MODE=dispatch` when explicitly requested.
"""

from __future__ import annotations

import ctypes
import functools
import os
import threading
from collections.abc import Callable
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode, _get_current_dispatch_mode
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
_FINITE_CHECK_OPS = frozenset({"isnan", "isinf", "isfinite"})


def _is_cuda_device(dev: Any) -> bool:
    if isinstance(dev, torch.device):
        return dev.type == "cuda"
    if isinstance(dev, str):
        return dev.startswith("cuda")
    return False


def _is_cpu_device(dev: Any) -> bool:
    if isinstance(dev, torch.device):
        return dev.type == "cpu"
    if isinstance(dev, str):
        return dev == "cpu"
    return False


def _has_bool_tensor_index(base_name: str, args: tuple[Any, ...]) -> bool:
    """Only `aten::index` with a boolean mask has a data-dependent output shape."""
    if base_name != "index" or len(args) < 2:
        return False
    idx_arg = args[1]
    if isinstance(idx_arg, (list, tuple)):
        return any(isinstance(t, torch.Tensor) and t.dtype == torch.bool for t in idx_arg)
    return isinstance(idx_arg, torch.Tensor) and idx_arg.dtype == torch.bool


def _tensor_nbytes(x: torch.Tensor) -> int:
    return int(x.numel() * x.element_size())


def _materialize_into_native(native_out: Any, res_cpu: Any, max_bytes: int) -> bool:
    """Copy exact CPU ground-truth values into PyTorch's native CUDA output buffers in-place."""
    if isinstance(native_out, torch.Tensor) and isinstance(res_cpu, torch.Tensor):
        if native_out.device.type != "cuda" or native_out.shape != res_cpu.shape:
            return False
        if _tensor_nbytes(native_out) <= max_bytes:
            _copy_cpu_into_cuda_direct(native_out.detach(), res_cpu)
        return True
    if (
        isinstance(native_out, (tuple, list))
        and isinstance(res_cpu, (tuple, list))
        and len(native_out) == len(res_cpu)
    ):
        for n_item, c_item in zip(native_out, res_cpu):
            if isinstance(n_item, torch.Tensor) and isinstance(c_item, torch.Tensor):
                if not _materialize_into_native(n_item, c_item, max_bytes):
                    return False
        return True
    return False


_tls = threading.local()
_installed_mode: SmallControlPlaneMode | None = None
_installed_wrappers: ControlPlaneWrapperHandle | None = None


def _is_small_cuda_tensor(x: Any, max_bytes: int) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cuda"
        and (x.numel() * x.element_size()) <= max_bytes
    )


def _to_cpu_obj(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor) and obj.device.type == "cuda":
        return _cuda_to_cpu_direct(obj.detach())
    return obj


def _to_cuda_tree(res_cpu: Any, target_dev: torch.device, max_bytes: int) -> Any:
    def _conv(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor) and obj.device.type == "cpu":
            if _tensor_nbytes(obj) <= max_bytes:
                return _cpu_to_cuda_direct(obj, target_dev)
            return torch.empty(obj.shape, dtype=obj.dtype, device=target_dev)
        return obj

    return tree_map(_conv, res_cpu)


def _scan_cuda_tensors(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    max_bytes: int,
    *,
    allow_tiny_float: bool = False,
) -> tuple[bool, torch.device | None]:
    """Return `(should_intercept, target_device)` for tensor-input control-plane ops.

    Implemented iteratively (no nested recursive closure) so failed scans never create a
    CPython self-reference cycle that delays refcount release of autograd CUDA tensors.
    """
    target_dev: torch.device | None = None
    total_cuda_bytes = 0
    stack: list[Any] = list(args)
    if kwargs:
        stack.extend(kwargs.values())

    while stack:
        obj = stack.pop()
        if isinstance(obj, torch.Tensor):
            if type(obj) is not torch.Tensor:
                return False, None
            nb = int(obj.numel() * obj.element_size())
            if nb > max_bytes:
                return False, None
            if obj.is_cuda:
                if obj.dtype not in _INTEGER_OR_BOOL_DTYPES:
                    if not (allow_tiny_float and obj.numel() <= 8):
                        return False, None
                total_cuda_bytes += nb
                if total_cuda_bytes > max_bytes:
                    return False, None
                if target_dev is None:
                    target_dev = obj.device
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)

    if target_dev is None:
        return False, None
    return True, target_dev


def _is_float_row_argmax(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    x = args[0] if args else kwargs.get("input")
    dim = args[1] if len(args) > 1 else kwargs.get("dim")
    return (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.ndim == 2
        and x.is_floating_point()
        and type(dim) is int
        and dim in (-1, 1)
    )


def _materialize_argmax_index(result: torch.Tensor, max_bytes: int) -> torch.Tensor:
    """Seed a valid index for greedy decoding after the timing-only CUDA launch."""
    # The allocator may recycle an old token or arbitrary bits. Only touch the
    # small result owned by the interposer, never the simulated logits.
    if type(result) is torch.Tensor and result.is_cuda and _tensor_nbytes(result) <= max_bytes:
        view = _direct_cpu_view(result)
        if view is not None:
            view.zero_()
    return result


def _has_tensor_or_list_index(idx: Any) -> bool:
    if isinstance(idx, (torch.Tensor, list)):
        return True
    if isinstance(idx, tuple):
        return any(isinstance(item, (torch.Tensor, list)) for item in idx)
    return False


def _has_bool_mask_index(idx: Any) -> bool:
    if isinstance(idx, torch.Tensor):
        return idx.dtype == torch.bool
    if isinstance(idx, tuple):
        return any(isinstance(item, torch.Tensor) and item.dtype == torch.bool for item in idx)
    return False


class SmallControlPlaneMode(TorchDispatchMode):
    """Legacy global `TorchDispatchMode` fallback (opt-in via `METAOPS_CUDA_CONTROL_PLANE_MODE=dispatch`)."""

    @classmethod
    def ignore_compile_internals(cls) -> bool:
        """Allow `torch.compile` / TorchInductor to compile and launch fused Triton kernels normally."""
        return True

    def __init__(self, max_bytes: int = _DEFAULT_MAX_BYTES) -> None:
        super().__init__()
        self.max_bytes = max_bytes

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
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

        if base_name == "argmax" and _is_float_row_argmax(args, kwargs):
            return _materialize_argmax_index(func(*args, **kwargs), self.max_bytes)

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

        if cuda_tensors:
            all_int_or_bool = all(t.dtype in _INTEGER_OR_BOOL_DTYPES for t in cuda_tensors)
            if not all_int_or_bool:
                is_tiny_finite_check = (
                    base_name in _FINITE_CHECK_OPS and all(t.numel() <= 8 for t in cuda_tensors)
                )
                if not is_tiny_finite_check:
                    return func(*args, **kwargs)
        elif base_name in {"arange", "linspace", "full", "zeros", "ones"}:
            req_dtype = kwargs.get("dtype")
            if req_dtype is not None and req_dtype not in _INTEGER_OR_BOOL_DTYPES:
                return func(*args, **kwargs)
            if req_dtype is None and base_name in {"linspace", "zeros", "ones"}:
                return func(*args, **kwargs)
            if req_dtype is None and base_name == "full" and len(args) >= 2 and isinstance(args[1], float):
                return func(*args, **kwargs)

        if not cuda_tensors and base_name in {"arange", "linspace", "full", "zeros", "ones"}:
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

        if base_name == "_to_copy":
            req_dev = kwargs.get("device")
            if _is_cpu_device(req_dev):
                return func(*args, **kwargs)
            if not cuda_tensors:
                return func(*args, **kwargs)
            if len(args) >= 1 and isinstance(args[0], torch.Tensor) and args[0].device.type == "cuda":
                src_t = args[0]
                req_dtype = kwargs.get("dtype")
                if (req_dtype is None or req_dtype == src_t.dtype) and src_t.is_contiguous():
                    return func(*args, **kwargs)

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
            cpu_args = tree_map(_to_cpu_obj, args)
            cpu_kwargs = tree_map(_to_cpu_obj, kwargs)
            if "device" in cpu_kwargs and cpu_kwargs["device"] is not None:
                if _is_cuda_device(cpu_kwargs["device"]):
                    cpu_kwargs["device"] = torch.device("cpu")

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

            return _to_cuda_tree(res_cpu, target_dev, self.max_bytes)
        except Exception:
            return func(*args, **kwargs)
        finally:
            _tls.in_cp = False


_TORCH_FACTORY_OPS: tuple[str, ...] = (
    "arange",
    "linspace",
    "full",
    "ones",
    "tril_indices",
    "triu_indices",
)

_TORCH_TENSOR_OPS: tuple[str, ...] = (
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
    "index_select",
    "gather",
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
    "sub",
    "mul",
    "div",
    "floor_divide",
    "remainder",
    "neg",
    "abs",
    "isnan",
    "isinf",
    "isfinite",
    "sort",
    "topk",
    "bincount",
    "tril",
    "triu",
)

_TENSOR_METHODS: tuple[str, ...] = (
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
    "isnan",
    "isinf",
    "isfinite",
    "sort",
    "topk",
    "bincount",
    "tril",
    "triu",
    "fill_",
)

_TENSOR_CAST_METHODS: tuple[str, ...] = (
    "int",
    "long",
    "short",
    "byte",
    "char",
    "bool",
    "float",
    "half",
    "bfloat16",
)

_TENSOR_CMP_DUNDERS: tuple[str, ...] = ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")

_TENSOR_ARITH_DUNDERS: tuple[str, ...] = (
    "__add__",
    "__radd__",
    "__sub__",
    "__rsub__",
    "__mul__",
    "__rmul__",
    "__floordiv__",
    "__rfloordiv__",
    "__mod__",
    "__rmod__",
    "__and__",
    "__rand__",
    "__or__",
    "__ror__",
    "__xor__",
    "__rxor__",
)

_TENSOR_UNARY_DUNDERS: tuple[str, ...] = ("__invert__", "__neg__", "__abs__")


def _wrap_torch_factory(name: str, orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    @functools.wraps(orig)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
        ):
            return orig(*args, **kwargs)

        # Fast-reject explicit non-int/bool float factories before touching CUDA/CPU
        req_dtype = kwargs.get("dtype")
        if req_dtype is not None and req_dtype not in _INTEGER_OR_BOOL_DTYPES:
            return orig(*args, **kwargs)
        if req_dtype is None:
            if name in ("linspace", "ones"):
                return orig(*args, **kwargs)
            if name == "full":
                fill_val = args[1] if len(args) >= 2 else kwargs.get("fill_value")
                if isinstance(fill_val, float):
                    return orig(*args, **kwargs)
            if name == "arange":
                if any(isinstance(a, float) for a in args) or any(
                    isinstance(kwargs.get(k), float) for k in ("start", "end", "step")
                ):
                    return orig(*args, **kwargs)

        dev_kw = kwargs.get("device")
        out_kw = kwargs.get("out")
        if dev_kw is not None and not _is_cuda_device(dev_kw) and not (
            type(out_kw) is torch.Tensor and out_kw.is_cuda
        ):
            return orig(*args, **kwargs)

        _tls.in_cp = True
        try:
            native_out = orig(*args, **kwargs)
            if (
                type(native_out) is torch.Tensor
                and native_out.is_cuda
                and native_out.dtype in _INTEGER_OR_BOOL_DTYPES
                and _tensor_nbytes(native_out) <= max_bytes
            ):
                cpu_kwargs = dict(kwargs)
                cpu_kwargs["device"] = torch.device("cpu")
                cpu_kwargs.pop("out", None)
                res_cpu = orig(*args, **cpu_kwargs)
                if type(res_cpu) is torch.Tensor:
                    _copy_cpu_into_cuda_direct(native_out.detach(), res_cpu)
            return native_out
        except Exception:
            return orig(*args, **kwargs)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_torch_tensor_op(name: str, orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    is_data_dep = name in _DATA_DEPENDENT_SHAPE_OPS
    allow_tiny_float = name in _FINITE_CHECK_OPS

    @functools.wraps(orig)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
        ):
            return orig(*args, **kwargs)
        if name == "argmax" and _is_float_row_argmax(args, kwargs):
            return _materialize_argmax_index(orig(*args, **kwargs), max_bytes)
        should, target_dev = _scan_cuda_tensors(
            args, kwargs, max_bytes, allow_tiny_float=allow_tiny_float
        )
        if not should or target_dev is None:
            return orig(*args, **kwargs)

        _tls.in_cp = True
        try:
            cpu_args = tree_map(_to_cpu_obj, args)
            out_kw = kwargs.get("out")
            cpu_kwargs = tree_map(_to_cpu_obj, kwargs)
            if "device" in cpu_kwargs and _is_cuda_device(cpu_kwargs["device"]):
                cpu_kwargs["device"] = torch.device("cpu")
            if type(out_kw) is torch.Tensor and out_kw.is_cuda:
                cpu_kwargs.pop("out", None)

            native_out: Any = None
            has_native = False
            if not is_data_dep:
                try:
                    native_out = orig(*args, **kwargs)
                    has_native = True
                except Exception:
                    has_native = False

            res_cpu = orig(*cpu_args, **cpu_kwargs)
            if has_native and _materialize_into_native(native_out, res_cpu, max_bytes):
                return native_out
            if type(out_kw) is torch.Tensor and out_kw.is_cuda and type(res_cpu) is torch.Tensor:
                if _materialize_into_native(out_kw, res_cpu, max_bytes):
                    return out_kw
            return _to_cuda_tree(res_cpu, target_dev, max_bytes)
        except Exception:
            return orig(*args, **kwargs)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_tensor_method(name: str, orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    is_inplace = name.endswith("_") and not name.startswith("__")
    is_data_dep = name in _DATA_DEPENDENT_SHAPE_OPS
    allow_tiny_float = name in _FINITE_CHECK_OPS

    @functools.wraps(orig)
    def _wrapped(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
            or type(self) is not torch.Tensor
            or not self.is_cuda
        ):
            return orig(self, *args, **kwargs)
        if name == "argmax" and _is_float_row_argmax((self, *args), kwargs):
            return _materialize_argmax_index(orig(self, *args, **kwargs), max_bytes)
        if self.dtype not in _INTEGER_OR_BOOL_DTYPES:
            if not (allow_tiny_float and self.numel() <= 8):
                return orig(self, *args, **kwargs)
        if (self.numel() * self.element_size()) > max_bytes:
            return orig(self, *args, **kwargs)

        # Ensure any extra tensor operands also fit within the small control-plane budget
        if args or kwargs:
            should, _ = _scan_cuda_tensors(
                (self, *args), kwargs, max_bytes, allow_tiny_float=allow_tiny_float
            )
            if not should:
                return orig(self, *args, **kwargs)

        _tls.in_cp = True
        try:
            cpu_self = _cuda_to_cpu_direct(self.detach())
            cpu_args = tree_map(_to_cpu_obj, args)
            cpu_kwargs = tree_map(_to_cpu_obj, kwargs)
            if "device" in cpu_kwargs and _is_cuda_device(cpu_kwargs["device"]):
                cpu_kwargs["device"] = torch.device("cpu")

            native_out: Any = None
            has_native = False
            if not is_data_dep:
                try:
                    native_out = orig(self, *args, **kwargs)
                    has_native = True
                except Exception:
                    has_native = False

            res_cpu = orig(cpu_self, *cpu_args, **cpu_kwargs)

            if is_inplace:
                if type(res_cpu) is torch.Tensor:
                    _copy_cpu_into_cuda_direct(self.detach(), res_cpu)
                return native_out if has_native else self

            if has_native and _materialize_into_native(native_out, res_cpu, max_bytes):
                return native_out
            return _to_cuda_tree(res_cpu, self.device, max_bytes)
        except Exception:
            return orig(self, *args, **kwargs)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_tensor_cast(orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    @functools.wraps(orig)
    def _wrapped(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
            or type(self) is not torch.Tensor
            or not self.is_cuda
            or self.dtype not in _INTEGER_OR_BOOL_DTYPES
            or (self.numel() * self.element_size()) > max_bytes
        ):
            return orig(self, *args, **kwargs)

        _tls.in_cp = True
        try:
            native_out = orig(self, *args, **kwargs)
            if (
                type(native_out) is torch.Tensor
                and native_out.is_cuda
                and native_out.dtype != self.dtype
                and _tensor_nbytes(native_out) <= max_bytes
            ):
                cpu_self = _cuda_to_cpu_direct(self.detach())
                res_cpu = orig(cpu_self, *args, **kwargs)
                if type(res_cpu) is torch.Tensor:
                    _copy_cpu_into_cuda_direct(native_out.detach(), res_cpu)
            return native_out
        except Exception:
            return orig(self, *args, **kwargs)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_tensor_to(orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    @functools.wraps(orig)
    def _wrapped(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
            or type(self) is not torch.Tensor
            or not self.is_cuda
            or self.dtype not in _INTEGER_OR_BOOL_DTYPES
            or (self.numel() * self.element_size()) > max_bytes
        ):
            return orig(self, *args, **kwargs)

        # Explicit D2H (.to("cpu")) already copies exact host RAM bytes via cudaMemcpyAsync
        if _is_cpu_device(kwargs.get("device")) or any(_is_cpu_device(a) for a in args):
            return orig(self, *args, **kwargs)

        _tls.in_cp = True
        try:
            native_out = orig(self, *args, **kwargs)
            if (
                type(native_out) is torch.Tensor
                and native_out.is_cuda
                and native_out is not self
                and _tensor_nbytes(native_out) <= max_bytes
            ):
                if native_out.dtype != self.dtype or not self.is_contiguous():
                    cpu_self = _cuda_to_cpu_direct(self.detach())
                    res_cpu = cpu_self.to(dtype=native_out.dtype)
                    _copy_cpu_into_cuda_direct(native_out.detach(), res_cpu)
            return native_out
        except Exception:
            return orig(self, *args, **kwargs)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_tensor_copy_(orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    @functools.wraps(orig)
    def _wrapped(self: torch.Tensor, src: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
            or type(self) is not torch.Tensor
            or type(src) is not torch.Tensor
            or not (self.is_cuda and src.is_cuda)
            or self.dtype not in _INTEGER_OR_BOOL_DTYPES
            or src.dtype not in _INTEGER_OR_BOOL_DTYPES
            or (self.numel() * self.element_size()) > max_bytes
            or (src.numel() * src.element_size()) > max_bytes
        ):
            return orig(self, src, *args, **kwargs)
        if (
            self.dtype == src.dtype
            and self.is_contiguous()
            and src.is_contiguous()
            and self.shape == src.shape
        ):
            return orig(self, src, *args, **kwargs)

        _tls.in_cp = True
        try:
            cpu_self = _cuda_to_cpu_direct(self.detach())
            cpu_src = _cuda_to_cpu_direct(src.detach())
            native_out = orig(self, src, *args, **kwargs)
            cpu_self.copy_(cpu_src)
            _copy_cpu_into_cuda_direct(self.detach(), cpu_self)
            return native_out
        except Exception:
            return orig(self, src, *args, **kwargs)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_tensor_binary_dunder(
    orig: Callable[..., Any], max_bytes: int, *, is_cmp: bool = False
) -> Callable[..., Any]:
    def _wrapped(self: torch.Tensor, other: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
            or type(self) is not torch.Tensor
            or not self.is_cuda
            or self.dtype not in _INTEGER_OR_BOOL_DTYPES
            or (self.numel() * self.element_size()) > max_bytes
        ):
            return orig(self, other)
        if isinstance(other, torch.Tensor):
            if (
                type(other) is not torch.Tensor
                or other.dtype not in _INTEGER_OR_BOOL_DTYPES
                or (other.numel() * other.element_size()) > max_bytes
            ):
                return orig(self, other)
        elif not isinstance(other, (int, float, bool)):
            return orig(self, other)
        elif not is_cmp and isinstance(other, float):
            return orig(self, other)

        _tls.in_cp = True
        try:
            cpu_self = _cuda_to_cpu_direct(self.detach())
            cpu_other = _cuda_to_cpu_direct(other.detach()) if (type(other) is torch.Tensor and other.is_cuda) else other
            native_out = orig(self, other)
            if type(native_out) is not torch.Tensor or not native_out.is_cuda:
                return native_out
            res_cpu = orig(cpu_self, cpu_other)
            if type(res_cpu) is torch.Tensor and _tensor_nbytes(native_out) <= max_bytes:
                _copy_cpu_into_cuda_direct(native_out.detach(), res_cpu)
            return native_out
        except Exception:
            return orig(self, other)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_tensor_unary_dunder(orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    def _wrapped(self: torch.Tensor) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
            or type(self) is not torch.Tensor
            or not self.is_cuda
            or self.dtype not in _INTEGER_OR_BOOL_DTYPES
            or (self.numel() * self.element_size()) > max_bytes
        ):
            return orig(self)

        _tls.in_cp = True
        try:
            cpu_self = _cuda_to_cpu_direct(self.detach())
            native_out = orig(self)
            if type(native_out) is torch.Tensor and native_out.is_cuda and _tensor_nbytes(native_out) <= max_bytes:
                res_cpu = orig(cpu_self)
                if type(res_cpu) is torch.Tensor:
                    _copy_cpu_into_cuda_direct(native_out.detach(), res_cpu)
            return native_out
        except Exception:
            return orig(self)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_tensor_getitem(orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    def _wrapped(self: torch.Tensor, idx: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
            or type(self) is not torch.Tensor
            or not self.is_cuda
            or self.dtype not in _INTEGER_OR_BOOL_DTYPES
            or (self.numel() * self.element_size()) > max_bytes
            or not _has_tensor_or_list_index(idx)
        ):
            return orig(self, idx)

        _tls.in_cp = True
        try:
            cpu_self = _cuda_to_cpu_direct(self.detach())
            cpu_idx = tree_map(_to_cpu_obj, idx)
            if _has_bool_mask_index(idx):
                res_cpu = orig(cpu_self, cpu_idx)
                return _to_cuda_tree(res_cpu, self.device, max_bytes)
            native_out = orig(self, idx)
            res_cpu = orig(cpu_self, cpu_idx)
            if type(native_out) is torch.Tensor and type(res_cpu) is torch.Tensor:
                if _materialize_into_native(native_out, res_cpu, max_bytes):
                    return native_out
            return _to_cuda_tree(res_cpu, self.device, max_bytes)
        except Exception:
            return orig(self, idx)
        finally:
            _tls.in_cp = False

    return _wrapped


def _wrap_tensor_setitem(orig: Callable[..., Any], max_bytes: int) -> Callable[..., Any]:
    def _wrapped(self: torch.Tensor, idx: Any, val: Any) -> Any:
        if (
            torch.compiler.is_compiling()
            or _get_current_dispatch_mode() is not None
            or getattr(_tls, "in_cp", False)
            or type(self) is not torch.Tensor
            or not self.is_cuda
            or self.dtype not in _INTEGER_OR_BOOL_DTYPES
            or (self.numel() * self.element_size()) > max_bytes
        ):
            return orig(self, idx, val)
        if isinstance(val, torch.Tensor) and (
            type(val) is not torch.Tensor or (val.numel() * val.element_size()) > max_bytes
        ):
            return orig(self, idx, val)

        _tls.in_cp = True
        try:
            cpu_self = _cuda_to_cpu_direct(self.detach())
            cpu_idx = tree_map(_to_cpu_obj, idx)
            cpu_val = _to_cpu_obj(val)
            native_out = orig(self, idx, val)
            orig(cpu_self, cpu_idx, cpu_val)
            _copy_cpu_into_cuda_direct(self.detach(), cpu_self)
            return native_out
        except Exception:
            return orig(self, idx, val)
        finally:
            _tls.in_cp = False

    return _wrapped


class ControlPlaneWrapperHandle:
    """Handle for installed targeted Python control-plane wrappers (supports clean uninstall)."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._saved_torch: dict[str, Any] = {}
        self._saved_tensor: dict[str, tuple[bool, Any]] = {}
        self._saved_cacheable: dict[str, tuple[bool, Any]] = {}
        self._active = False

    def install(self) -> None:
        if self._active:
            return
        max_bytes = self.max_bytes

        # Pre-populate PyTorch's lazy DeviceContext constructor set and TorchDynamo's
        # `torch.*` trace-rule table BEFORE replacing `torch.*` attributes so
        # `with torch.device("cuda"):` and `@torch.compile(dynamic=True)` keep matching
        # the original C built-in implementations with zero extra compilation overhead.
        try:
            from torch.utils._device import _device_constructors

            _device_constructors()
        except Exception:
            pass
        try:
            import torch._dynamo.trace_rules as _dynamo_trace_rules

            _dynamo_trace_rules.get_torch_obj_rule_map()
        except Exception:
            pass

        for name in _TORCH_FACTORY_OPS:
            orig = getattr(torch, name, None)
            if callable(orig):
                self._saved_torch[name] = orig
                setattr(torch, name, _wrap_torch_factory(name, orig, max_bytes))

        for name in _TORCH_TENSOR_OPS:
            orig = getattr(torch, name, None)
            if callable(orig):
                self._saved_torch[name] = orig
                setattr(torch, name, _wrap_torch_tensor_op(name, orig, max_bytes))

        # Mark wrapped `torch.*` callables as cacheable in PyTorch's AOTAutogradCache so
        # `@torch.compile` does not bypass AOTAutograd caching due to non-builtin wrappers.
        try:
            import torch._inductor.config as _inductor_cfg

            cacheable = getattr(_inductor_cfg, "unsafe_marked_cacheable_functions", None)
            if isinstance(cacheable, dict):
                for name in self._saved_torch:
                    fqn = f"torch.{name}"
                    had_key = fqn in cacheable
                    self._saved_cacheable[fqn] = (had_key, cacheable.get(fqn))
                    cacheable[fqn] = "metaops_control_plane_v1"
        except Exception:
            pass

        def _patch_tensor(attr: str, fn: Any) -> None:
            had_own = attr in torch.Tensor.__dict__
            prev = torch.Tensor.__dict__[attr] if had_own else getattr(torch.Tensor, attr, None)
            self._saved_tensor[attr] = (had_own, prev)
            setattr(torch.Tensor, attr, fn)

        # Preserve torch.Tensor.__hash__ explicitly across __eq__ patching
        orig_hash = torch.Tensor.__hash__

        for name in _TENSOR_METHODS:
            orig = getattr(torch.Tensor, name, None)
            if callable(orig):
                _patch_tensor(name, _wrap_tensor_method(name, orig, max_bytes))

        for name in _TENSOR_CAST_METHODS:
            orig = getattr(torch.Tensor, name, None)
            if callable(orig):
                _patch_tensor(name, _wrap_tensor_cast(orig, max_bytes))

        _patch_tensor("to", _wrap_tensor_to(torch.Tensor.to, max_bytes))
        _patch_tensor("copy_", _wrap_tensor_copy_(torch.Tensor.copy_, max_bytes))

        for name in _TENSOR_CMP_DUNDERS:
            orig = getattr(torch.Tensor, name, None)
            if callable(orig):
                _patch_tensor(name, _wrap_tensor_binary_dunder(orig, max_bytes, is_cmp=True))

        for name in _TENSOR_ARITH_DUNDERS:
            orig = getattr(torch.Tensor, name, None)
            if callable(orig):
                _patch_tensor(name, _wrap_tensor_binary_dunder(orig, max_bytes, is_cmp=False))

        for name in _TENSOR_UNARY_DUNDERS:
            orig = getattr(torch.Tensor, name, None)
            if callable(orig):
                _patch_tensor(name, _wrap_tensor_unary_dunder(orig, max_bytes))

        _patch_tensor("__getitem__", _wrap_tensor_getitem(torch.Tensor.__getitem__, max_bytes))
        _patch_tensor("__setitem__", _wrap_tensor_setitem(torch.Tensor.__setitem__, max_bytes))
        torch.Tensor.__hash__ = orig_hash  # type: ignore[assignment]
        self._active = True

    def uninstall(self) -> None:
        if not self._active:
            return
        for name, orig in self._saved_torch.items():
            setattr(torch, name, orig)
        for attr, (had_own, prev) in self._saved_tensor.items():
            if had_own:
                setattr(torch.Tensor, attr, prev)
            else:
                try:
                    delattr(torch.Tensor, attr)
                except AttributeError:
                    pass
        try:
            import torch._inductor.config as _inductor_cfg

            cacheable = getattr(_inductor_cfg, "unsafe_marked_cacheable_functions", None)
            if isinstance(cacheable, dict):
                for fqn, (had_key, prev_val) in self._saved_cacheable.items():
                    if had_key:
                        cacheable[fqn] = prev_val
                    else:
                        cacheable.pop(fqn, None)
        except Exception:
            pass
        self._saved_torch.clear()
        self._saved_tensor.clear()
        self._saved_cacheable.clear()
        self._active = False


def install_control_plane_fallback(
    max_bytes: int | None = None,
    *,
    mode: str | None = None,
) -> ControlPlaneWrapperHandle | SmallControlPlaneMode:
    """Permanently enable small control-plane CPU materialization for the current process.

    Defaults to targeted Python wrappers (`mode="python_wrap"`) so custom PyTorch ops
    (e.g. `torch.ops.flashinfer.*`) and `callwatch` `c_native` frame tracking remain completely
    untouched. Pass `mode="dispatch"` (or set `METAOPS_CUDA_CONTROL_PLANE_MODE=dispatch`) to use
    the legacy global `SmallControlPlaneMode` `TorchDispatchMode`.
    """
    global _installed_mode, _installed_wrappers
    selected = (
        mode
        or os.environ.get("METAOPS_CUDA_CONTROL_PLANE_MODE", "python_wrap")
    ).strip().lower()
    limit = max_bytes
    if limit is None:
        env_lim = os.environ.get("METAOPS_CUDA_CONTROL_PLANE_MAX_BYTES")
        limit = int(env_lim) if env_lim and env_lim.isdigit() else _DEFAULT_MAX_BYTES

    if selected == "dispatch":
        if _installed_mode is not None:
            return _installed_mode
        dm = SmallControlPlaneMode(max_bytes=limit)
        dm.__enter__()
        _installed_mode = dm
        return dm

    if _installed_wrappers is not None:
        return _installed_wrappers
    handle = ControlPlaneWrapperHandle(max_bytes=limit)
    handle.install()
    _installed_wrappers = handle
    return handle


def uninstall_control_plane_fallback() -> None:
    """Undo any control-plane fallback installed by `install_control_plane_fallback()`."""
    global _installed_mode, _installed_wrappers
    if _installed_wrappers is not None:
        _installed_wrappers.uninstall()
        _installed_wrappers = None
    if _installed_mode is not None:
        _installed_mode.__exit__(None, None, None)
        _installed_mode = None
