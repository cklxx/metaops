"""Zero-memory storage hooks: bounded staging ring, DCP resolve_data, and safetensors header proxy."""

from __future__ import annotations

import functools
import sys
import threading
from typing import Any

import torch
import torch._subclasses.fake_tensor as _ft_mod
from torch._subclasses.fake_tensor import FakeTensor
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner

from .config import get_config, is_meta_paused, pause_meta_modes

_RING_TLS = threading.local()
_DCP_HOOKS_INSTALLED = False
_SAFETENSORS_HOOKS_INSTALLED = False


def get_staging_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    ring_mib: int | None = None,
    save_pattern: str | None = None,
) -> torch.Tensor:
    """Materialize a real CPU tensor for storage writes using a bounded reusable ring buffer.

    Slices a ``memoryview`` over a thread-local ``bytearray`` and wraps it via
    ``torch.frombuffer``, guaranteeing ``tensor.untyped_storage().nbytes() == nbytes``
    so ``torch.save`` never bloats small tensors to the full ring capacity.
    """
    numel = 1
    for dim in shape:
        numel *= int(dim)
    elem_size = torch.empty((), dtype=dtype).element_size()
    nbytes = numel * elem_size

    cfg = get_config()
    pattern = cfg.save_pattern if save_pattern is None else str(save_pattern)
    eff_ring_mib = cfg.ring_mib if ring_mib is None else int(ring_mib)
    ring_bytes = max(0, eff_ring_mib) * (1024 * 1024)

    if nbytes == 0:
        return torch.empty(shape, dtype=dtype, device="cpu")

    if ring_bytes > 0 and nbytes <= ring_bytes:
        buf: bytearray | None = getattr(_RING_TLS, "buf", None)
        cur_pat: str | None = getattr(_RING_TLS, "pattern", None)
        if buf is None or len(buf) != ring_bytes or cur_pat != pattern:
            buf = bytearray(ring_bytes)
            if pattern in ("fast", "pos"):
                slab = bytes(((i * 31 + 17) & 0xFF) for i in range(256))
                q, r = divmod(ring_bytes, 256)
                buf[: q * 256] = slab * q
                if r:
                    buf[q * 256 :] = slab[:r]
            _RING_TLS.buf = buf
            _RING_TLS.mv = memoryview(buf)
            _RING_TLS.pattern = pattern
        mv: memoryview = _RING_TLS.mv
        return torch.frombuffer(mv[:nbytes], dtype=dtype).view(shape)

    # Single tensor larger than ring_bytes: transient allocation freed after write item finishes.
    if pattern in ("fast", "pos"):
        out = torch.empty(nbytes, dtype=torch.uint8, device="cpu")
        out.fill_(0x5A)
        return out.view(dtype).view(shape)
    return torch.zeros(shape, dtype=dtype, device="cpu")


def de_fake_tree(obj: Any) -> Any:
    """Convert any nested ``FakeTensor`` leaves to exact-sized real CPU tensors for ``torch.save``."""
    if _ft_mod.is_fake(obj) or isinstance(obj, FakeTensor):
        return torch.zeros(tuple(obj.shape), dtype=obj.dtype, device="cpu")
    if isinstance(obj, dict):
        return {k: de_fake_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [de_fake_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(de_fake_tree(v) for v in obj)
    return obj


def install_dcp_staging_hooks() -> None:
    """Idempotently install ``torch.save``/``torch.load`` and DCP ``DefaultSavePlanner`` hooks."""
    global _DCP_HOOKS_INSTALLED
    if _DCP_HOOKS_INSTALLED:
        return
    _DCP_HOOKS_INSTALLED = True

    orig_torch_save = torch.save
    orig_torch_load = torch.load

    @functools.wraps(orig_torch_save)
    def _wrapped_torch_save(*a: Any, **kw: Any) -> Any:
        with pause_meta_modes():
            if a:
                a = (de_fake_tree(a[0]), *a[1:])
            elif "obj" in kw:
                kw = {**kw, "obj": de_fake_tree(kw["obj"])}
            return orig_torch_save(*a, **kw)

    @functools.wraps(orig_torch_load)
    def _wrapped_torch_load(*a: Any, **kw: Any) -> Any:
        with pause_meta_modes():
            return orig_torch_load(*a, **kw)

    torch.save = _wrapped_torch_save
    torch.load = _wrapped_torch_load

    orig_resolve_data = DefaultSavePlanner.resolve_data

    def _meta_resolve_data(self: Any, write_item: Any) -> Any:
        out = orig_resolve_data(self, write_item)
        if isinstance(out, FakeTensor):
            with pause_meta_modes():
                return get_staging_tensor(tuple(out.shape), out.dtype)
        return out

    DefaultSavePlanner.resolve_data = _meta_resolve_data  # type: ignore[method-assign]


def install_safetensors_header_proxy() -> None:
    """Idempotently install header-only ``safetensors`` FakeTensor loading."""
    global _SAFETENSORS_HOOKS_INSTALLED
    if _SAFETENSORS_HOOKS_INSTALLED:
        return
    try:
        import safetensors
        import safetensors.torch as st_torch
    except ImportError:
        return
    _SAFETENSORS_HOOKS_INSTALLED = True

    st_dtypes: dict[str, torch.dtype] = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }
    if hasattr(torch, "float8_e4m3fn"):
        st_dtypes["F8_E4M3"] = torch.float8_e4m3fn
    if hasattr(torch, "float8_e5m2"):
        st_dtypes["F8_E5M2"] = torch.float8_e5m2

    class _MetaSafeOpenProxy:
        def __init__(self, real_f: Any) -> None:
            self._f = real_f

        def __enter__(self) -> _MetaSafeOpenProxy:
            self._f.__enter__()
            return self

        def __exit__(self, *a: Any) -> Any:
            return self._f.__exit__(*a)

        def keys(self) -> Any:
            return self._f.keys()

        def metadata(self) -> Any:
            return self._f.metadata()

        def get_slice(self, key: str) -> Any:
            return self._f.get_slice(key)

        def get_tensor(self, key: str) -> torch.Tensor:
            if (
                is_meta_paused()
                or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None
            ):
                return self._f.get_tensor(key)
            sl = self._f.get_slice(key)
            dt = st_dtypes[sl.get_dtype()]
            return torch.empty(tuple(sl.get_shape()), dtype=dt, device="cpu")

        def get_tensors(self) -> dict[str, torch.Tensor]:
            if (
                is_meta_paused()
                or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None
            ):
                if hasattr(self._f, "get_tensors"):
                    return self._f.get_tensors()
                return {k: self._f.get_tensor(k) for k in self._f.keys()}
            return {k: self.get_tensor(k) for k in self._f.keys()}

        def __getattr__(self, name: str) -> Any:
            return getattr(self._f, name)

    orig_safe_open = safetensors.safe_open

    @functools.wraps(orig_safe_open)
    def _meta_safe_open(*a: Any, **kw: Any) -> Any:
        real_f = orig_safe_open(*a, **kw)
        if is_meta_paused():
            return real_f
        return _MetaSafeOpenProxy(real_f)

    safetensors.safe_open = _meta_safe_open
    st_torch.safe_open = _meta_safe_open
    if "transformers.modeling_utils" in sys.modules:
        sys.modules["transformers.modeling_utils"].safe_open = _meta_safe_open

    orig_st_load_file = st_torch.load_file

    @functools.wraps(orig_st_load_file)
    def _meta_st_load_file(filename: Any, device: str | int = "cpu") -> dict[str, torch.Tensor]:
        if (
            is_meta_paused()
            or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is None
        ):
            return orig_st_load_file(filename, device=device)
        with _meta_safe_open(filename, framework="pt", device=device) as f:
            return {k: f.get_tensor(k) for k in f.keys()}

    st_torch.load_file = _meta_st_load_file
