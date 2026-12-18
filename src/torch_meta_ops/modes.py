"""Core nested PyTorch dispatch modes for Meta-operator execution."""

from __future__ import annotations

import contextlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .config import get_config, is_meta_paused


def _norm_dev(dev: Any, *, allow_int: bool = False) -> Any:
    if isinstance(dev, torch.device) and dev.type == "cuda":
        return torch.device("cpu")
    if isinstance(dev, str) and dev.startswith("cuda"):
        return torch.device("cpu")
    if allow_int and isinstance(dev, int) and not isinstance(dev, bool):
        return torch.device("cpu")
    return dev


@dataclass
class MetaOpStats:
    """Lightweight telemetry recorded during a ``meta_compute_context``."""

    cuda_redirects: int = 0
    pin_memory_stripped: int = 0
    scalar_resolutions: int = 0
    equal_resolutions: int = 0
    assert_resolutions: int = 0
    dispatched_ops: Counter[str] = field(default_factory=Counter)

    def summary(self) -> dict[str, Any]:
        return {
            "cuda_redirects": self.cuda_redirects,
            "pin_memory_stripped": self.pin_memory_stripped,
            "scalar_resolutions": self.scalar_resolutions,
            "equal_resolutions": self.equal_resolutions,
            "assert_resolutions": self.assert_resolutions,
            "unique_dispatched_ops": len(self.dispatched_ops),
            "total_dispatched_ops": sum(self.dispatched_ops.values()),
        }


class CudaToCpuFunctionMode(TorchFunctionMode):
    """Redirect CUDA device placements, casts, and pinned-memory requests to CPU."""

    def __init__(self, *, stats: MetaOpStats | None = None) -> None:
        super().__init__()
        self._stats = stats

    def _note_redirect(self) -> None:
        if self._stats is not None:
            self._stats.cuda_redirects += 1

    def __torch_function__(self, func, types_, args=(), kwargs=None):
        if is_meta_paused():
            return func(*args, **(kwargs or {}))
        kwargs = {} if kwargs is None else dict(kwargs)

        if func is torch.device:
            if args and (
                (isinstance(args[0], str) and args[0].startswith("cuda"))
                or (isinstance(args[0], torch.device) and args[0].type == "cuda")
            ):
                self._note_redirect()
                return torch.device("cpu")
            return func(*args, **kwargs)

        if func is torch.tensor and args and isinstance(args[0], (list, tuple)):
            seq = args[0]
            if any(isinstance(x, FakeTensor) for x in seq):
                target_dtype = kwargs.get("dtype")
                if target_dtype is None:
                    dtypes = [
                        x.dtype
                        if isinstance(x, torch.Tensor)
                        else (torch.float32 if isinstance(x, float) else torch.int64)
                        for x in seq
                    ]
                    target_dtype = dtypes[0]
                    for dt in dtypes[1:]:
                        target_dtype = torch.promote_types(target_dtype, dt)
                items = [
                    (
                        x.to(dtype=target_dtype, device="cpu")
                        if isinstance(x, torch.Tensor)
                        else torch.tensor(x, dtype=target_dtype, device="cpu")
                    ).reshape(())
                    for x in seq
                ]
                return torch.stack(items)

        if func is torch.Tensor.cuda:
            self._note_redirect()
            t = args[0]
            return torch.Tensor.to(t, "cpu", non_blocking=bool(kwargs.get("non_blocking", False)))

        if func is torch.Tensor.pin_memory:
            if self._stats is not None:
                self._stats.pin_memory_stripped += 1
            return args[0]

        if kwargs.get("pin_memory") is True:
            kwargs["pin_memory"] = False
            if self._stats is not None:
                self._stats.pin_memory_stripped += 1

        if "device" in kwargs:
            orig_dev = kwargs["device"]
            norm_dev = _norm_dev(orig_dev, allow_int=True)
            if norm_dev != orig_dev:
                self._note_redirect()
            kwargs["device"] = norm_dev

        if func is torch.Tensor.to:
            new_args = tuple(
                _norm_dev(
                    a,
                    allow_int=(
                        i == 0
                        and len(args) > 1
                        and args[0] is not None
                        and not isinstance(a, torch.dtype)
                    )
                    or isinstance(a, int),
                )
                if i > 0
                else a
                for i, a in enumerate(args)
            )
            if new_args != args:
                self._note_redirect()
            return func(*new_args, **kwargs)

        if any(
            (isinstance(a, torch.device) and a.type == "cuda")
            or (isinstance(a, str) and a.startswith("cuda"))
            for a in args
        ):
            self._note_redirect()
            new_args = tuple(_norm_dev(a) for a in args)
            return func(*new_args, **kwargs)

        return func(*args, **kwargs)


class FakeScalarDispatchMode(TorchDispatchMode):
    """Safely resolve data-dependent scalar ATen ops on FakeTensors."""

    def __init__(
        self,
        *,
        scalar_bool: bool = True,
        scalar_int: int = 1,
        scalar_float: float = 1.0,
        stats: MetaOpStats | None = None,
        record_op_counts: bool = False,
    ) -> None:
        super().__init__()
        self._scalar_bool = bool(scalar_bool)
        self._scalar_int = int(scalar_int)
        self._scalar_float = float(scalar_float)
        self._stats = stats
        self._record_op_counts = bool(record_op_counts)

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if is_meta_paused():
            return func(*args, **kwargs)

        if self._stats is not None and self._record_op_counts:
            self._stats.dispatched_ops[str(func)] += 1

        if func is torch.ops.aten._local_scalar_dense.default and args and isinstance(args[0], FakeTensor):
            if self._stats is not None:
                self._stats.scalar_resolutions += 1
            t = args[0]
            if t.dtype == torch.bool:
                return self._scalar_bool
            if not t.dtype.is_floating_point:
                return self._scalar_int
            return self._scalar_float

        if func is torch.ops.aten.equal.default and any(isinstance(a, FakeTensor) for a in args[:2]):
            if self._stats is not None:
                self._stats.equal_resolutions += 1
            return True

        if func is torch.ops.aten._assert_async.msg and args and isinstance(args[0], FakeTensor):
            if self._stats is not None:
                self._stats.assert_resolutions += 1
            return None

        assert_scalar = getattr(torch.ops.aten, "_assert_scalar", None)
        if assert_scalar is not None and func is assert_scalar.default and args and isinstance(args[0], FakeTensor):
            if self._stats is not None:
                self._stats.assert_resolutions += 1
            return None

        return func(*args, **kwargs)


@contextlib.contextmanager
def meta_compute_context(
    *,
    scalar_bool: bool | None = None,
    scalar_int: int | None = None,
    scalar_float: float | None = None,
    record_stats: bool = False,
    record_op_counts: bool = False,
) -> Iterator[MetaOpStats | None]:
    """Execute unmodified PyTorch/FSDP2/Miles code under nested Meta-operator dispatch modes.

    Yields a ``MetaOpStats`` instance when ``record_stats=True`` (or ``record_op_counts=True``),
    otherwise yields ``None`` for minimal overhead.
    """
    cfg = get_config()
    sb = cfg.scalar_bool if scalar_bool is None else bool(scalar_bool)
    si = cfg.scalar_int if scalar_int is None else int(scalar_int)
    sf = cfg.scalar_float if scalar_float is None else float(scalar_float)
    stats = MetaOpStats() if (record_stats or record_op_counts) else None

    with (
        FakeTensorMode(allow_non_fake_inputs=True),
        CudaToCpuFunctionMode(stats=stats),
        FakeScalarDispatchMode(
            scalar_bool=sb,
            scalar_int=si,
            scalar_float=sf,
            stats=stats,
            record_op_counts=record_op_counts,
        ),
    ):
        yield stats
