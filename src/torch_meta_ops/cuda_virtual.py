"""Virtual CUDA runtime emulation for CPU-only execution."""

from __future__ import annotations

import contextlib
import types
from typing import Any

import torch

from .config import get_config

_CUDA_HOOKS_INSTALLED = False


class _VirtualStream:
    """Lightweight no-op replacement for ``torch.cuda.Stream``."""

    device_type = "cuda"

    def __init__(self, device: Any = None, priority: int = 0) -> None:
        self.device = device
        self.priority = priority
        self.cuda_stream = 0

    def wait_stream(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def record_stream(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def wait_event(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def record_event(self, event: Any = None) -> Any:
        return event if event is not None else _VirtualEvent()

    def synchronize(self) -> None:
        pass

    def query(self) -> bool:
        return True

    def __enter__(self) -> _VirtualStream:
        return self

    def __exit__(self, *_args: Any) -> None:
        pass


class _VirtualEvent:
    """Lightweight no-op replacement for ``torch.cuda.Event``."""

    def __init__(
        self,
        enable_timing: bool = False,
        blocking: bool = False,
        interprocess: bool = False,
    ) -> None:
        self.enable_timing = enable_timing
        self.blocking = blocking
        self.interprocess = interprocess
        self.cuda_event = 0

    def record(self, stream: Any = None) -> None:
        _ = stream

    def wait(self, stream: Any = None) -> None:
        _ = stream

    def query(self) -> bool:
        return True

    def elapsed_time(self, end_event: Any) -> float:
        _ = end_event
        return 0.0

    def synchronize(self) -> None:
        pass


class _VirtualCudaDevice:
    """No-op class replacement for ``torch.cuda.device`` context manager."""

    def __init__(self, device: Any = None) -> None:
        self.device = device

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> None:
        return None


def install_virtual_cuda_hooks() -> None:
    """Idempotently patch ``torch.cuda`` and ``torch.autocast`` for CPU-only nodes."""
    global _CUDA_HOOKS_INSTALLED
    if _CUDA_HOOKS_INSTALLED:
        return
    _CUDA_HOOKS_INSTALLED = True

    dummy_stream = _VirtualStream()

    torch.cuda._lazy_init = lambda: None
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: get_config().world_size
    torch.cuda.current_device = lambda: get_config().local_rank
    torch.cuda.set_device = lambda _d: None
    torch.cuda.synchronize = lambda *_a, **_kw: None
    torch.cuda.empty_cache = lambda: None
    torch.cuda.ipc_collect = lambda: None
    torch.cuda.is_current_stream_capturing = lambda: False

    torch.cuda.Stream = _VirtualStream  # type: ignore[misc]
    torch.cuda.Event = _VirtualEvent  # type: ignore[misc]
    torch.cuda.current_stream = lambda *_a, **_kw: dummy_stream
    torch.cuda.default_stream = torch.cuda.current_stream
    torch.cuda.stream = lambda _s=None: contextlib.nullcontext()
    torch.cuda.device = _VirtualCudaDevice  # type: ignore[misc]

    torch.cuda.max_memory_allocated = lambda *_a, **_kw: 0
    torch.cuda.max_memory_reserved = lambda *_a, **_kw: 0
    torch.cuda.memory_allocated = lambda *_a, **_kw: 0
    torch.cuda.memory_reserved = lambda *_a, **_kw: 0
    torch.cuda.reset_peak_memory_stats = lambda *_a, **_kw: None
    torch.cuda.reset_accumulated_memory_stats = lambda *_a, **_kw: None
    torch.cuda.mem_get_info = lambda *_a, **_kw: (
        get_config().total_memory_mib * 1024 * 1024,
        get_config().total_memory_mib * 1024 * 1024,
    )

    torch.cuda.get_device_name = lambda *_a, **_kw: get_config().device_name
    torch.cuda.get_device_capability = lambda *_a, **_kw: get_config().device_capability
    torch.cuda.get_device_properties = lambda *_a, **_kw: types.SimpleNamespace(
        name=get_config().device_name,
        major=get_config().device_capability[0],
        minor=get_config().device_capability[1],
        total_memory=get_config().total_memory_mib * 1024 * 1024,
        multi_processor_count=get_config().multi_processor_count,
        pci_domain_id=0,
        pci_bus_id=0,
        pci_device_id=get_config().local_rank,
    )

    torch.cuda.get_rng_state = lambda *_a, **_kw: torch.zeros(64, dtype=torch.uint8)
    torch.cuda.set_rng_state = lambda *_a, **_kw: None
    torch.cuda.get_rng_state_all = lambda: [
        torch.zeros(64, dtype=torch.uint8) for _ in range(get_config().world_size)
    ]
    torch.cuda.set_rng_state_all = lambda *_a, **_kw: None
    torch.cuda.manual_seed = lambda *_a, **_kw: None
    torch.cuda.manual_seed_all = lambda *_a, **_kw: None

    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "current_device_index"):
        torch.accelerator.current_device_index = lambda: get_config().local_rank

    orig_generator = torch.Generator

    class _MetaGeneratorType(type):
        def __instancecheck__(cls, instance: Any) -> bool:
            return isinstance(instance, orig_generator)

        def __subclasscheck__(cls, subclass: type) -> bool:
            return subclass is cls or issubclass(subclass, orig_generator)

    class _MetaGenerator(metaclass=_MetaGeneratorType):
        """Type-preserving proxy for ``torch.Generator`` supporting PEP 604 ``Generator | None``."""

        def __new__(cls, device: Any = "cpu") -> Any:
            if (isinstance(device, str) and device.startswith("cuda")) or (
                isinstance(device, torch.device) and device.type == "cuda"
            ):
                device = "cpu"
            return orig_generator(device)

    torch.Generator = _MetaGenerator  # type: ignore[misc]

    orig_autocast = torch.autocast

    class _CpuAutocastProxy(orig_autocast):
        def __init__(self, device_type: str, *args: Any, **kwargs: Any) -> None:
            if device_type == "cuda":
                device_type = "cpu"
            super().__init__(device_type, *args, **kwargs)

    torch.autocast = _CpuAutocastProxy  # type: ignore[misc]
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        torch.amp.autocast = _CpuAutocastProxy  # type: ignore[misc]
