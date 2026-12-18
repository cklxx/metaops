"""Virtual CUDA runtime emulation with SimulationClock-backed Events and CUDAGraph capture/replay."""

from __future__ import annotations

import contextlib
import types
from typing import Any

import torch

from ..config import get_config
from ..cost_model.hardware import get_hardware_profile
from ..cost_model.roofline import OpCost
from .modes import capture_graph_costs, get_active_clock, record_op_cost

_CUDA_HOOKS_INSTALLED = False


class _VirtualEvent:
    """Clock-aware replacement for ``torch.cuda.Event``.

    ``elapsed_time(end_event)`` returns the simulated GPU duration in milliseconds
    recorded by the active ``SimulationClock`` between ``record()`` calls.
    """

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
        self._recorded_sim_us: float | None = None

    def record(self, stream: Any = None) -> None:
        _ = stream
        clk = get_active_clock()
        self._recorded_sim_us = clk.total_sim_us if clk is not None else 0.0

    def wait(self, stream: Any = None) -> None:
        _ = stream

    def query(self) -> bool:
        return True

    def elapsed_time(self, end_event: Any) -> float:
        start = self._recorded_sim_us
        end = getattr(end_event, "_recorded_sim_us", None)
        if start is None or end is None:
            return 0.0
        return max(0.0, (end - start) / 1000.0)  # milliseconds, matching CUDA Event API

    def synchronize(self) -> None:
        clk = get_active_clock()
        if clk is not None:
            clk.flush_pacing()


class _VirtualStream:
    """Lightweight replacement for ``torch.cuda.Stream``."""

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
        ev = event if event is not None else _VirtualEvent(enable_timing=True)
        ev.record(self)
        return ev

    def synchronize(self) -> None:
        clk = get_active_clock()
        if clk is not None:
            clk.flush_pacing()

    def query(self) -> bool:
        return True

    def __enter__(self) -> _VirtualStream:
        return self

    def __exit__(self, *_args: Any) -> None:
        pass


class _VirtualCudaDevice:
    """Type-preserving replacement for ``torch.cuda.device`` context manager."""

    def __init__(self, device: Any = None) -> None:
        self.device = device

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> None:
        return None


class _VirtualCUDAGraph:
    """Virtual ``torch.cuda.CUDAGraph`` capturing & replaying simulated operator costs."""

    def __init__(self, keep_graph: bool = False) -> None:
        self.keep_graph = keep_graph
        self.captured_costs: list[OpCost] = []
        self._capture_cm: Any = None

    def capture_begin(self, pool: Any = None, capture_error_mode: str = "global") -> None:
        _ = (pool, capture_error_mode)
        self.captured_costs = []
        self._capture_cm = capture_graph_costs(self.captured_costs)
        self._capture_cm.__enter__()

    def capture_end(self) -> None:
        if self._capture_cm is not None:
            self._capture_cm.__exit__(None, None, None)
            self._capture_cm = None

    def replay(self) -> None:
        # Graph replay eliminates per-kernel host launch overhead; replay captured costs directly.
        for cost in self.captured_costs:
            record_op_cost(cost)

    def reset(self) -> None:
        self.captured_costs.clear()

    def pool(self) -> tuple[int, int]:
        return (0, 0)

    def enable_debug_mode(self) -> None:
        pass


class _VirtualGraphContext:
    """Replacement for ``torch.cuda.graph(cuda_graph, ...)`` context manager."""

    def __init__(
        self,
        cuda_graph: _VirtualCUDAGraph,
        pool: Any = None,
        stream: Any = None,
        capture_error_mode: str = "global",
    ) -> None:
        self._graph = cuda_graph
        self._pool = pool
        self._stream = stream
        self._mode = capture_error_mode

    def __enter__(self) -> None:
        self._graph.capture_begin(pool=self._pool, capture_error_mode=self._mode)

    def __exit__(self, *_args: Any) -> None:
        self._graph.capture_end()


def _resolved_hw():
    cfg = get_config()
    hw = get_hardware_profile(cfg.gpu_profile)
    name = cfg.device_name or hw.device_name
    cap = cfg.device_capability or hw.compute_capability
    mem_mib = cfg.total_memory_mib or hw.total_memory_mib
    sms = cfg.multi_processor_count or hw.num_sms
    return name, cap, mem_mib, sms


def install_virtual_cuda_hooks() -> None:
    """Idempotently patch ``torch.cuda``, ``torch.Generator``, and ``torch.autocast``."""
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
    torch.cuda.synchronize = lambda *_a, **_kw: (
        get_active_clock().flush_pacing() if get_active_clock() is not None else None
    )
    torch.cuda.empty_cache = lambda: None
    torch.cuda.ipc_collect = lambda: None
    torch.cuda.is_current_stream_capturing = lambda: False

    torch.cuda.Stream = _VirtualStream  # type: ignore[misc]
    torch.cuda.Event = _VirtualEvent  # type: ignore[misc]
    torch.cuda.CUDAGraph = _VirtualCUDAGraph  # type: ignore[misc]
    torch.cuda.graph = _VirtualGraphContext  # type: ignore[misc]
    torch.cuda.graph_pool_handle = lambda: (0, 0)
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
        _resolved_hw()[2] * 1024 * 1024,
        _resolved_hw()[2] * 1024 * 1024,
    )

    torch.cuda.get_device_name = lambda *_a, **_kw: _resolved_hw()[0]
    torch.cuda.get_device_capability = lambda *_a, **_kw: _resolved_hw()[1]
    torch.cuda.get_device_properties = lambda *_a, **_kw: types.SimpleNamespace(
        name=_resolved_hw()[0],
        major=_resolved_hw()[1][0],
        minor=_resolved_hw()[1][1],
        total_memory=_resolved_hw()[2] * 1024 * 1024,
        multi_processor_count=_resolved_hw()[3],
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
