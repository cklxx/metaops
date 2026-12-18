"""Global configuration, clock mode, and thread-safe pause helpers for MetaOps."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterator

import torch._subclasses.fake_tensor as _ft_mod


class ClockMode(str, Enum):
    """How simulated GPU operator durations affect execution time."""

    OFF = "off"
    VIRTUAL = "virtual"
    PACED = "paced"


@dataclass
class MetaOpsConfig:
    """Unified configuration for MetaOps operator interception and GPU compute simulation."""

    # Virtual cluster / device topology
    world_size: int = 1
    local_rank: int = 0
    gpu_profile: str = "h20"
    calibration_path: str | Path | None = None
    clock_mode: ClockMode = ClockMode.VIRTUAL
    paced_batch_threshold_us: float = 2000.0
    record_events: bool = False
    max_events: int = 200_000

    # Virtual CUDA metadata (auto-populated from gpu_profile when None)
    device_name: str | None = None
    device_capability: tuple[int, int] | None = None
    total_memory_mib: int | None = None
    multi_processor_count: int | None = None

    # Bounded storage staging ring
    ring_mib: int = 16
    save_pattern: str = "zero"

    # Data-dependent scalar dispatch defaults
    scalar_bool: bool = True
    scalar_int: int = 1
    scalar_float: float = 1.0

    # Subsystem switches
    disable_torch_compile: bool = True
    enable_virtual_cuda: bool = True
    enable_distributed_hooks: bool = True
    enable_dcp_staging: bool = True
    enable_safetensors_proxy: bool = True
    enable_nn_hooks: bool = True
    enable_triton_hook: bool = False
    enable_kernel_patches: tuple[str, ...] = ()
    enable_aten_cost_tracking: bool = True


_CONFIG_LOCK = threading.RLock()
_ACTIVE_CONFIG = MetaOpsConfig()
_PAUSE_TLS = threading.local()


def get_config() -> MetaOpsConfig:
    """Return the live process-wide ``MetaOpsConfig``."""
    return _ACTIVE_CONFIG


def update_config(**kwargs: object) -> MetaOpsConfig:
    """Update fields on the active ``MetaOpsConfig`` in place."""
    with _CONFIG_LOCK:
        for k, v in kwargs.items():
            if v is None:
                continue
            if k == "clock_mode" and isinstance(v, str):
                v = ClockMode(v.lower())
            elif k == "world_size":
                v = max(1, int(v))  # type: ignore[arg-type]
            elif k == "local_rank":
                v = max(0, int(v))  # type: ignore[arg-type]
            elif k == "ring_mib":
                v = max(0, int(v))  # type: ignore[arg-type]
            elif k == "enable_kernel_patches":
                v = tuple(v)  # type: ignore[arg-type]
            if hasattr(_ACTIVE_CONFIG, k):
                setattr(_ACTIVE_CONFIG, k, v)
        return _ACTIVE_CONFIG


def is_meta_paused() -> bool:
    """Return True if the current thread is inside ``pause_meta_modes()``."""
    return int(getattr(_PAUSE_TLS, "depth", 0)) > 0


@contextlib.contextmanager
def pause_meta_modes() -> Iterator[None]:
    """Temporarily suspend FakeTensorMode and MetaOps dispatch modes on this thread."""
    depth = int(getattr(_PAUSE_TLS, "depth", 0))
    _PAUSE_TLS.depth = depth + 1
    try:
        with _ft_mod.unset_fake_temporarily():
            yield
    finally:
        _PAUSE_TLS.depth = depth
