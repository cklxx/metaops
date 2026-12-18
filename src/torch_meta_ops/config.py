"""Global configuration and pause-state helpers for torch-meta-ops."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import Iterator

import torch._subclasses.fake_tensor as _ft_mod


@dataclass
class MetaOpsConfig:
    """Runtime configuration for Meta-operator execution on pure CPU."""

    world_size: int = 1
    local_rank: int = 0
    ring_mib: int = 16
    save_pattern: str = "zero"
    device_name: str = "NVIDIA H20"
    device_capability: tuple[int, int] = (9, 0)
    total_memory_mib: int = 97871
    multi_processor_count: int = 78
    scalar_bool: bool = True
    scalar_int: int = 1
    scalar_float: float = 1.0
    disable_torch_compile: bool = True
    enable_virtual_cuda: bool = True
    enable_distributed_hooks: bool = True
    enable_dcp_staging: bool = True
    enable_safetensors_proxy: bool = True
    enable_nn_hooks: bool = True
    enable_custom_op_shims: bool = False


_CONFIG_LOCK = threading.RLock()
_ACTIVE_CONFIG = MetaOpsConfig()
_PAUSE_TLS = threading.local()


def get_config() -> MetaOpsConfig:
    """Return the live process-wide ``MetaOpsConfig``."""
    return _ACTIVE_CONFIG


def update_config(
    *,
    world_size: int | None = None,
    local_rank: int | None = None,
    ring_mib: int | None = None,
    save_pattern: str | None = None,
    device_name: str | None = None,
    device_capability: tuple[int, int] | None = None,
    total_memory_mib: int | None = None,
    multi_processor_count: int | None = None,
    scalar_bool: bool | None = None,
    scalar_int: int | None = None,
    scalar_float: float | None = None,
    disable_torch_compile: bool | None = None,
    enable_virtual_cuda: bool | None = None,
    enable_distributed_hooks: bool | None = None,
    enable_dcp_staging: bool | None = None,
    enable_safetensors_proxy: bool | None = None,
    enable_nn_hooks: bool | None = None,
    enable_custom_op_shims: bool | None = None,
) -> MetaOpsConfig:
    """Update fields on the active ``MetaOpsConfig`` in place."""
    with _CONFIG_LOCK:
        if world_size is not None:
            _ACTIVE_CONFIG.world_size = max(1, int(world_size))
        if local_rank is not None:
            _ACTIVE_CONFIG.local_rank = max(0, int(local_rank))
        if ring_mib is not None:
            _ACTIVE_CONFIG.ring_mib = max(0, int(ring_mib))
        if save_pattern is not None:
            _ACTIVE_CONFIG.save_pattern = str(save_pattern)
        if device_name is not None:
            _ACTIVE_CONFIG.device_name = str(device_name)
        if device_capability is not None:
            _ACTIVE_CONFIG.device_capability = (int(device_capability[0]), int(device_capability[1]))
        if total_memory_mib is not None:
            _ACTIVE_CONFIG.total_memory_mib = max(1, int(total_memory_mib))
        if multi_processor_count is not None:
            _ACTIVE_CONFIG.multi_processor_count = max(1, int(multi_processor_count))
        if scalar_bool is not None:
            _ACTIVE_CONFIG.scalar_bool = bool(scalar_bool)
        if scalar_int is not None:
            _ACTIVE_CONFIG.scalar_int = int(scalar_int)
        if scalar_float is not None:
            _ACTIVE_CONFIG.scalar_float = float(scalar_float)
        if disable_torch_compile is not None:
            _ACTIVE_CONFIG.disable_torch_compile = bool(disable_torch_compile)
        if enable_virtual_cuda is not None:
            _ACTIVE_CONFIG.enable_virtual_cuda = bool(enable_virtual_cuda)
        if enable_distributed_hooks is not None:
            _ACTIVE_CONFIG.enable_distributed_hooks = bool(enable_distributed_hooks)
        if enable_dcp_staging is not None:
            _ACTIVE_CONFIG.enable_dcp_staging = bool(enable_dcp_staging)
        if enable_safetensors_proxy is not None:
            _ACTIVE_CONFIG.enable_safetensors_proxy = bool(enable_safetensors_proxy)
        if enable_nn_hooks is not None:
            _ACTIVE_CONFIG.enable_nn_hooks = bool(enable_nn_hooks)
        if enable_custom_op_shims is not None:
            _ACTIVE_CONFIG.enable_custom_op_shims = bool(enable_custom_op_shims)
        return _ACTIVE_CONFIG


def is_meta_paused() -> bool:
    """Return True if the current thread is inside ``pause_meta_modes()``."""
    return int(getattr(_PAUSE_TLS, "depth", 0)) > 0


@contextlib.contextmanager
def pause_meta_modes() -> Iterator[None]:
    """Temporarily suspend FakeTensorMode and Meta-operator dispatch modes on this thread."""
    depth = int(getattr(_PAUSE_TLS, "depth", 0))
    _PAUSE_TLS.depth = depth + 1
    try:
        with _ft_mod.unset_fake_temporarily():
            yield
    finally:
        _PAUSE_TLS.depth = depth
