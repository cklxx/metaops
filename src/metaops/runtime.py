"""Unified high-level runtime orchestrator for MetaOps."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import torch._subclasses.fake_tensor as _ft_mod

from .config import ClockMode, MetaOpsConfig, get_config, pause_meta_modes, update_config
from .cost_model.clock import SimulationClock
from .cost_model.hardware import HardwareProfile
from .interceptors.cuda_virtual import install_virtual_cuda_hooks
from .interceptors.distributed import install_distributed_hooks
from .interceptors.modes import MetaOpStats, build_simulation_clock, meta_compute_context
from .interceptors.nn_hooks import install_nn_hooks
from .interceptors.storage import install_dcp_staging_hooks, install_safetensors_header_proxy
from .interceptors.triton_hook import install_triton_interceptor
from .kernels import ALL_KERNEL_LIBRARIES, patch_libraries
from .kernels.triton_ops import register_builtin_triton_meta_kernels

_BASE_INSTALLED = False


def install_meta_compute_hooks(
    world_size: int = 1,
    local_rank: int = 0,
    *,
    gpu_profile: str = "h20",
    calibration_path: str | Path | None = None,
    clock_mode: ClockMode | str = ClockMode.VIRTUAL,
    ring_mib: int = 16,
    save_pattern: str = "zero",
    device_name: str | None = None,
    device_capability: tuple[int, int] | None = None,
    total_memory_mib: int | None = None,
    enable_triton_hook: bool = False,
    enable_kernel_patches: tuple[str, ...] | list[str] = (),
    enable_custom_op_shims: bool = False,
    config: MetaOpsConfig | None = None,
) -> MetaOpsConfig:
    """Idempotently install MetaOps runtime hooks, virtual CUDA, distributed, storage, and kernel patches."""
    global _BASE_INSTALLED

    if config is not None:
        cfg = update_config(
            world_size=config.world_size,
            local_rank=config.local_rank,
            gpu_profile=config.gpu_profile,
            calibration_path=config.calibration_path,
            clock_mode=config.clock_mode,
            paced_batch_threshold_us=config.paced_batch_threshold_us,
            record_events=config.record_events,
            max_events=config.max_events,
            device_name=config.device_name,
            device_capability=config.device_capability,
            total_memory_mib=config.total_memory_mib,
            multi_processor_count=config.multi_processor_count,
            ring_mib=config.ring_mib,
            save_pattern=config.save_pattern,
            scalar_bool=config.scalar_bool,
            scalar_int=config.scalar_int,
            scalar_float=config.scalar_float,
            disable_torch_compile=config.disable_torch_compile,
            enable_virtual_cuda=config.enable_virtual_cuda,
            enable_distributed_hooks=config.enable_distributed_hooks,
            enable_dcp_staging=config.enable_dcp_staging,
            enable_safetensors_proxy=config.enable_safetensors_proxy,
            enable_nn_hooks=config.enable_nn_hooks,
            enable_triton_hook=config.enable_triton_hook,
            enable_kernel_patches=config.enable_kernel_patches,
            enable_aten_cost_tracking=config.enable_aten_cost_tracking,
        )
    else:
        patches = tuple(enable_kernel_patches)
        if enable_custom_op_shims and not patches:
            patches = ALL_KERNEL_LIBRARIES
        cfg = update_config(
            world_size=world_size,
            local_rank=local_rank,
            gpu_profile=gpu_profile,
            calibration_path=calibration_path,
            clock_mode=clock_mode,
            ring_mib=ring_mib,
            save_pattern=save_pattern,
            device_name=device_name,
            device_capability=device_capability,
            total_memory_mib=total_memory_mib,
            enable_triton_hook=enable_triton_hook or ("triton" in patches),
            enable_kernel_patches=patches,
        )

    if not _BASE_INSTALLED:
        _BASE_INSTALLED = True
        if cfg.disable_torch_compile:
            os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
        _ft_mod.init_gpu_context = lambda device: None

    if cfg.enable_nn_hooks:
        install_nn_hooks()
    if cfg.enable_virtual_cuda:
        install_virtual_cuda_hooks()
    if cfg.enable_distributed_hooks:
        install_distributed_hooks()
    if cfg.enable_dcp_staging:
        install_dcp_staging_hooks()
    if cfg.enable_safetensors_proxy:
        install_safetensors_header_proxy()
    if cfg.enable_triton_hook:
        install_triton_interceptor()
        register_builtin_triton_meta_kernels()
    if cfg.enable_kernel_patches:
        patch_libraries(cfg.enable_kernel_patches)

    return cfg


class MetaOpsRuntime:
    """Object-oriented lifecycle and simulation manager for MetaOps."""

    def __init__(self, config: MetaOpsConfig | None = None, **kwargs: Any) -> None:
        self.config = config if config is not None else MetaOpsConfig(**kwargs)
        self._installed = False
        self.clock: SimulationClock | None = None

    def install(self) -> MetaOpsConfig:
        cfg = install_meta_compute_hooks(config=self.config)
        self._installed = True
        return cfg

    def patch_libraries(
        self,
        libraries: tuple[str, ...] | list[str] = ALL_KERNEL_LIBRARIES,
        *,
        always_meta: bool = False,
    ) -> dict[str, list[str]]:
        return patch_libraries(libraries, always_meta=always_meta)

    def create_clock(
        self,
        *,
        gpu_profile: str | HardwareProfile | None = None,
        clock_mode: ClockMode | str | None = None,
        record_events: bool | None = None,
    ) -> SimulationClock:
        self.clock = build_simulation_clock(
            gpu_profile=gpu_profile or self.config.gpu_profile,
            calibration=str(self.config.calibration_path) if self.config.calibration_path else None,
            clock_mode=clock_mode or self.config.clock_mode,
            record_events=self.config.record_events if record_events is None else record_events,
            paced_batch_threshold_us=self.config.paced_batch_threshold_us,
        )
        return self.clock

    def context(
        self,
        *,
        record_stats: bool = False,
        record_op_counts: bool = False,
        record_events: bool | None = None,
        clock: SimulationClock | None = None,
    ) -> Any:
        if not self._installed:
            self.install()
        clk = clock if clock is not None else self.create_clock(record_events=record_events)
        return meta_compute_context(
            scalar_bool=self.config.scalar_bool,
            scalar_int=self.config.scalar_int,
            scalar_float=self.config.scalar_float,
            record_stats=record_stats,
            record_op_counts=record_op_counts,
            clock=clk,
            track_aten_costs=self.config.enable_aten_cost_tracking,
        )

    def wrap_callable(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _wrapped(*a: Any, **kw: Any) -> Any:
            with self.context():
                return fn(*a, **kw)

        return _wrapped

    def wrap_class_methods(
        self,
        target_cls: type[Any],
        method_names: Iterable[str],
        *,
        rank_attr: str = "rank",
        world_size_attr: str = "world_size",
    ) -> list[str]:
        """Wrap lifecycle methods on an actor/trainer/worker class to run under MetaOps."""
        marker = "_metaops_wrapped"
        if getattr(target_cls, marker, False):
            return []
        setattr(target_cls, marker, True)
        self.install()

        wrapped_names: list[str] = []
        for name in method_names:
            orig = getattr(target_cls, name, None)
            if orig is None or not callable(orig):
                continue

            @functools.wraps(orig)
            def _method(obj: Any, *a: Any, _orig: Any = orig, **kw: Any) -> Any:
                ws = getattr(obj, world_size_attr, None)
                rk = getattr(obj, rank_attr, None)
                update_config(
                    world_size=int(ws) if ws is not None else get_config().world_size,
                    local_rank=int(rk) if rk is not None else get_config().local_rank,
                )
                with self.context():
                    return _orig(obj, *a, **kw)

            setattr(target_cls, name, _method)
            wrapped_names.append(name)
        return wrapped_names


# Backward-compatible alias
MetaOperatorRuntime = MetaOpsRuntime

__all__ = [
    "MetaOpStats",
    "MetaOperatorRuntime",
    "MetaOpsRuntime",
    "install_meta_compute_hooks",
    "meta_compute_context",
    "pause_meta_modes",
]
