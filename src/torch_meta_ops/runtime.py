"""High-level runtime orchestrator for torch-meta-ops."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Iterable
from typing import Any

import torch._subclasses.fake_tensor as _ft_mod

from .config import MetaOpsConfig, get_config, pause_meta_modes, update_config
from .cuda_virtual import install_virtual_cuda_hooks
from .distributed import install_distributed_hooks
from .modes import MetaOpStats, meta_compute_context
from .nn_hooks import install_nn_hooks
from .registry import install_builtin_custom_op_shims
from .storage import install_dcp_staging_hooks, install_safetensors_header_proxy

_BASE_INSTALLED = False


def install_meta_compute_hooks(
    world_size: int = 1,
    local_rank: int = 0,
    *,
    ring_mib: int = 16,
    save_pattern: str = "zero",
    device_name: str = "NVIDIA H20",
    device_capability: tuple[int, int] = (9, 0),
    total_memory_mib: int = 97871,
    enable_custom_op_shims: bool = False,
    config: MetaOpsConfig | None = None,
) -> MetaOpsConfig:
    """Idempotently install all enabled Meta-operator runtime hooks for pure-CPU execution."""
    global _BASE_INSTALLED

    if config is not None:
        cfg = update_config(
            world_size=config.world_size,
            local_rank=config.local_rank,
            ring_mib=config.ring_mib,
            save_pattern=config.save_pattern,
            device_name=config.device_name,
            device_capability=config.device_capability,
            total_memory_mib=config.total_memory_mib,
            multi_processor_count=config.multi_processor_count,
            scalar_bool=config.scalar_bool,
            scalar_int=config.scalar_int,
            scalar_float=config.scalar_float,
            disable_torch_compile=config.disable_torch_compile,
            enable_virtual_cuda=config.enable_virtual_cuda,
            enable_distributed_hooks=config.enable_distributed_hooks,
            enable_dcp_staging=config.enable_dcp_staging,
            enable_safetensors_proxy=config.enable_safetensors_proxy,
            enable_nn_hooks=config.enable_nn_hooks,
            enable_custom_op_shims=config.enable_custom_op_shims,
        )
    else:
        cfg = update_config(
            world_size=world_size,
            local_rank=local_rank,
            ring_mib=ring_mib,
            save_pattern=save_pattern,
            device_name=device_name,
            device_capability=device_capability,
            total_memory_mib=total_memory_mib,
            enable_custom_op_shims=enable_custom_op_shims,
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
    if cfg.enable_custom_op_shims:
        install_builtin_custom_op_shims()

    return cfg


class MetaOperatorRuntime:
    """Object-oriented lifecycle wrapper around ``torch-meta-ops`` hooks and dispatch modes."""

    def __init__(self, config: MetaOpsConfig | None = None, **kwargs: Any) -> None:
        self.config = config if config is not None else MetaOpsConfig(**kwargs)
        self._installed = False

    def install(self) -> MetaOpsConfig:
        """Install runtime hooks using this runtime's configuration."""
        cfg = install_meta_compute_hooks(config=self.config)
        self._installed = True
        return cfg

    def context(
        self,
        *,
        record_stats: bool = False,
        record_op_counts: bool = False,
    ) -> Any:
        """Return a ``meta_compute_context`` context manager (auto-installing hooks if needed)."""
        if not self._installed:
            self.install()
        return meta_compute_context(
            scalar_bool=self.config.scalar_bool,
            scalar_int=self.config.scalar_int,
            scalar_float=self.config.scalar_float,
            record_stats=record_stats,
            record_op_counts=record_op_counts,
        )

    def wrap_callable(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """Return a wrapper executing ``fn`` inside ``self.context()``."""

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
        """Wrap lifecycle methods on an actor/trainer class so they run under Meta-operator mode."""
        marker = "_torch_meta_ops_wrapped"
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


__all__ = [
    "MetaOpStats",
    "MetaOperatorRuntime",
    "install_meta_compute_hooks",
    "meta_compute_context",
    "pause_meta_modes",
]
