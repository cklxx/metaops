"""torch-meta-ops: Pure-CPU Meta-operator compute library for PyTorch."""

from __future__ import annotations

from .config import MetaOpsConfig, get_config, is_meta_paused, pause_meta_modes, update_config
from .modes import (
    CudaToCpuFunctionMode,
    FakeScalarDispatchMode,
    MetaOpStats,
    meta_compute_context,
)
from .registry import (
    MetaRMSNorm,
    get_installed_module_shims,
    get_registered_meta_ops,
    install_builtin_custom_op_shims,
    meta_flash_attn_func,
    meta_flash_attn_kvpacked_func,
    meta_flash_attn_qkvpacked_func,
    meta_flash_attn_varlen_func,
    meta_flash_attn_with_kvcache,
    meta_fused_cross_entropy,
    meta_op,
    meta_rms_norm,
    meta_rotary_emb,
    meta_swiglu,
    register_meta_op,
)
from .runtime import MetaOperatorRuntime, install_meta_compute_hooks
from .storage import de_fake_tree, get_staging_tensor

__version__ = "0.1.0"

__all__ = [
    "CudaToCpuFunctionMode",
    "FakeScalarDispatchMode",
    "MetaOpStats",
    "MetaOperatorRuntime",
    "MetaOpsConfig",
    "MetaRMSNorm",
    "__version__",
    "de_fake_tree",
    "get_config",
    "get_installed_module_shims",
    "get_registered_meta_ops",
    "get_staging_tensor",
    "install_builtin_custom_op_shims",
    "install_meta_compute_hooks",
    "is_meta_paused",
    "meta_compute_context",
    "meta_flash_attn_func",
    "meta_flash_attn_kvpacked_func",
    "meta_flash_attn_qkvpacked_func",
    "meta_flash_attn_varlen_func",
    "meta_flash_attn_with_kvcache",
    "meta_fused_cross_entropy",
    "meta_op",
    "meta_rms_norm",
    "meta_rotary_emb",
    "meta_swiglu",
    "pause_meta_modes",
    "register_meta_op",
    "update_config",
]
