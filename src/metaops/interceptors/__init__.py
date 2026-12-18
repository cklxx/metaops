"""Multi-boundary operator interceptors for MetaOps."""

from .cuda_virtual import install_virtual_cuda_hooks
from .distributed import install_distributed_hooks, record_collective_cost
from .modes import (
    CudaToCpuFunctionMode,
    FakeScalarDispatchMode,
    MetaOpStats,
    build_simulation_clock,
    capture_graph_costs,
    get_active_clock,
    meta_compute_context,
    record_op_cost,
    suppress_aten_cost,
)
from .nn_hooks import has_fake_tensor, install_nn_hooks
from .registry import (
    MetaOpSpec,
    get_registered_meta_op_specs,
    get_registered_meta_ops,
    meta_op,
    register_meta_op,
    wrap_meta_kernel,
)
from .storage import de_fake_tree, get_staging_tensor, install_dcp_staging_hooks, install_safetensors_header_proxy
from .triton_hook import (
    get_registered_triton_kernels,
    install_triton_interceptor,
    register_triton_meta,
)

__all__ = [
    "CudaToCpuFunctionMode",
    "FakeScalarDispatchMode",
    "MetaOpSpec",
    "MetaOpStats",
    "build_simulation_clock",
    "capture_graph_costs",
    "de_fake_tree",
    "get_active_clock",
    "get_registered_meta_op_specs",
    "get_registered_meta_ops",
    "get_registered_triton_kernels",
    "get_staging_tensor",
    "has_fake_tensor",
    "install_dcp_staging_hooks",
    "install_distributed_hooks",
    "install_nn_hooks",
    "install_safetensors_header_proxy",
    "install_triton_interceptor",
    "install_virtual_cuda_hooks",
    "meta_compute_context",
    "meta_op",
    "record_collective_cost",
    "record_op_cost",
    "register_meta_op",
    "register_triton_meta",
    "suppress_aten_cost",
    "wrap_meta_kernel",
]
