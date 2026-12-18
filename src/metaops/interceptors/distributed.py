"""Dual-backend distributed hooks: real Gloo control plane + FakeProcessGroup tensor mesh + collective cost."""

from __future__ import annotations

import functools
import inspect
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
from torch._subclasses.fake_tensor import FakeTensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.device_mesh import init_device_mesh as _orig_init_device_mesh

from ..config import get_config, pause_meta_modes
from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from .modes import record_op_cost

try:
    import torch.testing._internal.distributed.fake_pg  # noqa: F401 - registers "fake" backend
except Exception:  # pragma: no cover
    pass

_DIST_HOOKS_INSTALLED = False
_FAKE_PG_CACHE: dict[tuple[Any, ...], Any] = {}


def _wrap_descriptor(mod: Any, attr: str, wrapper_factory: Any) -> None:
    if not hasattr(mod, attr):
        return
    raw_attr = inspect.getattr_static(mod, attr)
    is_static = isinstance(raw_attr, staticmethod)
    is_cls = isinstance(raw_attr, classmethod)
    orig_fn = raw_attr.__func__ if (is_static or is_cls) else getattr(mod, attr)
    wrapped_fn = wrapper_factory(orig_fn)
    if is_static:
        setattr(mod, attr, staticmethod(wrapped_fn))
    elif is_cls:
        setattr(mod, attr, classmethod(wrapped_fn))
    else:
        setattr(mod, attr, wrapped_fn)


def _create_fake_nd_device_mesh(
    mesh_shape: tuple[int, ...],
    *,
    mesh_dim_names: Any = None,
) -> DeviceMesh:
    """Build a 1D or N-D ``DeviceMesh`` backed by cached ``FakeProcessGroup`` sub-groups."""
    mesh_shape = tuple(int(d) for d in mesh_shape)
    if len(mesh_shape) == 1:
        key = ("fake_world_1d", mesh_shape, tuple(mesh_dim_names or ()))
        pg = _FAKE_PG_CACHE.get(key)
        if pg is None:
            pg = dist.new_group(backend="fake")
            _FAKE_PG_CACHE[key] = pg
        return DeviceMesh.from_group(pg, "cpu", mesh_dim_names=mesh_dim_names)

    world = 1
    for dim in mesh_shape:
        world *= dim
    mesh_tensor = torch.arange(world, dtype=torch.int64).reshape(mesh_shape)
    rank = dist.get_rank()
    dim_groups: list[Any] = []

    for dim_idx in range(len(mesh_shape)):
        perm = [i for i in range(len(mesh_shape)) if i != dim_idx] + [dim_idx]
        slices = mesh_tensor.permute(perm).reshape(-1, mesh_shape[dim_idx]).tolist()
        my_pg = None
        for ranks_in_group in slices:
            gkey = ("fake_sub", tuple(ranks_in_group))
            pg = _FAKE_PG_CACHE.get(gkey)
            if pg is None:
                pg = dist.new_group(ranks=ranks_in_group, backend="fake")
                _FAKE_PG_CACHE[gkey] = pg
            if rank in ranks_in_group:
                my_pg = pg
        assert my_pg is not None
        dim_groups.append(my_pg)

    return DeviceMesh.from_group(
        dim_groups,
        "cpu",
        mesh=mesh_tensor,
        mesh_dim_names=mesh_dim_names,
    )


def record_collective_cost(
    comm_kind: str,
    tensor: torch.Tensor,
    *,
    world_size: int | None = None,
    op_name: str | None = None,
) -> float:
    """Record simulated NVLink/IB collective communication cost on the active clock."""
    ws = world_size if world_size is not None else get_config().world_size
    if ws <= 1:
        return 0.0
    nbytes = float(tensor_nbytes(tensor))
    return record_op_cost(
        OpCost(
            op_name=op_name or f"dist::{comm_kind}",
            category="collective",
            dtype=dtype_name(tensor),
            comm_bytes=nbytes,
            comm_kind=comm_kind,
            world_size=int(ws),
        )
    )


def install_distributed_hooks() -> None:
    """Idempotently install dual-backend distributed hooks and real DTensor host coordinates."""
    global _DIST_HOOKS_INSTALLED
    if _DIST_HOOKS_INSTALLED:
        return
    _DIST_HOOKS_INSTALLED = True

    import torch.distributed.device_mesh as dm_mod
    import torch.distributed.tensor._utils as dtensor_utils

    orig_dm_init = DeviceMesh.__init__

    @functools.wraps(orig_dm_init)
    def _meta_dm_init(self: Any, device_type: str, *a: Any, **kw: Any) -> Any:
        with pause_meta_modes():
            if device_type == "cuda":
                device_type = "cpu"
            if a and isinstance(a[0], FakeTensor):
                m = a[0]
                a = (torch.arange(m.numel(), dtype=m.dtype).reshape(tuple(m.shape)), *a[1:])
            elif isinstance(kw.get("mesh"), FakeTensor):
                m = kw["mesh"]
                kw = {**kw, "mesh": torch.arange(m.numel(), dtype=m.dtype).reshape(tuple(m.shape))}
            return orig_dm_init(self, device_type, *a, **kw)

    DeviceMesh.__init__ = _meta_dm_init  # type: ignore[method-assign]

    def _pause_wrap(orig_fn: Any) -> Any:
        @functools.wraps(orig_fn)
        def _wrapped(*a: Any, **kw: Any) -> Any:
            with pause_meta_modes():
                return orig_fn(*a, **kw)

        return _wrapped

    _wrap_descriptor(DeviceMesh, "from_group", _pause_wrap)

    def _meta_init_device_mesh(
        device_type: str,
        mesh_shape: tuple[int, ...],
        *,
        mesh_dim_names: Any = None,
    ) -> DeviceMesh:
        if device_type == "cuda":
            with pause_meta_modes():
                return _create_fake_nd_device_mesh(mesh_shape, mesh_dim_names=mesh_dim_names)
        with pause_meta_modes():
            return _orig_init_device_mesh(device_type, mesh_shape, mesh_dim_names=mesh_dim_names)

    dm_mod.init_device_mesh = _meta_init_device_mesh

    orig_init_pg = dist.init_process_group

    @functools.wraps(orig_init_pg)
    def _meta_init_pg(*a: Any, **kw: Any) -> Any:
        if "backend" in kw and isinstance(kw["backend"], str) and "nccl" in kw["backend"]:
            kw["backend"] = kw["backend"].replace("nccl", "gloo")
        elif a and isinstance(a[0], str) and "nccl" in a[0]:
            a = (a[0].replace("nccl", "gloo"), *a[1:])
        return orig_init_pg(*a, **kw)

    dist.init_process_group = _meta_init_pg

    for attr in (
        "broadcast_object_list",
        "all_gather_object",
        "gather_object",
        "scatter_object_list",
        "_object_to_tensor",
        "_tensor_to_object",
    ):
        if not hasattr(c10d, attr):
            continue
        orig_fn = getattr(c10d, attr)
        wrapped = _pause_wrap(orig_fn)
        setattr(c10d, attr, wrapped)
        if hasattr(dist, attr):
            setattr(dist, attr, wrapped)

    for mod, attr in (
        (DeviceMesh, "_sym_get_coordinate"),
        (DeviceMesh, "get_coordinate"),
        (DeviceMesh, "_compute_coordinate_on_dim"),
        (DeviceMesh, "_compute_coordinates_from_mesh"),
        (dtensor_utils, "compute_local_shape_and_global_offset"),
        (dtensor_utils, "_compute_local_shape_and_global_offset"),
    ):
        _wrap_descriptor(mod, attr, _pause_wrap)
