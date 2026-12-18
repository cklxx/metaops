"""Meta-ized GPUDirect Storage (GDS / cuFile / KvikIO), NIXL, and MFlashKV sparse KV-block engine.

Enables pure-CPU simulation of modern GPU-direct KV-cache storage links without physical GPUs
or kernel-bypass drivers:
  - ``MetaCuFile`` (drop-in for ``kvikio.CuFile``): accepts ``FakeTensor`` / meta KV buffers,
    streams exact-size payloads via the bounded staging ring, issues REAL ``os.pread``/``os.pwrite``
    against target NVMe/POSIX/EFS storage, and records PCIe/GDS latency on ``SimulationClock``.
  - ``MetaMFlashKVClient``: models MiniMax MFlashKV-style asynchronous 4 KiB–64 KiB sparse KV
    block read/write batches with layer-ahead prefetch overlap and real high-IOPS disk pressure.
  - ``MetaNIXLAgent``: drop-in Meta proxy for NVIDIA NIXL (``VRAM <-> FILE`` GDS and
    ``VRAM <-> VRAM`` RDMA/UCX Prefill-Decode KV transfer).
"""

from __future__ import annotations

import os
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from ..config import pause_meta_modes
from ..cost_model.aten_flops import dtype_name, tensor_nbytes
from ..cost_model.roofline import OpCost
from ..interceptors.distributed import record_collective_cost
from ..interceptors.modes import record_op_cost, suppress_aten_cost
from ..interceptors.storage import get_staging_tensor
from ._patch_utils import ensure_module_path, patch_module_attrs


def _is_fake(t: Any) -> bool:
    return isinstance(t, FakeTensor) or (
        isinstance(t, torch.Tensor) and t.device.type == "meta"
    )


def _tensor_nbytes(buf: Any, size: int | None = None) -> int:
    if size is not None:
        return int(size)
    if isinstance(buf, torch.Tensor):
        return tensor_nbytes(buf)
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return len(buf)
    return 0


class MetaIOFuture:
    """Async I/O handle compatible with ``kvikio.IOFuture`` and async MFlashKV batch submissions."""

    def __init__(self, future: Future[int] | None = None, immediate_bytes: int = 0) -> None:
        self._future = future
        self._immediate = int(immediate_bytes)

    def get(self) -> int:
        if self._future is not None:
            return int(self._future.result())
        return self._immediate

    def done(self) -> bool:
        return True if self._future is None else self._future.done()

    def wait(self) -> int:
        return self.get()


class MetaCuFile:
    """Drop-in Meta replacement for ``kvikio.CuFile`` (NVIDIA GPUDirect Storage / cuFile).

    When ``buf`` is a ``FakeTensor`` or meta tensor, materializes exact byte slices from the
    bounded staging ring and executes REAL ``os.pread`` / ``os.pwrite`` against ``file_path``,
    giving storage systems authentic GDS block sizes and offsets with zero GPU VRAM.
    """

    def __init__(
        self,
        file_path: str | Path,
        flags: str = "r",
        *,
        dry_run: bool = False,
        max_workers: int = 4,
    ) -> None:
        self.file_path = Path(file_path)
        self.flags = flags
        self.dry_run = bool(dry_run)
        self._fd: int | None = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(max_workers)))
        if not self.dry_run:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            if "w" in flags and "+" not in flags:
                os_flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
            elif "r+" in flags or "w+" in flags or "a" in flags:
                os_flags = os.O_RDWR | os.O_CREAT
            else:
                os_flags = os.O_RDONLY
            self._fd = os.open(str(self.file_path), os_flags, 0o644)

    def __enter__(self) -> MetaCuFile:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _do_pread(self, buf: Any, nbytes: int, file_offset: int) -> int:
        if self.dry_run or nbytes <= 0:
            return nbytes
        assert self._fd is not None
        data = os.pread(self._fd, nbytes, file_offset)
        if isinstance(buf, torch.Tensor) and not _is_fake(buf) and buf.device.type == "cpu" and len(data) > 0:
            with suppress_aten_cost():
                src = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                dst = buf.contiguous().view(torch.uint8).reshape(-1)
                n = min(dst.numel(), src.numel())
                dst[:n].copy_(src[:n])
        return len(data)

    def _do_pwrite(self, buf: Any, nbytes: int, file_offset: int) -> int:
        if self.dry_run or nbytes <= 0:
            return nbytes
        assert self._fd is not None
        if isinstance(buf, torch.Tensor) and not _is_fake(buf) and buf.device.type == "cpu":
            payload = memoryview(buf.contiguous().view(torch.uint8).reshape(-1).numpy())[:nbytes]
        elif isinstance(buf, (bytes, bytearray, memoryview)):
            payload = memoryview(buf)[:nbytes]
        else:
            # Zero-VRAM FakeTensor: stream from bounded reusable staging ring!
            with suppress_aten_cost():
                staging = get_staging_tensor((nbytes,), torch.uint8)
            payload = memoryview(staging.numpy())[:nbytes]
        return os.pwrite(self._fd, payload, file_offset)

    def pread(
        self,
        buf: Any,
        size: int | None = None,
        file_offset: int = 0,
        task_size: int | None = None,
    ) -> MetaIOFuture:
        _ = task_size
        nbytes = _tensor_nbytes(buf, size)
        record_op_cost(
            OpCost(
                op_name="gpudirect::cufile_pread",
                category="kv_cache",
                dtype=dtype_name(buf),
                pcie_bytes=float(nbytes),
                hbm_write_bytes=float(nbytes),
            )
        )
        fut = self._pool.submit(self._do_pread, buf, nbytes, int(file_offset))
        return MetaIOFuture(fut)

    def pwrite(
        self,
        buf: Any,
        size: int | None = None,
        file_offset: int = 0,
        task_size: int | None = None,
    ) -> MetaIOFuture:
        _ = task_size
        nbytes = _tensor_nbytes(buf, size)
        record_op_cost(
            OpCost(
                op_name="gpudirect::cufile_pwrite",
                category="kv_cache",
                dtype=dtype_name(buf),
                pcie_bytes=float(nbytes),
                hbm_read_bytes=float(nbytes),
            )
        )
        fut = self._pool.submit(self._do_pwrite, buf, nbytes, int(file_offset))
        return MetaIOFuture(fut)

    def read(self, buf: Any, size: int | None = None, file_offset: int = 0) -> int:
        return self.pread(buf, size=size, file_offset=file_offset).get()

    def write(self, buf: Any, size: int | None = None, file_offset: int = 0) -> int:
        return self.pwrite(buf, size=size, file_offset=file_offset).get()

    raw_read = read
    raw_write = write


@dataclass
class MFlashKVStats:
    read_batches: int = 0
    write_batches: int = 0
    read_blocks: int = 0
    write_blocks: int = 0
    read_bytes: int = 0
    write_bytes: int = 0
    verified_blocks: int = 0
    real_io_ms: float = 0.0
    sim_gds_ms: float = 0.0


class MetaMFlashKVClient:
    """Pure-CPU simulator for MiniMax MFlashKV-style direct GPU↔NVMe sparse KV block I/O.

    Issues REAL 4 KiB–64 KiB random block ``os.pread`` / ``os.pwrite`` batches against a backing
    storage file (NVMe / EFS / POSIX) while accepting zero-memory ``FakeTensor`` KV pools and
    charging GPUDirect PCIe/RoCE transfer costs onto ``SimulationClock``.
    """

    def __init__(
        self,
        storage_path: str | Path,
        *,
        block_bytes: int = 4096,
        io_threads: int = 8,
        verify_blocks: bool = False,
        transport: str = "pcie",  # "pcie" (local NVMe GDS) | "roce" (remote NVMeoF / GPUNetIO)
        dry_run: bool = False,
    ) -> None:
        self.storage_path = Path(storage_path)
        self.block_bytes = max(512, int(block_bytes))
        self.verify_blocks = bool(verify_blocks)
        self.transport = transport.lower()
        self.dry_run = bool(dry_run)
        self._lock = threading.Lock()
        self.stats = MFlashKVStats()
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(io_threads)))
        self._fd: int | None = None
        if not self.dry_run:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self._fd = os.open(str(self.storage_path), os.O_RDWR | os.O_CREAT, 0o644)

    def __enter__(self) -> MetaMFlashKVClient:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def _make_block_payload(self, block_id: int, layer_id: int) -> bytes:
        hdr = struct.pack("<QQ", int(block_id) & 0xFFFFFFFFFFFFFFFF, int(layer_id) & 0xFFFFFFFFFFFFFFFF)
        if self.block_bytes <= 16:
            return hdr[: self.block_bytes]
        fill_byte = ((block_id * 31 + layer_id * 7 + 13) & 0xFF)
        return hdr + bytes([fill_byte]) * (self.block_bytes - 16)

    def _exec_write_batch(self, block_ids: list[int], layer_id: int) -> int:
        t0 = time.perf_counter()
        total = 0
        if not self.dry_run:
            assert self._fd is not None
            for bid in block_ids:
                offset = int(bid) * self.block_bytes
                payload = self._make_block_payload(bid, layer_id) if self.verify_blocks else b"\x00" * self.block_bytes
                total += os.pwrite(self._fd, payload, offset)
        else:
            total = len(block_ids) * self.block_bytes
        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.stats.write_batches += 1
            self.stats.write_blocks += len(block_ids)
            self.stats.write_bytes += total
            self.stats.real_io_ms += dt_ms
        return total

    def _exec_read_batch(self, block_ids: list[int], layer_id: int) -> int:
        t0 = time.perf_counter()
        total = 0
        verified = 0
        if not self.dry_run:
            assert self._fd is not None
            for bid in block_ids:
                offset = int(bid) * self.block_bytes
                data = os.pread(self._fd, self.block_bytes, offset)
                total += len(data)
                if self.verify_blocks and len(data) >= 16:
                    got_bid, got_lid = struct.unpack("<QQ", data[:16])
                    if got_bid != bid or got_lid != layer_id:
                        raise ValueError(
                            f"MFlashKV block corruption at block={bid} layer={layer_id}: "
                            f"got block={got_bid} layer={got_lid}"
                        )
                    verified += 1
        else:
            total = len(block_ids) * self.block_bytes
        dt_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.stats.read_batches += 1
            self.stats.read_blocks += len(block_ids)
            self.stats.read_bytes += total
            self.stats.verified_blocks += verified
            self.stats.real_io_ms += dt_ms
        return total

    def _record_gds_cost(self, op_name: str, kv_tensor: Any, total_bytes: int) -> float:
        if self.transport == "roce":
            us = record_op_cost(
                OpCost(
                    op_name=op_name,
                    category="kv_cache",
                    dtype=dtype_name(kv_tensor),
                    comm_bytes=float(total_bytes),
                    comm_kind="broadcast",
                    world_size=2,
                )
            )
        else:
            us = record_op_cost(
                OpCost(
                    op_name=op_name,
                    category="kv_cache",
                    dtype=dtype_name(kv_tensor),
                    pcie_bytes=float(total_bytes),
                    hbm_read_bytes=float(total_bytes),
                )
            )
        with self._lock:
            self.stats.sim_gds_ms += us / 1000.0
        return us

    def submit_write_batch(
        self,
        kv_cache: torch.Tensor,
        block_ids: list[int] | torch.Tensor,
        *,
        layer_id: int = 0,
    ) -> MetaIOFuture:
        """Asynchronously write sparse KV blocks from a Meta/Fake KV pool to backing storage."""
        bids = (
            [int(x) for x in block_ids.detach().cpu().reshape(-1).tolist()]
            if isinstance(block_ids, torch.Tensor)
            else [int(x) for x in block_ids]
        )
        self._record_gds_cost("mflashkv::write_batch", kv_cache, len(bids) * self.block_bytes)
        return MetaIOFuture(self._pool.submit(self._exec_write_batch, bids, int(layer_id)))

    def submit_read_batch(
        self,
        kv_cache: torch.Tensor,
        block_ids: list[int] | torch.Tensor,
        *,
        layer_id: int = 0,
    ) -> MetaIOFuture:
        """Asynchronously prefetch sparse KV blocks from backing storage into a Meta/Fake KV pool."""
        bids = (
            [int(x) for x in block_ids.detach().cpu().reshape(-1).tolist()]
            if isinstance(block_ids, torch.Tensor)
            else [int(x) for x in block_ids]
        )
        self._record_gds_cost("mflashkv::read_batch", kv_cache, len(bids) * self.block_bytes)
        return MetaIOFuture(self._pool.submit(self._exec_read_batch, bids, int(layer_id)))


class MetaNIXLAgent:
    """Drop-in Meta proxy for NVIDIA NIXL (``nixl_agent``) supporting GDS FILE & RDMA VRAM transfers."""

    def __init__(self, agent_name: str, config: Any = None) -> None:
        self.agent_name = agent_name
        self.config = config
        self._registered: dict[int, tuple[str, Any]] = {}
        self._handles: dict[int, dict[str, Any]] = {}
        self._next_id = 1

    def register_memory(self, descs: Any, mem_type: str = "VRAM", **_kwargs: Any) -> Any:
        reg_id = self._next_id
        self._next_id += 1
        self._registered[reg_id] = (str(mem_type).upper(), descs)
        return reg_id

    def initialize_xfer(
        self,
        operation: str,
        local_descs: list[tuple[Any, int, int]],
        remote_descs: list[tuple[Any, int, int]],
        remote_agent: str = "",
        **_kwargs: Any,
    ) -> int:
        hid = self._next_id
        self._next_id += 1
        self._handles[hid] = {
            "op": str(operation).upper(),
            "local": local_descs,
            "remote": remote_descs,
            "remote_agent": remote_agent,
            "state": "INIT",
        }
        return hid

    def transfer(self, handle: int) -> str:
        info = self._handles[handle]
        total_bytes = sum(int(d[1]) for d in info["local"])
        # FILE descriptors pass a Path or path string (with path separator/extension) when remote_agent is empty;
        # VRAM <-> VRAM RDMA/UCX transfers pass integer device pointers or a non-empty remote_agent name.
        is_file_xfer = (
            not info["remote_agent"]
            and any(isinstance(d[0], (str, Path)) for d in info["remote"])
        )
        if is_file_xfer:
            for (l_buf, nbytes, _l_off), (r_path, _r_len, r_off) in zip(info["local"], info["remote"]):
                if isinstance(r_path, (str, Path)):
                    with MetaCuFile(r_path, flags="r+" if Path(r_path).exists() else "w+") as cf:
                        if info["op"] == "WRITE":
                            cf.write(l_buf, size=int(nbytes), file_offset=int(r_off))
                        else:
                            cf.read(l_buf, size=int(nbytes), file_offset=int(r_off))
        else:
            # VRAM <-> VRAM RDMA/UCX transfer (Prefill -> Decode disaggregation)
            sample_t = info["local"][0][0] if info["local"] and isinstance(info["local"][0][0], torch.Tensor) else torch.empty(1, dtype=torch.bfloat16)
            record_op_cost(
                OpCost(
                    op_name=f"nixl::rdma_{info['op'].lower()}",
                    category="collective",
                    dtype=dtype_name(sample_t),
                    comm_bytes=float(total_bytes),
                    comm_kind="broadcast",
                    world_size=2,
                )
            )
        info["state"] = "DONE"
        return "DONE"

    def check_xfer_state(self, handle: int) -> str:
        return str(self._handles.get(handle, {}).get("state", "DONE"))


def patch_gpudirect_kv(*, always_meta: bool = False) -> list[str]:
    """Patch/shim ``kvikio``, ``nixl``, and ``mflashkv`` modules for pure-CPU GDS/KV simulation."""
    patched: list[str] = []

    kvikio_mod = ensure_module_path("kvikio")
    patch_module_attrs(kvikio_mod, {"CuFile": MetaCuFile, "IOFuture": MetaIOFuture}, always_meta=always_meta)
    patched.append("kvikio.CuFile")

    nixl_mod = ensure_module_path("nixl")
    nixl_api = ensure_module_path("nixl._api")
    patch_module_attrs(nixl_mod, {"nixl_agent": MetaNIXLAgent}, always_meta=always_meta)
    patch_module_attrs(nixl_api, {"nixl_agent": MetaNIXLAgent}, always_meta=always_meta)
    patched.append("nixl.nixl_agent")

    mflash_mod = ensure_module_path("mflashkv")
    patch_module_attrs(
        mflash_mod,
        {"MFlashKVClient": MetaMFlashKVClient, "MFlashKVStats": MFlashKVStats},
        always_meta=always_meta,
    )
    patched.append("mflashkv.MFlashKVClient")
    return patched
