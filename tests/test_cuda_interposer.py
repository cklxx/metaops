"""Tests for the C LD_PRELOAD CUDA/cuBLAS/NCCL/cuFile interposer (`libmetaops_cuda.so`)."""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
from pathlib import Path

import pytest

from metaops.cuda_interposer import (
    CudaInterposerStats,
    build_cuda_interposer,
    cuda_interposer_env,
    find_csrc_dir,
    get_cuda_interposer_stats,
    reset_cuda_interposer_stats,
    run_with_cuda_interposer,
)

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="libmetaops_cuda.so targets Linux ELF LD_PRELOAD",
)


def _rss_mib() -> float:
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def test_build_cuda_interposer_and_csrc_discovery(tmp_path: Path) -> None:
    csrc = find_csrc_dir()
    assert (csrc / "metaops_cuda.c").is_file()
    assert (csrc / "metaops_cuda.h").is_file()
    assert (csrc / "metaops_cuda.map").is_file()

    so = build_cuda_interposer(out_dir=tmp_path, force=True, build_soname_shims=True)
    assert so.is_file()
    assert so.stat().st_size > 10_000
    assert (tmp_path / "shims" / "libcudart.so.12").is_symlink()
    assert (tmp_path / "shims" / "libcuda.so.1").is_symlink()


def test_cuda_runtime_virtual_memory_and_small_roundtrip(tmp_path: Path) -> None:
    so = build_cuda_interposer(out_dir=tmp_path)
    lib = ctypes.CDLL(str(so))
    reset_cuda_interposer_stats(so)

    # Device count and H20 properties
    cnt = ctypes.c_int(0)
    assert lib.cudaGetDeviceCount(ctypes.byref(cnt)) == 0
    assert cnt.value == 8

    # Small allocation (<= 4 MiB): real RAM backed H2D -> D2H round-trip
    dev_small = ctypes.c_void_p()
    assert lib.cudaMalloc(ctypes.byref(dev_small), ctypes.c_size_t(4096)) == 0
    src = (ctypes.c_int32 * 4)(11, 22, 33, 44)
    dst = (ctypes.c_int32 * 4)(0, 0, 0, 0)
    assert lib.cudaMemcpy(dev_small, src, ctypes.c_size_t(16), 1) == 0  # H2D
    assert lib.cudaMemcpy(dst, dev_small, ctypes.c_size_t(16), 2) == 0  # D2H
    assert list(dst) == [11, 22, 33, 44]
    assert lib.cudaFree(dev_small) == 0

    # Large allocation (8 GiB): MAP_NORESERVE zero-RSS virtual VRAM!
    r0 = _rss_mib()
    dev_big = ctypes.c_void_p()
    eight_gib = 8 * 1024 * 1024 * 1024
    assert lib.cudaMalloc(ctypes.byref(dev_big), ctypes.c_size_t(eight_gib)) == 0
    assert lib.cudaMemset(dev_big, 0, ctypes.c_size_t(eight_gib)) == 0
    r1 = _rss_mib()
    assert (r1 - r0) < 32.0, f"Large virtual allocation faulted host RAM: delta={r1 - r0:.2f} MiB"

    st = get_cuda_interposer_stats(so)
    assert isinstance(st, CudaInterposerStats)
    assert st.virtual_peak_bytes >= eight_gib
    assert st.h2d_bytes == 16 and st.d2h_bytes == 16
    assert lib.cudaFree(dev_big) == 0


def test_cuda_host_device_pointer_alias_and_lifetime(tmp_path: Path) -> None:
    lib = ctypes.CDLL(str(build_cuda_interposer(out_dir=tmp_path)))
    host = ctypes.c_void_p()
    alias = ctypes.c_void_p()
    assert lib.cudaHostAlloc(ctypes.byref(host), ctypes.c_size_t(32), 2) == 0
    assert host.value is not None
    try:
        assert lib.cudaHostGetDevicePointer(ctypes.byref(alias), host, 0) == 0
        assert alias.value == host.value
        ctypes.memmove(host, b"metaops", 7)
        assert ctypes.string_at(alias, 7) == b"metaops"

        offset = ctypes.c_void_p(host.value + 2)
        assert lib.cudaHostGetDevicePointer(ctypes.byref(alias), offset, 0) == 0
        assert ctypes.string_at(alias, 5) == b"taops"
        assert lib.cudaHostGetDevicePointer(ctypes.byref(alias), host, 1) != 0

        unregistered = ctypes.create_string_buffer(8)
        assert lib.cudaHostGetDevicePointer(ctypes.byref(alias), unregistered, 0) != 0
        assert alias.value is None
    finally:
        assert lib.cudaFreeHost(host) == 0
    assert lib.cudaHostGetDevicePointer(ctypes.byref(alias), host, 0) != 0
    assert alias.value is None


def test_cuda_ctx_printf_fifo_limit_is_device_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("METAOPS_CUDA_NUM_GPUS", "2")
    lib = ctypes.CDLL(str(build_cuda_interposer(out_dir=tmp_path)))
    printf_fifo_limit = 1  # CU_LIMIT_PRINTF_FIFO_SIZE
    value = ctypes.c_size_t()
    assert lib.cuInit(0) == 0
    assert lib.cudaSetDevice(0) == 0
    assert lib.cuCtxGetLimit(ctypes.byref(value), printf_fifo_limit) == 0
    assert value.value == 1 << 20
    assert lib.cuCtxSetLimit(printf_fifo_limit, ctypes.c_size_t(2 << 20)) == 0

    assert lib.cudaSetDevice(1) == 0
    assert lib.cuCtxGetLimit(ctypes.byref(value), printf_fifo_limit) == 0
    assert value.value == 1 << 20
    assert lib.cuCtxSetLimit(printf_fifo_limit, ctypes.c_size_t(3 << 20)) == 0
    assert lib.cudaSetDevice(0) == 0
    assert lib.cuCtxGetLimit(ctypes.byref(value), printf_fifo_limit) == 0
    assert value.value == 2 << 20

    assert lib.cuCtxSetCurrent(None) == 0
    assert lib.cuCtxGetLimit(ctypes.byref(value), printf_fifo_limit) == 201
    assert lib.cuCtxSetLimit(printf_fifo_limit, ctypes.c_size_t(5 << 20)) == 201
    assert lib.cudaSetDevice(0) == 0
    assert lib.cuCtxGetLimit(ctypes.byref(value), printf_fifo_limit) == 0
    assert value.value == 2 << 20

    assert lib.cuCtxGetLimit(ctypes.byref(value), 5) == 0
    assert value.value == 32
    optin_smem = ctypes.c_int()
    assert lib.cudaDeviceGetAttribute(ctypes.byref(optin_smem), 97, 0) == 0
    assert lib.cuCtxGetLimit(ctypes.byref(value), 7) == 0
    assert value.value == optin_smem.value
    assert lib.cuCtxGetLimit(ctypes.byref(value), 8) == 0
    assert value.value == 0

    assert lib.cuCtxGetLimit(ctypes.byref(value), 0) == 801  # CUDA_ERROR_NOT_SUPPORTED
    assert lib.cuCtxSetLimit(0, ctypes.c_size_t(128)) == 801
    assert lib.cuCtxSetLimit(5, ctypes.c_size_t(128)) == 801
    assert lib.cuCtxGetLimit(None, printf_fifo_limit) == 1
    assert lib.cuCtxSetLimit(printf_fifo_limit, ctypes.c_size_t(0)) == 1

    def resolve(name: bytes) -> int:
        resolved = ctypes.c_void_p()
        status = ctypes.c_int(-1)
        assert lib.cuGetProcAddress_v2(
            name, ctypes.byref(resolved), 12000, ctypes.c_uint64(0), ctypes.byref(status)
        ) == 0
        assert status.value == 0 and resolved.value
        return resolved.value

    set_limit = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_size_t)(
        resolve(b"cuCtxSetLimit")
    )
    get_limit = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.c_int
    )(resolve(b"cuCtxGetLimit"))
    assert set_limit(printf_fifo_limit, ctypes.c_size_t(4 << 20)) == 0
    assert get_limit(ctypes.byref(value), printf_fifo_limit) == 0
    assert value.value == 4 << 20


def test_cublaslt_roofline_timing_and_event_elapsed_time(tmp_path: Path) -> None:
    so = build_cuda_interposer(out_dir=tmp_path)
    lib = ctypes.CDLL(str(so))
    reset_cuda_interposer_stats(so)

    # Create CUDA events
    ev_start = ctypes.c_void_p()
    ev_end = ctypes.c_void_p()
    assert lib.cudaEventCreate(ctypes.byref(ev_start)) == 0
    assert lib.cudaEventCreate(ctypes.byref(ev_end)) == 0

    # Create cuBLASLt descriptors for BF16 [1024, 2560] x [2560, 9728]
    # CUDA_R_16BF = 14, CUBLAS_COMPUTE_32F = 68
    lt_handle = ctypes.c_void_p()
    desc = ctypes.c_void_p()
    lay_a = ctypes.c_void_p()
    lay_b = ctypes.c_void_p()
    lay_c = ctypes.c_void_p()
    assert lib.cublasLtCreate(ctypes.byref(lt_handle)) == 0
    assert lib.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0) == 0
    assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay_a), 14, ctypes.c_uint64(1024), ctypes.c_uint64(2560), ctypes.c_int64(1024)) == 0
    assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay_b), 14, ctypes.c_uint64(2560), ctypes.c_uint64(9728), ctypes.c_int64(2560)) == 0
    assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay_c), 14, ctypes.c_uint64(1024), ctypes.c_uint64(9728), ctypes.c_int64(1024)) == 0

    assert lib.cudaEventRecord(ev_start, None) == 0
    alpha = ctypes.c_float(1.0)
    beta = ctypes.c_float(0.0)
    rc = lib.cublasLtMatmul(
        lt_handle, desc, ctypes.byref(alpha),
        None, lay_a, None, lay_b,
        ctypes.byref(beta), None, lay_c, None, lay_c,
        None, None, ctypes.c_size_t(0), None,
    )
    assert rc == 0
    assert lib.cudaEventRecord(ev_end, None) == 0

    ms = ctypes.c_float(0.0)
    assert lib.cudaEventElapsedTime(ctypes.byref(ms), ev_start, ev_end) == 0
    # H20 BF16 Roofline for 1024x9728x2560 is ~0.405 ms
    assert 0.25 <= ms.value <= 0.65, f"Unexpected simulated H20 GEMM time: {ms.value} ms"

    st = get_cuda_interposer_stats(so)
    assert st.cublas_gemms == 1
    assert abs(st.sim_gemm_us / 1000.0 - ms.value) < 1e-3

    lib.cublasLtMatrixLayoutDestroy(lay_a)
    lib.cublasLtMatrixLayoutDestroy(lay_b)
    lib.cublasLtMatrixLayoutDestroy(lay_c)
    lib.cublasLtMatmulDescDestroy(desc)
    lib.cublasLtDestroy(lt_handle)
    lib.cudaEventDestroy(ev_start)
    lib.cudaEventDestroy(ev_end)


def test_nccl_and_cufile_real_disk_io_via_ring_buffer(tmp_path: Path) -> None:
    so = build_cuda_interposer(out_dir=tmp_path)
    lib = ctypes.CDLL(str(so))
    reset_cuda_interposer_stats(so)

    class NcclUniqueId(ctypes.Structure):
        _fields_ = [("internal", ctypes.c_char * 128)]

    lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(NcclUniqueId)]
    lib.ncclGetUniqueId.restype = ctypes.c_int
    lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, NcclUniqueId, ctypes.c_int]
    lib.ncclCommInitRank.restype = ctypes.c_int

    # 1. Single-process NCCL AllReduce 32 MiB timing (empty uid => no cross-proc barrier, Hockney timing for 8 ranks)
    comm = ctypes.c_void_p()
    uid = NcclUniqueId()
    assert lib.ncclCommInitRank(ctypes.byref(comm), 8, uid, 0) == 0
    assert lib.ncclAllReduce(None, None, ctypes.c_size_t(16 * 1024 * 1024), 9, 0, comm, None) == 0
    assert lib.ncclCommDestroy(comm) == 0

    # 2. GPUDirect Storage cuFileWrite / cuFileRead on a 40 MiB virtual GPU slab
    class CUfileError(ctypes.Structure):
        _fields_ = [("err", ctypes.c_int), ("cu_err", ctypes.c_int)]

    class CUfileHandleUnion(ctypes.Union):
        _fields_ = [("fd", ctypes.c_int), ("handle", ctypes.c_void_p)]

    class CUfileDescr(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("handle", CUfileHandleUnion), ("fs_ops", ctypes.c_void_p)]

    lib.cuFileDriverOpen.restype = CUfileError
    lib.cuFileHandleRegister.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(CUfileDescr)]
    lib.cuFileHandleRegister.restype = CUfileError
    lib.cuFileWrite.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64]
    lib.cuFileWrite.restype = ctypes.c_ssize_t
    lib.cuFileRead.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64, ctypes.c_int64]
    lib.cuFileRead.restype = ctypes.c_ssize_t

    assert lib.cuFileDriverOpen().err == 0
    slab_size = 40 * 1024 * 1024
    dev_slab = ctypes.c_void_p()
    assert lib.cudaMalloc(ctypes.byref(dev_slab), ctypes.c_size_t(slab_size)) == 0

    with tempfile.NamedTemporaryFile(dir=str(tmp_path), delete=True) as tf:
        fh = ctypes.c_void_p()
        descr = CUfileDescr(type=1, handle=CUfileHandleUnion(fd=tf.fileno()), fs_ops=None)
        assert lib.cuFileHandleRegister(ctypes.byref(fh), ctypes.byref(descr)).err == 0
        nw = lib.cuFileWrite(fh, dev_slab, slab_size, 0, 0)
        nr = lib.cuFileRead(fh, dev_slab, slab_size, 0, 0)
        assert nw == slab_size
        assert nr == slab_size
        assert os.fstat(tf.fileno()).st_size == slab_size
        lib.cuFileHandleDeregister(fh)

    assert lib.cudaFree(dev_slab) == 0

    st = get_cuda_interposer_stats(so)
    assert st.nccl_collectives == 1
    assert st.sim_nccl_us > 100.0
    assert st.cufile_writes == 1 and st.cufile_reads == 1
    assert st.cufile_write_bytes == slab_size and st.cufile_read_bytes == slab_size
    assert st.sim_cufile_us > 500.0


def test_ld_preload_subprocess_runner_and_dlopen_redirection(tmp_path: Path) -> None:
    so = build_cuda_interposer(out_dir=tmp_path)
    env = cuda_interposer_env(lib_path=so, gpu_profile="h100", num_gpus=4, base_env={"CUDA_VISIBLE_DEVICES": ""})
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert str(so.resolve()) in env["LD_PRELOAD"]

    code = (
        "import ctypes\n"
        "from metaops.cuda_interposer import is_cuda_interposer_active, get_cuda_interposer_stats\n"
        "assert is_cuda_interposer_active()\n"
        "# Even on a pure-CPU node with no real NVIDIA driver, dlopen('libcuda.so.1') & libnvidia-ml succeed!\n"
        "libcuda = ctypes.CDLL('libcuda.so.1')\n"
        "cnt = ctypes.c_int(0)\n"
        "assert libcuda.cuInit(0) == 0\n"
        "assert libcuda.cuDeviceGetCount(ctypes.byref(cnt)) == 0\n"
        "assert cnt.value == 4\n"
        "nvml = ctypes.CDLL('libnvidia-ml.so.1')\n"
        "ncnt = ctypes.c_uint(0)\n"
        "assert nvml.nvmlInit_v2() == 0\n"
        "assert nvml.nvmlDeviceGetCount_v2(ctypes.byref(ncnt)) == 0\n"
        "assert ncnt.value == 4\n"
        "print('SUBPROC_OK')\n"
    )
    res = run_with_cuda_interposer(
        [sys.executable, "-c", code],
        lib_path=so,
        gpu_profile="h100",
        num_gpus=4,
        capture_output=True,
    )
    assert res.returncode == 0, f"STDOUT={res.stdout}\nSTDERR={res.stderr}"
    assert "SUBPROC_OK" in res.stdout


def test_cuda_interposer_paced_wall_clock(tmp_path: Path) -> None:
    so = build_cuda_interposer(out_dir=tmp_path)
    code = (
        "import ctypes, time\n"
        "lib = ctypes.CDLL(None)\n"
        "lt = ctypes.c_void_p()\n"
        "desc = ctypes.c_void_p()\n"
        "la, lb, lc = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()\n"
        "assert lib.cublasLtCreate(ctypes.byref(lt)) == 0\n"
        "assert lib.cublasLtMatmulDescCreate(ctypes.byref(desc), 68, 0) == 0\n"
        "assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(la), 14, ctypes.c_uint64(2048), ctypes.c_uint64(2560), ctypes.c_int64(2048)) == 0\n"
        "assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(lb), 14, ctypes.c_uint64(2560), ctypes.c_uint64(19456), ctypes.c_int64(2560)) == 0\n"
        "assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(lc), 14, ctypes.c_uint64(2048), ctypes.c_uint64(19456), ctypes.c_int64(2048)) == 0\n"
        "a = ctypes.c_float(1.0); b = ctypes.c_float(0.0)\n"
        "lib.cudaDeviceSynchronize()\n"
        "t0 = time.perf_counter()\n"
        "for _ in range(15):\n"
        "    assert lib.cublasLtMatmul(lt, desc, ctypes.byref(a), None, la, None, lb, ctypes.byref(b), None, lc, None, lc, None, None, ctypes.c_size_t(0), None) == 0\n"
        "lib.cudaDeviceSynchronize()\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "# 15 x ~1.59 ms H20 GEMM = ~23.9 ms paced wall time\n"
        "assert 18.0 <= dt_ms <= 60.0, f'Unexpected paced dt_ms={dt_ms}'\n"
        "print(f'PACED_OK:{dt_ms:.2f}')\n"
    )
    res = run_with_cuda_interposer(
        [sys.executable, "-c", code],
        lib_path=so,
        gpu_profile="h20",
        num_gpus=1,
        paced=True,
        capture_output=True,
    )
    assert res.returncode == 0, f"STDOUT={res.stdout}\nSTDERR={res.stderr}"
    assert "PACED_OK:" in res.stdout


def test_nccl_multiprocess_shm_collectives_and_batched_p2p(tmp_path: Path) -> None:
    """Verify real 2-process POSIX SHM NCCL (Broadcast/AllReduce/AllGather/Group P2P) + cleanup."""
    so = build_cuda_interposer(out_dir=tmp_path)
    driver = (
        "import ctypes, multiprocessing as mp, os\n"
        "class NcclUniqueId(ctypes.Structure):\n"
        "    _fields_ = [('internal', ctypes.c_char * 128)]\n"
        "def _worker(rank, uid_bytes, q):\n"
        "    lib = ctypes.CDLL(None)\n"
        "    lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, NcclUniqueId, ctypes.c_int]\n"
        "    lib.ncclCommInitRank.restype = ctypes.c_int\n"
        "    uid = NcclUniqueId(internal=uid_bytes)\n"
        "    comm = ctypes.c_void_p()\n"
        "    assert lib.ncclCommInitRank(ctypes.byref(comm), 2, uid, rank) == 0\n"
        "    # 1. Broadcast int64[2] from rank 0 -> rank 1\n"
        "    b = (ctypes.c_int64 * 2)(101, 202) if rank == 0 else (ctypes.c_int64 * 2)(0, 0)\n"
        "    assert lib.ncclBroadcast(b, b, ctypes.c_size_t(2), 4, 0, comm, None) == 0\n"
        "    assert list(b) == [101, 202], f'rank={rank} bcast={list(b)}'\n"
        "    # 2. AllReduce Sum & Max on int64[2]\n"
        "    s = (ctypes.c_int64 * 2)(10 + rank, 50 * (rank + 1))\n"
        "    out_sum = (ctypes.c_int64 * 2)(0, 0)\n"
        "    assert lib.ncclAllReduce(s, out_sum, ctypes.c_size_t(2), 4, 0, comm, None) == 0\n"
        "    assert list(out_sum) == [21, 150], f'rank={rank} sum={list(out_sum)}'\n"
        "    out_max = (ctypes.c_int64 * 2)(0, 0)\n"
        "    assert lib.ncclAllReduce(s, out_max, ctypes.c_size_t(2), 4, 2, comm, None) == 0\n"
        "    assert list(out_max) == [11, 100], f'rank={rank} max={list(out_max)}'\n"
        "    # 3. AllGather int64[1] -> int64[2]\n"
        "    ag_in = (ctypes.c_int64 * 1)(700 + rank)\n"
        "    ag_out = (ctypes.c_int64 * 2)(0, 0)\n"
        "    assert lib.ncclAllGather(ag_in, ag_out, ctypes.c_size_t(1), 4, comm, None) == 0\n"
        "    assert list(ag_out) == [700, 701], f'rank={rank} ag={list(ag_out)}'\n"
        "    # 4. Batched ncclGroupStart + ncclSend/ncclRecv + ncclGroupEnd (dcp.save gather_object pattern)\n"
        "    assert lib.ncclGroupStart() == 0\n"
        "    if rank == 0:\n"
        "        r0 = (ctypes.c_uint8 * 4)(0, 0, 0, 0)\n"
        "        r1 = (ctypes.c_uint8 * 4)(0, 0, 0, 0)\n"
        "        s0 = (ctypes.c_uint8 * 4)(1, 2, 3, 4)\n"
        "        assert lib.ncclSend(s0, ctypes.c_size_t(4), 1, 0, comm, None) == 0\n"
        "        assert lib.ncclRecv(r0, ctypes.c_size_t(4), 1, 0, comm, None) == 0\n"
        "        assert lib.ncclRecv(r1, ctypes.c_size_t(4), 1, 1, comm, None) == 0\n"
        "        assert lib.ncclGroupEnd() == 0\n"
        "        assert list(r0) == [1, 2, 3, 4] and list(r1) == [5, 6, 7, 8], (list(r0), list(r1))\n"
        "    else:\n"
        "        s1 = (ctypes.c_uint8 * 4)(5, 6, 7, 8)\n"
        "        assert lib.ncclSend(s1, ctypes.c_size_t(4), 1, 0, comm, None) == 0\n"
        "        assert lib.ncclGroupEnd() == 0\n"
        "    # 5. Back-to-back P2P messages across reused lower slots must preserve strict FIFO order\n"
        "    if rank == 0:\n"
        "        pad = (ctypes.c_uint8 * 4)(99, 99, 99, 99)\n"
        "        assert lib.ncclSend(pad, ctypes.c_size_t(4), 1, 0, comm, None) == 0\n"
        "    b_sync = (ctypes.c_int64 * 1)(0)\n"
        "    assert lib.ncclAllReduce(b_sync, b_sync, ctypes.c_size_t(1), 4, 0, comm, None) == 0\n"
        "    if rank == 1:\n"
        "        m1 = (ctypes.c_uint8 * 4)(10, 11, 12, 13)\n"
        "        assert lib.ncclSend(m1, ctypes.c_size_t(4), 1, 0, comm, None) == 0\n"
        "    assert lib.ncclAllReduce(b_sync, b_sync, ctypes.c_size_t(1), 4, 0, comm, None) == 0\n"
        "    if rank == 0:\n"
        "        pad_out = (ctypes.c_uint8 * 4)(0, 0, 0, 0)\n"
        "        assert lib.ncclRecv(pad_out, ctypes.c_size_t(4), 1, 0, comm, None) == 0\n"
        "    assert lib.ncclAllReduce(b_sync, b_sync, ctypes.c_size_t(1), 4, 0, comm, None) == 0\n"
        "    if rank == 1:\n"
        "        m2 = (ctypes.c_uint8 * 4)(20, 21, 22, 23)\n"
        "        assert lib.ncclSend(m2, ctypes.c_size_t(4), 1, 0, comm, None) == 0\n"
        "    else:\n"
        "        o1 = (ctypes.c_uint8 * 4)(0, 0, 0, 0)\n"
        "        o2 = (ctypes.c_uint8 * 4)(0, 0, 0, 0)\n"
        "        assert lib.ncclRecv(o1, ctypes.c_size_t(4), 1, 1, comm, None) == 0\n"
        "        assert lib.ncclRecv(o2, ctypes.c_size_t(4), 1, 1, comm, None) == 0\n"
        "        assert list(o1) == [10, 11, 12, 13] and list(o2) == [20, 21, 22, 23], (list(o1), list(o2))\n"
        "    assert lib.ncclCommDestroy(comm) == 0\n"
        "    q.put((rank, 'OK'))\n"
        "if __name__ == '__main__':\n"
        "    lib = ctypes.CDLL(None)\n"
        "    lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(NcclUniqueId)]\n"
        "    uid = NcclUniqueId()\n"
        "    assert lib.ncclGetUniqueId(ctypes.byref(uid)) == 0\n"
        "    shm_name = uid.internal.split(b'\\x00', 1)[0].decode()\n"
        "    q = mp.Queue()\n"
        "    p0 = mp.Process(target=_worker, args=(0, bytes(uid.internal), q))\n"
        "    p1 = mp.Process(target=_worker, args=(1, bytes(uid.internal), q))\n"
        "    p0.start(); p1.start()\n"
        "    p0.join(15); p1.join(15)\n"
        "    assert p0.exitcode == 0 and p1.exitcode == 0, (p0.exitcode, p1.exitcode)\n"
        "    res = sorted([q.get(timeout=5), q.get(timeout=5)])\n"
        "    assert res == [(0, 'OK'), (1, 'OK')], res\n"
        "    assert not os.path.exists('/dev/shm' + shm_name), f'SHM leaked: {shm_name}'\n"
        "    print('SHM_NCCL_OK')\n"
    )
    res = run_with_cuda_interposer(
        [sys.executable, "-c", driver],
        lib_path=so,
        gpu_profile="h20",
        num_gpus=2,
        control_plane_cpu=False,
        capture_output=True,
    )
    assert res.returncode == 0, f"STDOUT={res.stdout}\nSTDERR={res.stderr}"
    assert "SHM_NCCL_OK" in res.stdout


def test_cudnn9_cub_func_attrs_nvml_and_api_log(tmp_path: Path) -> None:
    """Verify CUB cudaFuncGetAttributes, NVML NUMA stubs, libcudnn.so.9 SDPA stubs, and API JSON log."""
    so = build_cuda_interposer(out_dir=tmp_path)
    api_log = tmp_path / "api_rank_%r.json"
    code = (
        "import ctypes, struct\n"
        "lib = ctypes.CDLL(None)\n"
        "# 1. cudaFuncGetAttributes (ptxVersion@32=90, binaryVersion@36=90, maxDynamicSharedSizeBytes@44=232448)\n"
        "buf = (ctypes.c_ubyte * 144)()\n"
        "assert lib.cudaFuncGetAttributes(buf, ctypes.c_void_p(0x1234)) == 0\n"
        "max_thr, num_regs, ptx, binv = struct.unpack_from('<iiii', bytes(buf), 24)\n"
        "max_dyn_smem = struct.unpack_from('<i', bytes(buf), 44)[0]\n"
        "assert (max_thr, num_regs, ptx, binv, max_dyn_smem) == (1024, 32, 90, 90, 232448)\n"
        "# 2. NVML NUMA path\n"
        "nvml = ctypes.CDLL('libnvidia-ml.so.1')\n"
        "assert nvml.nvmlInitWithFlags(0) == 0\n"
        "dev = ctypes.c_void_p()\n"
        "assert nvml.nvmlDeviceGetHandleByIndex_v2(1, ctypes.byref(dev)) == 0\n"
        "idx = ctypes.c_uint(99)\n"
        "assert nvml.nvmlDeviceGetIndex(dev, ctypes.byref(idx)) == 0\n"
        "assert idx.value == 1\n"
        "assert nvml.nvmlDeviceSetCpuAffinity(dev) == 0\n"
        "# 3. libcudnn.so.9 SDPA backend stubs\n"
        "cudnn = ctypes.CDLL('libcudnn.so.9')\n"
        "assert cudnn.cudnnGetVersion() >= 90000\n"
        "h = ctypes.c_void_p()\n"
        "assert cudnn.cudnnCreate(ctypes.byref(h)) == 0\n"
        "desc = ctypes.c_void_p()\n"
        "assert cudnn.cudnnBackendCreateDescriptor(1, ctypes.byref(desc)) == 0\n"
        "cnt = ctypes.c_int64(-1)\n"
        "val = ctypes.c_int32(99)\n"
        "assert cudnn.cudnnBackendGetAttribute(desc, 304, 1, ctypes.c_int64(1), ctypes.byref(cnt), ctypes.byref(val)) == 0\n"
        "assert cnt.value == 1 and val.value == 0\n"
        "assert cudnn.cudnnBackendDestroyDescriptor(desc) == 0\n"
        "assert cudnn.cudnnDestroy(h) == 0\n"
        "# Trigger 1 alloc so API log is dumped on exit\n"
        "p = ctypes.c_void_p()\n"
        "assert lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(1024)) == 0\n"
        "assert lib.cudaFree(p) == 0\n"
        "print('CUDNN_NVML_LOG_OK')\n"
    )
    res = run_with_cuda_interposer(
        [sys.executable, "-c", code],
        lib_path=so,
        gpu_profile="h20",
        num_gpus=2,
        control_plane_cpu=False,
        api_log_path=api_log,
        extra_env={"RANK": "0"},
        capture_output=True,
    )
    assert res.returncode == 0, f"STDOUT={res.stdout}\nSTDERR={res.stderr}"
    assert "CUDNN_NVML_LOG_OK" in res.stdout

    import json

    log_file = tmp_path / "api_rank_0.json"
    assert log_file.is_file()
    data = json.loads(log_file.read_text(encoding="utf-8"))
    assert data["rank"] == "0"
    assert data["api_counts"]["cudaMalloc"] >= 1
    assert data["api_counts"]["cudnnCreate"] >= 1
    assert data["api_counts"]["nvmlInitWithFlags"] >= 1
    assert data["api_counts"]["cudaFuncGetAttributes"] >= 1


def test_small_control_plane_mode_cpu_safety() -> None:
    import torch
    from metaops.control_plane import SmallControlPlaneMode

    mode = SmallControlPlaneMode(max_bytes=65536)
    with mode:
        x = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        assert int(x.sum().item()) == 10
        assert torch.cumsum(x, dim=0).tolist() == [1, 3, 6, 10]


def test_occupancy_cudnn_sdpa_workspace_and_nvidia_smi_shim(tmp_path: Path) -> None:
    """Verify SM occupancy model, cuDNN SDPA workspace propagation, and virtual nvidia-smi shim."""
    so = build_cuda_interposer(out_dir=tmp_path, force=True)
    lib = ctypes.CDLL(str(so))

    # 1. Hopper H20 SM occupancy for FlashInfer decode kernel (128 threads, 18 KiB dyn smem -> 8 blocks/SM)
    nb = ctypes.c_int(0)
    assert lib.cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(nb), ctypes.c_void_p(0x1234), 128, ctypes.c_size_t(18432)
    ) == 0
    assert nb.value == 8
    # Larger block/smem reduces active blocks monotonically
    nb_big = ctypes.c_int(0)
    assert lib.cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(nb_big), ctypes.c_void_p(0x1234), 256, ctypes.c_size_t(120000)
    ) == 0
    assert 1 <= nb_big.value < nb.value

    # 2. cuDNN v9 SDPA forward & backward execution-plan workspace propagation (attr 402)
    # Forward: SDPA_FWD (41) -> 256 B; Backward (1x32x1024x128): B*Hq*S*D*4 + 256 = 16,777,472 B
    # (PyTorch cudnn_frontend adds virtual dQ_accum + rowsum on top for exact 33,685,760 B total).
    for is_bwd, expected_ws in [(False, 256), (True, 16777472)]:
        q_desc = ctypes.c_void_p()
        op_desc = ctypes.c_void_p()
        og_desc = ctypes.c_void_p()
        heur_desc = ctypes.c_void_p()
        cfg_desc = ctypes.c_void_p()
        plan_desc = ctypes.c_void_p()
        assert lib.cudnnBackendCreateDescriptor(19, ctypes.byref(q_desc)) == 0
        dims = (ctypes.c_int64 * 4)(1, 32, 1024, 128)
        assert lib.cudnnBackendSetAttribute(q_desc, 902, 3, ctypes.c_int64(4), dims) == 0
        assert lib.cudnnBackendCreateDescriptor(43 if is_bwd else 41, ctypes.byref(op_desc)) == 0
        assert lib.cudnnBackendSetAttribute(
            op_desc, 2851 if is_bwd else 2800, 15, ctypes.c_int64(1), ctypes.byref(q_desc)
        ) == 0
        assert lib.cudnnBackendCreateDescriptor(15, ctypes.byref(og_desc)) == 0
        assert lib.cudnnBackendSetAttribute(og_desc, 801, 15, ctypes.c_int64(1), ctypes.byref(op_desc)) == 0
        assert lib.cudnnBackendCreateDescriptor(4, ctypes.byref(heur_desc)) == 0
        assert lib.cudnnBackendSetAttribute(heur_desc, 201, 15, ctypes.c_int64(1), ctypes.byref(og_desc)) == 0
        cnt = ctypes.c_int64(0)
        assert lib.cudnnBackendGetAttribute(
            heur_desc, 202, 15, ctypes.c_int64(1), ctypes.byref(cnt), ctypes.byref(cfg_desc)
        ) == 0
        assert cnt.value == 1 and cfg_desc.value
        assert lib.cudnnBackendCreateDescriptor(5, ctypes.byref(plan_desc)) == 0
        assert lib.cudnnBackendSetAttribute(plan_desc, 401, 15, ctypes.c_int64(1), ctypes.byref(cfg_desc)) == 0
        ws = ctypes.c_int64(-1)
        assert lib.cudnnBackendGetAttribute(
            plan_desc, 402, 3, ctypes.c_int64(1), ctypes.byref(cnt), ctypes.byref(ws)
        ) == 0
        assert ws.value == expected_ws
        for d in (plan_desc, cfg_desc, heur_desc, og_desc, op_desc, q_desc):
            lib.cudnnBackendDestroyDescriptor(d)

    # 3. Virtual nvidia-smi shim succeeds under LD_PRELOAD=libmetaops_cuda.so
    res = run_with_cuda_interposer(
        ["nvidia-smi", "--query-gpu=memory.total,name", "--format=csv,noheader,nounits"],
        lib_path=so,
        gpu_profile="h20",
        num_gpus=2,
        control_plane_cpu=False,
        capture_output=True,
    )
    assert res.returncode == 0, f"STDERR={res.stderr}"
    lines = [ln.strip() for ln in res.stdout.strip().splitlines() if ln.strip()]
    assert lines == ["97871, NVIDIA H20", "97871, NVIDIA H20"]
