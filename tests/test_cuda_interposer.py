"""Tests for the C LD_PRELOAD CUDA/cuBLAS/NCCL/cuFile interposer (`libmetaops_cuda.so`)."""

from __future__ import annotations

import ctypes
import os
import subprocess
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

    # 1. NCCL AllReduce 32 MiB across 8 ranks
    comm = ctypes.c_void_p()
    uid = (ctypes.c_char * 128)()
    assert lib.ncclGetUniqueId(uid) == 0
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
