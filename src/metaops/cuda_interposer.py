"""Python build, ctypes stats bridge, and subprocess runner for the C LD_PRELOAD CUDA interposer.

The C interposer (`libmetaops_cuda.so`) intercepts CUDA Driver (`libcuda.so.1`), CUDA Runtime
(`libcudart.so.12`), cuBLAS / cuBLASLt (`libcublas.so.12`, `libcublasLt.so.12`), NCCL
(`libnccl.so.2`), GPUDirect Storage (`libcufile.so.0`), and NVML (`libnvidia-ml.so.1`) calls at
the dynamic-linker boundary so unmodified CUDA-built PyTorch / `sgl_kernel` / `vLLM` / `cuFile`
binaries can run on CPU-only nodes or with 0 MiB real GPU memory.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class _MetaOpsCudaStatsC(ctypes.Structure):
    _fields_ = [
        ("kernel_launches", ctypes.c_uint64),
        ("cublas_gemms", ctypes.c_uint64),
        ("nccl_collectives", ctypes.c_uint64),
        ("cufile_reads", ctypes.c_uint64),
        ("cufile_writes", ctypes.c_uint64),
        ("virtual_alloc_calls", ctypes.c_uint64),
        ("virtual_alloc_bytes", ctypes.c_uint64),
        ("virtual_live_bytes", ctypes.c_uint64),
        ("virtual_peak_bytes", ctypes.c_uint64),
        ("small_backed_bytes", ctypes.c_uint64),
        ("h2d_bytes", ctypes.c_uint64),
        ("d2h_bytes", ctypes.c_uint64),
        ("d2d_bytes", ctypes.c_uint64),
        ("cufile_read_bytes", ctypes.c_uint64),
        ("cufile_write_bytes", ctypes.c_uint64),
        ("sim_gemm_us", ctypes.c_double),
        ("sim_kernel_us", ctypes.c_double),
        ("sim_nccl_us", ctypes.c_double),
        ("sim_cufile_us", ctypes.c_double),
        ("sim_total_us", ctypes.c_double),
    ]


@dataclass
class CudaInterposerStats:
    """Runtime statistics collected inside `libmetaops_cuda.so`."""

    kernel_launches: int = 0
    cublas_gemms: int = 0
    nccl_collectives: int = 0
    cufile_reads: int = 0
    cufile_writes: int = 0

    virtual_alloc_calls: int = 0
    virtual_alloc_bytes: int = 0
    virtual_live_bytes: int = 0
    virtual_peak_bytes: int = 0
    small_backed_bytes: int = 0

    h2d_bytes: int = 0
    d2h_bytes: int = 0
    d2d_bytes: int = 0
    cufile_read_bytes: int = 0
    cufile_write_bytes: int = 0

    sim_gemm_us: float = 0.0
    sim_kernel_us: float = 0.0
    sim_nccl_us: float = 0.0
    sim_cufile_us: float = 0.0
    sim_total_us: float = 0.0

    @property
    def sim_total_ms(self) -> float:
        return self.sim_total_us / 1000.0

    @property
    def virtual_peak_gib(self) -> float:
        return self.virtual_peak_bytes / float(1024**3)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sim_total_ms"] = round(self.sim_total_ms, 4)
        d["virtual_peak_gib"] = round(self.virtual_peak_gib, 4)
        return d


SONAME_SHIM_TARGETS: tuple[str, ...] = (
    "libcudart.so.12",
    "libcublas.so.12",
    "libcublasLt.so.12",
    "libcudnn.so.9",
    "libcuda.so.1",
    "libnccl.so.2",
    "libcufile.so.0",
    "libnvidia-ml.so.1",
)


def find_csrc_dir() -> Path:
    """Locate the directory containing `metaops_cuda.c`, `.h`, and `.map`."""
    here = Path(__file__).resolve().parent
    candidates = [
        here / "csrc",
        here.parent.parent / "csrc",
    ]
    for cand in candidates:
        if (cand / "metaops_cuda.c").is_file():
            return cand
    raise FileNotFoundError(
        f"Could not find metaops_cuda.c in any of {[str(c) for c in candidates]}"
    )


def default_shim_build_dir() -> Path:
    env_dir = os.environ.get("METAOPS_CUDA_BUILD_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "metaops" / "cuda_shim"


def build_cuda_interposer(
    out_dir: str | Path | None = None,
    *,
    force: bool = False,
    cc: str | None = None,
    build_soname_shims: bool = False,
    cuda_include_dir: str | Path | None = None,
    nvtx_include_dir: str | Path | None = None,
) -> Path:
    """Compile `libmetaops_cuda.so` (and optional SONAME alias symlinks) on Linux.

    Returns the path to `libmetaops_cuda.so`.
    """
    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            f"libmetaops_cuda.so targets Linux ELF LD_PRELOAD, not {sys.platform!r}."
        )

    csrc = find_csrc_dir()
    src_c = csrc / "metaops_cuda.c"
    src_map = csrc / "metaops_cuda.map"

    target_dir = Path(out_dir) if out_dir is not None else default_shim_build_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    so_path = target_dir / "libmetaops_cuda.so"

    compiler = cc or os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError("No C compiler found to build libmetaops_cuda.so")
    cuda_major = 12
    extra_flags: list[str] = []
    extra_sources: list[str] = []
    if cuda_include_dir is not None:
        include = Path(cuda_include_dir).resolve()
        probe = target_dir / "device_abi.c"
        probe.write_text('#include <stdio.h>\n#include <cuda_runtime_api.h>\n'
                         'int main(void) { printf("%d %zu\\n", CUDART_VERSION, sizeof(struct cudaDeviceProp)); }\n')
        probe_bin = target_dir / "device_abi"
        subprocess.run([compiler, f"-I{include}", str(probe), "-o", str(probe_bin)], check=True)
        version, prop_size = map(int, subprocess.check_output([str(probe_bin)], text=True).split())
        cuda_major = version // 1000
        if cuda_major not in (12, 13):
            raise ValueError(f"Unsupported CUDA Runtime ABI: {version}")
        extra_flags += [f"-I{include}", f"-DMETAOPS_CUDA_VERSION={version}",
                        f"-DMETAOPS_CUDA_DEVICE_PROP_SIZE={prop_size}"]
        extra_sources.append(str(csrc / "metaops_cuda_properties.c"))
        generated_map = target_dir / "metaops_cuda.map"
        generated_map.write_text(src_map.read_text().replace(".so.12", f".so.{cuda_major}"))
        src_map = generated_map
    if nvtx_include_dir is not None:
        nvtx_include = Path(nvtx_include_dir).resolve()
        if not (nvtx_include / "nvtx3/nvToolsExt.h").is_file():
            raise ValueError(f"NVTX3 headers not found in {nvtx_include}")
        extra_flags.append(f"-I{nvtx_include}")

    latest_src_mtime = max(p.stat().st_mtime for p in csrc.iterdir() if p.suffix in {".c", ".h", ".map"})
    needs_build = force or bool(extra_flags) or (not so_path.is_file()) or (so_path.stat().st_mtime < latest_src_mtime)

    if needs_build:
        tmp_so = target_dir / f".libmetaops_cuda.{os.getpid()}.so"
        cmd = [
            compiler,
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            f"-I{csrc}",
            *extra_flags,
            f"-Wl,--version-script={src_map}",
            "-Wl,-soname,libmetaops_cuda.so",
            str(src_c),
            str(csrc / "metaops_nvtx.c"),
            *extra_sources,
            "-o",
            str(tmp_so),
            "-ldl",
            "-lrt",
            "-lpthread",
            "-lm",
        ]
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to compile libmetaops_cuda.so:\nCMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        tmp_so.replace(so_path)

    if build_soname_shims:
        shims_dir = target_dir / "shims"
        shims_dir.mkdir(parents=True, exist_ok=True)
        for soname in SONAME_SHIM_TARGETS:
            soname = soname.replace(".so.12", f".so.{cuda_major}")
            link_path = shims_dir / soname
            if link_path.is_symlink() or link_path.exists():
                link_path.unlink()
            link_path.symlink_to(so_path.resolve())

    return so_path


def _resolve_loaded_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    if lib_path is not None:
        return ctypes.CDLL(str(lib_path))
    proc = ctypes.CDLL(None)
    if hasattr(proc, "metaops_cuda_get_stats"):
        return proc
    raise RuntimeError(
        "libmetaops_cuda.so is not loaded in the current process. "
        "Launch with `metaops cuda-run ...` / `LD_PRELOAD=/path/to/libmetaops_cuda.so` "
        "or pass `lib_path=` explicitly."
    )


def is_cuda_interposer_active() -> bool:
    """Return True if `libmetaops_cuda.so` is currently preloaded in this process."""
    try:
        proc = ctypes.CDLL(None)
        return hasattr(proc, "metaops_cuda_get_stats")
    except OSError:
        return False


def get_cuda_interposer_stats(lib_path: str | Path | None = None) -> CudaInterposerStats:
    """Read live counters and simulated GPU times from `libmetaops_cuda.so`."""
    lib = _resolve_loaded_lib(lib_path)
    fn = lib.metaops_cuda_get_stats
    fn.argtypes = [ctypes.POINTER(_MetaOpsCudaStatsC)]
    fn.restype = None

    raw = _MetaOpsCudaStatsC()
    fn(ctypes.byref(raw))
    return CudaInterposerStats(
        kernel_launches=int(raw.kernel_launches),
        cublas_gemms=int(raw.cublas_gemms),
        nccl_collectives=int(raw.nccl_collectives),
        cufile_reads=int(raw.cufile_reads),
        cufile_writes=int(raw.cufile_writes),
        virtual_alloc_calls=int(raw.virtual_alloc_calls),
        virtual_alloc_bytes=int(raw.virtual_alloc_bytes),
        virtual_live_bytes=int(raw.virtual_live_bytes),
        virtual_peak_bytes=int(raw.virtual_peak_bytes),
        small_backed_bytes=int(raw.small_backed_bytes),
        h2d_bytes=int(raw.h2d_bytes),
        d2h_bytes=int(raw.d2h_bytes),
        d2d_bytes=int(raw.d2d_bytes),
        cufile_read_bytes=int(raw.cufile_read_bytes),
        cufile_write_bytes=int(raw.cufile_write_bytes),
        sim_gemm_us=float(raw.sim_gemm_us),
        sim_kernel_us=float(raw.sim_kernel_us),
        sim_nccl_us=float(raw.sim_nccl_us),
        sim_cufile_us=float(raw.sim_cufile_us),
        sim_total_us=float(raw.sim_total_us),
    )


def reset_cuda_interposer_stats(lib_path: str | Path | None = None) -> None:
    """Reset counters and simulated clock inside `libmetaops_cuda.so`."""
    lib = _resolve_loaded_lib(lib_path)
    fn = lib.metaops_cuda_reset_stats
    fn.argtypes = []
    fn.restype = None
    fn()


def cuda_interposer_env(
    *,
    lib_path: str | Path | None = None,
    gpu_profile: str = "h20",
    num_gpus: int = 8,
    small_back_limit: int = 4 * 1024 * 1024,
    ring_mib: int = 16,
    trace: bool = False,
    paced: bool = False,
    control_plane_cpu: bool = True,
    api_log_path: str | Path | None = None,
    trace_log_path: str | Path | None = None,
    base_env: Mapping[str, str] | None = None,
    prepend_soname_shims: bool = False,
) -> dict[str, str]:
    """Inject the Mock library; nsys captures its optional NVTX API ranges."""
    so_path = (
        Path(lib_path).resolve()
        if lib_path is not None
        else build_cuda_interposer(build_soname_shims=prepend_soname_shims).resolve()
    )
    env = dict(os.environ if base_env is None else base_env)

    existing_preload = env.get("LD_PRELOAD", "").strip()
    env["LD_PRELOAD"] = f"{so_path}:{existing_preload}" if existing_preload else str(so_path)

    if prepend_soname_shims:
        shims_dir = so_path.parent / "shims"
        if not shims_dir.is_dir():
            build_cuda_interposer(out_dir=so_path.parent, build_soname_shims=True)
        existing_ld = env.get("LD_LIBRARY_PATH", "").strip()
        env["LD_LIBRARY_PATH"] = f"{shims_dir}:{existing_ld}" if existing_ld else str(shims_dir)

    env["METAOPS_CUDA_PROFILE"] = gpu_profile
    env["METAOPS_CUDA_NUM_GPUS"] = str(num_gpus)
    env["METAOPS_CUDA_SMALL_BACK_LIMIT"] = str(small_back_limit)
    env["METAOPS_CUDA_RING_MIB"] = str(ring_mib)
    # PyTorch short-circuits device_count() to 0 in Python if CUDA_VISIBLE_DEVICES="".
    if env.get("CUDA_VISIBLE_DEVICES") == "":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    if trace:
        env["METAOPS_CUDA_TRACE"] = "1"
    if paced:
        env["METAOPS_CUDA_PACED"] = "1"
    if api_log_path is not None:
        env["METAOPS_CUDA_API_LOG"] = str(api_log_path)
    if trace_log_path is not None:
        env["METAOPS_CUDA_TRACE_LOG"] = str(trace_log_path)
    if control_plane_cpu:
        env["METAOPS_CUDA_CONTROL_PLANE_CPU"] = "1"
        hook_dir = Path(__file__).resolve().parent / "_blackbox_hook"
        if hook_dir.is_dir():
            existing_pp = env.get("PYTHONPATH", "").strip()
            env["PYTHONPATH"] = f"{hook_dir}:{existing_pp}" if existing_pp else str(hook_dir)
    return env


def run_with_cuda_interposer(
    cmd: Sequence[str],
    *,
    lib_path: str | Path | None = None,
    gpu_profile: str = "h20",
    num_gpus: int = 8,
    small_back_limit: int = 4 * 1024 * 1024,
    ring_mib: int = 16,
    trace: bool = False,
    paced: bool = False,
    control_plane_cpu: bool = True,
    api_log_path: str | Path | None = None,
    trace_log_path: str | Path | None = None,
    prepend_soname_shims: bool = False,
    extra_env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    check: bool = False,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run an unmodified CUDA-built command under `libmetaops_cuda.so`."""
    base = dict(os.environ)
    if extra_env:
        base.update(extra_env)
    env = cuda_interposer_env(
        lib_path=lib_path,
        gpu_profile=gpu_profile,
        num_gpus=num_gpus,
        small_back_limit=small_back_limit,
        ring_mib=ring_mib,
        trace=trace,
        paced=paced,
        control_plane_cpu=control_plane_cpu,
        api_log_path=api_log_path,
        trace_log_path=trace_log_path,
        base_env=base,
        prepend_soname_shims=prepend_soname_shims,
    )
    return subprocess.run(
        list(cmd),
        env=env,
        cwd=str(cwd) if cwd is not None else None,
        check=check,
        capture_output=capture_output,
        text=True,
    )
