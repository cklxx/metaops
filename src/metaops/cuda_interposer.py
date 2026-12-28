"""Python build, ctypes stats bridge, and subprocess runner for the C LD_PRELOAD CUDA interposer.

The C interposer (`libmetaops_cuda.so`) intercepts CUDA Driver (`libcuda.so.1`), CUDA Runtime
(`libcudart.so.12`), cuBLAS / cuBLASLt (`libcublas.so.12`, `libcublasLt.so.12`), NCCL
(`libnccl.so.2`), GPUDirect Storage (`libcufile.so.0`), and NVML (`libnvidia-ml.so.1`) calls at
the dynamic-linker boundary so unmodified CUDA-built PyTorch / `sgl_kernel` / `vLLM` / `cuFile`
binaries can run on CPU-only nodes or with 0 MiB real GPU memory.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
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

_NVIDIA_SMI_SHIM_SOURCE = """#!/usr/bin/env python3
\"\"\"Lightweight virtual nvidia-smi shim for Zero-GPU metaops execution.\"\"\"
import os
import sys

PROFILES = {
    "h20": ("NVIDIA H20", 97871, "9.0"),
    "h100": ("NVIDIA H100 80GB HBM3", 81920, "9.0"),
    "h200": ("NVIDIA H200 SXM 141GB", 144384, "9.0"),
    "b200": ("NVIDIA B200 192GB", 196608, "10.0"),
}

prof = os.environ.get("METAOPS_CUDA_PROFILE", "h20").strip().lower()
name, mem_mib, cc = PROFILES.get(prof, PROFILES["h20"])
try:
    num_gpus = max(1, int(os.environ.get("METAOPS_CUDA_NUM_GPUS", "8")))
except ValueError:
    num_gpus = 8

args = sys.argv[1:]
selected = list(range(num_gpus))
query_fields = None
fmt_opts = set()
list_gpus = False

i = 0
while i < len(args):
    a = args[i]
    if a in ("-L", "--list-gpus"):
        list_gpus = True
    elif a.startswith("--query-gpu="):
        query_fields = [x.strip() for x in a.split("=", 1)[1].split(",") if x.strip()]
    elif a == "--query-gpu" and i + 1 < len(args):
        i += 1
        query_fields = [x.strip() for x in args[i].split(",") if x.strip()]
    elif a.startswith("--format="):
        fmt_opts = {x.strip().lower() for x in a.split("=", 1)[1].split(",")}
    elif a == "--format" and i + 1 < len(args):
        i += 1
        fmt_opts = {x.strip().lower() for x in args[i].split(",")}
    elif a.startswith("--id="):
        raw_ids = a.split("=", 1)[1].split(",")
        selected = [int(x) for x in raw_ids if x.strip().isdigit()]
    elif a in ("-i", "--id") and i + 1 < len(args):
        i += 1
        selected = [int(x) for x in args[i].split(",") if x.strip().isdigit()]
    i += 1

if list_gpus:
    for idx in selected:
        print(f"GPU {idx}: {name} (UUID: GPU-00000000-0000-0000-0000-0000000000{idx:02x})")
    sys.exit(0)

if query_fields is not None:
    nounits = "nounits" in fmt_opts
    noheader = "noheader" in fmt_opts
    if not noheader:
        print(", ".join(query_fields))
    for idx in selected:
        vals = []
        for f in query_fields:
            if f == "memory.total":
                vals.append(f"{mem_mib}" if nounits else f"{mem_mib} MiB")
            elif f == "memory.free":
                vals.append(f"{mem_mib}" if nounits else f"{mem_mib} MiB")
            elif f == "memory.used":
                vals.append("0" if nounits else "0 MiB")
            elif f == "name":
                vals.append(name)
            elif f == "index":
                vals.append(str(idx))
            elif f == "uuid":
                vals.append(f"GPU-00000000-0000-0000-0000-0000000000{idx:02x}")
            elif f == "compute_cap":
                vals.append(cc)
            elif f == "pci.bus_id":
                vals.append(f"00000000:{idx:02X}:00.0")
            elif f == "driver_version":
                vals.append("570.124.06")
            elif f in ("utilization.gpu", "utilization.memory"):
                vals.append("0" if nounits else "0 %")
            elif f == "temperature.gpu":
                vals.append("32")
            elif f == "power.draw":
                vals.append("70.00" if nounits else "70.00 W")
            else:
                vals.append("N/A")
        print(", ".join(vals))
    sys.exit(0)

print(f"+-----------------------------------------------------------------------------------------+")
print(f"| NVIDIA-SMI 570.124.06             Driver Version: 570.124.06     CUDA Version: 12.9     |")
print(f"+-----------------------------------------------------------------------------------------+")
for idx in selected:
    print(f"| {idx:>3d}  {name:<26s}   0MiB / {mem_mib}MiB |   0%      Default |")
print(f"+-----------------------------------------------------------------------------------------+")
"""


def ensure_nvidia_smi_shim(target_dir: Path) -> Path:
    """Create/refresh a lightweight virtual `nvidia-smi` executable in `target_dir/bin`."""
    bin_dir = target_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    smi_path = bin_dir / "nvidia-smi"
    if not smi_path.is_file() or smi_path.read_text(encoding="utf-8") != _NVIDIA_SMI_SHIM_SOURCE:
        smi_path.write_text(_NVIDIA_SMI_SHIM_SOURCE, encoding="utf-8")
        smi_path.chmod(0o755)
    return bin_dir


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


@contextmanager
def _build_lock(target: Path) -> Iterator[None]:
    import fcntl

    with (target / ".metaops-build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _cached_build(manifest: Path) -> dict[str, Any]:
    with suppress(FileNotFoundError, ValueError):
        data = json.loads(manifest.read_text())
        if isinstance(data, dict) and data.get("major") in (12, 13):
            return data
    return {}


def _build_inputs(csrc: Path, compiler: str, cuda: Path | None, nvtx: Path | None) -> dict[str, Any]:
    """Include paths and header revisions matter even when the shim sources are unchanged."""
    files = [p for p in csrc.iterdir() if p.suffix in {".c", ".h", ".map"}]
    files.append(Path(__file__))
    if cuda:
        files.extend(cuda / name for name in ("cuda_runtime_api.h", "driver_types.h", "cuda.h"))
    if nvtx:
        files.extend((nvtx / "nvtx3").rglob("*.h"))
    binary = shutil.which(compiler)
    if binary:
        files.append(Path(binary))
    revisions = {}
    for path in files:
        if path.is_file():
            stat = path.stat()
            revisions[str(path)] = [stat.st_mtime_ns, stat.st_size]
    return {
        "compiler": compiler,
        "cuda": str(cuda),
        "nvtx": str(nvtx),
        "CPATH": os.environ.get("CPATH"),
        "revisions": revisions,
    }


def _compile_interposer(csrc: Path, tmp: Path, compiler: str, cuda: Path | None, nvtx: Path | None) -> int:
    version_map = csrc / "metaops_cuda.map"
    sources = [csrc / "metaops_cuda.c", csrc / "metaops_nvtx.c"]
    flags = [f"-I{csrc}"]
    if nvtx:
        flags.append(f"-I{nvtx}")
    major = 12
    if cuda:
        probe = tmp / "device_abi.c"
        probe.write_text(
            "#include <stdio.h>\n#include <cuda_runtime_api.h>\n"
            'int main(void) { printf("%d %zu\\n", CUDART_VERSION, sizeof(struct cudaDeviceProp)); }\n'
        )
        binary = tmp / "device_abi"
        subprocess.run([compiler, f"-I{cuda}", probe, "-o", binary], check=True)
        version, size = map(int, subprocess.check_output([binary], text=True).split())
        major = version // 1000
        if major not in (12, 13):
            raise ValueError(f"Unsupported CUDA Runtime ABI: {version}")
        flags.extend(
            [f"-I{cuda}", f"-DMETAOPS_CUDA_VERSION={version}", f"-DMETAOPS_CUDA_DEVICE_PROP_SIZE={size}"]
        )
        sources.append(csrc / "metaops_cuda_properties.c")
        generated = tmp / "metaops_cuda.map"
        generated.write_text(version_map.read_text().replace(".so.12", f".so.{major}"))
        version_map = generated

    cmd = [
        compiler,
        "-O2",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        *flags,
        f"-Wl,--version-script={version_map}",
        *[str(p) for p in sources],
        "-Wl,-soname,libmetaops_cuda.so",
        "-o",
        str(tmp / "libmetaops_cuda.so"),
        "-ldl",
        "-lrt",
        "-lpthread",
        "-lm",
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Failed to compile libmetaops_cuda.so:\nCMD: {' '.join(cmd)}\n{result.stderr}")
    return major


def _nvtx_headers(explicit: str | Path | None, cuda: Path | None) -> Path | None:
    if explicit is not None:
        include = Path(explicit).resolve()
        if not (include / "nvtx3/nvToolsExt.h").is_file():
            raise ValueError(f"NVTX3 headers not found in {include}")
        return include
    for include in (cuda, Path("/usr/local/cuda/include"), Path("/usr/include")):
        if include and (include / "nvtx3/nvToolsExt.h").is_file():
            return include.resolve()
    return None


def _install_soname_shims(so_path: Path, major: int) -> None:
    shims = so_path.parent / "shims"
    shims.mkdir(exist_ok=True)
    resolved = so_path.resolve()
    for name in SONAME_SHIM_TARGETS:
        if name.endswith(".so.12"):
            stale = shims / name.replace(".so.12", ".so.13" if major == 12 else ".so.12")
            if stale.is_symlink() and stale.resolve() == resolved:
                stale.unlink()
        link = shims / name.replace(".so.12", f".so.{major}")
        if link.is_symlink():
            if link.resolve() == resolved:
                continue
            link.unlink()
        link.symlink_to(resolved)


def build_cuda_interposer(
    out_dir: str | Path | None = None,
    *,
    force: bool = False,
    cc: str | None = None,
    build_soname_shims: bool = False,
    cuda_include_dir: str | Path | None = None,
    nvtx_include_dir: str | Path | None = None,
) -> Path:
    """Compile the Linux interposer and optionally install matching SONAME aliases."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError(f"libmetaops_cuda.so targets Linux ELF LD_PRELOAD, not {sys.platform!r}.")

    csrc = find_csrc_dir()
    target = Path(out_dir) if out_dir is not None else default_shim_build_dir()
    target.mkdir(parents=True, exist_ok=True)
    so_path = target / "libmetaops_cuda.so"
    manifest = target / ".metaops-build.json"
    compiler = (
        cc or os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    )
    if not compiler:
        raise RuntimeError("No C compiler found to build libmetaops_cuda.so")
    cuda = Path(cuda_include_dir).resolve() if cuda_include_dir is not None else None
    nvtx = _nvtx_headers(nvtx_include_dir, cuda)

    # Serialize the cache check, probe and publication across processes and threads.
    with _build_lock(target):
        inputs = _build_inputs(csrc, compiler, cuda, nvtx)
        cached = _cached_build(manifest)
        if force or not so_path.is_file() or cached.get("inputs") != inputs:
            with tempfile.TemporaryDirectory(dir=target.resolve()) as directory:
                tmp = Path(directory)
                major = _compile_interposer(csrc, tmp, compiler, cuda, nvtx)
                stamp = tmp / manifest.name
                stamp.write_text(json.dumps({"inputs": inputs, "major": major}))
                manifest.unlink(missing_ok=True)
                (tmp / so_path.name).replace(so_path)
                stamp.replace(manifest)
        else:
            major = cached["major"]

        if build_soname_shims or (target / "shims").is_dir():
            _install_soname_shims(so_path, major)
        ensure_nvidia_smi_shim(target)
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
            # Installing aliases for an explicit library must never rebuild it
            # with default headers and silently replace a CUDA 13 build.
            with _build_lock(so_path.parent):
                cached = _cached_build(so_path.parent / ".metaops-build.json")
                _install_soname_shims(so_path, cached.get("major", 12))
        existing_ld = env.get("LD_LIBRARY_PATH", "").strip()
        env["LD_LIBRARY_PATH"] = f"{shims_dir}:{existing_ld}" if existing_ld else str(shims_dir)

    env["METAOPS_CUDA_PROFILE"] = gpu_profile
    env["METAOPS_CUDA_NUM_GPUS"] = str(num_gpus)
    env["METAOPS_CUDA_SMALL_BACK_LIMIT"] = str(small_back_limit)
    env["METAOPS_CUDA_RING_MIB"] = str(ring_mib)
    smi_bin_dir = ensure_nvidia_smi_shim(so_path.parent)
    existing_path = env.get("PATH", "").strip()
    if str(smi_bin_dir) not in existing_path.split(os.pathsep):
        env["PATH"] = f"{smi_bin_dir}{os.pathsep}{existing_path}" if existing_path else str(smi_bin_dir)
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
