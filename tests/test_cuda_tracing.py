"""CPU-only checks of NVTX forwarding, process state and Driver fallbacks."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from metaops.cuda_interposer import build_cuda_interposer, cuda_interposer_env

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ELF interposer")


@pytest.fixture(scope="module")
def nvtx(tmp_path_factory):
    # Test double: a domain handle is valid only in the process that created it.
    include = tmp_path_factory.mktemp("include")
    header = include / "nvtx3/nvToolsExt.h"
    header.parent.mkdir()
    header.write_text(r"""
#include <assert.h>
#include <unistd.h>
#define NVTX_VERSION 3
#define NVTX_EVENT_ATTRIB_STRUCT_SIZE sizeof(nvtxEventAttributes_t)
#define NVTX_MESSAGE_TYPE_ASCII 1
#define NVTX_PAYLOAD_TYPE_UNSIGNED_INT64 1
#define NVTX_PAYLOAD_TYPE_INT64 2
#define NVTX_PAYLOAD_TYPE_INT32 3
typedef void *nvtxDomainHandle_t;
typedef struct {
    unsigned version, size, category, messageType, payloadType;
    union { const char *ascii; } message;
    union { uint64_t ullValue; int64_t llValue; int32_t iValue; } payload;
} nvtxEventAttributes_t;

static nvtxDomainHandle_t nvtxDomainCreateA(const char *name) {
    if (getenv("TEST_NULL_DOMAIN") && !strcmp(name, "metaops.driver")) return NULL;
    return (void *)(intptr_t)getpid();
}
#define VALID(d) assert((intptr_t)(d) == getpid())
#define nvtxDomainNameCategoryA(d, c, s) VALID(d)
#define nvtxDomainRangePop(d) VALID(d)
static void nvtxDomainRangePushEx(nvtxDomainHandle_t d, const nvtxEventAttributes_t *a) {
    VALID(d);
    fprintf(stderr, "NVTX %s %lu\n", a->message.ascii, (unsigned long)a->payload.ullValue);
}
static void nvtxDomainMarkEx(nvtxDomainHandle_t d, const nvtxEventAttributes_t *a) {
    VALID(d);
    fprintf(stderr, "NVTX %s\n", a->message.ascii);
}
""")
    return include


@pytest.fixture(scope="module")
def traced(tmp_path_factory, nvtx):
    return build_cuda_interposer(tmp_path_factory.mktemp("build"), nvtx_include_dir=nvtx)


def events(so, code, **options):
    script = "import ctypes as C, os\nlib = C.CDLL(None)\n" + code
    env = {k: v for k, v in os.environ.items() if not k.startswith("METAOPS_CUDA_")}
    env.update(LD_PRELOAD=str(so), METAOPS_CUDA_NVTX="1", **options)
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, check=True, text=True, timeout=30
    )
    return [line[5:] for line in result.stderr.splitlines() if line.startswith("NVTX ")]


def test_nccl_internal_forwarding_has_one_range_per_public_call(traced):
    result = events(
        traced,
        """
class UniqueId(C.Structure):
    _fields_ = [("data", C.c_char * 128)]
a, b, c, d, e = (C.c_void_p() for _ in range(5))
assert lib.ncclCommInitRankConfig(C.byref(a), 1, UniqueId(), 0, None) == 0
assert lib.ncclCommInitRankScalable(C.byref(b), 1, 0, 0, None, None) == 0
assert lib.ncclCommInitAll(C.byref(c), 1, None) == 0
assert lib.ncclCommSplit(a, 0, 0, C.byref(d), None) == 0
assert lib.ncclCommShrink(a, None, 0, C.byref(e), None, 0) == 0
assert lib.ncclBcast(None, C.c_size_t(0), 1, 0, a, None) == 0
assert lib.ncclCommAbort(a) == 0
for comm in (b, c, d, e):
    assert lib.ncclCommDestroy(comm) == 0
""",
    )
    names = [
        "ncclCommInitRankConfig",
        "ncclCommInitRankScalable",
        "ncclCommInitAll",
        "ncclCommSplit",
        "ncclCommShrink",
        "ncclBcast",
        "ncclCommAbort",
    ] + ["ncclCommDestroy"] * 4
    assert result == [event for i, n in enumerate(names, 1) for event in (f"{n} {i}", f"exit/{i}")]


def test_fork_recreates_domains_and_resets_only_child_sequence(traced):
    result = events(
        traced,
        """
assert lib.cudaPeekAtLastError() == 0
pid = os.fork()
if pid == 0:
    os._exit(lib.cudaPeekAtLastError())
assert os.waitpid(pid, 0)[1] == 0
assert lib.cudaPeekAtLastError() == 0
""",
    )
    assert result == ["cudaPeekAtLastError 1", "exit/1"] * 2 + ["cudaPeekAtLastError 2", "exit/2"]


def test_null_domain_and_range_only_mode_keep_getters(traced):
    result = events(
        traced,
        """
assert lib.cuInit(0) == 0
for _ in range(2):
    assert lib.cudaGetLastError() == 0
""",
        TEST_NULL_DOMAIN="1",
        METAOPS_CUDA_NVTX_FULL="0",
    )
    assert result == ["cudaGetLastError 1", "cudaGetLastError 2"]


@pytest.mark.parametrize("strict", [False, True])
def test_driver_probe_and_invocation(traced, strict):
    options = {"METAOPS_CUDA_STRICT_DRIVER": "1"} if strict else {}
    result = events(
        traced,
        f"""
p, status = C.c_void_p(), C.c_int(-1)
def resolve(name):
    assert lib.cuGetProcAddress_v2(name, C.byref(p), 12000, C.c_uint64(0), C.byref(status)) == 0
    assert status.value == 0 and p.value
    return p.value
flags = C.c_uint(99)
get_flags = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_uint))(resolve(b"cuCtxGetFlags"))
assert get_flags(C.byref(flags)) == 0 and flags.value == 0
fallback = C.CFUNCTYPE(C.c_int)(resolve(b"cuUnknownExtension"))
assert fallback() == {801 if strict else 0}
""",
        **options,
    )
    assert result == [
        "cuGetProcAddress_v2 1",
        "exit/1",
        "cuCtxGetFlags 2",
        "exit/2",
        "cuGetProcAddress_v2 3",
        "cuUnknownExtension",
        "exit/3",
        "unsupported_driver_call",
    ]


def test_build_with_explicit_headers_is_serialized_and_cached(tmp_path, nvtx):
    def build():
        return build_cuda_interposer(tmp_path, nvtx_include_dir=nvtx, build_soname_shims=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = [task.result() for task in [pool.submit(build) for _ in range(4)]]
    assert len(set(outputs)) == 1
    so = outputs[0]
    assert (tmp_path / "shims/libcuda.so.1").resolve() == so.resolve()
    original = so.stat()
    assert build().stat().st_mtime_ns == original.st_mtime_ns
    assert build_cuda_interposer(tmp_path, force=True, nvtx_include_dir=nvtx).stat().st_ino != original.st_ino
    assert not any((tmp_path / name).exists() for name in ("device_abi", "device_abi.c", "metaops_cuda.map"))


def test_auxiliary_driver_outputs_and_pointer_attributes(traced):
    events(
        traced,
        """
uuid, uuid2 = C.create_string_buffer(16), C.create_string_buffer(16)
assert lib.cuDeviceGetUuid(uuid, 0) == lib.cuDeviceGetUuid_v2(uuid2, 0) == 0
assert uuid.raw == uuid2.raw and any(uuid.raw)
assert lib.cuDeviceGetUuid(uuid, -1) == 101
current, default = C.c_void_p(), C.c_void_p()
assert lib.cuCtxGetCurrent(C.byref(current)) == 0
assert lib.cuStreamGetCtx(None, C.byref(default)) == 0 and default.value == current.value
ptr = C.c_void_p()
assert lib.cudaMalloc(C.byref(ptr), C.c_size_t(64)) == 0
flag = C.c_uint(1)
assert lib.cuPointerSetAttribute(C.byref(flag), 6, C.c_void_p(ptr.value + 1)) == 0
flag.value = 0
assert lib.cuPointerGetAttribute(C.byref(flag), 6, ptr) == 0 and flag.value == 1
flag.value = 2
assert lib.cuPointerSetAttribute(C.byref(flag), 6, ptr) == 1
assert lib.cudaFree(ptr) == 0
""",
    )


def test_installing_aliases_preserves_explicit_build(tmp_path, nvtx):
    so = build_cuda_interposer(tmp_path, nvtx_include_dir=nvtx)
    original = so.stat()
    env = cuda_interposer_env(lib_path=so, prepend_soname_shims=True, base_env={})
    assert env["LD_LIBRARY_PATH"] == str(tmp_path / "shims")
    assert (tmp_path / "shims/libcudart.so.12").resolve() == so.resolve()
    assert so.stat().st_ino == original.st_ino
    assert so.stat().st_mtime_ns == original.st_mtime_ns


def test_workspace_clear_is_nested_inside_gemm(traced, tmp_path):
    profile = tmp_path / "workspace.tsv"
    profile.write_text(
        "metaops-workspace-v1 12090 9 0 78\n"
        "EX:17:9:7:0:0:14:14:14:17:7:17:68:0:0:-1:512 S 16 8 2\n"
    )
    result = events(
        traced,
        """
h = C.c_void_p()
assert lib.cublasCreate_v2(C.byref(h)) == 0
a, b, c, w = (C.c_void_p() for _ in range(4))
for ptr in (a, b, c, w):
    assert lib.cudaMalloc(C.byref(ptr), C.c_size_t(512)) == 0
C.memset(w, 0x5A, 512)
assert lib.cublasSetWorkspace_v2(h, w, C.c_size_t(512)) == 0
alpha, beta = C.c_float(1), C.c_float(0)
assert lib.cublasGemmEx(h, 0, 0, 17, 9, 7, C.byref(alpha), a, 14, 17, b, 14, 7,
                        C.byref(beta), c, 14, 17, 68, -1) == 0
# Four partial/full tiles need four 32-bit semaphores.
assert C.string_at(w, 512) == bytes(16) + b"Z" * 496
assert lib.cublasDestroy_v2(h) == 0
for ptr in (a, b, c, w):
    assert lib.cudaFree(ptr) == 0
""",
        METAOPS_CUDA_WORKSPACE_PROFILE=str(profile),
    )
    assert result.count("cudaMemsetAsync 8") == 1
    assert result[12:16] == ["cublasGemmEx 7", "cudaMemsetAsync 8", "exit/8", "exit/7"]
