"""CPU-only contracts for the optional vendor host backend."""

import ctypes as C
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from metaops.cuda_interposer import build_cuda_interposer

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ELF interposer")


def cubin(regs=40, shared=1024):
    """Minimal CUDA ELF with independent resource and initialized-global metadata."""
    names = (
        b"\0.shstrtab\0.text.synthetic\0.nv.shared.synthetic\0.nv.info.synthetic\0.strtab\0.symtab\0.data\0"
    )
    data = bytearray(64)
    sections = [(0,) * 10]

    def section(name, kind, payload, *, info=0, link=0, entry=0, extent=None):
        while len(data) % 8:
            data.append(0)
        offset = len(data)
        data.extend(payload)
        sections.append(
            (
                names.index(name),
                kind,
                0,
                0,
                offset,
                len(payload) if extent is None else extent,
                link,
                info,
                8,
                entry,
            )
        )

    section(b".shstrtab", 3, names)
    section(b".text.synthetic", 1, bytes(16), info=regs << 24)
    section(b".nv.shared.synthetic", 8, b"", extent=shared)
    section(b".nv.info.synthetic", 1, struct.pack("<BBHIII", 4, 5, 12, 256, 1, 1))
    section(b".strtab", 3, b"\0answer\0")
    symbols = bytes(24) + struct.pack("<IBBHQQ", 1, 0x11, 0, 7, 0, 4)
    section(b".symtab", 2, symbols, link=5, entry=24)
    section(b".data", 1, struct.pack("<I", 0x12345678))
    shoff = len(data)
    for values in sections:
        data.extend(struct.pack("<IIQQQQIIQQ", *values))
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    data[:64] = struct.pack(
        "<16sHHIQQQIHHHHHH", ident, 2, 190, 1, 0, 0, shoff, 80, 64, 0, 0, 64, len(sections), 1
    )
    return bytes(data)


def child_contract(image):
    lib = C.CDLL(None)
    ptr = C.c_void_p
    ref = C.byref
    buf = C.create_string_buffer(image)
    module, function, again = ptr(), ptr(), ptr()
    assert lib.cuModuleLoadData(ref(module), buf) == 0
    assert lib.cuModuleGetFunction(ref(function), module, b"synthetic") == 0
    assert lib.cuModuleGetFunction(ref(again), module, b"synthetic") == 0
    assert function.value == again.value
    value = C.c_int()
    for attr, expected in [(0, 256), (1, 1024), (4, 40), (6, 80), (7, 0), (9, -1), (10, 0), (15, 0)]:
        assert lib.cuFuncGetAttribute(ref(value), attr, function) == 0
        assert value.value == expected
    assert lib.cuFuncGetAttribute(ref(value), 16, function) == 1
    assert lib.cuFuncGetAttribute(ref(value), 999, function) == 1
    assert lib.cuFuncSetAttribute(function, 9, 75) == 0
    assert lib.cuFuncGetAttribute(ref(value), 9, function) == 0 and value.value == 75
    assert lib.cuFuncSetAttribute(function, 9, -1) == 0
    assert lib.cuFuncSetAttribute(function, 9, 101) == 1
    assert lib.cuFuncSetAttribute(function, 8, -1) == 1
    device_limit = C.c_int()
    assert lib.cuDeviceGetAttribute(ref(device_limit), 8, 0) == 0
    assert lib.cuFuncGetAttribute(ref(value), 8, function) == 0
    assert value.value == max(0, device_limit.value - 1024)
    assert lib.cuDeviceGetAttribute(ref(device_limit), 97, 0) == 0
    assert lib.cuFuncSetAttribute(function, 8, device_limit.value - 1024) == 0
    assert lib.cuFuncGetAttribute(ref(value), 8, function) == 0
    assert value.value == device_limit.value - 1024
    assert lib.cuModuleGetFunction(ref(again), module, b"missing") == 500
    address, size = C.c_uint64(), C.c_size_t()
    assert lib.cuModuleGetGlobal_v2(ref(address), ref(size), module, b"answer") == 0
    assert size.value == 4 and C.c_uint32.from_address(address.value).value == 0x12345678
    saved = address.value
    assert lib.cuModuleGetGlobal_v2(ref(address), ref(size), module, b"answer") == 0
    assert address.value == saved
    assert lib.cuModuleGetGlobal_v2(ref(address), ref(size), module, b"absent") == 500

    class LaunchConfig(C.Structure):
        _fields_ = [(name, C.c_uint) for name in ("gx", "gy", "gz", "bx", "by", "bz", "shared")]
        _fields_ += [("stream", ptr), ("attributes", ptr), ("count", C.c_uint)]

    config = LaunchConfig(1, 1, 1, 32, 1, 1, 0, None, None, 0)
    assert lib.cuLaunchKernelEx(ref(config), function, None, None) == 0
    config.count = 1
    assert lib.cuLaunchKernelEx(ref(config), function, None, None) == 801
    assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ref(value), function, 128, C.c_size_t(0)) == 0
    assert value.value > 0
    assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ref(value), function, 512, C.c_size_t(0)) == 0
    assert value.value == 0
    assert lib.cuModuleUnload(module) == 0
    status = C.c_int(-123)
    assert lib.cuGetProcAddress_v2(b"cuGetProcAddress", ref(again), 12000, C.c_uint64(), ref(status)) == 0
    assert status.value == 0
    resolver = C.CFUNCTYPE(C.c_int, C.c_char_p, C.POINTER(ptr), C.c_int, C.c_uint64, C.POINTER(C.c_int))(
        again.value
    )
    assert resolver(b"cuUnknownForVendorTest", ref(function), 12000, 0, ref(status)) == 0
    assert function.value and status.value == 0
    assert C.CFUNCTYPE(C.c_int)(function.value)() == 801
    table = ptr()
    assert lib.cuGetExportTable(ref(table), C.create_string_buffer(bytes(16))) == 801


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    return build_cuda_interposer(tmp_path_factory.mktemp("vendor-build"))


def run(shim, code, tmp_path, **env):
    attributes = tmp_path / "attributes.txt"
    attributes.write_text("75 8\n76 0\n16 108\n")
    source_path = str(Path(__file__).resolve().parents[1] / "src")
    python_path = source_path + os.pathsep + os.environ.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "LD_PRELOAD": str(shim),
            "PYTHONPATH": python_path,
            "METAOPS_CUDA_DEVICE_ATTRIBUTES": str(attributes),
            **env,
        },
    )
    assert result.returncode == 0, result.stderr
    return result


def test_cubin_resources_globals_and_driver_abi(shim, tmp_path):
    image = cubin()
    # Also test a fatbinary containing the same executable image.
    header = bytearray(64)
    struct.pack_into("<HHIQ", header, 0, 2, 0x101, 64, len(image))
    struct.pack_into("<I", header, 28, 80)
    fat = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(header) + len(image)) + header + image
    path = str(Path(__file__).resolve())
    for content in (image, bytes(fat)):
        run(
            shim,
            f"import runpy; runpy.run_path({path!r})['child_contract']({content!r})",
            tmp_path,
            METAOPS_CUBLASLT_LIBRARY="/unused/vendor.so",
        )


def test_vendor_forwarding_and_blas_handle_alias(shim, tmp_path):
    source = tmp_path / "vendor.c"
    source.write_text("""#include <stddef.h>
#include <stdlib.h>
size_t cublasLtGetVersion(void) { return 130101; }
int cublasLtCreate(void **h) { *h=malloc(4); *(int *)*h=739; return 0; }
int cublasLtDestroy(void *h) { free(h); return 0; }
int cublasLtMatmulAlgoGetHeuristic(void *h, void *op, void *a, void *b, void *c,
 void *d, void *p, int n, void *results, int *count) {
 (void)op;(void)a;(void)b;(void)c;(void)d;(void)p;(void)results;
 if (!h || *(int *)h!=739) return 1;
 *count=n; return 0;
}
""")
    vendor = tmp_path / "vendor.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(vendor)], check=True)
    result = run(
        shim,
        """import ctypes as C, json
lib=C.CDLL(None); h=C.c_void_p(); count=C.c_int()
assert lib.cublasCreate_v2(C.byref(h))==0
assert lib.cublasSetStream_v2(h, None)==0
assert lib.cublasSetWorkspace_v2(h, None, C.c_size_t(0))==0
assert lib.cublasLtMatmulAlgoGetHeuristic(h,None,None,None,None,None,None,3,None,C.byref(count))==0
assert count.value==3
assert lib.cublasDestroy_v2(h)==0
assert lib.cublasLtCreate(C.byref(h))==0
assert lib.cublasLtMatmulAlgoGetHeuristic(h,None,None,None,None,None,None,2,None,C.byref(count))==0
assert count.value==2
# Missing vendor symbols must not fall back to the virtual planner.
assert lib.cublasLtMatmulDescCreate(C.byref(C.c_void_p()),68,0)==7
assert lib.cublasLtDestroy(h)==0
print(json.dumps({'forwarded':True}))
""",
        tmp_path,
        METAOPS_CUBLASLT_LIBRARY=str(vendor),
    )
    assert json.loads(result.stdout)["forwarded"]


def test_missing_vendor_fails_without_fallback(shim, tmp_path):
    run(
        shim,
        "import ctypes as C; p=C.c_void_p(); assert C.CDLL(None).cublasLtCreate(C.byref(p))==7",
        tmp_path,
        METAOPS_CUBLASLT_LIBRARY=str(tmp_path / "absent.so"),
    )


def test_driver_event_stream_and_host_memory(shim, tmp_path):
    run(
        shim,
        """import ctypes as C
lib=C.CDLL(None); ref=C.byref; ptr=C.c_void_p
stream, event, host, device = ptr(), ptr(), ptr(), ptr()
assert lib.cuStreamCreate(None,0)==1
assert lib.cuStreamCreate(ref(stream),2)==1
assert lib.cuStreamCreate(ref(stream),1)==0 and stream.value
assert lib.cuEventCreate(None,0)==1
assert lib.cuEventCreate(ref(event),4)==1
assert lib.cuEventCreate(ref(event),2)==0 and event.value
assert lib.cuEventRecord(event,stream)==0
assert lib.cuEventQuery(event)==0
assert lib.cuStreamWaitEvent(stream,event,0)==0
assert lib.cuEventSynchronize(event)==0
assert lib.cuStreamSynchronize(stream)==0
assert lib.cuEventElapsedTime(ref(C.c_float()),event,event)==801
assert lib.cuEventDestroy_v2(event)==0
assert lib.cuStreamDestroy_v2(stream)==0
assert lib.cuEventRecord(None,None)==400
assert lib.cuStreamDestroy_v2(None)==400
assert lib.cuMemHostAlloc(ref(host),C.c_size_t(64),2)==0
assert lib.cuMemHostGetDevicePointer_v2(ref(device),host,0)==0
assert device.value==host.value
C.c_uint32.from_address(host.value).value=123456
out=C.c_uint32()
assert lib.cuMemcpyDtoH_v2(ref(out),device,C.c_size_t(4))==0 and out.value==123456
assert lib.cuMemFreeHost(host)==0
assert lib.cuMemHostGetDevicePointer_v2(ref(device),host,0)==1
assert lib.cuMemFreeHost(host)==1
assert lib.cuMemHostAlloc(None,C.c_size_t(64),0)==1
""",
        tmp_path,
        METAOPS_CUBLAS_LIBRARY="/unused/vendor.so",
    )


@pytest.mark.parametrize("family", ["blas", "dnn"])
@pytest.mark.parametrize("valid_version", [True, False])
def test_additional_vendor_routing(shim, tmp_path, family, valid_version):
    source = tmp_path / "vendor.c"
    if family == "blas":
        version = "13,1,1" if valid_version else "99,0,0"
        source.write_text(f"""#include <stdlib.h>
int cublasGetProperty(int p,int *out) {{ int v[3]={{{version}}}; *out=v[p]; return 0; }}
int cublasCreate_v2(void **p) {{ *p=malloc(8); return 0; }}
int cublasDestroy_v2(void *p) {{ free(p); return 0; }}
""")
        variable, create, destroy, failure = (
            "METAOPS_CUBLAS_LIBRARY",
            "cublasCreate_v2",
            "cublasDestroy_v2",
            7,
        )
    else:
        version = 92400 if valid_version else 99900
        source.write_text(f"""#include <stdlib.h>
#include <stddef.h>
size_t cudnnGetVersion(void) {{ return {version}; }}
int cudnnCreate(void **p) {{ *p=malloc(8); return 0; }}
int cudnnDestroy(void *p) {{ free(p); return 0; }}
""")
        variable, create, destroy, failure = "METAOPS_CUDNN_LIBRARY", "cudnnCreate", "cudnnDestroy", 3000
    vendor = tmp_path / "vendor.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(vendor)], check=True)
    code = f"import ctypes as C; l=C.CDLL(None); p=C.c_void_p(); assert l.{create}(C.byref(p))=={0 if valid_version else failure}"
    if valid_version:
        code += f"; assert p.value; assert l.{destroy}(p)==0"
        if family == "dnn":
            code += "; assert l.cudnnBackendCreateDescriptor(17,C.byref(C.c_void_p()))==3000"
    run(shim, code, tmp_path, **{variable: str(vendor)})
    # Passing the interposer itself must fail without recursing in the version check.
    run(
        shim,
        f"import ctypes as C; p=C.c_void_p(); assert C.CDLL(None).{create}(C.byref(p))=={failure}",
        tmp_path,
        **{variable: str(shim)},
    )


def test_module_owns_input_and_loads_files(shim, tmp_path):
    path = str(Path(__file__).resolve())
    run(
        shim,
        f"""import ctypes as C, runpy
from pathlib import Path
l=C.CDLL(None); p=C.c_void_p; ref=C.byref
image=runpy.run_path({path!r})['cubin']()
buffer=C.create_string_buffer(image); module=p(); function=p(); v=C.c_int()
assert l.cuModuleLoadData(ref(module),buffer)==0
C.memset(buffer,0,len(image))
assert l.cuModuleGetFunction(ref(function),module,b'synthetic')==0
assert l.cuFuncGetAttribute(ref(v),4,function)==0 and v.value==40
assert l.cuOccupancyMaxActiveBlocksPerMultiprocessor(ref(v),function,2147483647,C.c_size_t(-1))==0 and v.value==0
assert l.cuModuleUnload(module)==0
Path('kernel.cubin').write_bytes(image)
assert l.cuModuleLoad(ref(module),b'kernel.cubin')==0
Path('kernel.cubin').unlink()
assert l.cuModuleGetFunction(ref(function),module,b'synthetic')==0
assert l.cuModuleUnload(module)==0
assert l.cuModuleLoad(ref(module),b'missing.cubin')==301
Path('bad.cubin').write_bytes(image[:70])
assert l.cuModuleLoad(ref(module),b'bad.cubin')==209
assert module.value is None
""",
        tmp_path,
        METAOPS_CUBLASLT_LIBRARY="/unused/vendor.so",
    )


def test_mixed_runtime_driver_lifetimes_and_concurrency(shim, tmp_path):
    run(
        shim,
        """import ctypes as C
from concurrent.futures import ThreadPoolExecutor
l=C.CDLL(None); p=C.c_void_p; ref=C.byref
for event in [False,True]:
 create=l.cudaEventCreate if event else l.cudaStreamCreate
 destroy=l.cuEventDestroy_v2 if event else l.cuStreamDestroy_v2
 query=l.cudaEventQuery if event else l.cudaStreamQuery
 h=p(); assert create(ref(h))==0
 assert query(h)==0 and destroy(h)==0
 assert query(h)==400 and destroy(h)==400
 assert query(p(0x12345678))==400
 assert create(None)==1

def worker(i):
 for _ in range(50):
  stream,event=p(),p()
  assert l.cuStreamCreate(ref(stream),1)==0
  assert l.cudaEventCreate(ref(event))==0
  assert l.cuEventRecord(event,stream)==0
  assert l.cudaStreamWaitEvent(stream,event,0)==0
  assert l.cudaEventDestroy(event)==0
  assert l.cudaStreamDestroy(stream)==0
 return i
with ThreadPoolExecutor(max_workers=8) as pool: assert list(pool.map(worker,range(8)))==list(range(8))
""",
        tmp_path,
    )


def test_dynamic_lookup_uses_configured_backend(shim, tmp_path):
    source = tmp_path / "vendor.c"
    source.write_text("""#include <stddef.h>
size_t cublasLtGetVersion(void) {return 130101;}
int cublasGetProperty(int p,int *v) {int a[3]={13,1,1}; *v=a[p]; return 0;}
int cublasCreate_v2(void **h) {*h=(void *)0x5678; return 0;}
int vendor_unwrapped_extension(void) {return 719;}
int cublasLtCreate(void **h) {*h=(void *)0x1234; return 0;}
int cublasLtDestroy(void *h) {return h==(void *)0x1234?0:7;}
int cublasGemmEx_64(void *h,int ta,int tb,long m,long n,long k,const void *alpha,
 const void *a,int at,long lda,const void *b,int bt,long ldb,const void *beta,
 void *c,int ct,long ldc,int compute,int algo) {return m==4294967297L && n==3 && k==5 && ldc==4294967297L?0:7;}
""")
    vendor = tmp_path / "libcublas.so.13"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(vendor)], check=True)
    run(
        shim,
        """import ctypes as C
p=C.c_void_p; ref=C.byref; i=C.c_int64
# A bare SONAME uses the configured backend even when absent from the loader path.
l=C.CDLL('libcublas.so.13'); h=p()
assert l.cublasCreate_v2(ref(h))==0 and h.value==0x5678
assert l.cublasGemmEx_64(h,0,0,i(4294967297),i(3),i(5),None,None,0,i(4294967297),None,0,i(5),None,None,0,i(4294967297),68,-1)==0
# BLAS-only configuration resolves Lt from the same dependency graph.
lt=C.CDLL('libcublasLt.so.13'); assert lt.cublasLtCreate(ref(h))==0 and h.value==0x1234
assert lt.cublasLtDestroy(h)==0
# Global dependency loading keeps unwrapped symbols for framework linking.
global_lib=C.CDLL('libcublas.so.13',mode=C.RTLD_GLOBAL)
assert global_lib.vendor_unwrapped_extension()==719
""",
        tmp_path,
        METAOPS_CUBLAS_LIBRARY=str(vendor),
    )


def test_virtual_blas_modes_and_batched_forms(shim, tmp_path):
    run(
        shim,
        """import ctypes as C
l=C.CDLL(None); ref=C.byref; h=C.c_void_p(); v=C.c_int()
assert l.cublasCreate_v2(ref(h))==0
for setter,getter in [('cublasSetPointerMode_v2','cublasGetPointerMode_v2'),('cublasSetMathMode','cublasGetMathMode'),('cublasSetAtomicsMode','cublasGetAtomicsMode')]:
 assert getattr(l,setter)(h,1)==0
 assert getattr(l,getter)(h,ref(v))==0 and v.value==1
assert l.cublasGemmBatchedEx(h,0,0,7,9,11,None,None,0,7,None,0,11,None,None,0,7,3,68,-1)==0
assert l.cublasSgemmBatched(h,0,0,7,9,11,None,None,7,None,11,None,None,7,3)==0
assert l.cublasDestroy_v2(h)==0
""",
        tmp_path,
    )


def test_memset_workspace_bounds(shim, tmp_path):
    run(
        shim,
        """import ctypes as C
l=C.CDLL(None); p=C.c_void_p(); ref=C.byref; z=C.c_size_t
assert l.cudaMalloc(ref(p),z(32))==0
assert l.cudaMemset(p,5,z(32))==0
assert l.cudaMemset(C.c_void_p(p.value+24),0,z(9))==1
assert l.cudaMemset(p,0,z(-1))==1
assert l.cudaMemset(None,0,z(1))==1
assert l.cudaMemset(None,0,z(0))==0
assert C.c_ubyte.from_address(p.value+31).value==5
assert l.cudaFree(p)==0
""",
        tmp_path,
        METAOPS_CUBLASLT_LIBRARY="/unused/vendor.so",
    )


def test_lazy_fatbin_registration_without_matching_arch(shim, tmp_path):
    image = cubin()
    header = bytearray(64)
    struct.pack_into("<HHIQ", header, 0, 2, 0x101, 64, len(image))
    struct.pack_into("<I", header, 28, 90)
    fat = struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(header) + len(image)) + header + image
    run(
        shim,
        f"""import ctypes as C
l=C.CDLL(None); m=C.c_void_p(); f=C.c_void_p(); b=C.create_string_buffer({bytes(fat)!r})
assert l.cuModuleLoadData(C.byref(m),b)==0
assert l.cuModuleGetFunction(C.byref(f),m,b'synthetic')==500
assert l.cuModuleUnload(m)==0
""",
        tmp_path,
        METAOPS_CUBLASLT_LIBRARY="/unused/vendor.so",
    )


def test_concurrent_vendor_lifecycle_and_nested_alias(shim, tmp_path):
    source = tmp_path / "vendor.c"
    source.write_text("""#include <stdlib.h>
#include <stdatomic.h>
#include <unistd.h>
#include <stddef.h>
static atomic_int active;
size_t cublasLtGetVersion(void) {return 130101;}
int cublasGetProperty(int p,int *v) {int a[3]={13,1,1}; *v=a[p];return 0;}
int cublasLtCreate(void **h) {*h=malloc(8);return *h?0:3;}
int cublasLtDestroy(void *h) {free(h);return 0;}
int cublasCreate_v2(void **h) {
 if(atomic_fetch_add(&active,1)) {atomic_fetch_sub(&active,1);return 1;}
 usleep(2000);int r=cublasLtCreate(h);atomic_fetch_sub(&active,1);return r;
}
int cublasDestroy_v2(void *h) {return cublasLtDestroy(h);}
""")
    vendor = tmp_path / "vendor.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(vendor)], check=True)
    run(
        shim,
        """import ctypes as C
from concurrent.futures import ThreadPoolExecutor
l=C.CDLL('libcublas.so.13')
def worker(i):
 for _ in range(12):
  h=C.c_void_p()
  assert l.cublasCreate_v2(C.byref(h))==0
  assert l.cublasDestroy_v2(h)==0
 return i
with ThreadPoolExecutor(max_workers=8) as pool:assert list(pool.map(worker,range(8)))==list(range(8))
""",
        tmp_path,
        METAOPS_CUBLAS_LIBRARY=str(vendor),
    )


def test_driver_context_switching_is_thread_local(shim, tmp_path):
    run(
        shim,
        """import ctypes as C
from concurrent.futures import ThreadPoolExecutor
l=C.CDLL(None); p=C.c_void_p; ref=C.byref
contexts=[]
for dev in range(2):
 c=p();assert l.cuDevicePrimaryCtxRetain(ref(c),dev)==0;contexts.append(c)

def worker(dev):
 assert l.cuCtxSetCurrent(contexts[dev])==0
 out=C.c_int();ctx=p()
 assert l.cuCtxGetDevice(ref(out))==0 and out.value==dev
 assert l.cuCtxSetCurrent(None)==0
 assert l.cuCtxGetCurrent(ref(ctx))==0 and ctx.value is None
 assert l.cuCtxPushCurrent_v2(contexts[dev])==0
 assert l.cuCtxGetDevice(ref(out))==0 and out.value==dev
 assert l.cuCtxPopCurrent_v2(ref(ctx))==0 and ctx.value==contexts[dev].value
 assert l.cuCtxGetCurrent(ref(ctx))==0 and ctx.value is None
 assert l.cudaSetDevice(dev)==0
 assert l.cudaSetDevice(999)==101
 assert l.cuCtxGetDevice(ref(out))==0 and out.value==dev
 return dev
with ThreadPoolExecutor(max_workers=2) as pool: assert list(pool.map(worker,[0,1]))==[0,1]
""",
        tmp_path,
        METAOPS_CUBLASLT_LIBRARY="/unused/vendor.so",
    )


def test_rtld_next_keeps_callers_symbol_scope(shim, tmp_path):
    first = tmp_path / "first.c"
    second = tmp_path / "second.c"
    first.write_text("""#define _GNU_SOURCE
#include <dlfcn.h>
int audit_value(void) {return 17;}
int audit_next(void) {int (*fn)(void)=dlsym(RTLD_NEXT,"audit_value");return fn?fn():-1;}
""")
    second.write_text("int audit_value(void) {return 29;}")
    for source in [first, second]:
        subprocess.run(
            ["cc", "-shared", "-fPIC", str(source), "-o", str(source.with_suffix(".so")), "-ldl"], check=True
        )
    # One order puts the interposer before the caller, where resolving NEXT
    # relative to the interposer would incorrectly find the caller's own symbol.
    for preload in [
        f"{first.with_suffix('.so')}:{shim}:{second.with_suffix('.so')}",
        f"{shim}:{first.with_suffix('.so')}:{second.with_suffix('.so')}",
    ]:
        run(shim, "import ctypes as C; assert C.CDLL(None).audit_next()==29", tmp_path, LD_PRELOAD=preload)


def test_default_explicit_blas_loading(shim, tmp_path):
    run(
        shim,
        """import ctypes as C
for soname in ['libcublas.so.12', 'libcublasLt.so.12']:
 l=C.CDLL(soname);h=C.c_void_p()
 create=l.cublasLtCreate if 'Lt' in soname else l.cublasCreate_v2
 destroy=l.cublasLtDestroy if 'Lt' in soname else l.cublasDestroy_v2
 assert create(C.byref(h))==0 and h.value
 assert destroy(h)==0
""",
        tmp_path,
    )


def test_rtld_default_keeps_local_dependency_scope(shim, tmp_path):
    dependency = tmp_path / "dependency.c"
    dependency.write_text("int audit_local_value(void) {return 37;}")
    subprocess.run(
        ["cc", "-shared", "-fPIC", str(dependency), "-o", str(tmp_path / "dependency.so")], check=True
    )
    caller = tmp_path / "caller.c"
    caller.write_text("""#define _GNU_SOURCE
#include <dlfcn.h>
extern int audit_local_value(void);
int audit_local_lookup(void) {
 int (*fn)(void)=dlsym(RTLD_DEFAULT,"audit_local_value");
 return fn?fn():-1;
}
int audit_direct(void) {return audit_local_value();}
""")
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            str(caller),
            "-o",
            str(tmp_path / "caller.so"),
            "-L" + str(tmp_path),
            "-Wl,-rpath," + str(tmp_path),
            "-l:dependency.so",
            "-ldl",
        ],
        check=True,
    )
    run(
        shim,
        "import ctypes as C; assert C.CDLL('./caller.so', mode=C.RTLD_LOCAL).audit_local_lookup()==37",
        tmp_path,
    )


def test_virtual_blas_rejects_destroyed_and_unknown_state(shim, tmp_path):
    run(
        shim,
        """import ctypes as C
l=C.CDLL(None);h=C.c_void_p();v=C.c_int();stream=C.c_void_p()
assert l.cublasCreate_v2(C.byref(h))==0
assert l.cublasDestroy_v2(h)==0
for handle in [h,C.c_void_p(0x12345678)]:
 assert l.cublasDestroy_v2(handle)==7
 assert l.cublasSetStream_v2(handle,None)==7
 assert l.cublasSetWorkspace_v2(handle,None,C.c_size_t(0))==7
 assert l.cublasGetStream_v2(handle,C.byref(stream))==7
 for setter,getter in [('cublasSetPointerMode_v2','cublasGetPointerMode_v2'),('cublasSetMathMode','cublasGetMathMode'),('cublasSetAtomicsMode','cublasGetAtomicsMode')]:
  assert getattr(l,setter)(handle,1)==7
  assert getattr(l,getter)(handle,C.byref(v))==7
""",
        tmp_path,
    )


def test_lt_only_alias_lifecycle_is_serialized(shim, tmp_path):
    source = tmp_path / "vendor.c"
    source.write_text("""#include <stdlib.h>
#include <stdatomic.h>
#include <unistd.h>
#include <stddef.h>
static atomic_int active;
size_t cublasLtGetVersion(void) {return 130101;}
static int enter(void) {
 if(atomic_fetch_add(&active,1)) {atomic_fetch_sub(&active,1);return 1;}
 usleep(2000);return 0;
}
int cublasLtCreate(void **h) {
 if(enter()) return 1;
 *h=malloc(8);atomic_fetch_sub(&active,1);return *h?0:3;
}
int cublasLtDestroy(void *h) {
 if(enter()) return 1;
 free(h);atomic_fetch_sub(&active,1);return 0;
}
""")
    vendor = tmp_path / "vendor.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(vendor)], check=True)
    run(
        shim,
        """import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
l=C.CDLL(None); barrier=Barrier(8)
def worker(i):
 create,destroy=(l.cublasLtCreate,l.cublasLtDestroy) if i%2 else (l.cublasCreate_v2,l.cublasDestroy_v2)
 for _ in range(12):
  h=C.c_void_p();barrier.wait(timeout=10)
  assert create(C.byref(h))==0
  barrier.wait(timeout=10)
  assert destroy(h)==0
 return i
with ThreadPoolExecutor(max_workers=8) as pool: assert list(pool.map(worker,range(8)))==list(range(8))
""",
        tmp_path,
        METAOPS_CUBLASLT_LIBRARY=str(vendor),
        METAOPS_CUBLAS_LIBRARY="",
    )


def test_loader_architecture_abi(shim, tmp_path):
    run(
        shim,
        """import ctypes as C, platform
l=C.CDLL(None);p=C.c_void_p
l.dlvsym.argtypes=[p,C.c_char_p,C.c_char_p];l.dlvsym.restype=p
base=b'GLIBC_2.17' if platform.machine()=='aarch64' else b'GLIBC_2.2.5'
for name in [b'dlopen',b'dlsym']:
 old=l.dlvsym(None,name,base);new=l.dlvsym(None,name,b'GLIBC_2.34')
 assert old and new
 if name==b'dlopen':
  open_lib=C.CFUNCTYPE(p,C.c_char_p,C.c_int)(old)
  handle=open_lib(b'libcuda.so.1',2);assert handle
 else:
  lookup=C.CFUNCTYPE(p,p,C.c_char_p)(old)
  assert lookup(handle,b'cuInit')
  assert C.CFUNCTYPE(C.c_int,C.c_uint)(lookup(handle,b'cuInit'))(0)==0
  if platform.machine()=='x86_64':assert C.string_at(old,4)==bytes.fromhex('f30f1efa')
l.dlclose.argtypes=[p];assert l.dlclose(handle)==0
""",
        tmp_path,
    )


@pytest.mark.parametrize("profile", ["h20", "h100"])
def test_sm9_default_mode_is_not_vendor_gated(shim, tmp_path, profile):
    attributes = tmp_path / "sm9.txt"
    attributes.write_text("75 9\n76 0\n")
    run(
        shim,
        """import ctypes as C
l=C.CDLL(None);h=C.c_void_p();major=C.c_int()
assert l.cuDeviceGetAttribute(C.byref(major),75,0)==0 and major.value==9
for create,destroy in [(l.cublasCreate_v2,l.cublasDestroy_v2),(l.cublasLtCreate,l.cublasLtDestroy)]:
 assert create(C.byref(h))==0 and h.value
 assert destroy(h)==0
""",
        tmp_path,
        METAOPS_CUDA_PROFILE=profile,
        METAOPS_CUDA_DEVICE_ATTRIBUTES=str(attributes),
        METAOPS_CUBLAS_LIBRARY="",
        METAOPS_CUBLASLT_LIBRARY="",
        METAOPS_CUDNN_LIBRARY="",
    )
