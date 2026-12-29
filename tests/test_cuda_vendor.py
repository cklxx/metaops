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
