"""Exercise the Runtime and Driver exports on two threads for the NVTX test."""

import ctypes as C
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Dim3(C.Structure):
    _fields_ = [(name, C.c_uint) for name in ("x", "y", "z")]


def workload(barrier):
    runtime = C.CDLL("libcudart.so.12", use_errno=True)
    driver = C.CDLL("libcuda.so.1", use_errno=True)
    expected = []
    statuses = []
    # Scratch outputs are per-thread. Events and stream handles used here may be
    # NULL; allocated memory, modules and graphs have paired destruction calls.
    integer, wide, size = C.c_int(), C.c_uint64(), C.c_size_t()
    pointer, device_ptr, host_ptr = C.c_void_p(), C.c_void_p(), C.c_void_p()
    module, graph, graph_exec = C.c_void_p(), C.c_void_p(), C.c_void_p()
    text = C.c_char_p()
    scratch = C.create_string_buffer(4096)
    uint64 = C.c_uint64
    size_t = C.c_size_t
    ref = C.byref

    def call(name, *args, result=0):
        lib = runtime if name.startswith("cuda") else driver
        domain = "cuda_runtime" if name.startswith("cuda") else "cuda_driver"
        expected.append(f"{domain}:{name}")
        function = getattr(lib, name)
        if name in ("cudaGetErrorName", "cudaGetErrorString"):
            function.restype = C.c_char_p
        value = function(*args)
        assert value == result, (name, value, result)
        statuses.append(value)

    def callback(stream, error, data):
        call("cuCtxSynchronize")

    cb = C.CFUNCTYPE(None, C.c_void_p, C.c_int, C.c_void_p)(callback)
    barrier.wait()
    call("cudaGetDeviceCount", ref(integer))
    call("cudaSetDevice", 0)
    call("cudaGetDevice", ref(integer))
    call("cudaGetDeviceProperties", scratch, 0)
    call("cudaGetDeviceProperties_v2", scratch, 0)
    call("cudaDeviceGetAttribute", ref(integer), 75, 0)
    call("cudaDeviceGetPCIBusId", scratch, 64, 0)
    call("cudaDeviceCanAccessPeer", ref(integer), 0, 0)
    call("cudaDeviceEnablePeerAccess", 0, 0)
    call("cudaDeviceGetStreamPriorityRange", ref(integer), ref(integer))
    call("cudaDeviceGetDefaultMemPool", ref(pointer), 0)
    call("cudaDeviceSynchronize")
    call("cudaDriverGetVersion", ref(integer))
    call("cudaRuntimeGetVersion", ref(integer))
    call("cudaGetLastError")
    call("cudaPeekAtLastError")
    call("cudaGetErrorName", 0, result=b"cudaSuccess")
    call("cudaGetErrorString", 0, result=b"no error")
    call("cudaMalloc", ref(device_ptr), size_t(64))
    call("cudaFree", device_ptr)
    call("cudaMallocAsync", ref(device_ptr), size_t(64), None)
    call("cudaFreeAsync", device_ptr, None)
    call("cudaHostAlloc", ref(host_ptr), size_t(64), 0)
    call("cudaHostGetDevicePointer", ref(pointer), host_ptr, 0)
    assert pointer.value == host_ptr.value
    call("cudaFreeHost", host_ptr)
    call("cudaMallocHost", ref(host_ptr), size_t(64))
    call("cudaHostRegister", host_ptr, size_t(64), 0)
    call("cudaHostUnregister", host_ptr)
    call("cudaFreeHost", host_ptr)
    call("cudaMemGetInfo", ref(size), ref(size))
    call("cudaMemcpy", scratch, scratch, size_t(0), 1)
    call("cudaMemcpyAsync", scratch, scratch, size_t(0), 1, None)
    call("cudaMemcpyPeerAsync", scratch, 0, scratch, 0, size_t(0), None)
    call("cudaMemcpyToSymbol", None, scratch, size_t(0), size_t(0), 1)
    call("cudaMemset", scratch, 0, size_t(16))
    call("cudaMemsetAsync", scratch, 0, size_t(16), None)
    call("cudaPointerGetAttributes", scratch, None)
    call("cudaMemPoolGetAttribute", None, 0, ref(wide))
    call("cudaMemPoolSetAttribute", None, 0, ref(wide))
    call("cudaMemPoolSetAccess", None, None, size_t(0))
    call("cudaMemPoolTrimTo", None, size_t(0))
    call("cudaIpcGetMemHandle", scratch, None)
    call("cudaIpcOpenMemHandle", ref(pointer), scratch, 0)
    call("cudaIpcCloseMemHandle", pointer)
    call("cudaIpcGetEventHandle", scratch, None)
    call("cudaIpcOpenEventHandle", ref(pointer), scratch)
    call("cudaEventDestroy", pointer)
    for name, args in (
        ("cudaStreamCreate", ()),
        ("cudaStreamCreateWithFlags", (0,)),
        ("cudaStreamCreateWithPriority", (0, 0)),
    ):
        call(name, ref(pointer), *args)
        call("cudaStreamDestroy", pointer)
    call("cudaStreamSynchronize", None)
    call("cudaStreamQuery", None)
    call("cudaStreamWaitEvent", None, None, 0, result=400)
    call("cudaStreamAddCallback", None, cb, None, 0)
    call("cudaEventCreate", ref(pointer))
    call("cudaEventRecord", pointer, None)
    call("cudaEventRecordWithFlags", pointer, None, 0)
    call("cudaEventSynchronize", pointer)
    call("cudaEventQuery", pointer)
    call("cudaEventElapsedTime", ref(C.c_float()), pointer, pointer)
    call("cudaEventDestroy", pointer)
    call("cudaEventCreateWithFlags", ref(pointer), 2)
    call("cudaEventDestroy", pointer)
    call("cudaStreamBeginCapture", None, 0)
    call("cudaStreamIsCapturing", None, ref(integer))
    call("cudaStreamGetCaptureInfo_v2", None, ref(integer), ref(wide), ref(pointer), ref(pointer), ref(size))
    call("cudaStreamGetCaptureInfo", None, ref(integer), ref(wide), ref(pointer), ref(pointer), ref(size))
    call("cudaThreadExchangeStreamCaptureMode", ref(integer))
    call("cudaStreamEndCapture", None, ref(graph))
    call("cudaGraphInstantiateWithFlags", ref(graph_exec), graph, uint64(0))
    call("cudaGraphLaunch", graph_exec, None)
    call("cudaGraphGetNodes", graph, None, ref(size))
    call("cudaGraphNodeGetDependencies", None, None, ref(size))
    call("cudaGraphDebugDotPrint", graph, b"unused.dot", 0)
    call("cudaGraphExecDestroy", graph_exec)
    call("cudaGraphDestroy", graph)
    call("cudaLaunchKernel", None, Dim3(1, 1, 1), Dim3(1, 1, 1), None, size_t(0), None)
    call("cudaLaunchKernelExC", None, None, None)
    call("cudaFuncGetAttributes", scratch, None)
    call("cudaFuncSetAttribute", None, 0, 0)
    call("cudaGetSymbolAddress", ref(pointer), None)
    call("cudaOccupancyMaxActiveBlocksPerMultiprocessor", ref(integer), None, 32, size_t(0))
    call("cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", ref(integer), None, 32, size_t(0), 0)

    call("cuInit", 0)
    call("cuDriverGetVersion", ref(integer))
    call("cuGetExportTable", ref(pointer), scratch, result=801)
    call("cuDeviceGetCount", ref(integer))
    call("cuDeviceGet", ref(integer), 0)
    call("cuDeviceGetName", scratch, 64, 0)
    call("cuDeviceGetUuid", scratch, 0)
    call("cuDeviceGetUuid_v2", scratch, 0)
    call("cuDeviceGetAttribute", ref(integer), 75, 0)
    call("cuDeviceTotalMem_v2", ref(size), 0)
    call("cuDevicePrimaryCtxRetain", ref(pointer), 0)
    call("cuDevicePrimaryCtxRelease", 0)
    call("cuDevicePrimaryCtxRelease_v2", 0)
    call("cuDevicePrimaryCtxGetState", 0, ref(integer), ref(integer))
    call("cuCtxGetCurrent", ref(pointer))
    call("cuCtxGetFlags", ref(integer))
    call("cuStreamGetCtx", None, ref(pointer))
    call("cuCtxSetCurrent", pointer)
    call("cuCtxGetDevice", ref(integer))
    call("cuCtxSetLimit", 1, size_t(2 << 20))
    call("cuCtxGetLimit", ref(size), 1)
    assert size.value == 2 << 20
    call("cuCtxSynchronize")
    call("cuGetErrorString", 0, ref(text))
    call("cuGetErrorName", 0, ref(text))
    call("cuMemAlloc_v2", ref(wide), size_t(64))
    call("cuMemGetAddressRange_v2", ref(C.c_uint64()), ref(size), wide)
    call("cuPointerSetAttribute", ref(C.c_uint(1)), 6, wide)
    call("cuPointerGetAttribute", ref(integer), 6, wide)
    assert integer.value == 1
    call("cuMemFree_v2", wide)
    call("cuMemGetInfo_v2", ref(size), ref(size))
    call("cuMemAddressReserve", ref(wide), size_t(64), size_t(0), uint64(0), uint64(0))
    call("cuMemAddressFree", wide, size_t(64))
    call("cuMemCreate", ref(wide), size_t(64), None, uint64(0))
    call("cuMemMap", uint64(0), size_t(64), size_t(0), wide, uint64(0))
    call("cuMemUnmap", uint64(0), size_t(64))
    call("cuMemRelease", wide)
    call("cuMemRetainAllocationHandle", ref(wide), None)
    call("cuMemSetAccess", uint64(0), size_t(0), None, size_t(0))
    call("cuMemGetAllocationGranularity", ref(size), None, 0)
    call("cuModuleLoad", ref(module), b"unused.ptx")
    call("cuModuleUnload", module)
    call("cuModuleLoadData", ref(module), None)
    call("cuModuleUnload", module)
    call("cuModuleLoadDataEx", ref(module), None, 0, None, None)
    call("cuModuleGetFunction", ref(pointer), module, b"capture_test")
    call("cuFuncGetAttribute", ref(integer), 0, pointer)
    call("cuFuncSetAttribute", pointer, 0, 0)
    call("cuFuncSetCacheConfig", pointer, 0)
    call("cuOccupancyMaxActiveBlocksPerMultiprocessor", ref(integer), pointer, 32, size_t(0))
    call("cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", ref(integer), pointer, 32, size_t(0), 0)
    call("cuLaunchKernel", pointer, 1, 1, 1, 1, 1, 1, 0, None, None, None)
    call("cuLaunchCooperativeKernel", pointer, 1, 1, 1, 1, 1, 1, 0, None, None)
    call("cuLaunchKernelEx", None, pointer, None, None)
    call("cuModuleUnload", module)
    call("cuTensorMapEncodeTiled", scratch, 0, 0, None, None, None, None, None, 0, 0, 0, 0)
    call("cuTensorMapEncodeIm2col", scratch, 0, 0, None, None, None, None, None, 0, 0, None, 0, 0, 0, 0)
    call("cuTensorMapReplaceAddress", scratch, None)

    # Each resolver is invoked, followed by the returned public Driver wrapper.
    for resolver, args in (
        ("cuGetProcAddress", (12000, uint64(0))),
        ("cuGetProcAddress_v2", (12000, uint64(0), ref(integer))),
        ("cudaGetDriverEntryPoint", (uint64(0), ref(integer))),
        ("cudaGetDriverEntryPointByVersion", (12000, uint64(0), ref(integer))),
    ):
        call(resolver, b"cuCtxSynchronize", ref(pointer), *args)
        expected.append("cuda_driver:cuCtxSynchronize")
        assert C.CFUNCTYPE(C.c_int)(pointer.value)() == 0
    # Repeated and failed entries must be present, without deduplication.
    call("cudaMalloc", None, size_t(64), result=1)
    call("cudaMallocAsync", None, size_t(64), None, result=1)
    call("cuFuncGetAttribute", None, 0, None, result=1)
    for _ in range(2):
        call("cudaPeekAtLastError")
        call("cuCtxSynchronize")
    # New optional backend exports must also carry entry/return ranges. Invalid
    # arguments exercise their public boundary without requiring a vendor binary.
    source = (Path(__file__).parents[1] / "src/metaops/csrc/metaops_vendor_driver.h").read_text()
    extensions = re.findall(r"^METAOPS_API\([^,]+,\s*(\w+)", source, re.MULTILINE)
    invalid = {
        "cuKernelGetFunction",
        "cuKernelGetLibrary",
        "cuLibraryLoadData",
        "cuModuleGetGlobal_v2",
        "cuCtxGetLimit",
        "cuEventCreate",
        "cuStreamCreate",
        "cuMemHostAlloc",
        "cuMemFreeHost",
        "cuMemHostGetDevicePointer_v2",
    }
    for name in extensions:
        if name in ("cuCtxPopCurrent", "cuCtxPopCurrent_v2", "cuCtxPushCurrent", "cuCtxPushCurrent_v2"):
            call(name, None, result=201)
        elif name == "cuLibraryGetKernel":
            call(name, ref(pointer), None, b"synthetic")
        elif name == "cuKernelGetAttribute":
            call(name, ref(integer), 0, None, 0)
        elif name == "cuModuleLoadFatBinary":
            call(name, ref(pointer), None)
            call("cuModuleUnload", pointer)
        elif name in (
            "cuEventDestroy_v2",
            "cuEventQuery",
            "cuEventRecord",
            "cuEventSynchronize",
            "cuStreamDestroy_v2",
            "cuStreamWaitEvent",
        ):
            call(name, *([None] * 8), result=400)
        elif name in ("cuStreamSynchronize", "cuMemcpyDtoH_v2", "cuMemcpyHtoD_v2"):
            call(name, *([None] * 8))
        elif name == "cuCtxSetLimit":
            call(name, 1, size_t(0), result=1)
        elif name in invalid:
            call(name, *([None] * 8), result=1)
        elif name in ("cuLibraryUnload", "cuKernelSetAttribute", "cuMemsetD8Async"):
            call(name, *([None] * 8))
        else:
            call(name, *([None] * 8), result=801)
    return {
        "tid": threading.get_native_id(),
        "expected": expected,
        "invalid_returns": statuses.count(1),
        "unsupported_returns": statuses.count(801),
    }


if __name__ == "__main__":
    barrier = threading.Barrier(2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker = pool.submit(workload, barrier)
        print(json.dumps({"threads": [workload(barrier), worker.result()]}))
