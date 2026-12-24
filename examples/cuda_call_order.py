"""Actual two-thread CUDA calls through LD_PRELOAD; needs neither torch nor GPU.

LD_PRELOAD=... python cuda_call_order.py
The Mock library writes metaops-cuda-calls-*.jsonl automatically.
Prints independently expected per-thread sequences for the experiment runner.
"""

import ctypes as C
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

lib = C.CDLL("libcudart.so.12")
driver = C.CDLL("libcuda.so.1")
expected = {"main": [], "execute": []}
tids = {"main": threading.get_native_id()}


def call(role, name, *args):
    domain = "cuda_runtime" if name.startswith("cuda") else "cuda_driver"
    expected[role].append(f"{domain}:{name}")
    assert getattr(lib if domain == "cuda_runtime" else driver, name)(*args) == 0, name


count = C.c_int()
call("main", "cuInit", 0)
call("main", "cudaGetDeviceCount", C.byref(count))
call("main", "cudaGetDevice", C.byref(count))
call("main", "cudaPeekAtLastError")
call("main", "cuDriverGetVersion", C.byref(count))
event = C.c_void_p()
call("main", "cudaEventCreate", C.byref(event))
call("main", "cudaEventDestroy", event)


def execute():
    tids["execute"] = threading.get_native_id()
    if hasattr(lib, "metaops_cuda_call_log_set_thread_role"):
        assert lib.metaops_cuda_call_log_set_thread_role(b"execute") == 0
    stream, ptr, event, fn = (C.c_void_p() for _ in range(4))
    call("execute", "cudaStreamCreateWithFlags", C.byref(stream), 1)
    call("execute", "cudaMallocAsync", C.byref(ptr), C.c_size_t(64), stream)
    call("execute", "cudaEventCreateWithFlags", C.byref(event), 2)
    call("execute", "cudaEventRecordWithFlags", event, stream, 0)
    call("execute", "cudaStreamWaitEvent", stream, event, 0)
    call("execute", "cuCtxSetCurrent", None)
    call("execute", "cuLaunchKernel", None, 1, 1, 1, 1, 1, 1, 0, stream, None, None)
    # Exercise a Driver function pointer, not only direct shared-library calls.
    call("execute", "cuGetProcAddress", b"cuCtxSynchronize", C.byref(fn), 12000, C.c_uint64(0))
    expected["execute"].append("cuda_driver:cuCtxSynchronize")
    assert C.CFUNCTYPE(C.c_int)(fn.value)() == 0
    call("execute", "cudaEventRecordWithFlags", event, stream, 0)
    call("execute", "cudaFreeAsync", ptr, stream)
    call("execute", "cudaEventDestroy", event)
    call("execute", "cudaStreamDestroy", stream)


with ThreadPoolExecutor(max_workers=1) as pool:
    pool.submit(execute).result()
call("main", "cudaDeviceSynchronize")
call("main", "cuCtxSynchronize")
print(json.dumps({"pid": os.getpid(), "tids": tids, "expected": expected}))
