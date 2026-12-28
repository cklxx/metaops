"""Exercise host semantic execution through the public CUDA launch ABI."""

import ctypes as C
import os
import subprocess
import sys
from pathlib import Path

import pytest

from metaops.cuda_interposer import build_cuda_interposer

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ELF CUDA shim")


class Dim3(C.Structure):
    _fields_ = [(x, C.c_uint) for x in ("x", "y", "z")]


def test_long_kernel_name_and_bounded_arange(tmp_path, monkeypatch):
    monkeypatch.setenv("METAOPS_CUDA_CONTROL_KERNELS", "1")
    so = build_cuda_interposer(tmp_path)
    # Each shim owns an allocation registry. Isolate ELF symbol resolution from
    # other copies loaded by tests in this pytest process, as real preload use is.
    subprocess.run([sys.executable, str(Path(__file__)), str(so)], env=dict(os.environ), check=True)


def check_arange(so):
    lib = C.CDLL(str(so))
    lib.cudaLaunchKernel.argtypes = [C.c_void_p, Dim3, Dim3, C.POINTER(C.c_void_p), C.c_size_t, C.c_void_p]
    lib.__cudaRegisterFunction.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_char_p,
        C.c_char_p,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
    ]
    key = C.c_int()
    # Type-identifying suffix lies beyond the old 192-byte truncation boundary.
    name = (
        b"_ZN50_GLOBAL__N__2fa45684_17_RangeFactories_cu_38772b0829elementwise_kernel_with_indexIi"
        b"ZZZN2at6native15arange_cuda_outERKN3c106ScalarES6_S6_RNS1_6TensorEENKUlvE_clEvENKUlvE2_clEvEUllE_"
        b"EEvT_T0_PN15function_traitsISD_E11result_typeE"
    )
    lib.__cudaRegisterFunction(None, C.byref(key), name, name, 0, None, None, None, None, None)
    ptr = C.c_void_p()
    assert lib.cudaMalloc(C.byref(ptr), C.c_size_t(64)) == 0
    try:
        n = C.c_int(8)
        capture = (C.c_int64 * 2)(17, -3)
        args = (C.c_void_p * 3)(C.addressof(n), C.addressof(capture), C.addressof(ptr))
        assert lib.cudaLaunchKernel(C.byref(key), Dim3(1, 1, 1), Dim3(64, 1, 1), args, 0, None) == 0
        values = (C.c_int64 * 8)()
        assert lib.cudaMemcpy(values, ptr, C.c_size_t(64), 2) == 0
        assert list(values) == [17 - 3 * i for i in range(8)]
        # A lookalike with an incompatible parameter list must stay timing-only.
        other = C.c_int()
        lib.__cudaRegisterFunction(None, C.byref(other), name, name + b"X", 0, None, None, None, None, None)
        capture[0] = 100
        assert lib.cudaLaunchKernel(C.byref(other), Dim3(1, 1, 1), Dim3(64, 1, 1), args, 0, None) == 0
        for slot in range(3):
            missing = (C.c_void_p * 3)(*args)
            missing[slot] = None
            assert lib.cudaLaunchKernel(C.byref(key), Dim3(1, 1, 1), Dim3(64, 1, 1), missing, 0, None) == 0
        # Out-of-bounds span must be declined before any writes.
        # cudaMalloc rounds the backing allocation to a 512-byte block.
        n.value = 65536
        capture[0] = 100
        assert lib.cudaLaunchKernel(C.byref(key), Dim3(1, 1, 1), Dim3(64, 1, 1), args, 0, None) == 0
        assert lib.cudaMemcpy(values, ptr, C.c_size_t(64), 2) == 0
        assert list(values) == [17 - 3 * i for i in range(8)]
    finally:
        lib.cudaFree(ptr)


if __name__ == "__main__":
    check_arange(sys.argv[1])
