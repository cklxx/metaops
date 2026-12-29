"""Exercise the public CUDA/cuBLAS ABI and inspect backing bytes, independently of NVTX."""

import ctypes as C
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="ELF interposer")
HEADER = "metaops-workspace-v1 12090 9 0 78"
EX = "EX:64:32:16:0:0:14:14:14:64:16:64:68:0:0:-1:4096"
LT = "LT:64:32:16:0:0:14:14:14:64:16:64:68:0:0:0:4096"
P = C.c_void_p
CONV = "CONV:0:1:2:1:1:1:1:0:0:0:0:9:32:1:8:4:4:128:16:4:1:9:32:16:8:1:1:8:1:1:1:9:32:1:16:4:4:256:16:4:1"


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    from metaops.cuda_interposer import build_cuda_interposer

    return build_cuda_interposer(tmp_path_factory.mktemp("workspace-build"))


def check_in_child(shim, tmp_path, mode, lines, expected, header=HEADER):
    env = {k: v for k, v in os.environ.items() if not k.startswith("METAOPS_")}
    env.update(
        METAOPS_CUDA_API_LOG=str(tmp_path / "api.json"),
        METAOPS_CUDA_NVTX="0",
        METAOPS_CUDA_NUM_GPUS="2",
        METAOPS_CUDA_PROFILE="h20",
    )
    if lines:
        profile = tmp_path / "profile.tsv"
        profile.write_text("\n".join([header, *lines, ""]))
        env["METAOPS_CUDA_WORKSPACE_PROFILE"] = str(profile)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(shim), mode], env=env, check=True, timeout=30)
    stats = json.loads((tmp_path / "api.json").read_text())
    assert stats["api_counts"].get("cudaMemsetAsync", 0) == expected
    assert not stats["api_counts"].get("cudaStreamSynchronize")
    assert not stats["api_counts"].get("cudaLaunchKernel")


@pytest.mark.parametrize(
    "mode,lines,expected",
    [
        ("ex", [EX + " S 32 16 2"], 2),
        ("lt", [LT + " U 32 16 2"], 2),
        ("no_partition", [LT + " U 32 16 1"], 1),
        ("off", [], 0),
        ("off", [EX + " S 32 16 2", EX + " S 32 16 2"], 0),
        ("off", [EX + " S 32 16 2", "malformed"], 0),
        ("off", [EX + " S 32 16 2", "LT:1:2 U 1 1 1"], 0),
        ("off", [EX + " S 32 16 2", LT + " U 4294967296 1 1"], 0),
        ("off", [EX + " S 0 16 2"], 0),
        ("off", [EX + " S 32 16 1"], 0),
        ("off", [EX + " S 32 16 17"], 0),
        ("off", [EX + " S 1 1 2"], 0),
        ("off", [EX.replace("EX:64:", "EX:65:") + " S 32 16 2"], 0),
    ],
)
def test_workspace_initialization(shim, tmp_path, mode, lines, expected):
    check_in_child(shim, tmp_path, mode, lines, expected)


@pytest.mark.parametrize("device", ["12090 8 0 78", "12090 9 0 80", "13000 9 0 78"])
def test_incompatible_profile(shim, tmp_path, device):
    check_in_child(shim, tmp_path, "off", [EX + " S 32 16 2"], 0, header="metaops-workspace-v1 " + device)


@pytest.mark.parametrize(
    "mode,entry,expected",
    [
        ("conv", CONV + " W 48 0 0", 2),
        ("pointwise", CONV + " U 32 16 1", 2),
        ("conv_off", CONV.replace("9:32:1:8", "9:32:1:4") + " W 48 0 0", 0),
        ("conv_off", CONV + " W 0 0 0", 0),
        ("conv_off", CONV + " U 32 16 2", 0),
        ("conv_off", CONV + " W 48 2 0", 0),
        ("conv_off", "", 0),
    ],
)
def test_forward_workspace(shim, tmp_path, mode, entry, expected):
    check_in_child(shim, tmp_path, mode, [entry] if entry else [], expected)


def exercise_conv(lib, mode, a, b, c, w, stream, check):
    create = lib.cudnnBackendCreateDescriptor
    destroy = lib.cudnnBackendDestroyDescriptor

    def desc(kind):
        d = P()
        assert create(kind, C.byref(d)) == 0
        return d

    def set_attr(d, attr, kind, *values):
        elem = {0: P, 1: C.c_int32, 3: C.c_int64, 4: C.c_float, 6: P, 7: C.c_int32, 8: C.c_int32, 15: P}[kind]
        buf = (elem * len(values))(*values)
        assert lib.cudnnBackendSetAttribute(d, attr, kind, C.c_int64(len(values)), buf) == 0

    def tensor(uid, shape, stride):
        t = desc(17)
        for idx, kind, v in [
            (900, 3, [32]),
            (901, 1, [9]),
            (902, 3, shape),
            (903, 3, stride),
            (906, 3, [uid]),
        ]:
            set_attr(t, idx, kind, *v)
        return t

    h = P()
    assert lib.cudnnCreate(C.byref(h)) == 0 and lib.cudnnSetStream(h, stream) == 0
    x = tensor(1, [1, 8, 4, 4], [128, 16, 4, 1])
    wt = tensor(2, [16, 8, 1, 1], [8, 1, 1, 1])
    y = tensor(3, [1, 16, 4, 4], [256, 16, 4, 1])
    cv = desc(1)
    set_attr(cv, 100, 1, 0)
    set_attr(cv, 101, 7, 1)
    for idx in range(102, 106):
        v = int(idx < 104)
        set_attr(cv, idx, 3, v, v)
    set_attr(cv, 106, 3, 2)
    op = desc(10)
    set_attr(op, 700, 4, 1.0)
    set_attr(op, 701, 4, 0.0)
    for idx, v in enumerate((cv, wt, x, y)):
        set_attr(op, 702 + idx, 15, v)
    graph, heur, cfg, plan = [desc(k) for k in (15, 4, 3, 5)]
    set_attr(graph, 801, 15, op)
    set_attr(heur, 201, 15, graph)
    n = C.c_int64()
    for _ in range(2):
        assert lib.cudnnBackendGetAttribute(heur, 202, 15, C.c_int64(1), C.byref(n), C.byref(cfg)) == 0
        assert n.value == 1
    set_attr(plan, 401, 15, cfg)
    size = C.c_int64(-1)
    for _ in range(2):
        assert lib.cudnnBackendGetAttribute(plan, 402, 3, C.c_int64(1), C.byref(n), C.byref(size)) == 0
        assert size.value == 0
    for d in (x, wt, y, cv, op, graph, heur, cfg):
        assert destroy(d) == 0

    def execute(ptr=None, uids=(1, 3, 2), tensors=(a, c, b), operation=plan):
        pack = desc(16)
        set_attr(pack, 1000, 3, *uids)
        set_attr(pack, 1001, 6, *tensors)
        if ptr is not False:
            set_attr(pack, 1003, 6, ptr)
        assert lib.cudnnBackendExecute(h, operation, pack) == 0
        assert destroy(pack) == 0

    check(0)
    execute(False)
    execute(w)
    execute(c)
    execute(P(w.value + 1))
    execute(P(w.value + 4096))
    execute(uids=(1, 1, 3))
    execute(tensors=(a, None, b))
    execute(tensors=(P(a.value + 1), c, b))
    execute(operation=None)
    # A non-convolution plan keeps its external workspace size and never clears scratch.
    sdpa, graph, heur, cfg, other = [desc(k) for k in (41, 15, 4, 3, 5)]
    set_attr(graph, 801, 15, sdpa)
    set_attr(heur, 201, 15, graph)
    assert lib.cudnnBackendGetAttribute(heur, 202, 15, C.c_int64(1), C.byref(n), C.byref(cfg)) == 0
    set_attr(other, 401, 15, cfg)
    assert lib.cudnnBackendGetAttribute(other, 402, 3, C.c_int64(1), C.byref(n), C.byref(size)) == 0
    assert size.value == 256
    execute(operation=other)
    for d in (sdpa, graph, heur, cfg, other):
        assert destroy(d) == 0
    check(0)
    execute()
    check(0)  # caller buffers are untouched
    # The private handle holds the bound stream followed by the scratch pointer.
    fields = C.cast(h, C.POINTER(P))
    assert fields[0] == stream.value
    scratch = fields[1]
    if mode == "conv_off":
        assert not scratch
    else:
        assert scratch
        if mode == "conv":
            C.memset(scratch, 0x5A, 48)
            execute()
            assert fields[1] == scratch and C.string_at(scratch, 48) == bytes(48)
        else:
            C.memset(scratch, 0x5A, 4)
            execute()
            assert C.string_at(scratch, 4) == b"Z" * 4
    assert destroy(plan) == 0 and lib.cudnnDestroy(h) == 0


def exercise(path, mode):
    lib = C.CDLL(path)

    def alloc(size):
        p = P()
        assert lib.cudaMalloc(C.byref(p), C.c_size_t(size)) == 0 and p.value
        return p

    def opaque(name, *args):
        obj = P()
        assert getattr(lib, name)(C.byref(obj), *args) == 0 and obj.value
        return obj

    a, b, c, w = [alloc(4096) for _ in range(4)]
    stream = opaque("cudaStreamCreate")
    alpha, beta = C.byref(C.c_float(1.0)), C.byref(C.c_float(0.0))

    def reset():
        C.memset(w, 0x5A, 4096)

    def check(n):
        assert C.string_at(w, 4096) == bytes(n) + b"Z" * (4096 - n)

    reset()
    if mode in ("ex", "off"):
        h = opaque("cublasCreate_v2")
        other = opaque("cublasCreate_v2")

        def ex(handle=h, k=16, dt=14, operand=a):
            assert (
                lib.cublasGemmEx(
                    handle, 0, 0, 64, 32, k, alpha, operand, dt, 64, b, dt, 16, beta, c, 14, 64, 68, -1
                )
                == 0
            )

        def setbuf(ptr=w, cap=4096):
            assert lib.cublasSetWorkspace_v2(h, ptr, C.c_size_t(cap)) == 0

        setbuf()
        ex()
        check(16 if mode == "ex" else 0)
        reset()
        assert lib.cublasSetStream_v2(h, stream) == 0
        ex()
        setbuf()
        ex(other)
        ex(k=15)
        ex(dt=2)
        ex(operand=None)
        ex(operand=P(a.value + 3100))
        ex(operand=P(a.value + 1))
        ex(operand=P(0x10000))
        assert lib.cudaSetDevice(1) == 0
        ex()
        assert lib.cudaSetDevice(0) == 0
        check(0)
        for ptr, cap in [(None, 4096), (w, 8), (P(w.value + 1), 4096), (P(w.value + 256), 4096), (c, 4096)]:
            setbuf(ptr, cap)
            ex()
            check(0)
        # Allocator padding cannot satisfy the claimed capacity. Pinned host
        # memory and an operand overlapping just the tail are also ineligible.
        short = alloc(4095)
        host = opaque("cudaMallocHost", C.c_size_t(4096))
        for ptr in (short, host):
            C.memset(ptr, 0x5A, 32)
            setbuf(ptr)
            ex()
            assert C.string_at(ptr, 32) == b"Z" * 32
        assert lib.cudaFree(short) == lib.cudaFreeHost(host) == 0
        setbuf()
        ex(operand=P(w.value + 2048))
        check(0)
        ex()
        check(16 if mode == "ex" else 0)
        lib.cublasDestroy_v2(other)
        lib.cublasDestroy_v2(h)
    elif mode in ("lt", "no_partition"):
        handle = opaque("cublasLtCreate")
        desc = opaque("cublasLtMatmulDescCreate", 68, 0)

        def layout(r, n):
            return opaque("cublasLtMatrixLayoutCreate", 14, C.c_uint64(r), C.c_uint64(n), C.c_int64(r))

        la, lb, ld = layout(64, 16), layout(16, 32), layout(64, 32)
        pref = opaque("cublasLtMatmulPreferenceCreate")
        result = (C.c_uint64 * 12)()
        found = C.c_int(0)

        def choose():
            assert (
                lib.cublasLtMatmulAlgoGetHeuristic(
                    handle, desc, la, lb, ld, ld, pref, 1, result, C.byref(found)
                )
                == 0
            )
            assert found.value == 1

        def lt(algo=result, ptr=w, size=4096):
            assert (
                lib.cublasLtMatmul(
                    handle, desc, alpha, a, la, b, lb, beta, c, ld, c, ld, algo, ptr, C.c_size_t(size), stream
                )
                == 0
            )

        lt()
        choose()
        choose()
        check(0)
        lt(None)
        lt(algo=(C.c_uint64 * 12)())
        lt(ptr=None)
        lt(ptr=c)
        lt(size=8)
        check(0)
        lt()
        check(16 if mode == "lt" else 0)
        reset()
        if mode == "lt":
            choose()
            lt()
            check(16)
            reset()
        # A descriptor mutation invalidates the previous heuristic selection.
        trans = C.c_int(0)
        lib.cublasLtMatmulDescSetAttribute(desc, 3, C.byref(trans), C.c_size_t(4))
        lt()
        check(0)
        choose()
        batch = C.c_int(2)
        lib.cublasLtMatrixLayoutSetAttribute(la, 5, C.byref(batch), C.c_size_t(4))
        lt()
        check(0)
        for x in (la, lb, ld):
            lib.cublasLtMatrixLayoutDestroy(x)
        lib.cublasLtMatmulPreferenceDestroy(pref)
        lib.cublasLtMatmulDescDestroy(desc)
        lib.cublasLtDestroy(handle)
    elif mode in ("conv", "pointwise", "conv_off"):
        exercise_conv(lib, mode, a, b, c, w, stream, check)
    else:
        raise ValueError(mode)
    for ptr in (a, b, c, w):
        assert lib.cudaFree(ptr) == 0
    assert lib.cudaStreamDestroy(stream) == 0


if __name__ == "__main__":
    exercise(*sys.argv[1:])
