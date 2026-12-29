"""Check workspace planning through the public CUDA and library APIs on CPU."""

import ctypes as C
import math
import os
import subprocess
import sys
import textwrap

import pytest

from metaops.cuda_interposer import build_cuda_interposer, get_cuda_interposer_stats

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="ELF interposer")
P = C.c_void_p
REF = C.byref
SIZE = C.c_size_t
TILES = {15: (64, 64), 17: (64, 128), 18: (128, 64), 20: (128, 128), 23: (128, 256), 24: (256, 128)}


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return C.CDLL(str(build_cuda_interposer(tmp_path_factory.mktemp("build"))))


def opaque(fn, *args):
    ptr = P()
    assert fn(REF(ptr), *args) == 0 and ptr.value
    return ptr


@pytest.fixture
def buffers(lib):
    before = get_cuda_interposer_stats(lib._name).virtual_live_bytes
    tensors = [opaque(lib.cudaMalloc, SIZE(2**21)) for _ in range(4)]
    yield tensors
    for ptr in tensors:
        assert lib.cudaFree(ptr) == 0
    assert get_cuda_interposer_stats(lib._name).virtual_live_bytes == before


def reset(ptr):
    C.memset(ptr, 0x5A, 4096)


def check(ptr, n):
    assert C.string_at(ptr, 4096) == bytes(n) + b"Z" * (4096 - n)


def gemm(lib, h, tensors, m, n, k, *, dt=14, trans=0, algo=-1):
    a, b, c, _ = tensors
    alpha, beta = C.c_float(1), C.c_float(0)
    assert (
        lib.cublasGemmEx(
            h,
            trans,
            0,
            m,
            n,
            k,
            REF(alpha),
            a,
            dt,
            k if trans else m,
            b,
            dt,
            k,
            REF(beta),
            c,
            dt,
            m,
            68,
            algo,
        )
        == 0
    )


@pytest.mark.parametrize(
    "m,n,k,extent",
    [
        (64, 64, 32, 0),  # short K: no split
        (64, 64, 1024, 4),
        (65, 64, 1024, 8),
        (67, 71, 1024, 16),
        (256, 256, 1024, 64),
        (512, 512, 1024, 0),  # enough independent output tiles
    ],
)
@pytest.mark.parametrize("dt,trans", [(14, 0), (2, 1)])
def test_gemm_selection(lib, buffers, m, n, k, extent, dt, trans):
    h = opaque(lib.cublasCreate_v2)
    w = buffers[-1]
    reset(w)
    assert lib.cublasSetWorkspace_v2(h, w, SIZE(4096)) == 0
    gemm(lib, h, buffers, m, n, k, dt=dt, trans=trans)
    check(w, extent)
    assert lib.cublasDestroy_v2(h) == 0


def test_gemm_rebinding_and_invalid_buffers(lib, buffers):
    h = opaque(lib.cublasCreate_v2)
    a, b, c, w = buffers
    stream = opaque(lib.cudaStreamCreate)
    short = opaque(lib.cudaMalloc, SIZE(4095))
    host = opaque(lib.cudaMallocHost, SIZE(4096))
    reset(w)

    def bind(ptr=w, cap=4096):
        assert lib.cublasSetWorkspace_v2(h, ptr, SIZE(cap)) == 0

    def run(operand=a, **kw):
        gemm(lib, h, (operand, b, c, w), 64, 64, 1024, **kw)

    bind()
    assert lib.cublasSetStream_v2(h, stream) == 0
    run()
    bind()
    run(None)
    run(P(a.value + (2**21) - 512))
    run(P(w.value + 256))
    run(P(a.value + 1))
    run(dt=100)
    run(algo=17)
    assert lib.cudaSetDevice(1) == 0
    run()
    assert lib.cudaSetDevice(0) == 0
    check(w, 0)
    for ptr, cap in [(None, 4096), (w, 3), (P(w.value + 1), 4096), (c, 4096), (short, 4096), (host, 4096)]:
        if ptr:
            C.memset(ptr, 0x5A, 32)
        bind(ptr, cap)
        run()
        if ptr:
            assert C.string_at(ptr, 32) == b"Z" * 32
    bind()
    run()
    check(w, 4)
    assert lib.cudaFree(short) == lib.cudaFreeHost(host) == 0
    assert lib.cublasDestroy_v2(h) == lib.cudaStreamDestroy(stream) == 0


@pytest.fixture
def lt(lib, buffers, request):
    h = opaque(lib.cublasLtCreate)
    desc = opaque(lib.cublasLtMatmulDescCreate, 68, 0)
    pref = opaque(lib.cublasLtMatmulPreferenceCreate)
    layouts = []
    m, n, k = getattr(request, "param", (137, 99, 1024))
    for rows, cols in [(m, k), (k, n), (m, n)]:
        layouts.append(opaque(lib.cublasLtMatrixLayoutCreate, 14, SIZE(rows), SIZE(cols), C.c_int64(rows)))
    la, lb, ld = layouts
    a, b, c, w = buffers

    def select(budget, mask):
        for attr, obj in [(1, C.c_uint64(budget)), (3, C.c_uint(mask))]:
            assert lib.cublasLtMatmulPreferenceSetAttribute(pref, attr, REF(obj), SIZE(C.sizeof(obj))) == 0
        result = (C.c_uint64 * 12)()
        count = C.c_int()
        assert lib.cublasLtMatmulAlgoGetHeuristic(h, desc, la, lb, ld, ld, pref, 1, result, REF(count)) == 0
        assert count.value == 1
        # The algorithm is copyable. Workspace size follows it at offset 64.
        return (C.c_uint64 * 8).from_buffer_copy(result), result[8]

    def run(algo, capacity=4096):
        reset(w)
        alpha, beta = C.c_float(1), C.c_float(0)
        assert (
            lib.cublasLtMatmul(
                h, desc, REF(alpha), a, la, b, lb, REF(beta), c, ld, c, ld, algo, w, SIZE(capacity), None
            )
            == 0
        )

    yield select, run, la
    for layout in layouts:
        assert lib.cublasLtMatrixLayoutDestroy(layout) == 0
    assert lib.cublasLtMatmulDescDestroy(desc) == lib.cublasLtMatmulPreferenceDestroy(pref) == 0
    assert lib.cublasLtDestroy(h) == 0


def read_plan(lib, algo):
    values = []
    for attr in (1, 2, 3):
        val = C.c_uint()
        written = SIZE()
        assert lib.cublasLtMatmulAlgoConfigGetAttribute(algo, attr, REF(val), SIZE(4), REF(written)) == 0
        assert written.value == 4
        values.append(val.value)
    return values


@pytest.mark.parametrize(
    "budget,mask,scheme", [(0, 7, 0), (4096, 7, 1), (4096, 6, 0), (2**20, 7, 4), (2**20, 2, 2), (2**20, 1, 1)]
)
def test_lt_planning(lib, buffers, lt, budget, mask, scheme):
    select, run, _ = lt
    algo, required = select(budget, mask)
    tile, split, reduction = read_plan(lib, algo)
    assert reduction == scheme
    assert (split > 1) == bool(scheme)
    assert required <= budget
    tm, tn = TILES[tile]
    if scheme == 1:
        assert required == 4 * math.ceil(137 / tm) * math.ceil(99 / tn)
    elif scheme:
        assert required == 137 * 99 * split * (2 if scheme == 4 else 4)
    else:
        assert required == 0
    run(algo, budget)
    check(buffers[-1], required if scheme == 1 else 0)


@pytest.mark.parametrize("lt", [(640, 640, 1536)], indirect=True)
def test_scratch_capacity_does_not_force_parallel_reduction(lib, buffers, lt):
    # 100 output tiles on 78 SMs. Three partitions issue in four waves.
    # Two independent matrices fit, but do not exclude the in-place plan.
    select, run, _ = lt
    plane = 640 * 640 * 2
    for budget in (4096, 2 * plane):
        algo, size = select(budget, 7)
        assert read_plan(lib, algo) == [15, 3, 1]
        assert size == 100 * 4
        run(algo, budget)
        check(buffers[-1], size)

    algo, size = select(2 * plane, 4)
    assert read_plan(lib, algo) == [15, 2, 4]
    assert size == 2 * plane
    run(algo, size)
    check(buffers[-1], 0)

    # GemmEx and Lt share the planner, including the tensor-op default.
    h = opaque(lib.cublasCreate_v2)
    assert lib.cublasSetWorkspace_v2(h, buffers[-1], SIZE(2 * plane)) == 0
    gemm(lib, h, buffers, 640, 640, 1536, trans=1, algo=99)
    check(buffers[-1], 400)
    assert lib.cublasDestroy_v2(h) == 0


@pytest.mark.parametrize("lt", [(3072, 3072, 512)], indirect=True)
def test_tile_selection_precedes_split_search(lib, lt):
    # A fully occupied grid can reuse larger panels even without scratch.
    select, _, _ = lt
    algo, required = select(0, 7)
    assert read_plan(lib, algo) == [23, 1, 0]
    assert required == 0


def test_lt_explicit_tile_and_reduction(lib, buffers, lt):
    select, run, la = lt
    algo, _ = select(4096, 7)
    w = buffers[-1]

    def configure(tile, split, reduction):
        for attr, value in enumerate((tile, split, reduction), 1):
            assert lib.cublasLtMatmulAlgoConfigSetAttribute(algo, attr, REF(C.c_uint(value)), SIZE(4)) == 0

    for tile, (tm, tn) in TILES.items():
        configure(tile, 3, 1)
        run(algo)
        check(w, 4 * math.ceil(137 / tm) * math.ceil(99 / tn))
    for split, scheme in [(1, 0), (3, 2), (3, 4), (1025, 1)]:
        configure(15, split, scheme)
        run(algo)
        check(w, 0)
    configure(15, 3, 1)
    run(algo, 23)
    check(w, 0)
    run((C.c_uint64 * 8)())
    check(w, 0)
    run(None)  # implicit heuristic using the supplied workspace
    check(w, 24)
    assert lib.cublasLtMatrixLayoutSetAttribute(la, 5, REF(C.c_int(2)), SIZE(4)) == 0
    run(algo)
    check(w, 0)


@pytest.mark.parametrize(
    "channels,spatial,kernel,stride,pad,extent",
    [
        (8, (4, 4), 1, 1, 0, 0),
        (512, (4, 4), 1, 1, 0, 4),
        (64, (13, 13), 3, 1, 0, 8),
        (64, (19, 19), 3, 2, 1, 8),
        # One channel tile cannot split, even with 27 filter positions.
        (32, (5, 6, 9), 3, 1, 0, 0),
        (64, (5, 6, 9), 3, 1, 0, 8),
    ],
)
def test_forward_convolution(lib, buffers, channels, spatial, kernel, stride, pad, extent):
    rank = len(spatial)
    a, b, c, w = buffers
    stream = opaque(lib.cudaStreamCreate)
    reset(w)
    x_shape = [1, channels, *spatial]
    w_shape = [16, channels, *([kernel] * rank)]
    y_shape = [1, 16, *((v + 2 * pad - kernel) // stride + 1 for v in spatial)]

    def strides(dims):
        return [math.prod(dims[i + 1 :]) for i in range(len(dims))]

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
    x = tensor(1, x_shape, strides(x_shape))
    wt = tensor(2, w_shape, strides(w_shape))
    y = tensor(3, y_shape, strides(y_shape))
    cv = desc(1)
    set_attr(cv, 100, 1, 0)
    set_attr(cv, 101, 7, 1)
    for idx, v in enumerate((1, stride, pad, pad), start=102):
        set_attr(cv, idx, 3, *([v] * rank))
    set_attr(cv, 106, 3, rank)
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
    check(w, 0)
    execute()
    check(w, 0)
    fields = C.cast(h, C.POINTER(P))
    assert fields[0] == stream.value
    if extent:
        scratch = fields[1]
        assert scratch and fields[2] == extent
        C.memset(scratch, 0x5A, extent)
        execute()
        assert fields[1] == scratch and C.string_at(scratch, extent) == bytes(extent)
    else:
        assert not fields[1]
    assert destroy(plan) == 0 and lib.cudnnDestroy(h) == 0
    assert lib.cudaStreamDestroy(stream) == 0


@pytest.mark.parametrize(
    "attributes,expected",
    [
        ("97 20000", 15),  # too little shared memory per block
        ("12 4096", 15),  # register file per block cannot hold accumulators
        ("1 64", 15),  # every supported virtual tile uses at least 128 threads
        ("81 20000", 15),  # per-SM limit, even if a block could otherwise fit
        ("82 4096", 15),
        ("39 64", 15),
        ("106 0", 15),
        ("81 -1", 15),  # invalid signed attributes must not wrap to unsigned
        ("97 24576\n12 8192\n1 128", 0),  # smallest tile fits exactly
    ],
)
def test_heuristic_respects_resource_limits(lib, tmp_path, attributes, expected):
    snapshot = tmp_path / "attributes.txt"
    snapshot.write_text(attributes + "\n")
    env = os.environ.copy()
    env["METAOPS_CUDA_DEVICE_ATTRIBUTES"] = str(snapshot)
    script = textwrap.dedent(
        """
        import ctypes as C, sys
        lib=C.CDLL(sys.argv[1]); P=C.c_void_p; ref=C.byref; size=C.c_size_t
        def create(fn,*args):
            p=P(); assert getattr(lib,fn)(ref(p),*args)==0; return p
        h=create('cublasLtCreate')
        d=create('cublasLtMatmulDescCreate',68,0)
        a=create('cublasLtMatrixLayoutCreate',14,size(137),size(1024),C.c_int64(137))
        b=create('cublasLtMatrixLayoutCreate',14,size(1024),size(99),C.c_int64(1024))
        y=create('cublasLtMatrixLayoutCreate',14,size(137),size(99),C.c_int64(137))
        result=(C.c_uint64*12)(); count=C.c_int(123)
        rc=lib.cublasLtMatmulAlgoGetHeuristic(h,d,a,b,y,y,None,1,result,ref(count))
        assert rc==int(sys.argv[2]), (rc,count.value)
        assert count.value==(1 if rc==0 else 0), count.value
        for x in (a,b,y): assert lib.cublasLtMatrixLayoutDestroy(x)==0
        assert lib.cublasLtMatmulDescDestroy(d)==0
        assert lib.cublasLtDestroy(h)==0
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, lib._name, str(expected)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_heuristic_failure_does_not_return_candidate(lib):
    result = (C.c_uint64 * 12)()
    count = C.c_int(99)
    query = lib.cublasLtMatmulAlgoGetHeuristic
    for requested, output, returned in [(0, result, REF(count)), (1, None, REF(count)), (1, result, None)]:
        assert query(None, None, None, None, None, None, None, requested, output, returned) == 7
        if returned is not None:
            assert count.value == 0
    count.value = 99
    assert query(None, None, None, None, None, None, None, 1, result, REF(count)) == 15
    assert count.value == 0


@pytest.mark.parametrize("variant", ["batch", "row_major", "fp8", "mixed", "extended"])
def test_heuristic_unmodeled_geometry_allows_framework_fallback(lib, buffers, variant):
    h = opaque(lib.cublasLtCreate)
    desc = opaque(lib.cublasLtMatmulDescCreate, 68, 0)
    types = [28, 28, 14] if variant == "fp8" else [2, 2, 0] if variant == "mixed" else [14] * 3
    layouts = [
        opaque(lib.cublasLtMatrixLayoutCreate, dt, SIZE(r), SIZE(c), C.c_int64(r))
        for dt, (r, c) in zip(types, [(137, 1024), (1024, 99), (137, 99)], strict=True)
    ]
    if variant in {"batch", "row_major"}:
        for layout in layouts:
            attr, value = (5, 2) if variant == "batch" else (1, 1)
            assert lib.cublasLtMatrixLayoutSetAttribute(layout, attr, REF(C.c_int(value)), SIZE(4)) == 0
    if variant == "extended":
        assert lib.cublasLtMatmulDescSetAttribute(desc, 2, REF(C.c_int(1)), SIZE(4)) == 0
    result = (C.c_uint64 * 12)(*([0x5A] * 12))
    count = C.c_int(99)
    a, b, y = layouts
    assert lib.cublasLtMatmulAlgoGetHeuristic(h, desc, a, b, y, y, None, 1, result, REF(count)) == 0
    assert count.value == 1 and result[0] != 0 and result[8] == 0
    value, written = C.c_uint(), SIZE()
    assert lib.cublasLtMatmulAlgoConfigGetAttribute(result, 1, REF(value), SIZE(4), REF(written)) == 15
    # Default simulated execution stays available without inventing a clear.
    alpha, beta = C.c_float(1), C.c_float(0)
    x, v, out, workspace = buffers
    reset(workspace)
    assert (
        lib.cublasLtMatmul(
            h, desc, REF(alpha), x, a, v, b, REF(beta), out, y, out, y, result, workspace, SIZE(4096), None
        )
        == 0
    )
    check(workspace, 0)
    for layout in layouts:
        assert lib.cublasLtMatrixLayoutDestroy(layout) == 0
    assert lib.cublasLtMatmulDescDestroy(desc) == lib.cublasLtDestroy(h) == 0


def test_heuristic_generated_budget_and_mask_contract(lib):
    # Public API properties over inputs independent of any model trace.
    import random

    rng = random.Random(147)
    h = opaque(lib.cublasLtCreate)
    pref = opaque(lib.cublasLtMatmulPreferenceCreate)
    for _ in range(180):
        m, n, k = (rng.randint(1, 2049) for _ in range(3))
        dt, compute = rng.choice([(14, 68), (2, 68), (0, 68), (2, 64)])
        desc = opaque(lib.cublasLtMatmulDescCreate, compute, 0)
        layouts = [
            opaque(lib.cublasLtMatrixLayoutCreate, dt, SIZE(r), SIZE(c), C.c_int64(r))
            for r, c in [(m, k), (k, n), (m, n)]
        ]
        a, b, y = layouts
        mask = rng.randrange(8)
        budget = rng.choice([0, 3, 4, 256, 4096, 65536, 2**20, 2**24])
        for attr, value in [(1, C.c_uint64(budget)), (3, C.c_uint(mask))]:
            assert (
                lib.cublasLtMatmulPreferenceSetAttribute(pref, attr, REF(value), SIZE(C.sizeof(value))) == 0
            )
        results = []
        for _repeat in range(2):
            result = (C.c_uint64 * 12)()
            count = C.c_int()
            assert lib.cublasLtMatmulAlgoGetHeuristic(h, desc, a, b, y, y, pref, 1, result, REF(count)) == 0
            assert count.value == 1
            tile, split, reduction = read_plan(lib, result)
            assert tile in TILES and 1 <= split <= k
            assert reduction == 0 or mask & reduction
            assert result[8] <= budget
            assert (split == 1) == (reduction == 0)
            if reduction == 0:
                assert result[8] == 0
            results.append(bytes(result))
        assert results[0] == results[1]
        for layout in layouts:
            assert lib.cublasLtMatrixLayoutDestroy(layout) == 0
        assert lib.cublasLtMatmulDescDestroy(desc) == 0
    assert lib.cublasLtMatmulPreferenceDestroy(pref) == lib.cublasLtDestroy(h) == 0


@pytest.mark.parametrize("lt", [(96, 22000, 1024)], indirect=True)
def test_partial_tiles_count_as_scheduled_blocks(lib, lt):
    # Both dimensions contain partial tiles. For 256x128 the actual grid is
    # 1*172=172 blocks, enough for 78 SMs with one resident + one queued CTA.
    # Dividing useful element count by tile area incorrectly counts only 64.
    select, _, _ = lt
    algo, required = select(0, 7)
    assert read_plan(lib, algo) == [24, 1, 0]
    assert required == 0
