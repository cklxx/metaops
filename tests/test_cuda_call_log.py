"""GPU-free C recorder integration tests; only compiler, Python and pytest needed."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The build bridge has no torch dependency. Load it without package __init__.
spec = importlib.util.spec_from_file_location(
    "metaops_call_log_build", ROOT / "src/metaops/cuda_interposer.py"
)
build = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = build
spec.loader.exec_module(build)
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ELF interposer")


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    return build.build_cuda_interposer(tmp_path_factory.mktemp("shim"))


def run(shim, tmp_path, code=None):
    log = tmp_path / "calls-%p.jsonl"
    cmd = (
        [sys.executable, "-c", code]
        if code is not None
        else [sys.executable, str(ROOT / "examples/cuda_call_order.py")]
    )
    result = build.run_with_cuda_interposer(
        cmd, lib_path=shim, call_log_path=log, control_plane_cpu=False, capture_output=True, check=True
    )
    logs = [list(map(json.loads, p.read_text().splitlines())) for p in sorted(tmp_path.glob("calls-*.jsonl"))]
    return result, logs


def test_actual_two_thread_calls(shim, tmp_path):
    result, logs = run(shim, tmp_path)
    expected = json.loads(result.stdout)
    rows = logs[0]
    assert rows[0]["type"] == "header"
    assert rows[-1] == {
        "type": "summary",
        "pid": expected["pid"],
        "calls": 22,
        "written": 22,
        "dropped": 0,
        "io_error": 0,
        "unresolved_driver_symbols": 0,
    }
    calls = rows[1:-1]
    assert [r["sequence"] for r in calls] == list(range(1, 23))
    for role, tid in expected["tids"].items():
        thread = [r for r in calls if r["tid"] == tid]
        assert [r["name"] for r in thread] == expected["expected"][role]
        assert [r["thread_sequence"] for r in thread] == list(range(1, len(thread) + 1))
        assert {r["role"] for r in thread} == {role}
    assert expected["tids"]["main"] != expected["tids"]["execute"]
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(shim)], text=True)
    assert "cupti" not in symbols.lower()


def test_concurrent_batches(shim, tmp_path):
    _, logs = run(
        shim,
        tmp_path,
        """
import ctypes, concurrent.futures
lib = ctypes.CDLL(None)
def worker(_):
    for _ in range(1500):
        assert lib.cudaGetLastError() == 0
        assert lib.cuCtxSynchronize() == 0
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(worker, range(4)))
""",
    )
    rows = logs[0]
    assert rows[-1]["calls"] == rows[-1]["written"] == 12000
    assert rows[-1]["dropped"] == 0
    assert [r["sequence"] for r in rows[1:-1]] == list(range(1, 12001))
    for tid in {r["tid"] for r in rows[1:-1]}:
        thread = [r for r in rows[1:-1] if r["tid"] == tid]
        assert [r["thread_sequence"] for r in thread] == list(range(1, len(thread) + 1))
        assert [r["name"] for r in thread] == [
            "cuda_runtime:cudaGetLastError",
            "cuda_driver:cuCtxSynchronize",
        ] * (len(thread) // 2)


def test_fork_resets_identity_and_buffer(shim, tmp_path):
    _, logs = run(
        shim,
        tmp_path,
        """
import os, ctypes, sys
lib = ctypes.CDLL(None)
lib.cudaGetLastError()
child = os.fork()
if child == 0:
    lib.cuCtxSynchronize()
    sys.exit(0)
os.waitpid(child, 0)
lib.cudaGetLastError()
""",
    )
    assert len(logs) == 2
    assert sorted(r[-1]["written"] for r in logs) == [1, 2]
    for rows in logs:
        assert rows[1]["sequence"] == rows[1]["thread_sequence"] == 1
        assert rows[1]["pid"] == rows[1]["tid"] == rows[-1]["pid"]


def test_unresolved_symbol_is_reported_not_fabricated(shim, tmp_path):
    _, logs = run(
        shim,
        tmp_path,
        """
import ctypes as C
lib=C.CDLL(None); fn=C.c_void_p()
lib.cuGetProcAddress(b'cuMemAllocDefinitelyUnknown', C.byref(fn), 12000, C.c_uint64(0))
C.CFUNCTYPE(C.c_int)(fn.value)()
""",
    )
    assert logs[0][-1]["unresolved_driver_symbols"] == 1
    assert [r["name"] for r in logs[0][1:-1]] == ["cuda_driver:cuGetProcAddress"]


def test_existing_file_not_overwritten(shim, tmp_path):
    log = tmp_path / "existing.jsonl"
    log.write_text("original\n")
    result = build.run_with_cuda_interposer(
        [sys.executable, "-c", "import ctypes; ctypes.CDLL(None).cuInit(0)"],
        lib_path=shim,
        call_log_path=log,
        control_plane_cpu=False,
        capture_output=True,
        check=True,
    )
    assert log.read_text() == "original\n"
    assert "[metaops call log]" in result.stderr


def test_all_supported_public_entries_use_wrapper():
    source = (ROOT / "src/metaops/csrc/metaops_cuda.c").read_text()
    assert not re.search(
        r"^(?:cudaError_t|CUresult|const char \*)\s*(?:cuda\w+|cu[A-Z]\w*)\s*\(", source, re.MULTILINE
    )
    assert len(re.findall(r"^METAOPS_API(?:_STRING)?\(", source, re.MULTILINE)) == 130


def test_every_mock_export_on_main_and_execution_threads(shim, tmp_path, monkeypatch):
    monkeypatch.delenv("METAOPS_CUDA_CALL_LOG", raising=False)
    command = [sys.executable, str(ROOT / "tests/cuda_mock_workload.py")]
    baseline = build.run_with_cuda_interposer(
        command, lib_path=shim, control_plane_cpu=False, capture_output=True, check=True, cwd=tmp_path
    )
    defaults = list(tmp_path.glob("metaops-cuda-calls-*.jsonl"))
    assert len(defaults) == 1
    default_rows = [json.loads(line) for line in defaults[0].read_text().splitlines()]
    assert default_rows[-1]["calls"] == default_rows[-1]["written"] == 390
    assert default_rows[-1]["dropped"] == default_rows[-1]["io_error"] == 0
    result = build.run_with_cuda_interposer(
        command, lib_path=shim, call_log_path=tmp_path / "calls.jsonl",
        control_plane_cpu=False, capture_output=True, check=True,
        # Existing output may coexist; only the new entry log is counted.
        extra_env={"METAOPS_CUDA_API_LOG": str(tmp_path / "old-counts.json"),
                   "METAOPS_CUDA_TRACE_LOG": str(tmp_path / "old-trace.jsonl")},
    )
    expected, original = json.loads(result.stdout), json.loads(baseline.stdout)
    (tmp_path / "expected.json").write_text(result.stdout)
    rows = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    calls, summary = rows[1:-1], rows[-1]
    assert rows[0]["source"] == "metaops_mock"
    assert summary["calls"] == summary["written"] == len(calls)
    assert summary["dropped"] == summary["io_error"] == summary["unresolved_driver_symbols"] == 0
    assert [row["sequence"] for row in calls] == list(range(1, len(calls) + 1))
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(shim)], text=True)
    exports = {line.split()[-1].split("@")[0] for line in symbols.splitlines()}
    exports = {name for name in exports if re.fullmatch(r"(?:cuda[A-Z]\w*|cu[A-Z]\w*)", name)
               and not name.startswith("cuFile")}
    assert len(exports) == 130
    assert Counter("runtime" if name.startswith("cuda") else "driver" for name in exports) == {
        "runtime": 81, "driver": 49,
    }
    for role, thread in expected["threads"].items():
        assert thread["expected"] == original["threads"][role]["expected"]
        assert thread["returns"] == original["threads"][role]["returns"]
        auto_thread = [row for row in default_rows[1:-1]
                       if row["tid"] == original["threads"][role]["tid"]]
        assert [row["name"] for row in auto_thread] == thread["expected"]
        assert [row["thread_sequence"] for row in auto_thread] == list(range(1, len(auto_thread) + 1))
        observed = [row for row in calls if row["tid"] == thread["tid"]]
        assert [row["name"] for row in observed] == thread["expected"]
        assert Counter(row["name"] for row in observed) == Counter(thread["expected"])
        assert {row["name"].split(":", 1)[1] for row in observed} == exports
        assert {row["role"] for row in observed} == {role}
        assert [row["thread_sequence"] for row in observed] == list(range(1, len(observed) + 1))


@pytest.mark.parametrize("configured", [None, ""])
def test_direct_preload_collects_by_default_and_fork_is_separate(shim, tmp_path, configured):
    env = dict(os.environ, LD_PRELOAD=str(shim), RANK="3")
    if configured is None:
        env.pop("METAOPS_CUDA_CALL_LOG", None)
    else:
        env["METAOPS_CUDA_CALL_LOG"] = configured
    code = """
import ctypes, os, sys
lib = ctypes.CDLL(None)
lib.cudaGetLastError()
child = os.fork()
if child == 0:
    lib.cuCtxSynchronize()
    sys.exit(0)
os.waitpid(child, 0)
lib.cudaGetLastError()
"""
    result = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path,
                            capture_output=True, text=True, check=True)
    files = list(tmp_path.glob("metaops-cuda-calls-3-*.jsonl"))
    assert len(files) == 2
    logs = [[json.loads(line) for line in path.read_text().splitlines()] for path in files]
    assert sorted(rows[-1]["calls"] for rows in logs) == [1, 2]
    for path, rows in zip(files, logs):
        assert path.name in result.stderr
        assert rows[0]["source"] == "metaops_mock"
        assert rows[-1]["calls"] == rows[-1]["written"]
        assert rows[-1]["dropped"] == rows[-1]["io_error"] == 0
        assert rows[1]["pid"] == rows[1]["tid"] == rows[-1]["pid"]
        assert [row["thread_sequence"] for row in rows[1:-1]] == list(range(1, rows[-1]["calls"] + 1))


def test_direct_elf_calls_and_driver_aliases(shim, tmp_path):
    # A linked executable exercises actual ELF calls, beyond ctypes/dlsym.
    source = tmp_path / "caller.c"
    source.write_text("""
#include <stddef.h>
#include <stdint.h>
extern int cudaGetLastError(void), cuCtxSynchronize(void);
extern int cuGetProcAddress(const char *, void **, int, uint64_t);
int main(void) {
    void *allocate, *release, *primary;
    uint64_t address;
    if (cudaGetLastError() || cuCtxSynchronize()) return 1;
    if (cuGetProcAddress("cuMemAlloc", &allocate, 12000, 0) ||
        cuGetProcAddress("cuMemFree", &release, 12000, 0) ||
        cuGetProcAddress("cuDevicePrimaryCtxRelease", &primary, 12000, 0)) return 2;
    if (((int (*)(uint64_t *, size_t))allocate)(&address, 64) ||
        ((int (*)(uint64_t))release)(address) || ((int (*)(int))primary)(0)) return 3;
    return 0;
}
""")
    executable = tmp_path / "caller"
    subprocess.run(["gcc", str(source), f"-L{shim.parent}", "-lmetaops_cuda",
                    f"-Wl,-rpath,{shim.parent}", "-o", str(executable)], check=True)
    build.run_with_cuda_interposer(
        [str(executable)], lib_path=shim, call_log_path=tmp_path / "direct.jsonl",
        control_plane_cpu=False, check=True,
    )
    rows = [json.loads(line) for line in (tmp_path / "direct.jsonl").read_text().splitlines()]
    assert [row["name"] for row in rows[1:-1]] == [
        "cuda_runtime:cudaGetLastError", "cuda_driver:cuCtxSynchronize",
        *["cuda_driver:cuGetProcAddress"] * 3,
        "cuda_driver:cuMemAlloc_v2", "cuda_driver:cuMemFree_v2",
        "cuda_driver:cuDevicePrimaryCtxRelease_v2",
    ]
    assert rows[-1]["calls"] == rows[-1]["written"] == 8
    assert rows[-1]["unresolved_driver_symbols"] == 0


def test_logger_preserves_errno(shim, tmp_path):
    _, logs = run(shim, tmp_path, """
import ctypes as C
lib=C.CDLL(None, use_errno=True)
C.set_errno(73)
assert lib.cudaPeekAtLastError() == 0
assert C.get_errno() == 73
""")
    assert logs[0][-1]["calls"] == 1


def test_write_failure_is_observable(shim, tmp_path):
    result = build.run_with_cuda_interposer(
        [
            sys.executable,
            "-c",
            """
import ctypes, resource, signal
lib = ctypes.CDLL(None)
lib.cuInit(0)
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1, 1))
assert lib.metaops_cuda_call_log_flush() != 0
""",
        ],
        lib_path=shim,
        call_log_path=tmp_path / "failed.jsonl",
        control_plane_cpu=False,
        capture_output=True,
        check=True,
    )
    assert "[metaops call log]" in result.stderr
    assert b'"summary"' not in (tmp_path / "failed.jsonl").read_bytes()
