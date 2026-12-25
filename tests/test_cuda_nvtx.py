"""Validate public entry coverage and NVTX ranges against independent calls.

Set NSYS to an Nsight Systems executable for the real-profiler integration test.
The inventory covers both threads, aliases, indirect calls, nesting and errors.
"""
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("nvtx_builder", ROOT / "src/metaops/cuda_interposer.py")
build = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = build
spec.loader.exec_module(build)
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ELF interposer")


def test_public_entry_inventory():
    source = (ROOT / "src/metaops/csrc/metaops_cuda.c").read_text()
    assert not re.search(
        r"^(?:cudaError_t|CUresult|const char \*)\s*(?:cuda\w+|cu[A-Z]\w*)\s*\(", source, re.MULTILINE
    )
    entries = re.findall(r"^METAOPS_API\([^,]+,\s*(\w+)", source, re.MULTILINE)
    entries += re.findall(r"^METAOPS_API_STRING\(\s*(\w+)", source, re.MULTILINE)
    assert len(set(entries)) == 132
    assert len({n for n in entries if n.startswith("cuda")}) == 82


def test_capture_off_preserves_errno_and_writes_no_api_log(tmp_path):
    shim = build.build_cuda_interposer(tmp_path / "build")
    result = build.run_with_cuda_interposer(
        [sys.executable, "-c", """
import ctypes
lib = ctypes.CDLL(None, use_errno=True)
ctypes.set_errno(123)
assert lib.cudaPeekAtLastError() == 0
assert ctypes.get_errno() == 123
"""],
        lib_path=shim, control_plane_cpu=False, capture_output=True, check=True,
        extra_env={"METAOPS_CUDA_NVTX": "0"}, cwd=tmp_path,
    )
    assert "metaops call log" not in result.stderr
    assert not list(tmp_path.glob("*.jsonl"))
    symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(shim)], text=True)
    assert "metaops_cuda_call_log" not in symbols


def test_real_nsys_all_entries_ranges_and_returns(tmp_path):
    nsys = os.environ.get("NSYS") or shutil.which("nsys")
    if not nsys:
        pytest.skip("Set NSYS to run real NVTX profiler validation")
    include = Path(nsys).resolve().parent.parent / "target-linux-x64/nvtx/include"
    assert (include / "nvtx3/nvToolsExt.h").is_file()
    shim = build.build_cuda_interposer(tmp_path / "build", nvtx_include_dir=include, build_soname_shims=True)
    prefix = tmp_path / "capture"
    command = [nsys, "profile", "--sample=none", "--cpuctxsw=none", "--trace=nvtx",
               "--force-overwrite=true", "-o", str(prefix), "/usr/bin/env",
               "LD_PRELOAD=" + str(shim), "LD_LIBRARY_PATH=" + str(shim.parent / "shims"),
               "METAOPS_CUDA_NVTX=1", sys.executable,
               str(ROOT / "tests/cuda_mock_workload.py")]
    result = subprocess.run(command, capture_output=True, text=True, check=True, cwd=tmp_path)
    expected = next(json.loads(s) for s in result.stdout.splitlines() if s.startswith('{"pid"'))
    subprocess.run([nsys, "export", "--type=sqlite", "--force-overwrite=true", "-o",
                    str(prefix) + ".sqlite", str(prefix) + ".nsys-rep"], check=True,
                   capture_output=True)
    db = sqlite3.connect(str(prefix) + ".sqlite")
    domains = {d: n for d, n in db.execute(
        "select domainId,text from NVTX_EVENTS where eventType=75"
    ) if n in ("metaops.driver", "metaops.runtime")}
    exports = subprocess.check_output(["nm", "-D", "--defined-only", str(shim)], text=True)
    exports = {l.split()[-1].split("@")[0] for l in exports.splitlines()}
    exports = {n for n in exports if re.fullmatch(r"cuda[A-Z]\w*|cu[A-Z]\w*", n)
               and not n.startswith("cuFile")}
    assert len(exports) == 132
    for thread in expected["threads"].values():
        ranges = {}
        names = []
        returns = []
        last = 0
        for start, end, category, name, domain, sequence, value in db.execute(
            "select start,end,category,text,domainId,uint64Value,int64Value from NVTX_EVENTS "
            "where (globalTid & 16777215)=? and category in (1,2,3) and eventType in (34,59,60) order by start,eventId",
            (thread["tid"],),
        ):
            if domain not in domains:
                continue
            if category == 1:
                assert end is not None and end >= start and sequence > last
                last = sequence
                ranges[(domain, sequence)] = (start, end)
                names.append(("cuda_runtime:" if domains[domain].endswith("runtime")
                              else "cuda_driver:") + name)
            else:
                entry, exit_ = ranges.pop((domain, int(name.split("/")[1])))
                assert entry <= start <= exit_ and value is not None
                returns.append((category, value))
        assert not ranges
        assert names == thread["expected"]
        assert {n.split(":")[1] for n in names} == exports
        assert len(returns) == len(names) == 197
        assert returns.count((2, 1)) == 3
        assert returns.count((2, 801)) == 1
        assert sum(c == 3 for c, _ in returns) == 2
    assert not list(tmp_path.glob("*.jsonl"))


def test_explicit_missing_nvtx_headers_rejected(tmp_path):
    with pytest.raises(ValueError, match="NVTX3 headers"):
        build.build_cuda_interposer(tmp_path / "build", nvtx_include_dir=tmp_path / "missing")
