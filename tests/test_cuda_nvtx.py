"""Check the interposer's public entry points and NVTX event format."""

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from metaops.cuda_interposer import build_cuda_interposer, run_with_cuda_interposer
from metaops.evaluator import parse_nsys_sqlite

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ELF interposer")


def entry_names(source):
    entries = re.findall(r"^METAOPS_API\([^,]+,\s*(\w+)", source, re.MULTILINE)
    entries += re.findall(r"^METAOPS_API_STRING\(\s*(\w+)", source, re.MULTILINE)
    return set(entries)


def test_public_entry_inventory():
    source = (ROOT / "src/metaops/csrc/metaops_cuda.c").read_text()
    assert not re.search(
        r"^(?:cudaError_t|CUresult|const char \*)\s*(?:cuda\w+|cu[A-Z]\w*)\s*\(", source, re.MULTILINE
    )
    entries = entry_names(source)
    entries |= entry_names((ROOT / "src/metaops/csrc/metaops_vendor_driver.h").read_text())
    assert len({n for n in entries if n.startswith("cuda")}) == 83
    assert len({n for n in entries if not n.startswith("cuda")}) == 120


def test_capture_off_preserves_errno(tmp_path):
    shim = build_cuda_interposer(tmp_path / "build")
    run_with_cuda_interposer(
        [
            sys.executable,
            "-c",
            """
import ctypes
lib = ctypes.CDLL(None, use_errno=True)
ctypes.set_errno(123)
assert lib.cudaPeekAtLastError() == 0
assert ctypes.get_errno() == 123
""",
        ],
        lib_path=shim,
        control_plane_cpu=False,
        check=True,
        extra_env={"METAOPS_CUDA_NVTX": "0"},
        cwd=tmp_path,
    )


def test_real_nsys_all_entries_ranges_and_returns(tmp_path):
    nsys = os.environ.get("NSYS") or shutil.which("nsys")
    if not nsys:
        pytest.skip("Set NSYS to run real NVTX profiler validation")
    include = Path(nsys).resolve().parent.parent / "target-linux-x64/nvtx/include"
    assert (include / "nvtx3/nvToolsExt.h").is_file()
    shim = build_cuda_interposer(tmp_path / "build", nvtx_include_dir=include, build_soname_shims=True)
    prefix = tmp_path / "capture"
    command = [
        nsys,
        "profile",
        "--sample=none",
        "--cpuctxsw=none",
        "--trace=nvtx",
        "--force-overwrite=true",
        "-o",
        str(prefix),
        "/usr/bin/env",
        "LD_PRELOAD=" + str(shim),
        "LD_LIBRARY_PATH=" + str(shim.parent / "shims"),
        "METAOPS_CUDA_NVTX=1",
        sys.executable,
        str(ROOT / "tests/cuda_mock_workload.py"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True, cwd=tmp_path)
    # nsys also writes progress messages to stdout.
    threads = next(
        json.loads(line)["threads"] for line in result.stdout.splitlines() if line.startswith('{"threads"')
    )
    assert len(threads) == 2
    subprocess.run(
        [
            nsys,
            "export",
            "--type=sqlite",
            "--force-overwrite=true",
            "-o",
            str(prefix) + ".sqlite",
            str(prefix) + ".nsys-rep",
        ],
        check=True,
        capture_output=True,
    )
    db = sqlite3.connect(str(prefix) + ".sqlite")
    domains = {
        d: n
        for d, n in db.execute("select domainId,text from NVTX_EVENTS where eventType=75")
        if n in ("metaops.driver", "metaops.runtime")
    }
    exports = subprocess.check_output(["nm", "-D", "--defined-only", str(shim)], text=True)
    exports = {line.split()[-1].split("@")[0] for line in exports.splitlines()}
    exports = {
        n for n in exports if re.fullmatch(r"cuda[A-Z]\w*|cu[A-Z]\w*", n) and not n.startswith("cuFile")
    }
    expected_exports = entry_names((ROOT / "src/metaops/csrc/metaops_cuda.c").read_text())
    expected_exports |= entry_names((ROOT / "src/metaops/csrc/metaops_vendor_driver.h").read_text())
    assert exports == expected_exports
    profile = parse_nsys_sqlite(str(prefix) + ".sqlite")
    expected = Counter(n.split(":")[1] for thread in threads for n in thread["expected"])
    assert profile.api_counts == expected
    for thread in threads:
        ranges = {}
        names = []
        returns = []
        last = 0
        for start, end, category, name, domain, sequence, value in db.execute(
            "select start,end,category,text,domainId,uint64Value,int64Value from NVTX_EVENTS "
            "where (globalTid & 16777215)=? and category in (1,2,3) and eventType in (34,59,60) order by start,rowid",
            (thread["tid"],),
        ):
            if domain not in domains:
                continue
            if category == 1:
                assert end is not None and end >= start and sequence > last
                last = sequence
                ranges[(domain, sequence)] = (start, end)
                names.append(
                    ("cuda_runtime:" if domains[domain].endswith("runtime") else "cuda_driver:") + name
                )
            else:
                entry, exit_ = ranges.pop((domain, int(name.split("/")[1])))
                assert entry <= start <= exit_ and value is not None
                returns.append((category, value))
        assert not ranges
        assert names == thread["expected"]
        assert {n.split(":")[1] for n in names} == exports
        assert len(returns) == len(names)
        assert returns.count((2, 1)) == thread["invalid_returns"]
        assert returns.count((2, 801)) == thread["unsupported_returns"]
        assert sum(c == 3 for c, _ in returns) == 2


def test_explicit_missing_nvtx_headers_rejected(tmp_path):
    with pytest.raises(ValueError, match="NVTX3 headers"):
        build_cuda_interposer(tmp_path / "build", nvtx_include_dir=tmp_path / "missing")
