"""Compare raw per-thread APIs and direct library attribution for steady requests."""

import argparse
import bisect
import gzip
import json
from collections import Counter
from pathlib import Path

from trajectory import CORE, canonical, digest, load, mock_rows, native_rows


def compare(x, y):
    a = [r["name"] for r in x]
    b = [r["name"] for r in y]
    ca, cb = Counter(a), Counter(b)
    return {
        "native_count": len(a),
        "mock_count": len(b),
        "exact_order": a == b,
        "native_sha256": digest(a),
        "mock_sha256": digest(b),
        "delta": {n: cb[n] - ca[n] for n in sorted(ca.keys() | cb.keys()) if ca[n] != cb[n]},
        "first_difference": next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
        if a != b
        else None,
    }


def core(rows):
    return [dict(r, name=canonical(r["name"])) for r in rows if canonical(r["name"]) in CORE]


p = argparse.ArgumentParser()
p.add_argument("results", type=Path)
p.add_argument("--mock", default="mock-final")
a = p.parse_args()
out = a.results / "analysis"
out.mkdir(exist_ok=True)
left = load(a.results / "native", "native")
right = load(a.results / a.mock, "mock")
db = left["db"]
assert len(left["requests"]) == len(right["requests"]) == 3
# The previous exact vendor symbol inventory is valid only for this frozen CUDA
# environment; preserve it separately instead of guessing unnamed kernels.
symbols = Path(__file__).resolve().parent / "cudnn-binary-symbol-evidence.txt"
evidence = symbols.read_text().splitlines()
exact = set(evidence[1:])
expected_binary_sha = evidence[0].split()[0]
actual_binary_sha = (a.results / "native/cudnn.sha256").read_text().split()[0]
assert actual_binary_sha == expected_binary_sha
cudnn = {
    (pid, c)
    for pid, c, n, m in db.execute(
        "select k.globalPid,k.correlationId,s.value,t.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName join StringIds t on t.id=k.mangledName"
    )
    if (n and "cudnn" in n.lower()) or m in exact
}
report = {"requests": [], "mock_tag": a.mock, "cudnn_binary_sha256": actual_binary_sha}
for index, (x, y) in enumerate(zip(left["requests"], right["requests"])):
    record = {
        "index": index,
        "duration_ms": {"native": x["duration_ms"], "mock": y["duration_ms"]},
        "threads": {},
        "phases": {},
    }
    for role in ("main", "execute"):
        nx = x["rows"][role]
        my = y["rows"][role]
        raw = compare(nx, my)
        cx, cy = core(nx), core(my)
        spans = db.execute(
            "select n.start,n.end from NVTX_EVENTS n left join StringIds s on s.id=n.textId where n.globalTid=? and n.start>=? and n.start<? and n.end is not null and lower(coalesce(nullif(n.text,''),s.value)) like '%cublas%' order by n.start",
            (x["roles"][role], x["start"], x["end"]),
        ).fetchall()
        merged = []
        for start, end in spans:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(end, merged[-1][1])
            else:
                merged.append([start, end])
        starts = [s for s, e in merged]

        def tag(r, starts=starts, merged=merged, pid=x["roles"][role] & ~0xFFFFFF):
            i = bisect.bisect_right(starts, r["start"]) - 1
            if i >= 0 and r["end"] <= merged[i][1]:
                return "cublas"
            if (pid, r["correlation"]) in cudnn:
                return "cudnn_kernel"
            return "remaining"

        groups = {n: [r for r in cx if tag(r) == n] for n in ["cublas", "cudnn_kernel", "remaining"]}
        record["threads"][role] = {
            "driver": compare(
                native_rows(left["db"], x["start"], x["end"], x["roles"][role], True),
                mock_rows(right["db"], y["start"], y["end"], y["roles"][role], True),
            ),
            "all_runtime": raw,
            "core": compare(cx, cy),
            "library_core_counts": {n: dict(Counter(r["name"] for r in rs)) for n, rs in groups.items()},
            "remaining": compare(groups["remaining"], cy),
            "control": compare(
                [r for r in groups["remaining"] if r["name"] not in ("cudaLaunchKernel", "cudaMemsetAsync")],
                [r for r in cy if r["name"] not in ("cudaLaunchKernel", "cudaMemsetAsync")],
            ),
        }
        for label, rows in [("native", nx), ("mock", my)]:
            with gzip.open(out / f"{index}-{role}-{label}.jsonl.gz", "wt") as f:
                for row in rows:
                    f.write(json.dumps(row) + "\n")
        if role == "execute":
            native_core = groups["remaining"]
            mock_core = cy
            native_starts = [r["start"] for r in native_core]
            mock_starts = [r["start"] for r in mock_core]
            for phase in ["transformer", "block", "attention", "decode"]:
                ns = [s for s in x["spans"] if s["label"] == phase]
                ms = [s for s in y["spans"] if s["label"] == phase]
                pairs = []
                for n, m in zip(ns, ms):
                    xx = native_core[
                        bisect.bisect_left(native_starts, n["start"]) : bisect.bisect_left(
                            native_starts, n["end"]
                        )
                    ]
                    yy = mock_core[
                        bisect.bisect_left(mock_starts, m["start"]) : bisect.bisect_left(
                            mock_starts, m["end"]
                        )
                    ]
                    pairs.append(compare(xx, yy))
                record["phases"][phase] = {
                    "native_spans": len(ns),
                    "mock_spans": len(ms),
                    "exact": sum(t["exact_order"] for t in pairs),
                    "pairs": pairs,
                }
    report["requests"].append(record)
for tag in ("native", a.mock):
    result = json.loads((a.results / tag / "result.json").read_text())
    report[tag + "_result"] = {
        "workload_sha256": result["workload_sha256"],
        "config": result["config"],
        "params": result["params"],
        "backends": result["backends"],
        "nvidia_fds": result["nvidia_fds"],
        "outputs": result["outputs"],
    }
    report[tag + "_source_check"] = json.loads((a.results / tag / "source-check.json").read_text())
native_result = json.loads((a.results / "native/result.json").read_text())
mock_result = json.loads((a.results / a.mock / "result.json").read_text())
report["input_equality"] = {
    k: native_result[k] == mock_result[k]
    for k in [
        "params",
        "config",
        "packages",
        "backends",
        "workload_sha256",
        "framework_functions",
        "executor",
        "scheduler",
        "outputs",
    ]
}
report["input_equality"]["marker_label_order"] = [r[1] for r in native_result["markers"]] == [
    r[1] for r in mock_result["markers"]
]
report["nvtx_sequence_stability"] = {
    role: len({r["summary"][role]["sha256"] for r in right["requests"]}) == 1 for role in ("main", "execute")
}
report["phase_marker_validation"] = {}
for tag, data in [("native", left), (a.mock, right)]:
    side = [json.loads(line) for line in (a.results / tag / "ranges.jsonl").read_text().splitlines()]
    entries = []
    for request in data["requests"]:
        window = next(r for r in side if r["label"] == request["label"])
        expected = Counter(
            (r["tid"], r["label"]) for r in side if window["start_ns"] <= r["start_ns"] < window["end_ns"]
        )
        actual = Counter((r["tid"] & 0xFFFFFF, r["label"]) for r in request["spans"])
        entries.append({"request": request["label"], "equal": expected == actual})
    report["phase_marker_validation"][tag] = entries
    assert all(r["equal"] for r in entries)
report["native_sequence_stability"] = {
    role: len({r["summary"][role]["sha256"] for r in left["requests"]}) == 1 for role in ("main", "execute")
}
(out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
for r in report["requests"]:
    print(
        r["index"],
        r["duration_ms"],
        {
            k: (v["all_runtime"]["native_count"], v["all_runtime"]["mock_count"])
            for k, v in r["threads"].items()
        },
    )
