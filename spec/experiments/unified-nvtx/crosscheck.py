"""Verify per-thread entry identity plus complete NVTX ranges and exit values."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path


def accumulator():
    return {"count": 0, "hash": hashlib.sha256(), "counts": Counter(), "first": []}


def add(a, name):
    a["count"] += 1
    a["hash"].update((name + "\n").encode())
    a["counts"][name] += 1
    if len(a["first"]) < 12:
        a["first"].append(name)


def finish(a):
    return {
        "count": a["count"],
        "sha256": a["hash"].hexdigest(),
        "counts": dict(a["counts"]),
        "first": a["first"],
    }


def check(folder):
    db = sqlite3.connect(folder / "capture.sqlite")
    domains = {
        d: n
        for d, n in db.execute("select domainId,text from NVTX_EVENTS where eventType=75")
        if n in ("metaops.driver", "metaops.runtime")
    }
    expected_path = folder / "expected.json"
    expected = json.loads(expected_path.read_text()) if expected_path.exists() else None
    side = folder / "ranges.jsonl"
    windows = []
    side_rows = [json.loads(s) for s in side.open()] if side.exists() else []
    windows = [r for r in side_rows if r["label"].startswith("request ")]
    capture_window = next((r for r in side_rows if r["label"] == "NSYS_WINDOW"), None)
    nw = {}
    if windows:
        for row in db.execute(
            "select start,end,text from NVTX_EVENTS where domainId=0 and text like 'request %' and end is not null"
        ):
            nw[row[2]] = row[:2]
    nw["all"] = (-1, 2**63 - 1)
    reverse = {}
    for name, (s, e) in nw.items():
        for (tid,) in db.execute(
            "select distinct globalTid from NVTX_EVENTS where category=1 and domainId in ("
            + ",".join("?" * len(domains))
            + ") and start>=? and start<?",
            (*domains, s, e),
        ):
            reverse[(name, tid & 0xFFFFFF)] = accumulator()
    exits = 0
    ranges = 0
    errors = []
    # Consume each thread's nesting in timestamp order. Exit markers are directly
    # matched by (domain,thread-sequence) and must lie inside their own range.
    tids = [
        r[0]
        for r in db.execute(
            "select distinct globalTid from NVTX_EVENTS where category=1 and domainId in ("
            + ",".join("?" * len(domains))
            + ")",
            tuple(domains),
        )
    ]
    for tid in tids:
        active = {}
        last_sequence = 0
        for s, e, ty, cat, label, dom, seq, result in db.execute(
            "select start,end,eventType,category,text,domainId,uint64Value,int64Value from NVTX_EVENTS where globalTid=? and domainId in ("
            + ",".join("?" * len(domains))
            + ") and category in (1,2,3) and eventType in (34,59,60) order by start,eventId",
            (tid, *domains),
        ):
            if cat == 1:
                ranges += 1
                if e is None or e < s or seq <= last_sequence:
                    errors.append(["range", tid, label, seq, s, e])
                last_sequence = seq
                active[(dom, seq)] = (s, e, label)
                for name, (start, end) in nw.items():
                    if start <= s < end:
                        add(
                            reverse[(name, tid & 0xFFFFFF)],
                            ("cuda_driver:" if domains[dom].endswith("driver") else "cuda_runtime:") + label,
                        )
            else:
                exits += 1
                key = (dom, int(label.split("/")[1]))
                event = active.pop(key, None)
                if event is None or not event[0] <= s <= event[1]:
                    errors.append(["exit", tid, label, s, event])
                if result is None:
                    errors.append(["missing_result", tid, label])
        if active:
            errors.append(["unclosed", tid, len(active)])
    logs = {k: accumulator() for k in reverse}
    summaries = []
    for path in sorted(folder.glob("calls-*.jsonl")):
        for line in path.open():
            row = json.loads(line)
            if row["type"] == "summary":
                summaries.append(row)
                continue
            if row["type"] != "call":
                continue
            tid = row["tid"]
            scopes = []
            if capture_window is None or (
                row["pid"] == capture_window["pid"]
                and capture_window["start_ns"] <= row["start_ns"] < capture_window["end_ns"]
            ):
                scopes.append("all")
            scopes += [
                w["label"]
                for w in windows
                if row["pid"] == w["pid"] and w["start_ns"] <= row["start_ns"] < w["end_ns"]
            ]
            for name in scopes:
                key = (name, tid)
                if key not in reverse:
                    reverse[key] = accumulator()
                    logs[key] = accumulator()
                add(logs[key], row["name"])
    result = {
        "ranges": ranges,
        "exit_markers": exits,
        "range_errors": errors[:20],
        "summaries": summaries,
        "threads": {},
    }
    for key, nv in reverse.items():
        nv = finish(nv)
        log = finish(logs[key])
        ok = nv["count"] == log["count"] and nv["sha256"] == log["sha256"]
        result["threads"][str(key)] = {"nvtx": nv, "jsonl": log, "equal": ok}
        if expected:
            row = next(v for v in expected["threads"].values() if v["tid"] == key[1])
            h = hashlib.sha256(("\n".join(row["expected"]) + "\n").encode()).hexdigest()
            result["threads"][str(key)]["independent_expected_equal"] = h == nv["sha256"]
    result["passed"] = (
        bool(reverse)
        and not errors
        and ranges == exits
        and all(x["equal"] and x.get("independent_expected_equal", True) for x in result["threads"].values())
        and bool(summaries)
        and all(s["dropped"] == s["io_error"] == 0 for s in summaries)
    )
    (folder / "crosscheck.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("threads", "summaries")}, indent=2))
    print([(k, v["nvtx"]["count"], v["equal"]) for k, v in result["threads"].items()])
    assert result["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    check(p.parse_args().folder)
