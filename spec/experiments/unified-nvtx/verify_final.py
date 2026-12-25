"""Compare final NVTX against the transitional capture by request/thread role."""

import argparse
import json
from pathlib import Path

from trajectory import load

p = argparse.ArgumentParser()
p.add_argument("results", type=Path)
a = p.parse_args()
data = {t: load(a.results / t, "mock") for t in ("mock-dual", "mock-final")}
assert len(data["mock-dual"]["requests"]) == len(data["mock-final"]["requests"]) == 3
checks = []
for before, after in zip(data["mock-dual"]["requests"], data["mock-final"]["requests"]):
    for role in ("main", "execute"):
        x = before["summary"][role]
        y = after["summary"][role]
        checks.append(
            {
                "request": before["label"],
                "role": role,
                "dual": x["count"],
                "final": y["count"],
                "equal": x["sha256"] == y["sha256"],
                "driver_equal": x["driver"]["sha256"] == y["driver"]["sha256"],
            }
        )
db = data["mock-final"]["db"]
domains = {
    d: n
    for d, n in db.execute("select domainId,text from NVTX_EVENTS where eventType=75")
    if n in ("metaops.runtime", "metaops.driver", "metaops.library")
}
errors = []
ranges = 0
exits = 0
for (tid,) in db.execute("select distinct globalTid from NVTX_EVENTS where category=1"):
    active = {}
    last = 0
    for start, end, category, name, domain, seq, result in db.execute(
        "select start,end,category,text,domainId,uint64Value,int64Value from NVTX_EVENTS where globalTid=? and category in (1,2,3) and eventType in (34,59,60) order by start,eventId",
        (tid,),
    ):
        if domain not in domains:
            continue
        if category == 1:
            ranges += 1
            if end is None or end < start or seq <= last:
                errors.append(("range", tid, name))
            active[(domain, seq)] = (start, end)
            last = seq
        else:
            exits += 1
            r = active.pop((domain, int(name.split("/")[1])), None)
            if r is None or not r[0] <= start <= r[1] or result is None:
                errors.append(("exit", tid, name))
    if active:
        errors.append(("unclosed", tid, len(active)))
result = {
    "checks": checks,
    "ranges": ranges,
    "exits": exits,
    "errors": errors[:20],
    "no_independent_jsonl": not list((a.results / "mock-final").glob("calls-*.jsonl")),
}
result["passed"] = (
    bool(checks)
    and ranges == exits
    and not errors
    and result["no_independent_jsonl"]
    and all(r["equal"] and r["driver_equal"] for r in checks)
)
(a.results / "final-validation.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
assert result["passed"]
