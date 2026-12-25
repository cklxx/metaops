"""Summarize NVTX/NSYS API trajectories. Preserve raw names and thread identity."""

import hashlib
import re
import sqlite3
from collections import Counter

CORE = {
    "cudaMalloc",
    "cudaFree",
    "cudaMemcpy",
    "cudaMemcpyAsync",
    "cudaMemset",
    "cudaMemsetAsync",
    "cudaLaunchKernel",
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "cudaEventRecord",
    "cudaStreamWaitEvent",
}


def norm(name):
    return re.sub(r"_v\d{4,}$", "", name)


def canonical(name):
    name = norm(name).removesuffix("_ptsz")
    return {
        "cudaLaunchKernelExC": "cudaLaunchKernel",
        "cudaLaunchKernelEx": "cudaLaunchKernel",
        "cudaEventRecordWithFlags": "cudaEventRecord",
    }.get(name, name)


def digest(names):
    return hashlib.sha256(("\n".join(names) + ("\n" if names else "")).encode()).hexdigest()


def summarize(rows):
    names = [r["name"] for r in rows]
    core = [canonical(n) for n in names if canonical(n) in CORE]
    return {
        "count": len(rows),
        "counts": dict(Counter(names)),
        "sha256": digest(names),
        "core_count": len(core),
        "core_counts": dict(Counter(core)),
        "core_sha256": digest(core),
        "api_total_ms": sum(r["end"] - r["start"] for r in rows) / 1e6,
    }


def native_rows(db, start, end, tid, driver=False):
    return [
        {"start": s, "end": e, "name": norm(n), "correlation": c}
        for s, e, n, c in db.execute(
            "select r.start,r.end,s.value,r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where r.start>=? and r.start<? and r.globalTid=? and r.eventClass=? order by r.start,r.rowid",
            (start, end, tid, 1 if driver else 0),
        )
    ]


def mock_rows(db, start, end, tid, driver=False):
    domain = "metaops.driver" if driver else "metaops.runtime"
    return [
        {"start": s, "end": e, "name": n, "sequence": q}
        for s, e, n, q in db.execute(
            "select start,end,text,uint64Value from NVTX_EVENTS where category=1 and eventType in (59,60) and domainId=(select domainId from NVTX_EVENTS where eventType=75 and text=? limit 1) and start>=? and start<? and globalTid=? order by start,eventId",
            (domain, start, end, tid),
        )
    ]


def load(folder, mode):
    db = sqlite3.connect(folder / "capture.sqlite")
    requests = []
    for start, end, label, tid in db.execute(
        "select start,end,text,globalTid from NVTX_EVENTS where domainId=0 and text like 'request %' and eventType in (59,60) and end is not null order by start"
    ):
        execute = db.execute(
            "select globalTid from NVTX_EVENTS where domainId=0 and text='05 execute' and start>=? and start<?",
            (start, end),
        ).fetchall()
        assert len(execute) == 1
        roles = {"main": tid, "execute": execute[0][0]}
        rows = {}
        summary = {}
        for role, gtid in roles.items():
            rows[role] = (native_rows if mode == "native" else mock_rows)(db, start, end, gtid)
            summary[role] = summarize(rows[role])
            summary[role]["tid"] = gtid & 0xFFFFFF
            dr = (native_rows if mode == "native" else mock_rows)(db, start, end, gtid, True)
            summary[role]["driver"] = summarize(dr)
        spans = [
            {"start": s, "end": e, "label": n, "tid": t}
            for s, e, n, t in db.execute(
                "select start,end,text,globalTid from NVTX_EVENTS where domainId=0 and start>=? and start<? and end is not null and eventType in(59,60) order by start",
                (start, end),
            )
        ]
        assert rows["main"] and rows["execute"], (folder, label, "missing API thread")
        requests.append(
            {
                "start": start,
                "end": end,
                "label": label,
                "duration_ms": (end - start) / 1e6,
                "roles": roles,
                "rows": rows,
                "summary": summary,
                "spans": spans,
            }
        )
    return {"db": db, "requests": requests}
