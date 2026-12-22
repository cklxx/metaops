"""Whitebox Fidelity Evaluator for Zero-GPU AI Storage & Compute Simulation.

Compares a Reference run (Real GPU RL) against a Candidate run (either a 2nd Real GPU run
to establish the Real-vs-Real Self-Consistency Ceiling, or our Zero-GPU Blackbox Simulator)
across five whitebox dimensions to produce a transparent 0–100 Composite Fidelity Score:

  1. S_cw_set    (20%): Python call-stack set coverage (`1 - Jaccard distance`, exact
                        `lixinqi/callwatch` `get_stacks_diff_by_func_name` semantics)
  2. S_cw_seq    (25%): Python chronological call-stack sequence similarity via exact
                        Myers O((N+M)D) edit distance (`1 - d_edit / max(|A|, |B|)`)
  3. S_cw_time   (15%): Temporal alignment (relative-timestamp MAE along matched call
                        sequence + storage I/O phase duration alignment)
  4. S_cuda_nsys (20%): Bottom-layer CUDA/NCCL/cuBLAS/cuDNN API fidelity comparing Real GPU
                        `nsys` SQLite traces vs Zero-GPU `libmetaops_cuda.so` API & timeline logs
  5. S_io_mem    (20%): Storage payload & VRAM topology fidelity (`.distcp` shard byte exactness,
                        D2H/H2D transfer volume alignment, and PyTorch peak virtual VRAM match)
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# 1. Exact lixinqi/callwatch Stack Extraction & Set Similarity
# ---------------------------------------------------------------------------


def extract_callwatch_sequence(
    cw_path: str | Path,
) -> tuple[list[tuple[str, ...]], list[float], list[int]]:
    """Parse a `callwatch/1` (or `metaops.timed_callwatch`) JSON report.

    Returns:
      - `stacks`: ordered list of function-name tuples `(f0, f1, ..., target)`
      - `timestamps_us`: ordered list of `first_seen_us` (falls back to index if absent)
      - `counts`: ordered list of hit `count` integers
    """
    raw = json.loads(Path(cw_path).read_text(encoding="utf-8"))
    hits = raw.get("hits", [])
    stacks: list[tuple[str, ...]] = []
    timestamps: list[float] = []
    counts: list[int] = []
    for idx, hit in enumerate(hits):
        frames = hit.get("frames", [])
        if not frames:
            continue
        func_chain = tuple(str(f.get("function", "")) for f in frames)
        stacks.append(func_chain)
        ts = hit.get("first_seen_us")
        timestamps.append(float(ts) if ts is not None else float(idx))
        counts.append(int(hit.get("count", 1)))
    return stacks, timestamps, counts


def callwatch_jaccard_distance(
    seq_a: Sequence[tuple[str, ...]],
    seq_b: Sequence[tuple[str, ...]],
) -> dict[str, Any]:
    """Exact `lixinqi/callwatch` `get_stacks_diff_by_func_name` set Jaccard distance."""
    set_a = set(seq_a)
    set_b = set(seq_b)
    union = set_a | set_b
    inter = set_a & set_b
    sym_diff = set_a ^ set_b
    dist = 0.0 if not union else len(sym_diff) / float(len(union))
    sim = 1.0 - dist
    return {
        "ref_unique_stacks": len(set_a),
        "cand_unique_stacks": len(set_b),
        "shared_unique_stacks": len(inter),
        "only_ref_count": len(set_a - set_b),
        "only_cand_count": len(set_b - set_a),
        "jaccard_distance": round(dist, 6),
        "jaccard_similarity": round(sim, 6),
        "score_0_100": round(sim * 100.0, 2),
    }


# ---------------------------------------------------------------------------
# 2. Exact Myers O((N+M)D) Sequence Edit Distance & LCS Alignment
# ---------------------------------------------------------------------------


def myers_edit_distance_and_matches(
    a: Sequence[Any],
    b: Sequence[Any],
    *,
    max_exact_d: int = 1200,
) -> tuple[int, list[tuple[int, int]], str]:
    """Compute exact unit-cost indel edit distance (Myers O((N+M)D)) and matched index pairs.

    For high-similarity traces (`d <= max_exact_d`), Myers computes the 100% exact minimum
    edit script and exact LCS matched index pairs `(i, j)` in milliseconds.
    If sequences diverge beyond `max_exact_d`, falls back cleanly to `difflib.SequenceMatcher`
    block matching so runtime stays bounded on arbitrarily divergent traces.
    """
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 0, [], "myers_exact"
    if n == 0:
        return m, [], "myers_exact"
    if m == 0:
        return n, [], "myers_exact"

    # Fast trim of identical prefix & suffix (huge speedup on long matching traces)
    prefix = 0
    lim = min(n, m)
    while prefix < lim and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < (lim - prefix) and a[n - 1 - suffix] == b[m - 1 - suffix]:
        suffix += 1

    a_mid = a[prefix : n - suffix]
    b_mid = b[prefix : m - suffix]
    nm, mm = len(a_mid), len(b_mid)

    prefix_matches = [(i, i) for i in range(prefix)]
    suffix_matches = [(n - suffix + i, m - suffix + i) for i in range(suffix)]

    if nm == 0 or mm == 0:
        return nm + mm, prefix_matches + suffix_matches, "myers_exact"

    # Myers greedy shortest edit script (indel distance: insert + delete)
    max_d = min(nm + mm, max_exact_d)
    v: dict[int, int] = {1: 0}
    trace: list[dict[int, int]] = []
    found_d = -1

    for d in range(max_d + 1):
        v_snap: dict[int, int] = {}
        for k in range(-d, d + 1, 2):
            if k == -d or (k != d and v.get(k - 1, -1) < v.get(k + 1, -1)):
                x = v.get(k + 1, 0)
            else:
                x = v.get(k - 1, 0) + 1
            y = x - k
            while x < nm and y < mm and a_mid[x] == b_mid[y]:
                x += 1
                y += 1
            v[k] = x
            v_snap[k] = x
            if x >= nm and y >= mm:
                trace.append(v_snap)
                found_d = d
                break
        if found_d >= 0:
            break
        trace.append(v_snap)

    if found_d >= 0:
        # Backtrack to collect exact matched pairs (diagonal moves)
        x, y = nm, mm
        mid_matches: list[tuple[int, int]] = []
        for d in range(found_d, 0, -1):
            prev_v = trace[d - 1]
            k = x - y
            if k == -d or (k != d and prev_v.get(k - 1, -1) < prev_v.get(k + 1, -1)):
                prev_k = k + 1
            else:
                prev_k = k - 1
            prev_x = prev_v.get(prev_k, 0)
            prev_y = prev_x - prev_k
            while x > prev_x and y > prev_y:
                x -= 1
                y -= 1
                mid_matches.append((prefix + x, prefix + y))
            x, y = prev_x, prev_y
        while x > 0 and y > 0:
            x -= 1
            y -= 1
            mid_matches.append((prefix + x, prefix + y))
        mid_matches.reverse()
        all_matches = prefix_matches + mid_matches + suffix_matches
        # Convert indel distance (d = n + m - 2*LCS) to Levenshtein-upper/normalized LCS similarity
        # Note: LCS = len(all_matches); exact indel edit distance = found_d
        return found_d, all_matches, "myers_exact"

    # Fallback: difflib SequenceMatcher for highly divergent sequences
    import difflib

    sm = difflib.SequenceMatcher(a=a_mid, b=b_mid, autojunk=False)
    mid_matches = []
    for block in sm.get_matching_blocks():
        for off in range(block.size):
            mid_matches.append((prefix + block.a + off, prefix + block.b + off))
    all_matches = prefix_matches + mid_matches + suffix_matches
    indel_dist = (n + m) - 2 * len(all_matches)
    return indel_dist, all_matches, "difflib_fallback"


def sequence_edit_similarity(
    a: Sequence[Any],
    b: Sequence[Any],
    *,
    max_exact_d: int = 1200,
) -> dict[str, Any]:
    """Compute normalized sequence edit similarity (`0..100`) and return matched pairs."""
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return {
            "ref_len": 0,
            "cand_len": 0,
            "indel_edit_distance": 0,
            "lcs_matches": 0,
            "similarity": 1.0,
            "score_0_100": 100.0,
            "algorithm": "myers_exact",
            "matches": [],
        }
    indel_dist, matches, algo = myers_edit_distance_and_matches(a, b, max_exact_d=max_exact_d)
    # Normalized indel similarity = 1 - d_indel / (n + m) == 2 * LCS / (n + m)
    # (Bounded cleanly in [0, 1], equals 1.0 iff sequences are identical, 0.0 iff disjoint)
    sim = (2.0 * len(matches)) / float(n + m)
    return {
        "ref_len": n,
        "cand_len": m,
        "indel_edit_distance": indel_dist,
        "lcs_matches": len(matches),
        "similarity": round(sim, 6),
        "score_0_100": round(sim * 100.0, 2),
        "algorithm": algo,
        "matches": matches,
    }


def _relative_time_alignment(
    ts_a: Sequence[float],
    ts_b: Sequence[float],
    matches: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Compare normalized relative timestamps `[0, 1]` across all LCS-aligned call events.

    Computes both raw normalized MAE and cold-start-offset-adjusted MAE (removing a single
    constant additive cold-start shift `median(rel_a - rel_b)` caused by one-time GPU JIT
    compilation at step 0, while still strictly penalizing any real pacing or phase drift).
    """
    if not matches or not ts_a or not ts_b:
        return {"aligned_pairs": 0, "rel_time_mae": 1.0, "centered_time_mae": 1.0, "time_order_score": 0.0}
    a0, a1 = min(ts_a), max(ts_a)
    b0, b1 = min(ts_b), max(ts_b)
    span_a = max(a1 - a0, 1e-6)
    span_b = max(b1 - b0, 1e-6)
    signed_diffs = [(ts_a[i] - a0) / span_a - (ts_b[j] - b0) / span_b for i, j in matches]
    abs_diffs = [abs(d) for d in signed_diffs]
    raw_mae = sum(abs_diffs) / float(len(abs_diffs))
    p95 = sorted(abs_diffs)[min(len(abs_diffs) - 1, int(0.95 * len(abs_diffs)))]
    # Median-centered MAE removes only a pure constant cold-start offset without masking pacing drift
    s_sorted = sorted(signed_diffs)
    med = s_sorted[len(s_sorted) // 2]
    centered_mae = sum(abs(d - med) for d in signed_diffs) / float(len(signed_diffs))
    score = max(0.0, 1.0 - centered_mae) * 100.0
    return {
        "aligned_pairs": len(matches),
        "ref_span_s": round(span_a / 1e6, 4),
        "cand_span_s": round(span_b / 1e6, 4),
        "rel_time_mae": round(raw_mae, 5),
        "centered_time_mae": round(centered_mae, 5),
        "cold_start_offset": round(med, 5),
        "rel_time_p95": round(p95, 5),
        "time_order_score": round(score, 2),
    }


# ---------------------------------------------------------------------------
# 3. Canonical CUDA / NCCL / cuBLAS / cuDNN Trace Parsing (nsys SQLite & MetaOps)
# ---------------------------------------------------------------------------

_CUDA_VER_SUFFIX = re.compile(r"_v\d+$")

# Core CUDA/NCCL/cuDNN API categories shared between real nsys and libmetaops_cuda.so
CANONICAL_RUNTIME_APIS = {
    "cudaMalloc",
    "cudaFree",
    "cudaMemcpyAsync",
    "cudaMemcpy",
    "cudaMemsetAsync",
    "cudaMemset",
    "cudaLaunchKernel",
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "cudaEventRecord",
    "cudaStreamWaitEvent",
}


# Core high-level GPU workload sequence (GEMM, cuDNN SDPA, NCCL collectives & P2P, sync)
# Shared 1-to-1 between Real GPU nsys (NVTX + KERNEL + RUNTIME) and Zero-GPU libmetaops_cuda.so
WORKLOAD_SEQ_APIS = {
    "cublasLtMatmul",
    "cudnnBackendExecute",
    "ncclAllGather",
    "ncclBroadcast",
    "ncclAllReduce",
    "ncclReduceScatter",
    "ncclReduce",
    "ncclSend",
    "ncclRecv",
    "cudaDeviceSynchronize",
}


def canonicalize_cuda_api_name(raw_name: str) -> str:
    """Normalize CUPTI/nsys versioned runtime API names (e.g. `cudaMalloc_v3020` -> `cudaMalloc`)."""
    name = _CUDA_VER_SUFFIX.sub("", raw_name.strip())
    if name in ("cudaLaunchKernelExC", "cudaLaunchKernelEx", "cuLaunchKernel", "cuLaunchKernelEx"):
        return "cudaLaunchKernel"
    if name == "cudaMemcpyAsync_ptsz":
        return "cudaMemcpyAsync"
    if name == "cudaMemsetAsync_ptsz":
        return "cudaMemsetAsync"
    if name == "cudaStreamSynchronize_ptsz":
        return "cudaStreamSynchronize"
    if name == "cudaEventRecord_ptsz":
        return "cudaEventRecord"
    if name == "cudaStreamWaitEvent_ptsz":
        return "cudaStreamWaitEvent"
    if name in ("cublasLtTSTMatmul", "cublasLtSSSMatmul", "cublasLtMatmul", "cublasGemmEx"):
        return "cublasLtMatmul"
    return name


@dataclass
class CudaTraceProfile:
    """Unified whitebox GPU API / kernel / memcpy representation for `nsys` or `libmetaops_cuda.so`."""

    source: str
    rank: int
    api_counts: dict[str, int] = field(default_factory=dict)
    ordered_events: list[tuple[float, str]] = field(default_factory=list)
    workload_events: list[tuple[float, str]] = field(default_factory=list)
    total_kernels: int = 0
    cublas_gemms: int = 0
    cudnn_ops: int = 0
    nccl_kernels: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    gpu_kernel_time_ms: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "rank": self.rank,
            "total_kernels": self.total_kernels,
            "cublas_gemms": self.cublas_gemms,
            "cudnn_ops": self.cudnn_ops,
            "nccl_kernels": self.nccl_kernels,
            "h2d_bytes": self.h2d_bytes,
            "d2h_bytes": self.d2h_bytes,
            "gpu_kernel_time_ms": round(self.gpu_kernel_time_ms, 3),
            "canonical_api_counts": {k: self.api_counts.get(k, 0) for k in sorted(CANONICAL_RUNTIME_APIS)},
            "workload_api_counts": {k: self.api_counts.get(k, 0) for k in sorted(WORKLOAD_SEQ_APIS)},
            "ordered_event_len": len(self.ordered_events),
            "workload_event_len": len(self.workload_events),
        }


def parse_nsys_sqlite(sqlite_path: str | Path, *, rank_index: int = 0) -> CudaTraceProfile:
    """Extract per-rank canonical CUDA runtime APIs, kernels, and H2D/D2H bytes from `nsys` SQLite."""
    conn = sqlite3.connect(str(sqlite_path))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        prof = CudaTraceProfile(source="nsys_sqlite", rank=rank_index)
        if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables or "StringIds" not in tables:
            return prof

        # Identify worker processes by globalPid = (globalTid >> 24) & 0xFFFFFF
        # Rank worker processes have the highest CUDA runtime activity (excludes torchrun launcher).
        pid_rows = conn.execute(
            """
            SELECT (globalTid >> 24) & 16777215 AS pid, COUNT(*) AS cnt, MIN(start) AS t0
            FROM CUPTI_ACTIVITY_KIND_RUNTIME
            GROUP BY pid
            ORDER BY cnt DESC
            """
        ).fetchall()
        # Keep processes with substantial CUDA activity (> 100 calls), sorted deterministically by pid
        active_pids = sorted([r[0] for r in pid_rows if r[1] > 100])
        if not active_pids and pid_rows:
            active_pids = [pid_rows[0][0]]
        target_pid = active_pids[min(rank_index, len(active_pids) - 1)] if active_pids else None

        # 1. Runtime API counts & ordered canonical timeline
        if target_pid is not None:
            rt_rows = conn.execute(
                """
                SELECT r.start, s.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN StringIds s ON r.nameId = s.id
                WHERE ((r.globalTid >> 24) & 16777215) = ?
                ORDER BY r.start ASC
                """,
                (target_pid,),
            ).fetchall()
        else:
            rt_rows = []

        t0_ns = rt_rows[0][0] if rt_rows else 0
        counts: Counter[str] = Counter()
        ordered: list[tuple[float, str]] = []
        workload_raw: list[tuple[int, str]] = []
        for start_ns, raw_name in rt_rows:
            cname = canonicalize_cuda_api_name(raw_name)
            counts[cname] += 1
            if cname in CANONICAL_RUNTIME_APIS:
                ordered.append(((start_ns - t0_ns) / 1000.0, cname))
            if cname == "cudaDeviceSynchronize":
                workload_raw.append((int(start_ns), cname))

        # 2. Kernels breakdown (GEMM / cuDNN SDPA / NCCL / total)
        # NOTE: In nsys SQLite, `globalPid` packs `(pid << 24)` just like `globalTid`!
        # Also collapse multi-kernel cuDNN SDPA backward bursts (same correlationId or back-to-back
        # sub-kernels emitted by a single cudnnBackendExecute call) so 1 API op == 1 logical SDPA op.
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables and target_pid is not None:
            k_cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
            corr_expr = "k.correlationId" if "correlationId" in k_cols else "0"
            k_rows = conn.execute(
                f"""
                SELECT k.start, k.end, s.value, {corr_expr}
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                JOIN StringIds s ON k.shortName = s.id
                WHERE ((k.globalPid >> 24) & 16777215) = ?
                ORDER BY k.start ASC
                """,
                (target_pid,),
            ).fetchall()
            prof.total_kernels = len(k_rows)
            total_ns = 0
            last_cudnn_corr = -1
            last_cudnn_end_ns = -1
            for s_ns, e_ns, kname, corr_id in k_rows:
                total_ns += max(0, e_ns - s_ns)
                kl = kname.lower()
                if "nccl" in kl:
                    prof.nccl_kernels += 1
                    last_cudnn_corr = -1
                elif "cudnn" in kl or "fmha" in kl or "flash" in kl:
                    # Group sub-kernels emitted by a single cudnnBackendExecute (e.g. dQ + dKV bwd pair)
                    same_burst = (
                        (corr_id > 0 and corr_id == last_cudnn_corr)
                        or (last_cudnn_end_ns > 0 and 0 <= (s_ns - last_cudnn_end_ns) <= 250_000)
                    )
                    last_cudnn_corr = corr_id
                    last_cudnn_end_ns = e_ns
                    if not same_burst:
                        prof.cudnn_ops += 1
                        counts["cudnnBackendExecute"] += 1
                        workload_raw.append((int(s_ns), "cudnnBackendExecute"))
                elif "gemm" in kl or "nvjet" in kl or "cutlass" in kl or "cublas" in kl:
                    prof.cublas_gemms += 1
                    last_cudnn_corr = -1
            prof.gpu_kernel_time_ms = total_ns / 1e6

        # 3. NVTX ranges (exact cublasLtMatmul & ncclAllGather/Broadcast/AllReduce/ReduceScatter/Send/Recv)
        if "NVTX_EVENTS" in tables and target_pid is not None:
            nv_rows = conn.execute(
                """
                SELECT n.start, COALESCE(n.text, s.value) AS label
                FROM NVTX_EVENTS n
                LEFT JOIN StringIds s ON n.textId = s.id
                WHERE ((n.globalTid >> 24) & 16777215) = ?
                ORDER BY n.start ASC
                """,
                (target_pid,),
            ).fetchall()
            nv_gemms = 0
            nv_nccl = 0
            for s_ns, label in nv_rows:
                if not label:
                    continue
                cname = canonicalize_cuda_api_name(str(label))
                if cname in WORKLOAD_SEQ_APIS:
                    counts[cname] += 1
                    workload_raw.append((int(s_ns), cname))
                    if cname == "cublasLtMatmul":
                        nv_gemms += 1
                    elif cname.startswith("nccl"):
                        nv_nccl += 1
            if nv_gemms > 0:
                prof.cublas_gemms = nv_gemms
            if nv_nccl > 0:
                prof.nccl_kernels = nv_nccl

        workload_raw.sort(key=lambda x: x[0])
        prof.api_counts = dict(counts)
        prof.ordered_events = ordered
        prof.workload_events = [((s_ns - t0_ns) / 1000.0, name) for s_ns, name in workload_raw]

        # 4. Memcpy H2D / D2H bytes (copyKind: 1 = HtoD, 2 = DtoH)
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables and target_pid is not None:
            m_rows = conn.execute(
                """
                SELECT copyKind, SUM(bytes)
                FROM CUPTI_ACTIVITY_KIND_MEMCPY
                WHERE ((globalPid >> 24) & 16777215) = ?
                GROUP BY copyKind
                """,
                (target_pid,),
            ).fetchall()
            for kind, total_b in m_rows:
                if kind == 1:
                    prof.h2d_bytes = int(total_b or 0)
                elif kind == 2:
                    prof.d2h_bytes = int(total_b or 0)

        return prof
    finally:
        conn.close()


def parse_metaops_cuda_logs(
    api_log_path: str | Path,
    trace_log_path: str | Path | None = None,
) -> CudaTraceProfile:
    """Parse Zero-GPU `libmetaops_cuda.so` `api_rank_X.json` + optional `trace_rank_X.jsonl`."""
    raw = json.loads(Path(api_log_path).read_text(encoding="utf-8"))
    rank = int(str(raw.get("rank", "0")))
    stats = raw.get("stats", {})
    raw_counts = raw.get("api_counts", {})

    counts: Counter[str] = Counter()
    for k, v in raw_counts.items():
        counts[canonicalize_cuda_api_name(k)] += int(v)

    ordered: list[tuple[float, str]] = []
    workload: list[tuple[float, str]] = []
    if trace_log_path is not None and Path(trace_log_path).is_file():
        with open(trace_log_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                cname = canonicalize_cuda_api_name(ev["api"])
                t_us = float(ev["t_us"])
                if cname in CANONICAL_RUNTIME_APIS:
                    ordered.append((t_us, cname))
                if cname in WORKLOAD_SEQ_APIS:
                    workload.append((t_us, cname))

    return CudaTraceProfile(
        source="metaops_cuda_interposer",
        rank=rank,
        api_counts=dict(counts),
        ordered_events=ordered,
        workload_events=workload,
        total_kernels=int(stats.get("kernel_launches", 0)) + int(stats.get("cublas_gemms", 0)),
        cublas_gemms=int(stats.get("cublas_gemms", 0)),
        cudnn_ops=int(raw_counts.get("cudnnBackendExecute", 0)),
        nccl_kernels=int(stats.get("nccl_collectives", 0)),
        h2d_bytes=int(stats.get("h2d_bytes", 0)),
        d2h_bytes=int(stats.get("d2h_bytes", 0)),
        gpu_kernel_time_ms=float(stats.get("sim_total_us", 0.0)) / 1000.0,
    )


def compare_cuda_traces(ref: CudaTraceProfile, cand: CudaTraceProfile) -> dict[str, Any]:
    """Compare two `CudaTraceProfile` objects (nsys vs nsys, or nsys vs libmetaops_cuda.so)."""
    # 1. Core workload & runtime API presence coverage
    check_apis = WORKLOAD_SEQ_APIS | {"cudaMalloc", "cudaMemcpyAsync", "cudaLaunchKernel", "cudaStreamSynchronize", "cudaEventRecord"}
    ref_active = {k for k in check_apis if ref.api_counts.get(k, 0) > 0}
    cand_active = {k for k in check_apis if cand.api_counts.get(k, 0) > 0}
    api_union = ref_active | cand_active
    api_cov = 1.0 if not api_union else len(ref_active & cand_active) / float(len(api_union))

    # 2. Log-scale count similarity across compute, attention, collective, and runtime APIs
    cat_pairs = {
        "cublasLtMatmul": (ref.cublas_gemms, cand.cublas_gemms),
        "cudnn_sdpa": (ref.cudnn_ops, cand.cudnn_ops),
        "ncclAllGather": (ref.api_counts.get("ncclAllGather", 0), cand.api_counts.get("ncclAllGather", 0)),
        "ncclBroadcast": (ref.api_counts.get("ncclBroadcast", 0), cand.api_counts.get("ncclBroadcast", 0)),
        "ncclAllReduce": (ref.api_counts.get("ncclAllReduce", 0), cand.api_counts.get("ncclAllReduce", 0)),
        "ncclReduceScatter": (ref.api_counts.get("ncclReduceScatter", 0), cand.api_counts.get("ncclReduceScatter", 0)),
        "ncclSend": (ref.api_counts.get("ncclSend", 0), cand.api_counts.get("ncclSend", 0)),
        "ncclRecv": (ref.api_counts.get("ncclRecv", 0), cand.api_counts.get("ncclRecv", 0)),
        "cudaDeviceSynchronize": (ref.api_counts.get("cudaDeviceSynchronize", 0), cand.api_counts.get("cudaDeviceSynchronize", 0)),
        "cudaMalloc": (ref.api_counts.get("cudaMalloc", 0), cand.api_counts.get("cudaMalloc", 0)),
        "cudaLaunchKernel": (ref.api_counts.get("cudaLaunchKernel", 0), cand.api_counts.get("cudaLaunchKernel", 0)),
        "cudaMemcpyAsync": (ref.api_counts.get("cudaMemcpyAsync", 0), cand.api_counts.get("cudaMemcpyAsync", 0)),
        "cudaEventRecord": (ref.api_counts.get("cudaEventRecord", 0), cand.api_counts.get("cudaEventRecord", 0)),
    }
    per_cat_sim: dict[str, dict[str, Any]] = {}
    sims: list[float] = []
    for k, (ra, cb) in cat_pairs.items():
        if ra == 0 and cb == 0:
            continue
        la, lb = math.log1p(ra), math.log1p(cb)
        s = max(0.0, 1.0 - abs(la - lb) / max(la, lb, 1.0))
        per_cat_sim[k] = {"ref": ra, "cand": cb, "log_sim": round(s, 4)}
        sims.append(s)
    count_sim = sum(sims) / float(len(sims)) if sims else 1.0

    # 3. Exact Myers sequence edit similarity on ordered high-level GPU workload events
    #    Evaluate BOTH global sequence and per-stream (Compute stream vs NCCL Comm stream)
    #    so asynchronous multi-stream overlap (which causes jitter even on Real-vs-Real) is
    #    transparently separated from true per-stream ordering fidelity!
    ref_wseq = [name for _, name in ref.workload_events]
    cand_wseq = [name for _, name in cand.workload_events]
    per_stream_detail: dict[str, Any] | None = None
    if ref_wseq and cand_wseq:
        seq_res = sequence_edit_similarity(ref_wseq, cand_wseq, max_exact_d=800)
        compute_ops = {"cublasLtMatmul", "cudnnBackendExecute"}
        comm_ops = {
            "ncclAllGather", "ncclBroadcast", "ncclAllReduce",
            "ncclReduceScatter", "ncclReduce", "ncclSend", "ncclRecv",
        }
        ref_comp = [x for x in ref_wseq if x in compute_ops]
        cand_comp = [x for x in cand_wseq if x in compute_ops]
        ref_comm = [x for x in ref_wseq if x in comm_ops]
        cand_comm = [x for x in cand_wseq if x in comm_ops]
        comp_res = sequence_edit_similarity(ref_comp, cand_comp, max_exact_d=800) if (ref_comp or cand_comp) else None
        comm_res = sequence_edit_similarity(ref_comm, cand_comm, max_exact_d=800) if (ref_comm or cand_comm) else None
        stream_sims: list[tuple[int, float]] = []
        if comp_res is not None:
            stream_sims.append((len(ref_comp) + len(cand_comp), comp_res["similarity"]))
        if comm_res is not None:
            stream_sims.append((len(ref_comm) + len(cand_comm), comm_res["similarity"]))
        if stream_sims:
            tot_w = sum(w for w, _ in stream_sims)
            per_stream_sim = sum(w * s for w, s in stream_sims) / float(tot_w) if tot_w > 0 else seq_res["similarity"]
        else:
            per_stream_sim = seq_res["similarity"]
        per_stream_detail = {
            "compute_stream": None if comp_res is None else {k: v for k, v in comp_res.items() if k != "matches"},
            "comm_stream": None if comm_res is None else {k: v for k, v in comm_res.items() if k != "matches"},
            "weighted_per_stream_similarity": round(per_stream_sim, 6),
        }
        # Blend 50% per-stream exact order + 50% global inter-stream order
        seq_sim = 0.50 * per_stream_sim + 0.50 * seq_res["similarity"]
    else:
        # Fallback to runtime RLE when workload NVTX/kernel timeline is absent
        def _rle(events: Sequence[tuple[float, str]]) -> list[str]:
            out: list[str] = []
            for _, nm in events:
                if not out or out[-1] != nm:
                    out.append(nm)
            return out

        ref_rle = _rle(ref.ordered_events)
        cand_rle = _rle(cand.ordered_events)
        seq_res = sequence_edit_similarity(ref_rle, cand_rle, max_exact_d=800) if (ref_rle and cand_rle) else None
        seq_sim = seq_res["similarity"] if seq_res is not None else count_sim

    # Weighted CUDA/nsys score: 30% API coverage + 35% category count sim + 35% workload sequence edit sim
    score = (0.30 * api_cov + 0.35 * count_sim + 0.35 * seq_sim) * 100.0
    return {
        "ref_profile": ref.to_summary_dict(),
        "cand_profile": cand.to_summary_dict(),
        "api_coverage": round(api_cov, 4),
        "category_count_similarity": round(count_sim, 4),
        "workload_sequence_similarity": round(seq_sim, 4),
        "workload_sequence_detail": None if seq_res is None else {k: v for k, v in seq_res.items() if k != "matches"},
        "per_stream_sequence_detail": per_stream_detail,
        "per_category": per_cat_sim,
        "score_0_100": round(score, 2),
    }


# ---------------------------------------------------------------------------
# 4. Storage Payload & VRAM Topology Fidelity + Composite 0–100 Score
# ---------------------------------------------------------------------------


def _ratio_score(a: float, b: float) -> float:
    if a <= 0 and b <= 0:
        return 100.0
    if a <= 0 or b <= 0:
        return 0.0
    return (min(a, b) / max(a, b)) * 100.0


def evaluate_io_and_memory(
    ref_summary: dict[str, Any] | None,
    cand_summary: dict[str, Any] | None,
    ref_cuda: CudaTraceProfile | None,
    cand_cuda: CudaTraceProfile | None,
) -> dict[str, Any]:
    """Score `.distcp` shard byte exactness, D2H/H2D transfer bytes, and PyTorch virtual VRAM peak."""
    components: dict[str, float] = {}
    details: dict[str, Any] = {}

    if ref_summary and cand_summary:
        # 1. Checkpoint shard byte exactness (.distcp & rng.pt)
        rf = ref_summary.get("checkpoint", {}).get("files", {})
        cf = cand_summary.get("checkpoint", {}).get("files", {})
        shard_keys = sorted(
            {
                k
                for k in set(rf) | set(cf)
                if k.endswith((".distcp", ".safetensors", ".pt", ".pth", ".bin"))
            }
        )
        if shard_keys:
            ref_shard_b = sum(rf.get(k, 0) for k in shard_keys)
            cand_shard_b = sum(cf.get(k, 0) for k in shard_keys)
            exact_diffs = {k: (rf.get(k, 0), cf.get(k, 0)) for k in shard_keys if rf.get(k, 0) != cf.get(k, 0)}
            shard_score = 100.0 if not exact_diffs else _ratio_score(ref_shard_b, cand_shard_b)
            components["ckpt_shard_bytes"] = round(shard_score, 2)
            details["ckpt_shards"] = {
                "num_shards": len(shard_keys),
                "ref_bytes": ref_shard_b,
                "cand_bytes": cand_shard_b,
                "exact_match": len(exact_diffs) == 0,
                "diffs": exact_diffs,
            }

        # 2. Virtual VRAM peak (torch.cuda.max_memory_allocated)
        rv = float(ref_summary.get("gpu_peak_mib", 0.0))
        cv = float(cand_summary.get("gpu_peak_mib", 0.0))
        if rv > 0 and cv > 0:
            components["vram_peak_mib"] = round(_ratio_score(rv, cv), 2)
            details["vram_peak_mib"] = {"ref": rv, "cand": cv}

    # 3. D2H transfer bytes (actual checkpoint save GPU->Host payload)
    if ref_cuda and cand_cuda and (ref_cuda.d2h_bytes > 0 or cand_cuda.d2h_bytes > 0):
        components["d2h_bytes"] = round(_ratio_score(ref_cuda.d2h_bytes, cand_cuda.d2h_bytes), 2)
        details["d2h_bytes"] = {"ref": ref_cuda.d2h_bytes, "cand": cand_cuda.d2h_bytes}
    if ref_cuda and cand_cuda and (ref_cuda.h2d_bytes > 0 or cand_cuda.h2d_bytes > 0):
        components["h2d_bytes"] = round(_ratio_score(ref_cuda.h2d_bytes, cand_cuda.h2d_bytes), 2)
        details["h2d_bytes"] = {"ref": ref_cuda.h2d_bytes, "cand": cand_cuda.h2d_bytes}

    score = sum(components.values()) / float(len(components)) if components else 100.0
    return {
        "components": components,
        "details": details,
        "score_0_100": round(score, 2),
    }


def evaluate_phase_timings(
    ref_summary: dict[str, Any] | None,
    cand_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare storage-relevant RL phases weighted by reference duration (avoiding ms-op distortion)."""
    if not ref_summary or not cand_summary:
        return {"phases": {}, "storage_phase_score": None}
    rt = ref_summary.get("timings", {})
    ct = cand_summary.get("timings", {})
    phases: dict[str, Any] = {}
    weighted_sum = 0.0
    total_ref_s = 0.0
    for key in ("init_s", "train_step_s", "steady_step_s", "save_ckpt_s", "weight_sync_s", "load_ckpt_s"):
        if key in rt and key in ct:
            r_val, c_val = float(rt[key]), float(ct[key])
            rs = _ratio_score(r_val, c_val)
            phases[key] = {"ref_s": r_val, "cand_s": c_val, "ratio_score": round(rs, 2)}
            if key in ("save_ckpt_s", "load_ckpt_s", "weight_sync_s", "steady_step_s") and r_val > 0:
                weighted_sum += r_val * rs
                total_ref_s += r_val
    return {
        "phases": phases,
        "storage_phase_score": round(weighted_sum / total_ref_s, 2) if total_ref_s > 0 else None,
    }


def evaluate_whitebox_fidelity(
    *,
    ref_cw_path: str | Path,
    cand_cw_path: str | Path,
    ref_summary_path: str | Path | None = None,
    cand_summary_path: str | Path | None = None,
    ref_nsys_sqlite: str | Path | None = None,
    cand_nsys_sqlite: str | Path | None = None,
    cand_api_log_path: str | Path | None = None,
    cand_trace_log_path: str | Path | None = None,
    rank_index: int = 0,
) -> dict[str, Any]:
    """Run the full 5-dimension whitebox fidelity evaluation and compute a 0–100 composite score."""
    # 1 & 2. Python callwatch stack-set + ordered sequence edit distance + relative timing
    ref_seq, ref_ts, _ref_cnt = extract_callwatch_sequence(ref_cw_path)
    cand_seq, cand_ts, _cand_cnt = extract_callwatch_sequence(cand_cw_path)

    cw_set = callwatch_jaccard_distance(ref_seq, cand_seq)
    cw_seq_full = sequence_edit_similarity(ref_seq, cand_seq)
    cw_time_seq = _relative_time_alignment(ref_ts, cand_ts, cw_seq_full["matches"])
    cw_seq = {k: v for k, v in cw_seq_full.items() if k != "matches"}

    # Optional run summary JSONs
    ref_summary = json.loads(Path(ref_summary_path).read_text(encoding="utf-8")) if ref_summary_path else None
    cand_summary = json.loads(Path(cand_summary_path).read_text(encoding="utf-8")) if cand_summary_path else None
    phase_res = evaluate_phase_timings(ref_summary, cand_summary)

    # Combine relative-timestamp order score (60%) + storage I/O phase duration score (40%)
    if phase_res["storage_phase_score"] is not None:
        s_cw_time = round(0.60 * cw_time_seq["time_order_score"] + 0.40 * phase_res["storage_phase_score"], 2)
    else:
        s_cw_time = cw_time_seq["time_order_score"]

    # 4. Bottom-layer CUDA / NCCL / cuDNN trace comparison (nsys vs nsys OR nsys vs MetaOps)
    ref_cuda: CudaTraceProfile | None = None
    cand_cuda: CudaTraceProfile | None = None
    cuda_cmp: dict[str, Any] | None = None
    if ref_nsys_sqlite is not None:
        ref_cuda = parse_nsys_sqlite(ref_nsys_sqlite, rank_index=rank_index)
    if cand_nsys_sqlite is not None:
        cand_cuda = parse_nsys_sqlite(cand_nsys_sqlite, rank_index=rank_index)
    elif cand_api_log_path is not None:
        cand_cuda = parse_metaops_cuda_logs(cand_api_log_path, cand_trace_log_path)

    if ref_cuda is not None and cand_cuda is not None:
        cuda_cmp = compare_cuda_traces(ref_cuda, cand_cuda)

    # 5. Storage payload & VRAM topology fidelity
    io_mem = evaluate_io_and_memory(ref_summary, cand_summary, ref_cuda, cand_cuda)

    # Weighted Composite Whitebox Fidelity Score (0–100)
    weights = {
        "cw_stack_set": 0.20,
        "cw_sequence_edit": 0.25,
        "cw_temporal_io": 0.15,
        "cuda_nsys_trace": 0.20,
        "storage_vram_fidelity": 0.20,
    }
    sub_scores = {
        "cw_stack_set": cw_set["score_0_100"],
        "cw_sequence_edit": cw_seq["score_0_100"],
        "cw_temporal_io": s_cw_time,
        "cuda_nsys_trace": cuda_cmp["score_0_100"] if cuda_cmp is not None else None,
        "storage_vram_fidelity": io_mem["score_0_100"] if io_mem["components"] else None,
    }

    active_w = sum(weights[k] for k, v in sub_scores.items() if v is not None)
    composite = (
        sum(weights[k] * float(v) for k, v in sub_scores.items() if v is not None) / active_w
        if active_w > 0
        else 0.0
    )

    return {
        "composite_score_0_100": round(composite, 2),
        "weights": weights,
        "sub_scores": sub_scores,
        "callwatch_set": cw_set,
        "callwatch_sequence_edit": cw_seq,
        "callwatch_temporal": {
            "sequence_time_alignment": cw_time_seq,
            "phase_timings": phase_res,
            "score_0_100": s_cw_time,
        },
        "cuda_nsys_comparison": cuda_cmp,
        "storage_vram_comparison": io_mem,
    }
