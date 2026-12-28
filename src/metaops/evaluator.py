"""Whitebox Fidelity Evaluator for Zero-GPU AI Storage & Compute Simulation.

Compares a Reference run (Real GPU) against a Candidate run (either a 2nd Real GPU run
to establish the Real-vs-Real Self-Consistency Ceiling, or our Zero-GPU Blackbox Simulator)
across five universal, zero-instrumentation whitebox dimensions:

  Core Business Metrics (70%):
    1. timing_order     (40%): Universal timing & pacing fidelity from `callwatch` timestamps
                               (1/3 centered relative-timestamp MAE + 1/3 K-segment interval
                               duration ratio + 1/3 end-to-end wall-clock span ratio)
    2. transfer_volume  (30%): Data transfer volume fidelity (Checkpoint disk bytes + D2H + H2D)

  Execution Path Metrics (30%):
    3. cuda_rp_expr     (10%): Single-timeline PyTorch-direct CUDA Runtime API structural similarity
                               via `lixinqi/rp_expr` (`1 - get_deduped_structural_diff(E_A, E_B)`),
                               filtering out closed-source NVIDIA library internals (`nccl`/`cublas`/`cudnn`)
    4. cw_sequence_edit (10%): Python chronological call-stack sequence similarity via exact
                               Myers O((N+M)D) LCS edit distance (`2 * LCS / (|A| + |B|)`)
    5. cw_stack_set     (10%): Python call-stack weighted symmetric difference matching latest
                               `lixinqi/callwatch` (`StackInfo` with `stack2repeated_count`):
                               `1 - mean_{s in U}(|c_a(s) - c_b(s)| / (c_a(s) + c_b(s)))`
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
    counts_a: Sequence[int] | None = None,
    counts_b: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Latest `lixinqi/callwatch` (`get_stacks_diff_by_func_name`) count-weighted stack distance.

    Aggregates repeated hit counts per unique function-name tuple (`stack2repeated_count`).
    For every stack `s` in `U = A | B`, its contribution is:
        p(s) = |c_a(s) - c_b(s)| / (c_a(s) + c_b(s))
    Exact match (same stack & count) -> 0; partial match (same stack, different count) -> (0, 1);
    one-sided stack -> 1. Total distance is `fsum(p(s)) / |U|`.
    """
    ca: dict[tuple[str, ...], int] = {}
    for idx, st in enumerate(seq_a):
        c = int(counts_a[idx]) if counts_a is not None else 1
        ca[st] = ca.get(st, 0) + max(1, c)

    cb: dict[tuple[str, ...], int] = {}
    for idx, st in enumerate(seq_b):
        c = int(counts_b[idx]) if counts_b is not None else 1
        cb[st] = cb.get(st, 0) + max(1, c)

    set_a = set(ca)
    set_b = set(cb)
    union = set_a | set_b
    inter = set_a & set_b

    exact_matches = 0
    partial_diffs: list[dict[str, Any]] = []
    contributions: list[float] = []
    for st in sorted(union):
        va = ca.get(st, 0)
        vb = cb.get(st, 0)
        p = abs(va - vb) / float(va + vb)
        contributions.append(p)
        if va > 0 and vb > 0:
            if va == vb:
                exact_matches += 1
            else:
                partial_diffs.append(
                    {
                        "stack": "->".join(st[-3:]),
                        "ref_count": va,
                        "cand_count": vb,
                        "contribution": round(p, 4),
                    }
                )

    dist = 0.0 if not union else math.fsum(contributions) / float(len(union))
    sim = 1.0 - dist
    raw_jaccard_dist = 0.0 if not union else len(set_a ^ set_b) / float(len(union))
    partial_diffs.sort(key=lambda x: (-x["contribution"], x["stack"]))
    return {
        "ref_unique_stacks": len(set_a),
        "cand_unique_stacks": len(set_b),
        "union_unique_stacks": len(union),
        "shared_unique_stacks": len(inter),
        "exact_match_stacks": exact_matches,
        "partial_match_stacks": len(partial_diffs),
        "only_ref_count": len(set_a - set_b),
        "only_cand_count": len(set_b - set_a),
        "weighted_stack_distance": round(dist, 6),
        "jaccard_distance": round(raw_jaccard_dist, 6),
        "jaccard_similarity": round(sim, 6),
        "score_0_100": round(sim * 100.0, 2),
        "top_partial_diffs": partial_diffs[:10],
        "sample_only_ref": ["->".join(st[-3:]) for st in sorted(set_a - set_b)[:5]],
        "sample_only_cand": ["->".join(st[-3:]) for st in sorted(set_b - set_a)[:5]],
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
    *,
    num_segments: int = 8,
    min_segment_us: float = 20_000.0,
) -> dict[str, Any]:
    """Compare global timing order, K-segment interval durations, and wall-clock span.

    All three sub-metrics are 100% universal (derived purely from LCS-aligned `callwatch`
    timestamps with zero manual phase tags):
      1. `time_order_score`: `1 - MAE_centered` over normalized `[0, 1]` relative timestamps
      2. `segment_duration_score`: mean `min(dt_a, dt_b) / max(dt_a, dt_b)` across `K=8`
         equal-count segments (filtering micro-jitter segments `< 20 ms`), preventing long
         checkpoint I/O from masking compute step-pacing or cold-start speed gaps
      3. `wall_span_score`: end-to-end wall-clock span ratio `min(T_a, T_b) / max(T_a, T_b)`
    """
    if not matches or not ts_a or not ts_b:
        return {
            "aligned_pairs": 0,
            "rel_time_mae": 1.0,
            "centered_time_mae": 1.0,
            "time_order_score": 0.0,
            "segment_duration_score": 0.0,
            "wall_span_score": 0.0,
            "segments": [],
        }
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
    span_ratio = (min(span_a, span_b) / max(span_a, span_b)) * 100.0 if max(span_a, span_b) > 0 else 100.0

    # K-segment interval duration ratio (prevents long I/O phases from masking compute pacing error)
    n_m = len(matches)
    k_seg = min(num_segments, max(1, n_m // 20))
    seg_details: list[dict[str, Any]] = []
    seg_ratios: list[float] = []
    if n_m >= 2:
        for s_idx in range(k_seg):
            lo = (s_idx * (n_m - 1)) // k_seg
            hi = ((s_idx + 1) * (n_m - 1)) // k_seg
            if hi <= lo:
                continue
            ia0, ib0 = matches[lo]
            ia1, ib1 = matches[hi]
            dt_a = max(0.0, ts_a[ia1] - ts_a[ia0])
            dt_b = max(0.0, ts_b[ib1] - ts_b[ib0])
            mx = max(dt_a, dt_b)
            if mx < min_segment_us:
                continue
            r_seg = (min(dt_a, dt_b) / mx) * 100.0
            seg_ratios.append(r_seg)
            seg_details.append(
                {
                    "seg": s_idx,
                    "ref_s": round(dt_a / 1e6, 4),
                    "cand_s": round(dt_b / 1e6, 4),
                    "ratio_score": round(r_seg, 2),
                }
            )
    seg_score = (sum(seg_ratios) / float(len(seg_ratios))) if seg_ratios else span_ratio

    return {
        "aligned_pairs": len(matches),
        "ref_span_s": round(span_a / 1e6, 4),
        "cand_span_s": round(span_b / 1e6, 4),
        "wall_span_score": round(span_ratio, 2),
        "segment_duration_score": round(seg_score, 2),
        "active_segments": len(seg_ratios),
        "segments": seg_details,
        "rel_time_mae": round(raw_mae, 5),
        "centered_time_mae": round(centered_mae, 5),
        "cold_start_offset": round(med, 5),
        "rel_time_p95": round(p95, 5),
        "time_order_score": round(score, 2),
    }


# ---------------------------------------------------------------------------
# 2b. Structural Distance via `lixinqi/rp_expr` (`get_deduped_structural_diff`)
# ---------------------------------------------------------------------------


def _fallback_rp_expr_structural_diff(
    a_ids: list[int],
    b_ids: list[int],
    *,
    window_size: int = 8,
) -> float | None:
    """Pure-Python fallback implementing joint window-k repeat-pattern folding & reachable set diff.

    Used only when `lixinqi/rp_expr` (which depends on `torch`) is not installed in the current
    environment. Whenever `rp_expr` is importable, `rp_expr.get_deduped_structural_diff` is called
    directly.
    """
    if not a_ids and not b_ids:
        return None
    if not a_ids or not b_ids:
        return 1.0

    sep = -1
    seq = list(a_ids) + [sep] + list(b_ids)
    next_sym = max(max(a_ids), max(b_ids)) + 1
    sym_children: dict[int, tuple[int, ...]] = {}

    while True:
        best_score = 0
        best_pat: tuple[int, ...] | None = None
        best_starts: list[int] = []
        n = len(seq)
        max_len = min(window_size, n // 2)
        if max_len < 2:
            break

        for L in range(2, max_len + 1):
            positions: dict[tuple[int, ...], list[int]] = {}
            for i in range(n - L + 1):
                sub = tuple(seq[i : i + L])
                if sep in sub:
                    continue
                positions.setdefault(sub, []).append(i)
            for pat, idxs in positions.items():
                if len(idxs) < 2:
                    continue
                disjoint: list[int] = []
                last_end = -1
                for pos in idxs:
                    if pos >= last_end:
                        disjoint.append(pos)
                        last_end = pos + L
                if len(disjoint) < 2:
                    continue
                sc = (L - 1) * (len(disjoint) - 1)
                if sc > best_score:
                    best_score = sc
                    best_pat = pat
                    best_starts = disjoint

        if best_pat is None:
            break

        sym_id = next_sym
        next_sym += 1
        sym_children[sym_id] = best_pat
        L = len(best_pat)
        start_set = set(best_starts)
        new_seq: list[int] = []
        i = 0
        while i < n:
            if i in start_set:
                new_seq.append(sym_id)
                i += L
            else:
                new_seq.append(seq[i])
                i += 1
        seq = new_seq

    sep_idx = seq.index(sep)
    left_root = seq[:sep_idx]
    right_root = seq[sep_idx + 1 :]

    def _reachable(tokens: list[int]) -> set[int]:
        visited: set[int] = set()
        stack = list(tokens)
        while stack:
            tok = stack.pop()
            if tok in visited:
                continue
            visited.add(tok)
            if tok in sym_children:
                stack.extend(sym_children[tok])
        return visited

    set_a = _reachable(left_root)
    set_b = _reachable(right_root)
    union = set_a | set_b
    if not union:
        return None
    return len(set_a ^ set_b) / float(len(union))


def rp_expr_structural_similarity(
    seq_a: Sequence[Any],
    seq_b: Sequence[Any],
    *,
    window_size: int = 8,
) -> dict[str, Any]:
    """Compute structural similarity `1 - get_deduped_structural_diff(a, b)` via `lixinqi/rp_expr`."""
    vocab: dict[Any, int] = {}

    def _encode(seq: Sequence[Any]) -> list[int]:
        return [vocab.setdefault(item, len(vocab)) for item in seq]

    a_ids = _encode(seq_a)
    b_ids = _encode(seq_b)

    backend = "rp_expr_fallback"
    try:
        from rp_expr import get_deduped_structural_diff  # type: ignore[import-not-found]

        diff = get_deduped_structural_diff(a_ids, b_ids)
        backend = "lixinqi/rp_expr"
    except Exception:
        diff = _fallback_rp_expr_structural_diff(a_ids, b_ids, window_size=window_size)

    if diff is None:
        diff = 0.0
    sim = max(0.0, min(1.0, 1.0 - float(diff)))
    return {
        "ref_len": len(a_ids),
        "cand_len": len(b_ids),
        "vocab_size": len(vocab),
        "structural_diff": round(float(diff), 6),
        "similarity": round(sim, 6),
        "score_0_100": round(sim * 100.0, 2),
        "backend": backend,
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
    if name in ("cudaEventRecord_ptsz", "cudaEventRecordWithFlags", "cudaEventRecordWithFlags_ptsz"):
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
    """Extract per-rank canonical CUDA runtime APIs, kernels, and H2D/D2H bytes from `nsys` SQLite.

    Supports both:
      1. Real GPU `nsys profile -t cuda,nvtx,cublas,cudnn` (reads `CUPTI_ACTIVITY_KIND_RUNTIME`,
         stripping closed-source NVIDIA library internals inside `cublas`/`nccl`/`cudnn`).
      2. Zero-GPU `nsys profile -t nvtx` with `libmetaops_cuda.so` (`METAOPS_CUDA_NVTX=1`),
         reading unified Runtime, Driver and library NVTX ranges (and legacy `metaops_cuda` captures).
    """
    conn = sqlite3.connect(str(sqlite_path))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        prof = CudaTraceProfile(source="nsys_sqlite", rank=rank_index)
        has_cupti_rt = "CUPTI_ACTIVITY_KIND_RUNTIME" in tables and "StringIds" in tables
        cupti_rt_count = 0
        if has_cupti_rt:
            cupti_rt_count = int(conn.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()[0])

        # Fallback path: Zero-GPU `nsys profile -t nvtx` (`libmetaops_cuda.so` NVTX instrumentation)
        if cupti_rt_count == 0 and "NVTX_EVENTS" in tables:
            prof.source = "nsys_nvtx_zero_gpu"
            nv_columns = {r[1] for r in conn.execute("PRAGMA table_info(NVTX_EVENTS)")}
            # Restrict process selection as well as event selection to API domains.
            domain_clause = ""
            domains = {}
            if "domainId" in nv_columns:
                domains = {
                    int(d): name
                    for d, name in conn.execute(
                        "SELECT DISTINCT domainId, text FROM NVTX_EVENTS WHERE eventType=75 "
                        "AND text IN ('metaops.runtime', 'metaops.driver', 'metaops.library')"
                    )
                }
                if domains:
                    domain_clause = " AND n.domainId IN (" + ",".join(map(str, domains)) + ")"
                    if "category" in nv_columns:
                        domain_clause += " AND n.category = 1"
            nv_pid_rows = conn.execute(
                f"""
                SELECT (n.globalTid >> 24) & 16777215 AS pid, COUNT(*) AS cnt
                FROM NVTX_EVENTS n
                WHERE n.eventType IN (59,60){domain_clause}
                GROUP BY pid
                ORDER BY cnt DESC
                """
            ).fetchall()
            active_pids = sorted([r[0] for r in nv_pid_rows if r[1] > 5])
            if not active_pids and nv_pid_rows:
                active_pids = [nv_pid_rows[0][0]]
            target_pid = active_pids[min(rank_index, len(active_pids) - 1)] if active_pids else None
            if target_pid is None:
                return prof
            has_sids = "StringIds" in tables and "textId" in nv_columns
            label = "COALESCE(n.text, s.value)" if has_sids else "n.text"
            join = "LEFT JOIN StringIds s ON n.textId = s.id" if has_sids else ""
            domain = "n.domainId" if domain_clause else "NULL"
            nv_rows = conn.execute(
                f"""
                SELECT n.start, {label}, {domain}
                FROM NVTX_EVENTS n {join}
                WHERE ((n.globalTid >> 24) & 16777215) = ? AND n.eventType IN (59,60){domain_clause}
                ORDER BY n.start ASC
                """,
                (target_pid,),
            )
            t0_ns = None
            raw_counts: Counter[str] = Counter()
            counts: Counter[str] = Counter()
            ordered: list[tuple[float, str]] = []
            workload: list[tuple[float, str]] = []
            for start_ns, raw_lbl, domain_id in nv_rows:
                if t0_ns is None:
                    t0_ns = start_ns
                if not raw_lbl or raw_lbl == "metaops_cuda":
                    continue
                # Preserve the public entry names. Legacy normalization would
                # otherwise fold cuLaunchKernel into its Runtime counterpart.
                if domains:
                    raw_counts[raw_lbl] += 1
                cname = (
                    raw_lbl
                    if domains.get(domain_id) == "metaops.driver"
                    else canonicalize_cuda_api_name(raw_lbl)
                )
                counts[cname] += 1
                rel_us = (start_ns - t0_ns) / 1000.0
                if cname in CANONICAL_RUNTIME_APIS:
                    ordered.append((rel_us, cname))
                if cname in WORKLOAD_SEQ_APIS:
                    workload.append((rel_us, cname))
            prof.api_counts = dict(raw_counts if domain_clause else counts)
            prof.ordered_events = ordered
            prof.workload_events = workload
            prof.total_kernels = counts.get("cudaLaunchKernel", 0) + counts.get("cublasLtMatmul", 0)
            prof.cublas_gemms = counts.get("cublasLtMatmul", 0)
            prof.cudnn_ops = counts.get("cudnnBackendExecute", 0)
            prof.nccl_kernels = sum(v for k, v in counts.items() if k.startswith("nccl"))
            return prof

        if not has_cupti_rt:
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

        # 1. Runtime API counts & ordered canonical timeline (filtering out closed-source NVIDIA
        #    library internal sub-calls inside cublas/nccl/cudnn so only PyTorch-direct CPU
        #    Runtime API calls are compared 1-to-1 against Zero-GPU).
        r_cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")}
        has_rt_corr = "correlationId" in r_cols
        if target_pid is not None:
            if has_rt_corr:
                rt_rows = conn.execute(
                    """
                    SELECT r.start, r.end, r.globalTid, s.value, r.correlationId
                    FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                    JOIN StringIds s ON r.nameId = s.id
                    WHERE ((r.globalTid >> 24) & 16777215) = ?
                    ORDER BY r.start ASC
                    """,
                    (target_pid,),
                ).fetchall()
            else:
                rt_rows = [
                    (st, en, gtid, val, -1)
                    for st, en, gtid, val in conn.execute(
                        """
                        SELECT r.start, r.end, r.globalTid, s.value
                        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                        JOIN StringIds s ON r.nameId = s.id
                        WHERE ((r.globalTid >> 24) & 16777215) = ?
                        ORDER BY r.start ASC
                        """,
                        (target_pid,),
                    ).fetchall()
                ]
        else:
            rt_rows = []

        lib_nvtx_ranges: list[tuple[int, int]] = []
        if "NVTX_EVENTS" in tables and target_pid is not None:
            nv_span_rows = conn.execute(
                """
                SELECT n.start, n.end, COALESCE(n.text, s.value) AS label
                FROM NVTX_EVENTS n
                LEFT JOIN StringIds s ON n.textId = s.id
                WHERE ((n.globalTid >> 24) & 16777215) = ? AND n.end > n.start
                ORDER BY n.start ASC
                """,
                (target_pid,),
            ).fetchall()
            for ns_s, ns_e, lbl in nv_span_rows:
                if not lbl:
                    continue
                ls = str(lbl)
                ll = ls.lower()
                if ls.startswith(("nccl", "cublas", "cudnn")) or "cublas" in ll or "nccl" in ll:
                    lib_nvtx_ranges.append((int(ns_s), int(ns_e)))

        # cuDNN v9 graph API (`cudnnBackendExecute`) does not emit NVTX ranges under `nsys -t cudnn`;
        # identify its internal kernel launches via `CUPTI_ACTIVITY_KIND_KERNEL` (`cudnn*` demangled
        # names) and its immediately preceding private scratchpad setup (`cudaFree`/`cudaMalloc`/
        # small `cudaMemsetAsync <= 16 KiB`) so closed-source cuDNN internals match cublas/nccl handling.
        cudnn_kernel_corrs: set[int] = set()
        small_memset_corrs: set[int] = set()
        if has_rt_corr and target_pid is not None:
            if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
                k_cols_pre = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
                if "correlationId" in k_cols_pre:
                    name_col = "demangledName" if "demangledName" in k_cols_pre else "shortName"
                    for cid, kname in conn.execute(
                        f"""
                        SELECT k.correlationId, s.value
                        FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON k.{name_col} = s.id
                        WHERE ((k.globalPid >> 24) & 16777215) = ?
                        """,
                        (target_pid,),
                    ).fetchall():
                        if kname and "cudnn" in str(kname).lower():
                            cudnn_kernel_corrs.add(int(cid))
            if "CUPTI_ACTIVITY_KIND_MEMSET" in tables:
                ms_cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMSET)")}
                if "correlationId" in ms_cols and "bytes" in ms_cols:
                    for cid, nbytes in conn.execute(
                        """
                        SELECT correlationId, bytes
                        FROM CUPTI_ACTIVITY_KIND_MEMSET
                        WHERE ((globalPid >> 24) & 16777215) = ?
                        """,
                        (target_pid,),
                    ).fetchall():
                        if nbytes is not None and int(nbytes) <= 16384:
                            small_memset_corrs.add(int(cid))

        # Mark closed-source library internal runtime rows (cuBLAS/NCCL NVTX + cuDNN v9 internals)
        n_rt = len(rt_rows)
        is_lib_internal = [False] * n_rt
        nv_idx = 0
        n_nv = len(lib_nvtx_ranges)
        for idx_r, (start_ns, end_ns, _tid, raw_name, corr_id) in enumerate(rt_rows):
            while nv_idx < n_nv and lib_nvtx_ranges[nv_idx][1] < start_ns:
                nv_idx += 1
            in_lib = False
            for k_idx in range(nv_idx, min(nv_idx + 8, n_nv)):
                rs_i, re_i = lib_nvtx_ranges[k_idx]
                if rs_i <= start_ns and end_ns <= re_i:
                    in_lib = True
                    break
                if rs_i > start_ns:
                    break
            if in_lib or (corr_id >= 0 and corr_id in cudnn_kernel_corrs):
                is_lib_internal[idx_r] = True

        # Walk immediately backward on the same thread from each cuDNN v9 kernel launch over
        # contiguous private scratchpad setup calls (`cudaFree`, `cudaMalloc`, small
        # `cudaMemsetAsync <= 16 KiB`). Require a cuDNN handle-init marker before stripping
        # `cudaMalloc`/`cudaFree`, and NEVER strip PyTorch CUDACachingAllocator `cudaMalloc`
        # calls preceded by `cudaStreamIsCapturing*`.
        cudnn_init_markers = (
            "cuModuleLoadData",
            "cuLibraryLoadData",
            "cudaStreamCreateWithFlags",
            "cudaHostAlloc",
        )
        if cudnn_kernel_corrs:
            for idx_r, (_, _, tid, _, corr_id) in enumerate(rt_rows):
                if corr_id not in cudnn_kernel_corrs:
                    continue
                j = idx_r - 1
                saw_cudnn_init = False
                while j >= 0:
                    if rt_rows[j][2] != tid:
                        j -= 1
                        continue
                    if is_lib_internal[j]:
                        j -= 1
                        continue
                    raw_j = rt_rows[j][3]
                    if any(raw_j.startswith(m) for m in cudnn_init_markers):
                        saw_cudnn_init = True
                        j -= 1
                        continue
                    prev_cname = canonicalize_cuda_api_name(raw_j)
                    prev_corr = rt_rows[j][4]
                    if prev_cname not in CANONICAL_RUNTIME_APIS:
                        j -= 1
                        continue
                    if prev_cname == "cudaMemsetAsync" and prev_corr in small_memset_corrs:
                        is_lib_internal[j] = True
                        j -= 1
                        continue
                    if prev_cname in ("cudaMalloc", "cudaFree"):
                        if not saw_cudnn_init:
                            break
                        preceded_by_capture = False
                        seen_same_tid = 0
                        k = j - 1
                        while k >= 0 and seen_same_tid < 2:
                            if rt_rows[k][2] == tid:
                                seen_same_tid += 1
                                if rt_rows[k][3].startswith("cudaStreamIsCapturing"):
                                    preceded_by_capture = True
                                    break
                            k -= 1
                        if preceded_by_capture:
                            break
                        is_lib_internal[j] = True
                        j -= 1
                        continue
                    break

        t0_ns = rt_rows[0][0] if rt_rows else 0
        counts: Counter[str] = Counter()
        ordered: list[tuple[float, str]] = []
        workload_raw: list[tuple[int, str]] = []
        for idx_r, (start_ns, _end_ns, _tid, raw_name, _corr_id) in enumerate(rt_rows):
            if is_lib_internal[idx_r]:
                continue
            cname = canonicalize_cuda_api_name(raw_name)
            counts[cname] += 1
            if cname in CANONICAL_RUNTIME_APIS:
                ordered.append(((start_ns - t0_ns) / 1000.0, cname))
            if cname == "cudaDeviceSynchronize":
                workload_raw.append((int(start_ns), cname))

        # 2. Kernels breakdown (GEMM / cuDNN SDPA / NCCL / total)
        # NOTE: In nsys SQLite, `globalPid` packs `(pid << 24)` just like `globalTid`!
        # Join `k.correlationId = r.correlationId` when available so cuDNN SDPA events are placed
        # on the SAME CPU launch clock (`r.start`) as NVTX `cublasLtMatmul` / `nccl*` events,
        # avoiding fake ordering inversions when GPU execution lags behind CPU launch.
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables and target_pid is not None:
            k_cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
            r_cols = {r[1] for r in conn.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")}
            has_corr = "correlationId" in k_cols and "correlationId" in r_cols
            if has_corr:
                k_rows = conn.execute(
                    """
                    SELECT k.start, k.end, s.value, k.correlationId, COALESCE(r.start, k.start) AS launch_ts
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k
                    JOIN StringIds s ON k.shortName = s.id
                    LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON k.correlationId = r.correlationId
                    WHERE ((k.globalPid >> 24) & 16777215) = ?
                    ORDER BY launch_ts ASC, k.start ASC
                    """,
                    (target_pid,),
                ).fetchall()
            else:
                k_rows = conn.execute(
                    """
                    SELECT k.start, k.end, s.value, 0, k.start AS launch_ts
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
            for s_ns, e_ns, kname, corr_id, launch_ns in k_rows:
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
                        workload_raw.append((int(launch_ns), "cudnnBackendExecute"))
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


def compare_cuda_traces(
    ref: CudaTraceProfile,
    cand: CudaTraceProfile,
    *,
    max_runtime_events: int = 50000,
) -> dict[str, Any]:
    """Compare two `CudaTraceProfile` objects on the single true CPU-side CUDA Runtime API timeline.

    The Zero-GPU simulator has no hardware GPU compute/comm streams; the only real shared timeline
    between Real GPU (`nsys` `CUPTI_ACTIVITY_KIND_RUNTIME`, excluding closed-source NVIDIA library
    internals inside `nccl`/`cublas`/`cudnn`) and Zero-GPU (`libmetaops_cuda.so`) is the ordered
    sequence of PyTorch-direct CUDA Runtime API calls:

        S_runtime = (1 - get_deduped_structural_diff(E_A_direct_rt, E_B_direct_rt)) * 100
    """
    core_rt = {
        "cudaMalloc",
        "cudaFree",
        "cudaMemcpyAsync",
        "cudaMemsetAsync",
        "cudaLaunchKernel",
        "cudaStreamSynchronize",
        "cudaDeviceSynchronize",
        "cudaEventRecord",
        "cudaStreamWaitEvent",
    }
    ref_rseq = [name for _, name in ref.ordered_events if name in core_rt][:max_runtime_events]
    cand_rseq = [name for _, name in cand.ordered_events if name in core_rt][:max_runtime_events]

    rp_res = rp_expr_structural_similarity(ref_rseq, cand_rseq)
    api_diff = {
        k: {"ref": ref.api_counts.get(k, 0), "cand": cand.api_counts.get(k, 0)}
        for k in sorted(core_rt)
        if ref.api_counts.get(k, 0) > 0 or cand.api_counts.get(k, 0) > 0
    }
    return {
        "ref_profile": ref.to_summary_dict(),
        "cand_profile": cand.to_summary_dict(),
        "timeline": "direct_cuda_runtime_api",
        "rp_expr": rp_res,
        "direct_api_counts": api_diff,
        "score_0_100": rp_res["score_0_100"],
    }


# ---------------------------------------------------------------------------
# 4. Data Transfer Volume (`搬运量`) & Composite 0–100 Score
# ---------------------------------------------------------------------------


def _ratio_score(a: float, b: float) -> float:
    if a <= 0 and b <= 0:
        return 100.0
    if a <= 0 or b <= 0:
        return 0.0
    return (min(a, b) / max(a, b)) * 100.0


def evaluate_transfer_volume(
    ref_summary: dict[str, Any] | None,
    cand_summary: dict[str, Any] | None,
    ref_cuda: CudaTraceProfile | None,
    cand_cuda: CudaTraceProfile | None,
) -> dict[str, Any]:
    """Score pure data transfer volumes (`搬运量`): Checkpoint disk bytes, D2H bytes, and H2D bytes.

    Virtual VRAM peak (`torch.cuda.max_memory_allocated`) is also recorded under `details` as a
    resource-alignment invariant without mixing memory footprint into transfer volume.
    """
    components: dict[str, float] = {}
    details: dict[str, Any] = {}

    if ref_summary and cand_summary:
        # 1. Checkpoint disk write volume (`.distcp`, `.safetensors`, `.pt`, etc.)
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

        # Auxiliary resource invariant (not mixed into transfer volume)
        rv = float(ref_summary.get("gpu_peak_mib", 0.0))
        cv = float(cand_summary.get("gpu_peak_mib", 0.0))
        if rv > 0 and cv > 0:
            details["vram_peak_mib"] = {
                "ref": rv,
                "cand": cv,
                "ratio_score": round(_ratio_score(rv, cv), 2),
            }

    # 2. D2H transfer bytes (GPU -> Host)
    if ref_cuda and cand_cuda and (ref_cuda.d2h_bytes > 0 or cand_cuda.d2h_bytes > 0):
        components["d2h_bytes"] = round(_ratio_score(ref_cuda.d2h_bytes, cand_cuda.d2h_bytes), 2)
        details["d2h_bytes"] = {"ref": ref_cuda.d2h_bytes, "cand": cand_cuda.d2h_bytes}
    # 3. H2D transfer bytes (Host -> GPU)
    if ref_cuda and cand_cuda and (ref_cuda.h2d_bytes > 0 or cand_cuda.h2d_bytes > 0):
        components["h2d_bytes"] = round(_ratio_score(ref_cuda.h2d_bytes, cand_cuda.h2d_bytes), 2)
        details["h2d_bytes"] = {"ref": ref_cuda.h2d_bytes, "cand": cand_cuda.h2d_bytes}

    score = sum(components.values()) / float(len(components)) if components else 100.0
    return {
        "components": components,
        "details": details,
        "score_0_100": round(score, 2),
    }


# Backward-compatible alias
evaluate_io_and_memory = evaluate_transfer_volume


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
    """Run the 5-dimension whitebox fidelity evaluation with core business metrics highlighted."""
    # 1. Python callwatch count-weighted stack diff + ordered sequence edit distance + universal timing
    ref_seq, ref_ts, ref_cnt = extract_callwatch_sequence(ref_cw_path)
    cand_seq, cand_ts, cand_cnt = extract_callwatch_sequence(cand_cw_path)

    cw_set = callwatch_jaccard_distance(ref_seq, cand_seq, counts_a=ref_cnt, counts_b=cand_cnt)
    cw_seq_full = sequence_edit_similarity(ref_seq, cand_seq)
    cw_time_seq = _relative_time_alignment(ref_ts, cand_ts, cw_seq_full["matches"])
    cw_seq = {k: v for k, v in cw_seq_full.items() if k != "matches"}

    # Universal timing & pacing score (zero manual phase instrumentation):
    # 1/3 global relative call timeline + 1/3 K-segment interval duration ratio + 1/3 wall-clock span ratio
    s_timing_order = round(
        (
            cw_time_seq["time_order_score"]
            + cw_time_seq["segment_duration_score"]
            + cw_time_seq["wall_span_score"]
        )
        / 3.0,
        2,
    )

    # Optional run summary JSONs (for checkpoint disk bytes & auxiliary VRAM check)
    ref_summary = json.loads(Path(ref_summary_path).read_text(encoding="utf-8")) if ref_summary_path else None
    cand_summary = json.loads(Path(cand_summary_path).read_text(encoding="utf-8")) if cand_summary_path else None

    # 2. Bottom-layer GPU trace comparison purely via `lixinqi/rp_expr` structural distance
    ref_cuda: CudaTraceProfile | None = None
    cand_cuda: CudaTraceProfile | None = None
    cuda_cmp: dict[str, Any] | None = None
    if ref_nsys_sqlite is not None:
        ref_cuda = parse_nsys_sqlite(ref_nsys_sqlite, rank_index=rank_index)
    if cand_nsys_sqlite is not None:
        cand_cuda = parse_nsys_sqlite(cand_nsys_sqlite, rank_index=rank_index)
        if cand_api_log_path is not None and cand_cuda.source == "nsys_nvtx_zero_gpu":
            aux = parse_metaops_cuda_logs(cand_api_log_path, None)
            cand_cuda.h2d_bytes = aux.h2d_bytes
            cand_cuda.d2h_bytes = aux.d2h_bytes
            cand_cuda.gpu_kernel_time_ms = aux.gpu_kernel_time_ms
    elif cand_api_log_path is not None:
        cand_cuda = parse_metaops_cuda_logs(cand_api_log_path, cand_trace_log_path)

    if ref_cuda is not None and cand_cuda is not None:
        cuda_cmp = compare_cuda_traces(ref_cuda, cand_cuda)

    # 3. Pure data transfer volume (`搬运量`: Checkpoint disk bytes + D2H + H2D)
    transfer_vol = evaluate_transfer_volume(ref_summary, cand_summary, ref_cuda, cand_cuda)

    # Weighted Composite Whitebox Fidelity Score (0–100):
    # Core business metrics (70%): timing_order (40%) + transfer_volume (30%)
    # Execution path fidelity (30%): cuda_rp_expr (10%) + cw_sequence_edit (10%) + cw_stack_set (10%)
    weights = {
        "timing_order": 0.40,
        "transfer_volume": 0.30,
        "cuda_rp_expr": 0.10,
        "cw_sequence_edit": 0.10,
        "cw_stack_set": 0.10,
    }
    sub_scores = {
        "transfer_volume": transfer_vol["score_0_100"] if transfer_vol["components"] else None,
        "timing_order": s_timing_order,
        "cuda_rp_expr": cuda_cmp["score_0_100"] if cuda_cmp is not None else None,
        "cw_sequence_edit": cw_seq["score_0_100"],
        "cw_stack_set": cw_set["score_0_100"],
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
        "transfer_volume_comparison": transfer_vol,
        "timing_order_comparison": {
            "sequence_time_alignment": cw_time_seq,
            "score_0_100": s_timing_order,
        },
        "cuda_rp_expr_comparison": cuda_cmp,
        "callwatch_sequence_edit": cw_seq,
        "callwatch_set": cw_set,
    }
