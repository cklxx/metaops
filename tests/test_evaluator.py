"""Unit tests for the whitebox fidelity evaluator (`metaops.evaluator`)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from metaops.evaluator import (
    callwatch_jaccard_distance,
    canonicalize_cuda_api_name,
    evaluate_whitebox_fidelity,
    myers_edit_distance_and_matches,
    parse_nsys_sqlite,
    rp_expr_structural_similarity,
    sequence_edit_similarity,
)


def _write_cw_json(path: Path, hits: list[tuple[list[str], float, int]]) -> None:
    payload = {
        "schema": "callwatch/1",
        "hits": [
            {
                "index": idx + 1,
                "target": f"mod:{funcs[-1]}",
                "count": cnt,
                "first_seen_us": ts_us,
                "frames": [{"function": fn, "file": "m.py", "path": "/m.py", "line": idx + 1, "qualname": fn, "module": "m"} for fn in funcs],
            }
            for idx, (funcs, ts_us, cnt) in enumerate(hits)
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _build_mock_nsys_sqlite(path: Path, events: list[tuple[int, str]], d2h_bytes: int, h2d_bytes: int) -> None:
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER, nameId INTEGER)"
    )
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, globalPid INTEGER, shortName INTEGER)"
    )
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (copyKind INTEGER, bytes INTEGER, globalPid INTEGER)"
    )

    strings: dict[str, int] = {}

    def _sid(s: str) -> int:
        if s not in strings:
            sid = len(strings) + 1
            strings[s] = sid
            conn.execute("INSERT INTO StringIds VALUES (?, ?)", (sid, s))
        return strings[s]

    # Put 120 events on PID 1001 so it passes the >100 worker threshold
    global_tid = 1001 << 24
    for idx, (t_ns, name) in enumerate(events):
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)", (t_ns, t_ns + 100, global_tid, _sid(name)))
    for extra in range(120):
        t = 10_000_000 + extra * 1000
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?)", (t, t + 50, global_tid, _sid("cudaLaunchKernel_v7000")))

    # Add representative kernels (GEMM, cuDNN, NCCL) with real nsys globalPid = pid << 24 packing
    for kname in ("nvjet_bf16_gemm", "cudnn_fmha_fwd", "ncclDevKernel_AllReduce"):
        conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", (1000, 5000, global_tid, _sid(kname)))

    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1, ?, ?)", (h2d_bytes, global_tid))
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2, ?, ?)", (d2h_bytes, global_tid))
    conn.commit()
    conn.close()


def test_myers_edit_distance_exact_and_jaccard() -> None:
    a = [("main", "init"), ("main", "fwd"), ("main", "bwd"), ("main", "save"), ("main", "load")]
    b = [("main", "init"), ("main", "fwd"), ("main", "extra"), ("main", "bwd"), ("main", "save"), ("main", "load")]

    d, matches, algo = myers_edit_distance_and_matches(a, b)
    assert algo == "myers_exact"
    assert d == 1
    assert len(matches) == 5

    seq = sequence_edit_similarity(a, b)
    assert abs(seq["similarity"] - (10.0 / 11.0)) < 1e-5

    jac = callwatch_jaccard_distance(a, b)
    assert jac["shared_unique_stacks"] == 5
    assert abs(jac["jaccard_distance"] - (1.0 / 6.0)) < 1e-5
    assert abs(jac["weighted_stack_distance"] - (1.0 / 6.0)) < 1e-5

    # Latest lixinqi/callwatch count-weighted partial match: ref=10 vs cand=11 -> p=1/21
    wc = callwatch_jaccard_distance(
        [("main", "step"), ("main", "save")],
        [("main", "step"), ("main", "save")],
        counts_a=[10, 1],
        counts_b=[11, 1],
    )
    assert wc["exact_match_stacks"] == 1
    assert wc["partial_match_stacks"] == 1
    assert abs(wc["weighted_stack_distance"] - ((1.0 / 21.0) / 2.0)) < 1e-5


def test_rp_expr_structural_similarity() -> None:
    same = rp_expr_structural_similarity(["GEMM", "SDPA", "AllReduce"] * 4, ["GEMM", "SDPA", "AllReduce"] * 4)
    assert same["structural_diff"] == 0.0
    assert same["score_0_100"] == 100.0

    reordered = rp_expr_structural_similarity(["A", "B", "C"] * 5, ["A", "C", "B"] * 5)
    assert 0.0 < reordered["structural_diff"] <= 1.0
    assert reordered["score_0_100"] < 100.0

    empty = rp_expr_structural_similarity([], [])
    assert empty["score_0_100"] == 100.0


def test_canonicalize_and_end_to_end_whitebox_evaluator(tmp_path: Path) -> None:
    assert canonicalize_cuda_api_name("cudaMalloc_v3020") == "cudaMalloc"
    assert canonicalize_cuda_api_name("cudaLaunchKernelExC_v11060") == "cudaLaunchKernel"

    ref_cw = tmp_path / "ref_cw.json"
    cand_cw = tmp_path / "cand_cw.json"
    _write_cw_json(
        ref_cw,
        [
            (["main", "init"], 1000.0, 1),
            (["main", "train", "fwd"], 2000.0, 2),
            (["main", "train", "bwd"], 3000.0, 2),
            (["main", "save"], 4000.0, 1),
            (["main", "load"], 5000.0, 1),
        ],
    )
    _write_cw_json(
        cand_cw,
        [
            (["main", "init"], 1050.0, 1),
            (["main", "train", "fwd"], 2050.0, 2),
            (["main", "train", "bwd"], 3050.0, 2),
            (["main", "save"], 4050.0, 1),
            (["main", "load"], 5050.0, 1),
        ],
    )

    ref_sum = tmp_path / "ref_sum.json"
    cand_sum = tmp_path / "cand_sum.json"
    summary_data = {
        "gpu_peak_mib": 4546.43,
        "timings": {"init_s": 2.0, "train_step_s": 0.3, "save_ckpt_s": 4.0, "weight_sync_s": 0.01, "load_ckpt_s": 1.3},
        "checkpoint": {"files": {"model/__0_0.distcp": 979815937, "rng.pt": 7037}},
    }
    ref_sum.write_text(json.dumps(summary_data), encoding="utf-8")
    cand_sum.write_text(json.dumps(summary_data), encoding="utf-8")

    nsys_db = tmp_path / "ref.sqlite"
    _build_mock_nsys_sqlite(
        nsys_db,
        [
            (1000, "cudaMalloc_v3020"),
            (2000, "cudaMemcpyAsync_v3020"),
            (3000, "cudaStreamSynchronize_v3020"),
        ],
        d2h_bytes=2_000_000_000,
        h2d_bytes=3_000_000_000,
    )
    prof = parse_nsys_sqlite(nsys_db, rank_index=0)
    assert prof.api_counts["cudaMalloc"] == 1
    assert prof.api_counts["cudaLaunchKernel"] == 120
    assert prof.cublas_gemms == 1 and prof.cudnn_ops == 1 and prof.nccl_kernels == 1
    assert prof.d2h_bytes == 2_000_000_000

    api_log = tmp_path / "api_rank_0.json"
    api_log.write_text(
        json.dumps(
            {
                "rank": "0",
                "stats": {
                    "kernel_launches": 120,
                    "cublas_gemms": 1,
                    "nccl_collectives": 1,
                    "h2d_bytes": 3_000_000_000,
                    "d2h_bytes": 2_000_000_000,
                    "sim_total_us": 10000.0,
                },
                "api_counts": {
                    "cudaMalloc": 1,
                    "cudaMemcpyAsync": 1,
                    "cudaStreamSynchronize": 1,
                    "cudaLaunchKernel": 120,
                    "cudnnBackendExecute": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    trace_log = tmp_path / "trace_rank_0.jsonl"
    trace_lines = [
        json.dumps({"t_us": 1.0, "api": "cudaMalloc"}),
        json.dumps({"t_us": 2.0, "api": "cudnnBackendExecute"}),
        json.dumps({"t_us": 3.0, "api": "cudaMemcpyAsync"}),
        json.dumps({"t_us": 4.0, "api": "cudaStreamSynchronize"}),
    ] + [json.dumps({"t_us": 10.0 + i, "api": "cudaLaunchKernel"}) for i in range(120)]
    trace_log.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")

    rep = evaluate_whitebox_fidelity(
        ref_cw_path=ref_cw,
        cand_cw_path=cand_cw,
        ref_summary_path=ref_sum,
        cand_summary_path=cand_sum,
        ref_nsys_sqlite=nsys_db,
        cand_api_log_path=api_log,
        cand_trace_log_path=trace_log,
    )
    assert rep["composite_score_0_100"] == 100.0, rep
    assert rep["cuda_rp_expr_comparison"]["timeline"] == "direct_cuda_runtime_api"
    assert rep["cuda_rp_expr_comparison"]["rp_expr"]["score_0_100"] == 100.0
    assert rep["weights"] == {
        "transfer_volume": 0.30,
        "timing_order": 0.30,
        "cuda_rp_expr": 0.15,
        "cw_sequence_edit": 0.15,
        "cw_stack_set": 0.10,
    }
    assert set(rep["sub_scores"].keys()) == set(rep["weights"].keys())
    assert rep["callwatch_set"]["score_0_100"] == 100.0
    assert rep["callwatch_sequence_edit"]["score_0_100"] == 100.0
    assert rep["timing_order_comparison"]["score_0_100"] == 100.0
    assert rep["cuda_rp_expr_comparison"]["score_0_100"] == 100.0
    assert rep["transfer_volume_comparison"]["score_0_100"] == 100.0
    assert "vram_peak_mib" not in rep["transfer_volume_comparison"]["components"]
    assert "vram_peak_mib" in rep["transfer_volume_comparison"]["details"]
