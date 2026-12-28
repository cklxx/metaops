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
        "timing_order": 0.40,
        "transfer_volume": 0.30,
        "cuda_rp_expr": 0.10,
        "cw_sequence_edit": 0.10,
        "cw_stack_set": 0.10,
    }
    assert set(rep["sub_scores"].keys()) == set(rep["weights"].keys())
    assert rep["callwatch_set"]["score_0_100"] == 100.0
    assert rep["callwatch_sequence_edit"]["score_0_100"] == 100.0
    assert rep["timing_order_comparison"]["score_0_100"] == 100.0
    assert rep["timing_order_comparison"]["sequence_time_alignment"]["segment_duration_score"] == 100.0
    assert rep["cuda_rp_expr_comparison"]["score_0_100"] == 100.0
    assert rep["transfer_volume_comparison"]["score_0_100"] == 100.0
    assert "vram_peak_mib" not in rep["transfer_volume_comparison"]["components"]
    assert "vram_peak_mib" in rep["transfer_volume_comparison"]["details"]


def test_parse_nsys_sqlite_zero_gpu_nvtx(tmp_path: Path) -> None:
    db = tmp_path / "zero_gpu_nvtx.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, eventType INTEGER, text TEXT, textId INTEGER, globalTid INTEGER)"
    )
    gtid = 42 << 24
    events = [
        (1000, 1050, 59, "metaops_cuda"),
        (2000, 2100, 59, "cudaMalloc"),
        (3000, 3100, 59, "cudaLaunchKernel"),
        (4000, 4100, 59, "cublasLtMatmul"),
        (5000, 5100, 59, "cudnnBackendExecute"),
        (6000, 6100, 59, "cudaMemcpyAsync"),
        (7000, 7200, 59, "cudaStreamSynchronize"),
        (8000, 8100, 59, "ncclAllReduce"),
        (9000, 9200, 59, "cudaDeviceSynchronize"),
    ]
    for st, en, et, txt in events:
        conn.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, NULL, ?)", (st, en, et, txt, gtid))
    conn.commit()
    conn.close()

    prof = parse_nsys_sqlite(db, rank_index=0)
    assert prof.source == "nsys_nvtx_zero_gpu"
    assert [e[1] for e in prof.ordered_events] == [
        "cudaMalloc",
        "cudaLaunchKernel",
        "cudaMemcpyAsync",
        "cudaStreamSynchronize",
        "cudaDeviceSynchronize",
    ]
    assert [e[1] for e in prof.workload_events] == [
        "cublasLtMatmul",
        "cudnnBackendExecute",
        "ncclAllReduce",
        "cudaDeviceSynchronize",
    ]


def test_parse_nsys_sqlite_filters_cudnn9_internals(tmp_path: Path) -> None:
    db = tmp_path / "real_cudnn9.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER, globalTid INTEGER)"
    )
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER, demangledName INTEGER, correlationId INTEGER, globalPid INTEGER)"
    )
    conn.execute(
        "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET (correlationId INTEGER, bytes INTEGER, value INTEGER, globalPid INTEGER)"
    )
    strings = {
        1: "cudaMalloc_v3020",
        2: "cudaLaunchKernel_v7000",
        3: "cudaFree_v3020",
        4: "cudaMemsetAsync_v3020",
        5: "cuLaunchKernelEx",
        6: "vectorized_elementwise_kernel",
        7: "cudnn_generated_fort_native_sdpa_sm90_flash_fprop_kernel0_0",
        8: "cuLibraryLoadData",
        9: "cudaStreamIsCapturing_v10000",
    }
    for sid, val in strings.items():
        conn.execute("INSERT INTO StringIds VALUES (?, ?)", (sid, val))

    gtid = 100 << 24
    # PyTorch alloc + launch, cuDNN v9 init + kernel, then PyTorch allocator cudaMalloc before cuDNN SDPA
    rt_rows = [
        (1000, 1050, 1, 10, gtid),  # PyTorch cudaMalloc (keep)
        (2000, 2050, 2, 11, gtid),  # PyTorch cudaLaunchKernel (keep)
        (3000, 3050, 3, 12, gtid),  # cuDNN internal cudaFree (strip)
        (3100, 3150, 1, 13, gtid),  # cuDNN internal cudaMalloc (strip)
        (3200, 3250, 4, 14, gtid),  # cuDNN internal cudaMemsetAsync 4B (strip)
        (3250, 3270, 8, 17, gtid),  # cuLibraryLoadData (cuDNN init marker)
        (3300, 3350, 5, 15, gtid),  # cuDNN internal cuLaunchKernelEx (strip)
        (500_000, 500_010, 9, 18, gtid),  # cudaStreamIsCapturing_v10000
        (500_020, 500_030, 1, 19, gtid),  # PyTorch CUDACachingAllocator cudaMalloc (MUST keep)
        (500_050, 500_060, 4, 20, gtid),  # cuDNN 4B scratch memset (strip)
        (500_070, 500_080, 5, 21, gtid),  # cuDNN kernel launch (strip)
        (600_000, 600_050, 2, 16, gtid),  # PyTorch cudaLaunchKernel (keep)
    ]
    conn.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)", rt_rows)
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (2010, 2040, 6, 6, 11, ?)", (gtid,))
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (3310, 3340, 7, 7, 15, ?)", (gtid,))
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (500075, 500090, 7, 7, 21, ?)", (gtid,))
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (600010, 600040, 6, 6, 16, ?)", (gtid,))
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (14, 4, 0, ?)", (gtid,))
    conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (20, 4, 0, ?)", (gtid,))
    conn.commit()
    conn.close()

    prof = parse_nsys_sqlite(db, rank_index=0)
    assert [e[1] for e in prof.ordered_events] == [
        "cudaMalloc",
        "cudaLaunchKernel",
        "cudaMalloc",
        "cudaLaunchKernel",
    ]
    assert prof.cudnn_ops == 2


def test_segment_duration_exposes_compute_mismatch_hidden_by_long_io() -> None:
    from metaops.evaluator import _relative_time_alignment

    # 160 aligned events: first 120 events = compute phase (ref 3.0s vs cand 0.5s -> 6x too fast!),
    # last 40 events = checkpoint save phase (ref 100.0s vs cand 100.0s).
    # Wall span ratio alone is 100.5/103.0 = 97.6%, hiding the 6x compute gap;
    # K=8 segment duration ratio MUST expose the compute-phase gap!
    ts_a = [i * 25_000.0 for i in range(120)] + [3_000_000.0 + i * 2_500_000.0 for i in range(40)]
    ts_b = [i * 4_166.7 for i in range(120)] + [500_000.0 + i * 2_500_000.0 for i in range(40)]
    matches = [(i, i) for i in range(160)]
    res = _relative_time_alignment(ts_a, ts_b, matches)
    assert res["wall_span_score"] > 97.0
    assert res["segment_duration_score"] < 45.0
    assert res["active_segments"] == 8


def test_unified_nvtx_keeps_all_public_calls_and_ignores_framework_ranges(tmp_path: Path) -> None:
    db = tmp_path / "unified.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, eventType INTEGER, text TEXT, textId INTEGER, globalTid INTEGER, domainId INTEGER)"
        )
        gtid = (42 << 24) | 43
        rows = [
            (0, None, 75, "metaops.runtime", None, gtid, 2),
            (0, None, 75, "metaops.driver", None, gtid, 1),
            (0, None, 75, "metaops.library", None, gtid, 3),
            (1, 90, 59, "transformer", None, gtid, 0),
            (2, 20, 59, "cudaLaunchKernel", None, gtid, 2),
            (3, 19, 59, "cuLaunchKernel", None, gtid, 1),
            (18, None, 34, "exit/2", None, gtid, 1),
            (19, None, 34, "exit/1", None, gtid, 2),
            (30, 50, 60, "cublasLtMatmul", None, gtid, 3),
            (49, None, 34, "exit/3", None, gtid, 3),
            (51, 52, 59, "cudaGetDevice", None, gtid, 2),
            (53, 54, 59, "cudaGetDevice", None, gtid, 2),
            (55, 56, 59, "cuDeviceGetUuid_v2", None, gtid, 1),
        ]
        # A busy unrelated process must not displace the Mock API process.
        rows += [(100 + i, 200 + i, 59, "transformer", None, (7 << 24) | 7, 0) for i in range(20)]
        conn.executemany("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?,?,?)", rows)
    result = parse_nsys_sqlite(db)
    assert result.api_counts == {
        "cudaLaunchKernel": 1,
        "cuLaunchKernel": 1,
        "cublasLtMatmul": 1,
        "cudaGetDevice": 2,
        "cuDeviceGetUuid_v2": 1,
    }
    assert [n for _, n in result.ordered_events] == ["cudaLaunchKernel"]
