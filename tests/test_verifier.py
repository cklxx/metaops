"""Unit tests for the Ring-4 Hard-Gate Verifier & Decision-Consistency engine."""

from __future__ import annotations

from metaops.verifier import (
    StorageRunMetrics,
    compute_kendall_tau,
    compute_spearman_rho,
    evaluate_ring4_suite,
    verify_hard_gate,
)


def _mk(
    case_id: str,
    mode: str,
    save_s: float,
    *,
    stall_s: float | None = None,
    ckpt_files: int = 3,
    ckpt_bytes: int = 4 * 1024**3,
    semantic_ok: bool = True,
    vram_mib: float = 0.0,
) -> StorageRunMetrics:
    return StorageRunMetrics(
        case_id=case_id,
        mode=mode,
        backend="test",
        exit_code=0,
        semantic_ok=semantic_ok,
        real_gpu_vram_delta_mib=vram_mib,
        ckpt_files=ckpt_files,
        ckpt_bytes=ckpt_bytes,
        save_s=save_s,
        stall_s=save_s if stall_s is None else stall_s,
        load_s=save_s * 0.5,
    )


def test_hard_gate_pass_and_negative_veto() -> None:
    real = _mk("nvme", "real_gpu", 2.0, vram_mib=12000.0)
    sim_ok = _mk("nvme", "zero_gpu", 2.05, vram_mib=0.0)
    assert verify_hard_gate(real, sim_ok).passed is True

    # Silent semantic corruption must be unconditionally vetoed
    sim_corrupt = _mk("nvme", "zero_gpu", 2.01, semantic_ok=False)
    v_corrupt = verify_hard_gate(real, sim_corrupt)
    assert v_corrupt.passed is False
    assert "semantic_roundtrip" in v_corrupt.failed_invariants

    # Missing 10% bytes (reward hacking / truncated write) must be vetoed
    sim_trunc = _mk("nvme", "zero_gpu", 1.80, ckpt_bytes=int(0.9 * real.ckpt_bytes))
    v_trunc = verify_hard_gate(real, sim_trunc)
    assert v_trunc.passed is False
    assert "byte_volume_match" in v_trunc.failed_invariants

    # Touching real GPU VRAM in Zero-GPU mode must be vetoed
    sim_vram = _mk("nvme", "zero_gpu", 2.00, vram_mib=512.0)
    v_vram = verify_hard_gate(real, sim_vram)
    assert v_vram.passed is False
    assert "zero_real_vram" in v_vram.failed_invariants


def test_ring4_rank_order_and_delta_consistency() -> None:
    real_runs = {
        "tmpfs": _mk("tmpfs", "real_gpu", 0.8),
        "nvme_t8": _mk("nvme_t8", "real_gpu", 2.0),
        "seaweed_s3": _mk("seaweed_s3", "real_gpu", 6.0),
        "juicefs_s3": _mk("juicefs_s3", "real_gpu", 10.0),
    }
    sim_runs = {
        "tmpfs": _mk("tmpfs", "zero_gpu", 0.85),
        "nvme_t8": _mk("nvme_t8", "zero_gpu", 2.1),
        "seaweed_s3": _mk("seaweed_s3", "zero_gpu", 6.3),
        "juicefs_s3": _mk("juicefs_s3", "zero_gpu", 10.2),
    }
    neg_fault = (real_runs["nvme_t8"], _mk("neg_missing_file", "zero_gpu", 1.9, ckpt_files=2))
    rep = evaluate_ring4_suite(real_runs, sim_runs, metric="save_s", negative_pairs=[neg_fault])
    assert rep.overall_verdict == "PASS"
    assert rep.all_hard_gates_passed is True
    assert rep.kendall_tau == 1.0
    assert rep.spearman_rho == 1.0
    assert rep.pairwise_agreement_pct == 100.0
    assert rep.mean_delta_fidelity_pct > 95.0
    assert rep.negative_catch_rate_pct == 100.0


def test_rank_correlations_detect_inversion() -> None:
    assert compute_kendall_tau([1.0, 2.0, 3.0], [1.0, 3.0, 2.0]) < 1.0
    assert compute_spearman_rho([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == -1.0
