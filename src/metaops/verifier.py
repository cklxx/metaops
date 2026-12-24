"""Ring-4 Hard-Gate Verifier & Decision-Consistency (Meta-Test) Engine for MetaOps.

Unlike a pure scalar evaluator (which yields a continuous 0-100 score that can mask
fatal semantic distortions), the Verifier enforces a strict two-stage contract:

1. **Hard Invariant Gate (0/1 Veto)**:
   Every run must satisfy non-negotiable physical and semantic invariants:
   - zero process failures across all ranks
   - lossless control-plane and checkpoint metadata roundtrip
   - zero real GPU VRAM consumption in Zero-GPU mode
   - exact checkpoint file-count match and <= 1% byte-volume fidelity vs real GPU
   If *any* hard invariant fails, the overall verdict is unconditionally ``FAIL``.

2. **Ring-4 Decision & Delta Consistency (Meta-Test)**:
   Across a suite of real storage backends / checkpoint strategies measured on both
   real GPUs and Zero-GPU CPU, verifies that decisions made under Zero-GPU preserve:
   - exact pairwise winner agreement (``A faster than B``)
   - Kendall tau / Spearman rho rank-order consistency
   - relative speedup / regression ratio fidelity (``delta_sim ~= delta_real``)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class StorageRunMetrics:
    """Measured telemetry from a single real-GPU or Zero-GPU storage/checkpoint run."""

    case_id: str
    mode: str  # "real_gpu" or "zero_gpu"
    backend: str
    exit_code: int = 0
    semantic_ok: bool = True
    real_gpu_vram_delta_mib: float = 0.0
    ckpt_files: int = 0
    ckpt_bytes: int = 0
    save_s: float = 0.0
    stall_s: float = 0.0  # training-thread stall time (== save_s for sync, staging time for async)
    load_s: float = 0.0
    peak_rss_gib: float = 0.0
    vpeak_gib: float = 0.0
    notes: str = ""

    @property
    def ckpt_gib(self) -> float:
        return self.ckpt_bytes / float(1024**3)

    @property
    def save_gbps(self) -> float:
        return self.ckpt_gib / max(self.save_s, 1e-6)

    @property
    def load_gbps(self) -> float:
        return self.ckpt_gib / max(self.load_s, 1e-6)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ckpt_gib"] = round(self.ckpt_gib, 4)
        d["save_gbps"] = round(self.save_gbps, 4)
        d["load_gbps"] = round(self.load_gbps, 4)
        return d


@dataclass(frozen=True)
class InvariantCheck:
    """Single 0/1 hard invariant check result."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class HardGateVerdict:
    """Hard-gate verification verdict for a Zero-GPU run against its Real-GPU reference."""

    case_id: str
    passed: bool
    checks: tuple[InvariantCheck, ...]
    failed_invariants: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "verdict": "PASS" if self.passed else "FAIL",
            "passed": self.passed,
            "failed_invariants": list(self.failed_invariants),
            "checks": [asdict(c) for c in self.checks],
        }


@dataclass(frozen=True)
class PairwiseComparison:
    """A-vs-B competitor or strategy comparison across Real GPU and Zero-GPU."""

    name: str
    case_a: str
    case_b: str
    metric: str
    real_a: float
    real_b: float
    sim_a: float
    sim_b: float
    real_ratio: float
    sim_ratio: float
    winner_real: str
    winner_sim: str
    direction_match: bool
    delta_fidelity_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Ring4Report:
    """Full Ring-4 Meta-Test report: Hard Gate + Rank-Order + Delta Consistency."""

    hard_gates: tuple[HardGateVerdict, ...]
    all_hard_gates_passed: bool
    metric: str
    cases_evaluated: tuple[str, ...]
    kendall_tau: float
    spearman_rho: float
    pairwise_agreement_pct: float
    mean_delta_fidelity_pct: float
    comparisons: tuple[PairwiseComparison, ...]
    negative_controls: tuple[HardGateVerdict, ...] = field(default_factory=tuple)
    negative_catch_rate_pct: float = 100.0

    @property
    def overall_verdict(self) -> str:
        if not self.all_hard_gates_passed:
            return "FAIL"
        if self.negative_controls and self.negative_catch_rate_pct < 100.0:
            return "FAIL"
        if self.pairwise_agreement_pct < 100.0:
            return "WARN"
        return "PASS"

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_verdict": self.overall_verdict,
            "all_hard_gates_passed": self.all_hard_gates_passed,
            "metric": self.metric,
            "cases_evaluated": list(self.cases_evaluated),
            "kendall_tau": round(self.kendall_tau, 4),
            "spearman_rho": round(self.spearman_rho, 4),
            "pairwise_agreement_pct": round(self.pairwise_agreement_pct, 2),
            "mean_delta_fidelity_pct": round(self.mean_delta_fidelity_pct, 2),
            "negative_catch_rate_pct": round(self.negative_catch_rate_pct, 2),
            "hard_gates": [g.to_dict() for g in self.hard_gates],
            "comparisons": [c.to_dict() for c in self.comparisons],
            "negative_controls": [n.to_dict() for n in self.negative_controls],
        }


def verify_hard_gate(
    real_ref: StorageRunMetrics,
    sim_run: StorageRunMetrics,
    *,
    byte_tol_ratio: float = 0.01,
    max_zero_gpu_vram_mib: float = 1.0,
) -> HardGateVerdict:
    """Enforce non-negotiable 0/1 hard invariants on a Zero-GPU run vs Real-GPU reference."""
    checks: list[InvariantCheck] = []

    checks.append(
        InvariantCheck(
            name="exit_zero",
            passed=(sim_run.exit_code == 0 and real_ref.exit_code == 0),
            detail=f"real_rc={real_ref.exit_code}, sim_rc={sim_run.exit_code}",
        )
    )
    checks.append(
        InvariantCheck(
            name="semantic_roundtrip",
            passed=bool(sim_run.semantic_ok and real_ref.semantic_ok),
            detail=f"real_ok={real_ref.semantic_ok}, sim_ok={sim_run.semantic_ok}",
        )
    )
    checks.append(
        InvariantCheck(
            name="zero_real_vram",
            passed=(sim_run.real_gpu_vram_delta_mib <= max_zero_gpu_vram_mib),
            detail=f"sim_vram_delta={sim_run.real_gpu_vram_delta_mib:.2f} MiB (limit {max_zero_gpu_vram_mib:.2f})",
        )
    )
    checks.append(
        InvariantCheck(
            name="file_count_match",
            passed=(real_ref.ckpt_files > 0 and sim_run.ckpt_files == real_ref.ckpt_files),
            detail=f"real_files={real_ref.ckpt_files}, sim_files={sim_run.ckpt_files}",
        )
    )
    if real_ref.ckpt_bytes > 0:
        rel_err = abs(sim_run.ckpt_bytes - real_ref.ckpt_bytes) / float(real_ref.ckpt_bytes)
        bytes_ok = rel_err <= byte_tol_ratio
        bytes_detail = (
            f"real={real_ref.ckpt_bytes}B, sim={sim_run.ckpt_bytes}B, rel_err={rel_err * 100:.3f}%"
        )
    else:
        bytes_ok = False
        bytes_detail = f"invalid reference bytes={real_ref.ckpt_bytes}"
    checks.append(
        InvariantCheck(
            name="byte_volume_match",
            passed=bytes_ok,
            detail=bytes_detail,
        )
    )

    failed = tuple(c.name for c in checks if not c.passed)
    return HardGateVerdict(
        case_id=sim_run.case_id,
        passed=(len(failed) == 0),
        checks=tuple(checks),
        failed_invariants=failed,
    )


def _rank_vector(values: Sequence[float]) -> list[float]:
    """Compute average ranks (1-based) with tie handling."""
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def compute_kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Kendall's tau-b rank correlation in [-1.0, 1.0]."""
    n = len(x)
    if n < 2:
        return 1.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            elif dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0.0:
        return 1.0
    return (concordant - discordant) / denom


def compute_spearman_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman's rank correlation in [-1.0, 1.0]."""
    n = len(x)
    if n < 2:
        return 1.0
    rx = _rank_vector(x)
    ry = _rank_vector(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return 1.0
    return max(-1.0, min(1.0, round(num / (den_x * den_y), 12)))


def delta_fidelity_pct(real_ratio: float, sim_ratio: float) -> float:
    """Symmetric log-ratio fidelity in (0, 100]: 100 when sim_ratio == real_ratio."""
    if real_ratio <= 0.0 or sim_ratio <= 0.0:
        return 0.0
    return 100.0 * math.exp(-abs(math.log(sim_ratio / real_ratio)))


def compare_pair(
    name: str,
    real_a: StorageRunMetrics,
    real_b: StorageRunMetrics,
    sim_a: StorageRunMetrics,
    sim_b: StorageRunMetrics,
    *,
    metric: str = "save_s",
    lower_is_better: bool = True,
) -> PairwiseComparison:
    """Compare candidate A vs candidate B on Real GPU and Zero-GPU for decision consistency."""
    ra = float(getattr(real_a, metric))
    rb = float(getattr(real_b, metric))
    sa = float(getattr(sim_a, metric))
    sb = float(getattr(sim_b, metric))

    r_ratio = ra / max(rb, 1e-9)
    s_ratio = sa / max(sb, 1e-9)

    if lower_is_better:
        w_real = real_a.case_id if ra <= rb else real_b.case_id
        w_sim = sim_a.case_id if sa <= sb else sim_b.case_id
    else:
        w_real = real_a.case_id if ra >= rb else real_b.case_id
        w_sim = sim_a.case_id if sa >= sb else sim_b.case_id

    return PairwiseComparison(
        name=name,
        case_a=real_a.case_id,
        case_b=real_b.case_id,
        metric=metric,
        real_a=round(ra, 4),
        real_b=round(rb, 4),
        sim_a=round(sa, 4),
        sim_b=round(sb, 4),
        real_ratio=round(r_ratio, 4),
        sim_ratio=round(s_ratio, 4),
        winner_real=w_real,
        winner_sim=w_sim,
        direction_match=(w_real == w_sim),
        delta_fidelity_pct=round(delta_fidelity_pct(r_ratio, s_ratio), 2),
    )


def evaluate_ring4_suite(
    real_runs: dict[str, StorageRunMetrics],
    sim_runs: dict[str, StorageRunMetrics],
    *,
    metric: str = "save_s",
    named_pairs: Sequence[tuple[str, str, str, str]] | None = None,
    negative_pairs: Sequence[tuple[StorageRunMetrics, StorageRunMetrics]] = (),
    min_meaningful_diff_ratio: float = 0.05,
) -> Ring4Report:
    """Evaluate a complete Ring-4 Meta-Test suite across multiple real storage cases.

    Args:
        real_runs: Mapping ``case_id -> real GPU run metrics``.
        sim_runs: Mapping ``case_id -> Zero-GPU run metrics``.
        metric: Primary ranking metric (e.g. ``save_s``, ``stall_s``, ``load_s``).
        named_pairs: Optional explicit comparisons ``(label, case_a, case_b, metric)``.
            If omitted, all meaningful pairs with real relative diff >= ``min_meaningful_diff_ratio``
            are automatically compared.
        negative_pairs: Optional fault-injected ``(real_ref, faulty_sim)`` pairs to audit that
            Hard Gate catches 100% of silent regressions.
    """
    common_ids = tuple(cid for cid in real_runs if cid in sim_runs)
    hard_gates = tuple(verify_hard_gate(real_runs[cid], sim_runs[cid]) for cid in common_ids)
    all_passed = all(g.passed for g in hard_gates)

    real_vals = [float(getattr(real_runs[cid], metric)) for cid in common_ids]
    sim_vals = [float(getattr(sim_runs[cid], metric)) for cid in common_ids]

    tau = compute_kendall_tau(real_vals, sim_vals)
    rho = compute_spearman_rho(real_vals, sim_vals)

    comparisons: list[PairwiseComparison] = []
    if named_pairs:
        for label, ca, cb, m in named_pairs:
            if ca in real_runs and cb in real_runs and ca in sim_runs and cb in sim_runs:
                comparisons.append(
                    compare_pair(label, real_runs[ca], real_runs[cb], sim_runs[ca], sim_runs[cb], metric=m)
                )
    else:
        for i in range(len(common_ids)):
            for j in range(i + 1, len(common_ids)):
                ca, cb = common_ids[i], common_ids[j]
                ra = float(getattr(real_runs[ca], metric))
                rb = float(getattr(real_runs[cb], metric))
                if max(ra, rb) > 0 and abs(ra - rb) / max(ra, rb) >= min_meaningful_diff_ratio:
                    comparisons.append(
                        compare_pair(f"{ca} vs {cb}", real_runs[ca], real_runs[cb], sim_runs[ca], sim_runs[cb], metric=metric)
                    )

    if comparisons:
        agree_pct = 100.0 * sum(1 for c in comparisons if c.direction_match) / len(comparisons)
        mean_df = sum(c.delta_fidelity_pct for c in comparisons) / len(comparisons)
    else:
        agree_pct = 100.0
        mean_df = 100.0

    neg_verdicts = tuple(verify_hard_gate(r, s) for r, s in negative_pairs)
    if neg_verdicts:
        neg_catch = 100.0 * sum(1 for v in neg_verdicts if not v.passed) / len(neg_verdicts)
    else:
        neg_catch = 100.0

    return Ring4Report(
        hard_gates=hard_gates,
        all_hard_gates_passed=all_passed,
        metric=metric,
        cases_evaluated=common_ids,
        kendall_tau=tau,
        spearman_rho=rho,
        pairwise_agreement_pct=agree_pct,
        mean_delta_fidelity_pct=mean_df,
        comparisons=tuple(comparisons),
        negative_controls=neg_verdicts,
        negative_catch_rate_pct=neg_catch,
    )
