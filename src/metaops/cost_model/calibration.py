"""Vidur-style empirical GPU calibration LUT and roofline auto-fitter."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .hardware import HardwareProfile


@dataclass
class CalibrationSample:
    """One micro-benchmarked operator point measured on a real GPU."""

    features: tuple[float, ...]
    us: float
    flops: float = 0.0
    hbm_bytes: float = 0.0
    category: str = "other"
    dtype: str = "bfloat16"


@dataclass
class CalibrationProfile:
    """Empirical micro-benchmark lookup table + fitted roofline parameters for a GPU."""

    hardware_name: str
    device_name: str
    torch_version: str = ""
    samples: dict[str, list[CalibrationSample]] = field(default_factory=dict)
    fitted_launch_us: dict[str, float] = field(default_factory=dict)
    fitted_eff_compute: dict[str, float] = field(default_factory=dict)
    fitted_eff_memory: dict[str, float] = field(default_factory=dict)

    def predict_residual_ratio(
        self,
        lut_key: str,
        features: tuple[float, ...],
        estimator: Any,
        *,
        max_log_dist: float = 2.5,
        k: int = 4,
    ) -> float | None:
        """Interpolate empirical roofline correction factor ``rho = t_real / t_roofline``.

        Because FLOPs and HBM bytes are already scaled analytically by ``t_roofline``,
        interpolating ``rho`` in log-feature space gives 0% error at exact calibrated points
        and accurate extrapolation to unseen shapes (e.g., wider MLP/QKV projections or
        different KV lengths).
        """
        pts = self.samples.get(lut_key)
        if not pts:
            return None

        dim = len(features)
        q_log = [math.log2(max(float(v), 1e-6)) for v in features]
        dists: list[tuple[float, float]] = []

        for s in pts:
            if len(s.features) != dim or s.us <= 0:
                continue
            m_dim = s.features[0] if (s.category in ("gemm", "gemm_fp8", "moe_gemm") and len(s.features) >= 3) else None
            base_s = estimator.base_roofline_us(
                category=s.category,
                dtype=s.dtype,
                flops=s.flops,
                hbm_bytes=s.hbm_bytes,
                m_dim=m_dim,
                use_fitted=True,
            )
            if base_s <= 0:
                continue
            rho = max(0.2, min(5.0, float(s.us) / base_s))
            d2 = 0.0
            for qv, sv in zip(q_log, s.features):
                diff = qv - math.log2(max(float(sv), 1e-6))
                d2 += diff * diff
            dist = math.sqrt(d2 / max(dim, 1))
            if dist < 1e-9:
                return rho
            dists.append((dist, rho))

        if not dists:
            return None
        dists.sort(key=lambda x: x[0])
        if dists[0][0] > max_log_dist:
            return None

        top = dists[: min(k, len(dists))]
        w_sum = 0.0
        log_r_sum = 0.0
        for dist, rho in top:
            w = 1.0 / (dist * dist + 1e-6)
            w_sum += w
            log_r_sum += w * math.log(rho)
        return math.exp(log_r_sum / w_sum)

    def predict_lut_us(
        self,
        lut_key: str,
        features: tuple[float, ...],
        *,
        max_log_dist: float = 0.85,
        k: int = 3,
    ) -> float | None:
        """Inverse-distance log-space k-NN interpolation over profiled GPU samples.

        Returns ``None`` if ``lut_key`` is absent or the query shape lies outside the
        calibrated neighborhood (so caller smoothly falls back to calibrated roofline).
        """
        pts = self.samples.get(lut_key)
        if not pts:
            return None

        dim = len(features)
        q_log = [math.log2(max(float(v), 1e-6)) for v in features]
        dists: list[tuple[float, float]] = []

        for s in pts:
            if len(s.features) != dim or s.us <= 0:
                continue
            d2 = 0.0
            for qv, sv in zip(q_log, s.features):
                diff = qv - math.log2(max(float(sv), 1e-6))
                d2 += diff * diff
            dist = math.sqrt(d2 / max(dim, 1))
            if dist < 1e-9:
                return float(s.us)
            dists.append((dist, float(s.us)))

        if not dists:
            return None
        dists.sort(key=lambda x: x[0])
        if dists[0][0] > max_log_dist:
            return None

        top = dists[: min(k, len(dists))]
        # Interpolate in log-time space with inverse-squared distance weights
        w_sum = 0.0
        log_t_sum = 0.0
        for dist, us in top:
            w = 1.0 / (dist * dist + 1e-6)
            w_sum += w
            log_t_sum += w * math.log(us)
        return math.exp(log_t_sum / w_sum)

    def fit_roofline(self, hw: HardwareProfile) -> None:
        """Fit per-category ``launch_us``, ``eff_compute``, and ``eff_memory`` from samples."""
        by_cat: dict[str, list[CalibrationSample]] = {}
        for sample_list in self.samples.values():
            for s in sample_list:
                if s.us > 0:
                    by_cat.setdefault(s.category, []).append(s)

        for cat, items in by_cat.items():
            # Estimate launch overhead from smallest-work samples
            small = sorted(items, key=lambda s: (s.flops + s.hbm_bytes))[: max(1, len(items) // 5)]
            raw_launch = min(s.us for s in small) * 0.7
            launch = max(2.0, min(25.0, raw_launch))
            self.fitted_launch_us[cat] = round(launch, 3)

            comp_ratios: list[float] = []
            mem_ratios: list[float] = []
            for s in items:
                net_us = max(0.5, s.us - launch)
                peak_f = hw.peak_tflops_for_dtype(s.dtype) * 1e6  # FLOP/us
                peak_b = hw.hbm_bandwidth_gbps * 1e3  # B/us
                t_c_ideal = s.flops / max(peak_f, 1.0) if s.flops > 0 else 0.0
                t_m_ideal = s.hbm_bytes / max(peak_b, 1.0) if s.hbm_bytes > 0 else 0.0
                if t_c_ideal > 1.5 * t_m_ideal and t_c_ideal > 5.0:
                    eff = t_c_ideal / net_us
                    if 0.05 <= eff <= 1.2:
                        comp_ratios.append(eff)
                elif t_m_ideal > 1.5 * t_c_ideal and t_m_ideal > 5.0:
                    eff = t_m_ideal / net_us
                    if 0.05 <= eff <= 1.3:
                        mem_ratios.append(eff)

            if comp_ratios:
                comp_ratios.sort()
                self.fitted_eff_compute[cat] = round(comp_ratios[len(comp_ratios) // 2], 4)
            if mem_ratios:
                mem_ratios.sort()
                self.fitted_eff_memory[cat] = round(mem_ratios[len(mem_ratios) // 2], 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware_name": self.hardware_name,
            "device_name": self.device_name,
            "torch_version": self.torch_version,
            "fitted_launch_us": self.fitted_launch_us,
            "fitted_eff_compute": self.fitted_eff_compute,
            "fitted_eff_memory": self.fitted_eff_memory,
            "samples": {
                k: [
                    {
                        "features": list(s.features),
                        "us": round(s.us, 4),
                        "flops": s.flops,
                        "hbm_bytes": s.hbm_bytes,
                        "category": s.category,
                        "dtype": s.dtype,
                    }
                    for s in v
                ]
                for k, v in self.samples.items()
            },
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationProfile:
        samples: dict[str, list[CalibrationSample]] = {}
        for k, raw_list in (data.get("samples") or {}).items():
            samples[k] = [
                CalibrationSample(
                    features=tuple(float(x) for x in item["features"]),
                    us=float(item["us"]),
                    flops=float(item.get("flops", 0.0)),
                    hbm_bytes=float(item.get("hbm_bytes", 0.0)),
                    category=str(item.get("category", "other")),
                    dtype=str(item.get("dtype", "bfloat16")),
                )
                for item in raw_list
            ]
        return cls(
            hardware_name=str(data.get("hardware_name", "unknown")),
            device_name=str(data.get("device_name", "Unknown GPU")),
            torch_version=str(data.get("torch_version", "")),
            samples=samples,
            fitted_launch_us={k: float(v) for k, v in (data.get("fitted_launch_us") or {}).items()},
            fitted_eff_compute={k: float(v) for k, v in (data.get("fitted_eff_compute") or {}).items()},
            fitted_eff_memory={k: float(v) for k, v in (data.get("fitted_eff_memory") or {}).items()},
        )

    @classmethod
    def load(cls, path: str | Path) -> CalibrationProfile:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_builtin_calibration(hardware_name: str) -> CalibrationProfile | None:
    """Load packaged calibration JSON for ``hardware_name`` if present."""
    profiles_dir = Path(__file__).resolve().parent.parent / "profiles"
    cand = profiles_dir / f"{hardware_name.strip().lower()}_calibrated.json"
    if cand.is_file():
        return CalibrationProfile.load(cand)
    return None
