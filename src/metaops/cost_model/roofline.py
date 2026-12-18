"""Analytical Roofline + wave-efficiency + Hockney collective + Residual-Roofline Calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .hardware import HardwareProfile

if TYPE_CHECKING:
    from .calibration import CalibrationProfile


@dataclass(frozen=True)
class OpCost:
    """Structured compute, memory, and communication work descriptor for one operator call."""

    op_name: str
    category: str = "other"
    dtype: str = "bfloat16"
    flops: float = 0.0
    hbm_read_bytes: float = 0.0
    hbm_write_bytes: float = 0.0
    comm_bytes: float = 0.0
    comm_kind: str = ""  # all_reduce | all_gather | reduce_scatter | all_to_all | broadcast
    world_size: int = 1
    pcie_bytes: float = 0.0
    # Optional feature tuple for empirical residual-LUT interpolation (e.g., (M, N, K) or (B, Q, KV, H, D))
    lut_key: str = ""
    lut_features: tuple[float, ...] = ()

    @property
    def hbm_bytes(self) -> float:
        return self.hbm_read_bytes + self.hbm_write_bytes


class RooflineEstimator:
    """Predicts GPU kernel execution time (microseconds) using Residual-Roofline Calibration.

    Combines:
      1. Smooth analytical roofline (compute FLOP/s, HBM GB/s, wave occupancy, launch overhead).
      2. Vidur-style empirical residual LUT: interpolates the measured ratio
         ``rho = t_real / t_roofline`` in log-feature space, preserving exact FLOP/byte scaling
         even for unseen shapes far outside the calibration grid.
      3. Hockney alpha-beta collective model (NVLink intra-node vs IB inter-node) and PCIe GDS model.
    """

    def __init__(
        self,
        hardware: HardwareProfile,
        calibration: CalibrationProfile | None = None,
        *,
        smooth_p: float = 4.0,
    ) -> None:
        self.hardware = hardware
        self.calibration = calibration
        self.smooth_p = float(smooth_p)

    def base_roofline_us(
        self,
        *,
        category: str,
        dtype: str,
        flops: float,
        hbm_bytes: float,
        pcie_bytes: float = 0.0,
        m_dim: float | None = None,
        use_fitted: bool = True,
    ) -> float:
        """Compute smooth roofline latency (microseconds) for a single kernel."""
        launch_us = self._get_launch_us(category, use_fitted=use_fitted)
        eff_comp = self._get_eff_compute(category, use_fitted=use_fitted)
        eff_mem = self._get_eff_memory(category, use_fitted=use_fitted)

        # Small-batch / wave-occupancy penalty for GEMM & MoE in decode regime
        if category in ("gemm", "gemm_fp8", "moe_gemm") and m_dim is not None:
            m_val = max(1.0, float(m_dim))
            wave_scale = 0.45 + 0.55 * (1.0 - math.exp(-m_val / 64.0))
            eff_comp *= wave_scale

        # L2 cache boost for tiny working sets on elementwise/norm kernels
        l2_bytes = self.hardware.l2_cache_mib * 1024.0 * 1024.0
        if 0 < hbm_bytes < l2_bytes * 0.25 and category in ("norm", "elementwise", "quant"):
            eff_mem = min(1.35, eff_mem * 1.25)

        t_comp_us = 0.0
        if flops > 0:
            peak_flops_per_us = self.hardware.peak_tflops_for_dtype(dtype) * 1e6
            t_comp_us = flops / max(peak_flops_per_us * eff_comp, 1.0)

        t_mem_us = 0.0
        if hbm_bytes > 0:
            bw_bytes_per_us = self.hardware.hbm_bandwidth_gbps * 1e3
            t_mem_us = hbm_bytes / max(bw_bytes_per_us * eff_mem, 1.0)

        if t_comp_us > 0 and t_mem_us > 0:
            p = self.smooth_p
            kernel_us = (t_comp_us**p + t_mem_us**p) ** (1.0 / p)
        else:
            kernel_us = max(t_comp_us, t_mem_us)

        if pcie_bytes > 0:
            pcie_us = pcie_bytes / max(self.hardware.pcie_bandwidth_gbps * 1e3, 1.0)
            kernel_us = max(kernel_us, pcie_us)

        return launch_us + kernel_us

    def estimate_us(self, cost: OpCost) -> tuple[float, str]:
        """Return ``(estimated_microseconds, source)``."""
        # 1. Collective communication (Hockney Ring/Tree alpha-beta model)
        if cost.comm_bytes > 0 and cost.world_size > 1:
            return self._estimate_collective_us(cost), "roofline"

        # 2. Pure PCIe GPUDirect KV transfer
        if cost.pcie_bytes > 0 and cost.flops == 0 and cost.hbm_bytes == 0:
            launch = self._get_launch_us("kv_cache", use_fitted=True)
            bw_bytes_per_us = self.hardware.pcie_bandwidth_gbps * 1e3
            return launch + (cost.pcie_bytes / max(bw_bytes_per_us, 1.0)), "roofline"

        m_dim = cost.lut_features[0] if (cost.category in ("gemm", "gemm_fp8", "moe_gemm") and len(cost.lut_features) >= 3) else None
        base_us = self.base_roofline_us(
            category=cost.category,
            dtype=cost.dtype,
            flops=cost.flops,
            hbm_bytes=cost.hbm_bytes,
            pcie_bytes=cost.pcie_bytes,
            m_dim=m_dim,
            use_fitted=True,
        )

        # 3. Residual-Roofline Empirical Calibration LUT: scale roofline by interpolated (t_real / t_base)
        if self.calibration is not None and cost.lut_key and cost.lut_features:
            rho = self.calibration.predict_residual_ratio(cost.lut_key, cost.lut_features, self)
            if rho is not None:
                return base_us * rho, "lut"

        source = "calibrated_roofline" if self.calibration is not None else "roofline"
        return base_us, source

    def _estimate_collective_us(self, cost: OpCost) -> float:
        p = max(2, int(cost.world_size))
        intra = p <= self.hardware.intra_node_gpus
        bw_gbps = self.hardware.nvlink_bandwidth_gbps if intra else self.hardware.ib_bandwidth_gbps
        eff_bw_bytes_per_us = bw_gbps * (0.82 if intra else 0.78) * 1e3
        alpha_us = (8.0 + 1.5 * math.log2(p)) if intra else (28.0 + 4.0 * math.log2(p))

        kind = cost.comm_kind.lower()
        if kind == "all_reduce":
            algo_factor = 2.0 * (p - 1) / p
        elif kind in ("all_gather", "reduce_scatter", "all_to_all"):
            algo_factor = (p - 1) / p
        elif kind == "broadcast":
            algo_factor = 1.0
        else:
            algo_factor = 2.0 * (p - 1) / p
        return alpha_us + (algo_factor * cost.comm_bytes) / max(eff_bw_bytes_per_us, 1.0)

    def _get_launch_us(self, cat: str, *, use_fitted: bool = True) -> float:
        if use_fitted and self.calibration is not None and cat in self.calibration.fitted_launch_us:
            return self.calibration.fitted_launch_us[cat]
        return self.hardware.launch_overhead_us.get(cat, self.hardware.launch_overhead_us["other"])

    def _get_eff_compute(self, cat: str, *, use_fitted: bool = True) -> float:
        if use_fitted and self.calibration is not None and cat in self.calibration.fitted_eff_compute:
            return self.calibration.fitted_eff_compute[cat]
        return self.hardware.eff_compute.get(cat, self.hardware.eff_compute["other"])

    def _get_eff_memory(self, cat: str, *, use_fitted: bool = True) -> float:
        if use_fitted and self.calibration is not None and cat in self.calibration.fitted_eff_memory:
            return self.calibration.fitted_eff_memory[cat]
        return self.hardware.eff_memory.get(cat, self.hardware.eff_memory["other"])
