"""Hardware profiles for GPU compute and interconnect simulation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HardwareProfile:
    """Physical hardware specs and baseline roofline efficiency factors for a target GPU."""

    name: str
    device_name: str
    compute_capability: tuple[int, int]
    num_sms: int
    hbm_capacity_gib: float
    hbm_bandwidth_gbps: float  # Peak HBM bandwidth in GB/s (1e9 B/s)
    peak_fp32_tflops: float
    peak_bf16_tflops: float
    peak_fp16_tflops: float
    peak_fp8_tflops: float
    peak_int8_tops: float
    nvlink_bandwidth_gbps: float  # Per-GPU unidirectional NVLink bus BW (GB/s)
    ib_bandwidth_gbps: float = 50.0  # Inter-node RDMA/IB per-GPU BW (GB/s)
    pcie_bandwidth_gbps: float = 52.0  # Effective H2D/D2H PCIe Gen5 BW (GB/s)
    l2_cache_mib: float = 50.0
    intra_node_gpus: int = 8

    # Per-category roofline efficiency & kernel launch overhead (microseconds).
    # Empirical calibration (calibration.py) overrides these automatically.
    eff_compute: dict[str, float] = field(
        default_factory=lambda: {
            "gemm": 0.72,
            "gemm_fp8": 0.65,
            "moe_gemm": 0.55,
            "attention_prefill": 0.68,
            "attention_decode": 0.45,
            "mla_decode": 0.50,
            "norm": 0.50,
            "elementwise": 0.50,
            "quant": 0.55,
            "sampling": 0.35,
            "kv_cache": 0.55,
            "optimizer": 0.50,
            "other": 0.50,
        }
    )
    eff_memory: dict[str, float] = field(
        default_factory=lambda: {
            "gemm": 0.78,
            "gemm_fp8": 0.75,
            "moe_gemm": 0.68,
            "attention_prefill": 0.75,
            "attention_decode": 0.78,
            "mla_decode": 0.75,
            "norm": 0.72,
            "elementwise": 0.76,
            "quant": 0.72,
            "sampling": 0.55,
            "kv_cache": 0.75,
            "optimizer": 0.75,
            "other": 0.70,
        }
    )
    launch_overhead_us: dict[str, float] = field(
        default_factory=lambda: {
            "gemm": 5.0,
            "gemm_fp8": 6.0,
            "moe_gemm": 12.0,
            "attention_prefill": 12.0,
            "attention_decode": 10.0,
            "mla_decode": 12.0,
            "norm": 4.0,
            "elementwise": 3.5,
            "quant": 5.0,
            "sampling": 8.0,
            "kv_cache": 4.5,
            "collective": 12.0,
            "optimizer": 6.0,
            "other": 4.0,
        }
    )

    @property
    def total_memory_mib(self) -> int:
        return int(round(self.hbm_capacity_gib * 1024))

    def peak_tflops_for_dtype(self, dtype_str: str) -> float:
        dt = dtype_str.lower()
        if "float8" in dt or "fp8" in dt or "e4m3" in dt or "e5m2" in dt:
            return self.peak_fp8_tflops
        if "int8" in dt or "i8" in dt:
            return self.peak_int8_tops
        if "bfloat16" in dt or "bf16" in dt:
            return self.peak_bf16_tflops
        if "float16" in dt or "fp16" in dt or "half" in dt:
            return self.peak_fp16_tflops
        return self.peak_fp32_tflops


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "h20": HardwareProfile(
        name="h20",
        device_name="NVIDIA H20",
        compute_capability=(9, 0),
        num_sms=78,
        hbm_capacity_gib=95.58,
        hbm_bandwidth_gbps=4000.0,
        peak_fp32_tflops=44.0,
        peak_bf16_tflops=148.0,
        peak_fp16_tflops=148.0,
        peak_fp8_tflops=296.0,
        peak_int8_tops=296.0,
        nvlink_bandwidth_gbps=450.0,  # 900 GB/s bidirectional -> 450 GB/s unidirectional
        ib_bandwidth_gbps=50.0,
        pcie_bandwidth_gbps=52.0,
        l2_cache_mib=60.0,
    ),
    "h100": HardwareProfile(
        name="h100",
        device_name="NVIDIA H100 80GB HBM3",
        compute_capability=(9, 0),
        num_sms=132,
        hbm_capacity_gib=80.0,
        hbm_bandwidth_gbps=3350.0,
        peak_fp32_tflops=67.0,
        peak_bf16_tflops=989.0,
        peak_fp16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        peak_int8_tops=1979.0,
        nvlink_bandwidth_gbps=450.0,
        ib_bandwidth_gbps=50.0,
        pcie_bandwidth_gbps=52.0,
        l2_cache_mib=50.0,
    ),
    "h200": HardwareProfile(
        name="h200",
        device_name="NVIDIA H200 SXM 141GB",
        compute_capability=(9, 0),
        num_sms=132,
        hbm_capacity_gib=141.0,
        hbm_bandwidth_gbps=4800.0,
        peak_fp32_tflops=67.0,
        peak_bf16_tflops=989.0,
        peak_fp16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        peak_int8_tops=1979.0,
        nvlink_bandwidth_gbps=450.0,
        ib_bandwidth_gbps=50.0,
        pcie_bandwidth_gbps=52.0,
        l2_cache_mib=50.0,
    ),
    "b200": HardwareProfile(
        name="b200",
        device_name="NVIDIA B200 192GB",
        compute_capability=(10, 0),
        num_sms=160,
        hbm_capacity_gib=192.0,
        hbm_bandwidth_gbps=8000.0,
        peak_fp32_tflops=80.0,
        peak_bf16_tflops=2250.0,
        peak_fp16_tflops=2250.0,
        peak_fp8_tflops=4500.0,
        peak_int8_tops=4500.0,
        nvlink_bandwidth_gbps=900.0,
        ib_bandwidth_gbps=100.0,
        pcie_bandwidth_gbps=55.0,
        l2_cache_mib=96.0,
    ),
    "a100": HardwareProfile(
        name="a100",
        device_name="NVIDIA A100-SXM4-80GB",
        compute_capability=(8, 0),
        num_sms=108,
        hbm_capacity_gib=80.0,
        hbm_bandwidth_gbps=2039.0,
        peak_fp32_tflops=19.5,
        peak_bf16_tflops=312.0,
        peak_fp16_tflops=312.0,
        peak_fp8_tflops=312.0,
        peak_int8_tops=624.0,
        nvlink_bandwidth_gbps=300.0,
        ib_bandwidth_gbps=25.0,
        pcie_bandwidth_gbps=26.0,
        l2_cache_mib=40.0,
    ),
}


def get_hardware_profile(name: str | HardwareProfile = "h20") -> HardwareProfile:
    """Resolve a ``HardwareProfile`` by canonical preset name or pass through an instance."""
    if isinstance(name, HardwareProfile):
        return name
    key = name.strip().lower().replace("_sxm", "").replace("-sxm", "")
    if key in HARDWARE_PROFILES:
        return HARDWARE_PROFILES[key]
    raise KeyError(f"Unknown hardware profile {name!r}; available: {sorted(HARDWARE_PROFILES)}")
