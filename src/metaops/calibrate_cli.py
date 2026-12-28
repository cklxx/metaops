"""Real-GPU micro-benchmark calibrator and GPU-vs-MetaOps timing accuracy validator CLI."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

from .cost_model.calibration import CalibrationProfile, CalibrationSample, load_builtin_calibration
from .cost_model.hardware import get_hardware_profile
from .cost_model.roofline import OpCost, RooflineEstimator


def _bench_cuda_us(fn: Any, *, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))
    return float(statistics.median(times_ms) * 1000.0)


def calibrate_on_gpu(
    *,
    gpu_profile: str = "h20",
    out_path: Path | None = None,
    iters: int = 25,
) -> CalibrationProfile:
    """Profile real CUDA kernels (`torch.mm`, `sgl_kernel`, `flashinfer`) and build a CalibrationProfile."""
    if not torch.cuda.is_available():
        raise RuntimeError("calibrate_on_gpu requires a real CUDA GPU")

    hw = get_hardware_profile(gpu_profile)
    dev = torch.device("cuda:0")
    cal = CalibrationProfile(
        hardware_name=hw.name,
        device_name=torch.cuda.get_device_name(0),
        torch_version=str(torch.__version__),
    )

    try:
        import sgl_kernel  # type: ignore[import-not-found]
    except Exception:
        sgl_kernel = None

    try:
        import flashinfer  # type: ignore[import-not-found]
    except Exception:
        flashinfer = None

    # 1. BF16 GEMM grid (decode M=1..32 + prefill M=128..4096 across Qwen3/Llama shapes)
    gemm_bf16_samples: list[CalibrationSample] = []
    for m in (1, 4, 16, 64, 256, 1024, 4096):
        for n, k in ((2560, 2560), (4096, 4096), (9728, 2560), (2560, 9728), (11008, 4096), (14336, 4096)):
            a = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
            b = torch.randn((k, n), dtype=torch.bfloat16, device=dev)
            us = _bench_cuda_us(lambda: torch.mm(a, b), iters=iters)
            gemm_bf16_samples.append(
                CalibrationSample(
                    features=(float(m), float(n), float(k)),
                    us=us,
                    flops=2.0 * m * n * k,
                    hbm_bytes=float((m * k + k * n + m * n) * 2),
                    category="gemm",
                    dtype="bfloat16",
                )
            )
    cal.samples["gemm_bfloat16"] = gemm_bf16_samples

    # 2. FP8 Scaled GEMM (sgl_kernel.fp8_scaled_mm)
    if sgl_kernel is not None and hasattr(sgl_kernel, "fp8_scaled_mm") and hasattr(torch, "float8_e4m3fn"):
        fp8_samples: list[CalibrationSample] = []
        for m in (1, 16, 64, 256, 1024, 4096):
            for n, k in ((2560, 2560), (4096, 4096), (9728, 2560), (14336, 4096)):
                a = torch.randn((m, k), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
                # sgl_kernel.fp8_scaled_mm expects col-major mat_b (k, n) with stride (1, k)
                b_t = torch.randn((n, k), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn).t()
                sa = torch.ones((m, 1), dtype=torch.float32, device=dev)
                sb = torch.ones((1, n), dtype=torch.float32, device=dev)
                try:
                    us = _bench_cuda_us(
                        lambda: sgl_kernel.fp8_scaled_mm(a, b_t, sa, sb, torch.bfloat16),
                        iters=iters,
                    )
                    fp8_samples.append(
                        CalibrationSample(
                            features=(float(m), float(n), float(k)),
                            us=us,
                            flops=2.0 * m * n * k,
                            hbm_bytes=float(m * k + k * n + m * n * 2),
                            category="gemm_fp8",
                            dtype="float8_e4m3fn",
                        )
                    )
                except Exception:
                    pass
        if fp8_samples:
            cal.samples["gemm_fp8"] = fp8_samples

    # 3. sgl_kernel RMSNorm, FusedAddRMSNorm, SiLU&Mul, RotaryEmbedding
    if sgl_kernel is not None:
        rms_samples: list[CalibrationSample] = []
        add_rms_samples: list[CalibrationSample] = []
        silu_samples: list[CalibrationSample] = []
        for tokens in (1, 16, 64, 256, 1024, 4096):
            for hidden in (2560, 4096, 5120):
                x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
                w = torch.ones((hidden,), dtype=torch.bfloat16, device=dev)
                res = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
                us_r = _bench_cuda_us(lambda: sgl_kernel.rmsnorm(x, w, 1e-6), iters=iters)
                rms_samples.append(
                    CalibrationSample(
                        features=(float(tokens), float(hidden)),
                        us=us_r,
                        flops=float(4 * tokens * hidden),
                        hbm_bytes=float((2 * tokens * hidden + hidden) * 2),
                        category="norm",
                        dtype="bfloat16",
                    )
                )
                us_ar = _bench_cuda_us(lambda: sgl_kernel.fused_add_rmsnorm(x, res, w, 1e-6), iters=iters)
                add_rms_samples.append(
                    CalibrationSample(
                        features=(float(tokens), float(hidden)),
                        us=us_ar,
                        flops=float(5 * tokens * hidden),
                        hbm_bytes=float((4 * tokens * hidden + hidden) * 2),
                        category="norm",
                        dtype="bfloat16",
                    )
                )
            for inter in (6912, 9728, 11008, 14336):
                gate_up = torch.randn((tokens, inter * 2), dtype=torch.bfloat16, device=dev)
                us_s = _bench_cuda_us(lambda: sgl_kernel.silu_and_mul(gate_up), iters=iters)
                silu_samples.append(
                    CalibrationSample(
                        features=(float(tokens), float(inter)),
                        us=us_s,
                        flops=float(5 * tokens * inter),
                        hbm_bytes=float(3 * tokens * inter * 2),
                        category="elementwise",
                        dtype="bfloat16",
                    )
                )
        cal.samples["rmsnorm_bfloat16"] = rms_samples
        cal.samples["fused_add_rmsnorm_bfloat16"] = add_rms_samples
        cal.samples["silu_and_mul_bfloat16"] = silu_samples

    # 4. FlashInfer Prefill & Decode PagedAttention
    if flashinfer is not None:
        ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
        prefill_samples: list[CalibrationSample] = []
        decode_samples: list[CalibrationSample] = []
        page_size = 16
        for h_q, h_kv, d in ((32, 8, 128),):
            for bs, qlen in ((1, 256), (1, 1024), (2, 1024), (4, 1024), (1, 4096)):
                try:
                    num_pages = (qlen + page_size - 1) // page_size
                    total_pages = bs * num_pages
                    q = torch.randn((bs * qlen, h_q, d), dtype=torch.bfloat16, device=dev)
                    k_cache = torch.randn((total_pages, page_size, h_kv, d), dtype=torch.bfloat16, device=dev)
                    v_cache = torch.randn((total_pages, page_size, h_kv, d), dtype=torch.bfloat16, device=dev)
                    qo_indptr = torch.arange(0, bs + 1, dtype=torch.int32, device=dev) * qlen
                    kv_indptr = torch.arange(0, bs + 1, dtype=torch.int32, device=dev) * num_pages
                    kv_indices = torch.arange(0, total_pages, dtype=torch.int32, device=dev)
                    last_len = torch.full((bs,), ((qlen - 1) % page_size) + 1, dtype=torch.int32, device=dev)
                    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
                    wrapper.plan(qo_indptr, kv_indptr, kv_indices, last_len, h_q, h_kv, d, page_size, causal=True, q_data_type=torch.bfloat16)
                    us_p = _bench_cuda_us(lambda: wrapper.run(q, (k_cache, v_cache)), iters=iters)
                    prefill_samples.append(
                        CalibrationSample(
                            features=(float(bs), float(qlen), float(qlen), float(h_q), float(d)),
                            us=us_p,
                            flops=2.0 * bs * h_q * qlen * qlen * d,
                            hbm_bytes=float((2 * bs * qlen * h_q * d + 2 * bs * qlen * h_kv * d) * 2),
                            category="attention_prefill",
                            dtype="bfloat16",
                        )
                    )
                except Exception:
                    pass

            for bs, kvlen in ((1, 512), (1, 2048), (4, 1024), (16, 1024), (32, 2048), (64, 1024)):
                try:
                    num_pages = (kvlen + page_size - 1) // page_size
                    total_pages = bs * num_pages
                    q = torch.randn((bs, h_q, d), dtype=torch.bfloat16, device=dev)
                    k_cache = torch.randn((total_pages, page_size, h_kv, d), dtype=torch.bfloat16, device=dev)
                    v_cache = torch.randn((total_pages, page_size, h_kv, d), dtype=torch.bfloat16, device=dev)
                    kv_indptr = torch.arange(0, bs + 1, dtype=torch.int32, device=dev) * num_pages
                    kv_indices = torch.arange(0, total_pages, dtype=torch.int32, device=dev)
                    last_len = torch.full((bs,), ((kvlen - 1) % page_size) + 1, dtype=torch.int32, device=dev)
                    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
                    wrapper.plan(kv_indptr, kv_indices, last_len, h_q, h_kv, d, page_size, q_data_type=torch.bfloat16)
                    us_d = _bench_cuda_us(lambda: wrapper.run(q, (k_cache, v_cache)), iters=iters)
                    decode_samples.append(
                        CalibrationSample(
                            features=(float(bs), float(kvlen), float(h_q), float(h_kv), float(d)),
                            us=us_d,
                            flops=4.0 * bs * kvlen * h_q * d,
                            hbm_bytes=float((2 * bs * h_q * d + 2 * bs * kvlen * h_kv * d) * 2),
                            category="attention_decode",
                            dtype="bfloat16",
                        )
                    )
                except Exception:
                    pass
        if prefill_samples:
            cal.samples["attn_prefill_bfloat16"] = prefill_samples
        if decode_samples:
            cal.samples["attn_decode_bfloat16"] = decode_samples

    cal.fit_roofline(hw)
    if out_path is not None:
        cal.save(out_path)
    return cal


def validate_on_gpu(
    *,
    gpu_profile: str = "h20",
    calibration_path: Path | None = None,
    iters: int = 25,
) -> dict[str, Any]:
    """Compare real H20 CUDA timings vs MetaOps simulation on unseen shapes & a Qwen3-4B layer."""
    if not torch.cuda.is_available():
        raise RuntimeError("validate_on_gpu requires a real CUDA GPU")

    import sgl_kernel  # type: ignore[import-not-found]
    import flashinfer  # type: ignore[import-not-found]

    hw = get_hardware_profile(gpu_profile)
    cal = CalibrationProfile.load(calibration_path) if calibration_path else load_builtin_calibration(hw.name)
    est = RooflineEstimator(hw, cal)
    dev = torch.device("cuda:0")

    cases: list[dict[str, Any]] = []

    def _check(name: str, real_us: float, cost: OpCost) -> None:
        sim_us, src = est.estimate_us(cost)
        ape = abs(sim_us - real_us) / max(real_us, 1e-3) * 100.0
        cases.append(
            {
                "name": name,
                "real_us": round(real_us, 2),
                "sim_us": round(sim_us, 2),
                "ratio": round(sim_us / max(real_us, 1e-3), 3),
                "ape_pct": round(ape, 2),
                "source": src,
            }
        )

    # Held-out (unseen) BF16 GEMMs (intermediate M/N/K not in calibration grid!)
    for m, n, k in ((8, 2560, 2560), (32, 9728, 2560), (512, 4096, 4096), (2048, 9728, 2560), (3072, 2560, 9728)):
        a = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        b = torch.randn((k, n), dtype=torch.bfloat16, device=dev)
        real_us = _bench_cuda_us(lambda: torch.mm(a, b), iters=iters)
        _check(
            f"gemm_bf16[{m}x{n}x{k}]",
            real_us,
            OpCost(
                op_name="aten.mm.default",
                category="gemm",
                dtype="bfloat16",
                flops=2.0 * m * n * k,
                hbm_read_bytes=float((m * k + k * n) * 2),
                hbm_write_bytes=float(m * n * 2),
                lut_key="gemm_bfloat16",
                lut_features=(float(m), float(n), float(k)),
            ),
        )

    # Held-out sgl_kernel ops
    for tokens, hidden, inter in ((32, 2560, 9728), (512, 2560, 9728), (2048, 4096, 11008)):
        x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
        r = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
        w = torch.ones((hidden,), dtype=torch.bfloat16, device=dev)
        gu = torch.randn((tokens, inter * 2), dtype=torch.bfloat16, device=dev)

        _check(
            f"sgl_rmsnorm[{tokens}x{hidden}]",
            _bench_cuda_us(lambda: sgl_kernel.rmsnorm(x, w, 1e-6), iters=iters),
            OpCost(
                op_name="sgl_kernel::rmsnorm",
                category="norm",
                dtype="bfloat16",
                flops=float(4 * tokens * hidden),
                hbm_read_bytes=float((tokens * hidden + hidden) * 2),
                hbm_write_bytes=float(tokens * hidden * 2),
                lut_key="rmsnorm_bfloat16",
                lut_features=(float(tokens), float(hidden)),
            ),
        )
        _check(
            f"sgl_fused_add_rmsnorm[{tokens}x{hidden}]",
            _bench_cuda_us(lambda: sgl_kernel.fused_add_rmsnorm(x, r, w, 1e-6), iters=iters),
            OpCost(
                op_name="sgl_kernel::fused_add_rmsnorm",
                category="norm",
                dtype="bfloat16",
                flops=float(5 * tokens * hidden),
                hbm_read_bytes=float((2 * tokens * hidden + hidden) * 2),
                hbm_write_bytes=float((2 * tokens * hidden) * 2),
                lut_key="fused_add_rmsnorm_bfloat16",
                lut_features=(float(tokens), float(hidden)),
            ),
        )
        _check(
            f"sgl_silu_and_mul[{tokens}x{inter}]",
            _bench_cuda_us(lambda: sgl_kernel.silu_and_mul(gu), iters=iters),
            OpCost(
                op_name="sgl_kernel::silu_and_mul",
                category="elementwise",
                dtype="bfloat16",
                flops=float(5 * tokens * inter),
                hbm_read_bytes=float(2 * tokens * inter * 2),
                hbm_write_bytes=float(tokens * inter * 2),
                lut_key="silu_and_mul_bfloat16",
                lut_features=(float(tokens), float(inter)),
            ),
        )

    # Full Qwen3-4B single Transformer block: Prefill (B=2, S=1024) + Decode (B=32, KV=1024)
    # Real GPU execution using torch.mm + sgl_kernel + flashinfer vs MetaOps end-to-end simulation
    from .cost_model.clock import SimulationClock
    from .config import ClockMode
    from .interceptors.modes import meta_compute_context
    from .kernels.flashinfer_ops import (
        MetaBatchDecodeWithPagedKVCacheWrapper,
        MetaBatchPrefillWithPagedKVCacheWrapper,
    )
    from .kernels.sgl_kernel_ops import meta_fused_add_rmsnorm, meta_rmsnorm, meta_silu_and_mul

    hidden, inter, h_q, h_kv, head_dim, page_size = 2560, 9728, 32, 8, 128, 16
    qkv_dim = (h_q + 2 * h_kv) * head_dim  # 6144
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)

    w_norm1 = torch.ones((hidden,), dtype=torch.bfloat16, device=dev)
    w_norm2 = torch.ones((hidden,), dtype=torch.bfloat16, device=dev)
    w_qkv = torch.randn((hidden, qkv_dim), dtype=torch.bfloat16, device=dev)
    w_o = torch.randn((h_q * head_dim, hidden), dtype=torch.bfloat16, device=dev)
    w_gu = torch.randn((hidden, inter * 2), dtype=torch.bfloat16, device=dev)
    w_down = torch.randn((inter, hidden), dtype=torch.bfloat16, device=dev)

    e2e_results: dict[str, Any] = {}
    for regime, bs, qlen, kvlen in (("qwen3_4b_layer_prefill", 2, 1024, 1024), ("qwen3_4b_layer_decode", 32, 1, 1024)):
        total_q = bs * qlen
        num_pages = (kvlen + page_size - 1) // page_size
        total_pages = bs * num_pages
        x = torch.randn((total_q, hidden), dtype=torch.bfloat16, device=dev)
        res = torch.randn((total_q, hidden), dtype=torch.bfloat16, device=dev)
        k_cache = torch.randn((total_pages, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
        v_cache = torch.randn((total_pages, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=dev)
        qo_indptr = torch.arange(0, bs + 1, dtype=torch.int32, device=dev) * qlen
        kv_indptr = torch.arange(0, bs + 1, dtype=torch.int32, device=dev) * num_pages
        kv_indices = torch.arange(0, total_pages, dtype=torch.int32, device=dev)
        last_len = torch.full((bs,), ((kvlen - 1) % page_size) + 1, dtype=torch.int32, device=dev)

        if qlen > 1:
            fi_wrap = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
            fi_wrap.plan(qo_indptr, kv_indptr, kv_indices, last_len, h_q, h_kv, head_dim, page_size, causal=True, q_data_type=torch.bfloat16)
        else:
            fi_wrap = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
            fi_wrap.plan(kv_indptr, kv_indices, last_len, h_q, h_kv, head_dim, page_size, q_data_type=torch.bfloat16)

        def _run_real_layer() -> torch.Tensor:
            h = sgl_kernel.rmsnorm(x, w_norm1, 1e-6)
            qkv = torch.mm(h, w_qkv)
            q = qkv[:, : h_q * head_dim].view(total_q, h_q, head_dim)
            attn_out = fi_wrap.run(q, (k_cache, v_cache)).reshape(total_q, h_q * head_dim)
            h_o = torch.mm(attn_out, w_o)
            # Use a fresh residual view without unbounded in-place explosion across benchmark iterations
            res_tmp = res.clone()
            sgl_kernel.fused_add_rmsnorm(h_o, res_tmp, w_norm2, 1e-6)
            gu = torch.mm(h_o, w_gu)
            act = sgl_kernel.silu_and_mul(gu)
            return torch.mm(act, w_down)

        real_layer_us = _bench_cuda_us(_run_real_layer, iters=iters)

        # Simulate the EXACT same layer on pure CPU using MetaOps!
        clk = SimulationClock(est, mode=ClockMode.VIRTUAL, record_events=True)
        qo_cpu = qo_indptr.cpu()
        kvi_cpu = kv_indptr.cpu()
        kvidx_cpu = kv_indices.cpu()
        last_cpu = last_len.cpu()
        with meta_compute_context(clock=clk, track_aten_costs=True):
            mx = torch.empty((total_q, hidden), dtype=torch.bfloat16)
            mres = torch.empty((total_q, hidden), dtype=torch.bfloat16)
            mw_n1 = torch.empty((hidden,), dtype=torch.bfloat16)
            mw_n2 = torch.empty((hidden,), dtype=torch.bfloat16)
            mw_qkv = torch.empty((hidden, qkv_dim), dtype=torch.bfloat16)
            mw_o = torch.empty((h_q * head_dim, hidden), dtype=torch.bfloat16)
            mw_gu = torch.empty((hidden, inter * 2), dtype=torch.bfloat16)
            mw_down = torch.empty((inter, hidden), dtype=torch.bfloat16)
            mk_cache = torch.empty((total_pages, page_size, h_kv, head_dim), dtype=torch.bfloat16)
            mv_cache = torch.empty((total_pages, page_size, h_kv, head_dim), dtype=torch.bfloat16)
            mws = torch.empty(1, dtype=torch.uint8)
            if qlen > 1:
                mfi = MetaBatchPrefillWithPagedKVCacheWrapper(mws, "NHD")
                mfi.plan(qo_cpu, kvi_cpu, kvidx_cpu, last_cpu, h_q, h_kv, head_dim, page_size, causal=True)
            else:
                mfi = MetaBatchDecodeWithPagedKVCacheWrapper(mws, "NHD")
                mfi.plan(kvi_cpu, kvidx_cpu, last_cpu, h_q, h_kv, head_dim, page_size)

            mh = meta_rmsnorm(mx, mw_n1, 1e-6)
            mqkv = torch.mm(mh, mw_qkv)
            mq = mqkv[:, : h_q * head_dim].view(total_q, h_q, head_dim)
            mattn = mfi.run(mq, (mk_cache, mv_cache)).reshape(total_q, h_q * head_dim)
            mho = torch.mm(mattn, mw_o)
            mres_tmp = mres.clone()
            meta_fused_add_rmsnorm(mho, mres_tmp, mw_n2, 1e-6)
            mgu = torch.mm(mho, mw_gu)
            mact = meta_silu_and_mul(mgu)
            _mout = torch.mm(mact, mw_down)

        sim_layer_us = clk.total_sim_us
        ape = abs(sim_layer_us - real_layer_us) / max(real_layer_us, 1e-3) * 100.0
        e2e_results[regime] = {
            "real_us": round(real_layer_us, 2),
            "sim_us": round(sim_layer_us, 2),
            "ratio": round(sim_layer_us / max(real_layer_us, 1e-3), 3),
            "ape_pct": round(ape, 2),
            "breakdown_ms": clk.summary()["by_category_ms"],
        }

    avg_op_mape = round(sum(c["ape_pct"] for c in cases) / max(1, len(cases)), 2)
    return {
        "hardware": hw.name,
        "device_name": torch.cuda.get_device_name(0),
        "held_out_op_mape_pct": avg_op_mape,
        "held_out_ops": cases,
        "e2e_qwen3_4b_layers": e2e_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="metaops",
        description="MetaOps calibration, GPU validation, and C LD_PRELOAD CUDA interposer CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Profile GPU micro-benchmarks and write calibration JSON")
    p_cal.add_argument("--gpu", default="h20")
    p_cal.add_argument("--out", required=True)
    p_cal.add_argument("--iters", type=int, default=25)

    p_val = sub.add_parser("validate", help="Validate MetaOps simulation accuracy vs real GPU")
    p_val.add_argument("--gpu", default="h20")
    p_val.add_argument("--calibration", default=None)
    p_val.add_argument("--iters", type=int, default=25)
    p_val.add_argument("--out", default=None)

    p_build = sub.add_parser("build-cuda-shim", help="Compile libmetaops_cuda.so LD_PRELOAD interposer")
    p_build.add_argument("--out-dir", default=None, help="Output directory for libmetaops_cuda.so")
    p_build.add_argument("--force", action="store_true", help="Force rebuild even if up to date")
    p_build.add_argument("--cc", default=None, help="C compiler binary (default: gcc/cc)")
    p_build.add_argument("--cuda-include-dir", default=None, help="CUDA 12/13 headers for the target Runtime ABI")
    p_build.add_argument("--nvtx-include-dir", default=None, help="Directory containing nvtx3/nvToolsExt.h")
    p_build.add_argument(
        "--soname-shims",
        action="store_true",
        help="Also create SONAME symlinks (libcudart.so.12, etc.) under <out-dir>/shims/",
    )

    p_run = sub.add_parser(
        "cuda-run",
        help="Run an unmodified CUDA-built command under LD_PRELOAD=libmetaops_cuda.so",
    )
    p_run.add_argument("--gpu", default="h20", help="Target virtual GPU profile (h20/h100/h200/b200)")
    p_run.add_argument("--num-gpus", type=int, default=8, help="Virtual GPU count reported by cudaGetDeviceCount")
    p_run.add_argument(
        "--small-back-limit",
        type=int,
        default=4 * 1024 * 1024,
        help="Allocations <= this byte threshold are backed by real RAM (default: 4 MiB)",
    )
    p_run.add_argument("--ring-mib", type=int, default=16, help="Staging ring buffer size in MiB for GDS/D2H")
    p_run.add_argument("--lib-path", default=None, help="Pre-built libmetaops_cuda.so path")
    p_run.add_argument("--soname-shims", action="store_true", help="Prepend SONAME shims to LD_LIBRARY_PATH")
    p_run.add_argument("--trace", action="store_true", help="Enable METAOPS_CUDA_TRACE stderr tracing")
    p_run.add_argument("--paced", action="store_true", help="Pace wall-clock syncs to simulated GPU time")
    p_run.add_argument(
        "--no-control-plane-cpu",
        action="store_true",
        help="Disable tiny control-plane CPU fallback (pure C-only mode)",
    )
    p_run.add_argument("--api-log", default=None, help="Dump per-API call counts JSON to path (supports %%r / %%p)")
    p_run.add_argument("--trace-log", default=None, help="Dump ordered timestamped CUDA API JSONL trace to path (supports %%r / %%p)")
    p_run.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute (prefix with --)")

    p_eval = sub.add_parser(
        "evaluate",
        help="Compute whitebox fidelity score (callwatch edit distance + timing + nsys/CUDA trace + storage bytes)",
    )
    p_eval.add_argument("--ref-cw", required=True, help="Reference (Real GPU) callwatch JSON path")
    p_eval.add_argument("--cand-cw", required=True, help="Candidate (GPU #2 or Zero-GPU Sim) callwatch JSON path")
    p_eval.add_argument("--ref-summary", default=None, help="Reference run summary JSON (timings/checkpoint/gpu_peak_mib)")
    p_eval.add_argument("--cand-summary", default=None, help="Candidate run summary JSON")
    p_eval.add_argument("--ref-nsys", default=None, help="Reference nsys exported SQLite path")
    p_eval.add_argument("--cand-nsys", default=None, help="Candidate nsys exported SQLite path (for Real-vs-Real)")
    p_eval.add_argument("--cand-api-log", default=None, help="Candidate Zero-GPU METAOPS_CUDA_API_LOG JSON path")
    p_eval.add_argument("--cand-trace-log", default=None, help="Candidate Zero-GPU METAOPS_CUDA_TRACE_LOG JSONL path")
    p_eval.add_argument("--rank", type=int, default=0, help="Rank index to select inside multi-rank nsys SQLite")
    p_eval.add_argument("--out", default=None, help="Optional output JSON report path")

    args = parser.parse_args(argv)
    if args.cmd == "build-cuda-shim":
        from .cuda_interposer import build_cuda_interposer

        so_path = build_cuda_interposer(
            out_dir=args.out_dir,
            force=args.force,
            cc=args.cc,
            build_soname_shims=args.soname_shims,
            cuda_include_dir=args.cuda_include_dir,
            nvtx_include_dir=args.nvtx_include_dir,
        )
        print(str(so_path))
        return 0

    if args.cmd == "cuda-run":
        from .cuda_interposer import run_with_cuda_interposer

        cmd = list(args.command)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            parser.error("cuda-run requires a command, e.g. `metaops cuda-run -- python train.py`")
        res = run_with_cuda_interposer(
            cmd,
            lib_path=args.lib_path,
            gpu_profile=args.gpu,
            num_gpus=args.num_gpus,
            small_back_limit=args.small_back_limit,
            ring_mib=args.ring_mib,
            trace=args.trace,
            paced=args.paced,
            control_plane_cpu=not args.no_control_plane_cpu,
            api_log_path=args.api_log,
            trace_log_path=args.trace_log,
            prepend_soname_shims=args.soname_shims,
        )
        return int(res.returncode)

    if args.cmd == "evaluate":
        from .evaluator import evaluate_whitebox_fidelity

        rep = evaluate_whitebox_fidelity(
            ref_cw_path=Path(args.ref_cw),
            cand_cw_path=Path(args.cand_cw),
            ref_summary_path=Path(args.ref_summary) if args.ref_summary else None,
            cand_summary_path=Path(args.cand_summary) if args.cand_summary else None,
            ref_nsys_sqlite=Path(args.ref_nsys) if args.ref_nsys else None,
            cand_nsys_sqlite=Path(args.cand_nsys) if args.cand_nsys else None,
            cand_api_log_path=Path(args.cand_api_log) if args.cand_api_log else None,
            cand_trace_log_path=Path(args.cand_trace_log) if args.cand_trace_log else None,
            rank_index=args.rank,
        )
        text = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
        return 0

    if args.cmd == "calibrate":
        cal = calibrate_on_gpu(gpu_profile=args.gpu, out_path=Path(args.out), iters=args.iters)
        print(
            json.dumps(
                {
                    "saved": args.out,
                    "device_name": cal.device_name,
                    "sample_counts": {k: len(v) for k, v in cal.samples.items()},
                    "fitted_launch_us": cal.fitted_launch_us,
                    "fitted_eff_compute": cal.fitted_eff_compute,
                    "fitted_eff_memory": cal.fitted_eff_memory,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "validate":
        rep = validate_on_gpu(
            gpu_profile=args.gpu,
            calibration_path=Path(args.calibration) if args.calibration else None,
            iters=args.iters,
        )
        text = json.dumps(rep, indent=2)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        print(text)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
