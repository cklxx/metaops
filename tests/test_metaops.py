"""Comprehensive test suite for metaops: non-native kernels, GPUDirect/MFlashKV, Triton, Roofline, and FSDP2."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from metaops import (
    CalibrationProfile,
    CalibrationSample,
    ClockMode,
    HardwareProfile,
    OpCost,
    RooflineEstimator,
    SimulationClock,
    get_hardware_profile,
    get_registered_meta_ops,
    meta_op,
    register_meta_op,
)


def _run_py_isolated(code: str, *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_COMPILE_DISABLE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def test_sgl_kernel_vllm_flashinfer_io_and_gpu_clock(tmp_path: Path) -> None:
    trace_path = tmp_path / "trace.json"
    _run_py_isolated(
        f"""
import json
import torch
from torch._subclasses.fake_tensor import FakeTensor
from metaops import (
    ClockMode,
    MetaOpsConfig,
    MetaOpsRuntime,
    ALL_KERNEL_LIBRARIES,
)

rt = MetaOpsRuntime(
    MetaOpsConfig(
        world_size=4,
        local_rank=0,
        gpu_profile="h20",
        clock_mode=ClockMode.VIRTUAL,
        record_events=True,
        enable_kernel_patches=ALL_KERNEL_LIBRARIES,
    )
)
rt.install()

import sgl_kernel
import vllm._custom_ops as vops
import flashinfer
import deep_gemm
import deep_ep

# Real CPU metadata tensors for MoE alignment & FlashInfer planning
topk_ids = torch.empty((16, 2), dtype=torch.int32)
topk_w = torch.empty((16, 2), dtype=torch.float32)
sorted_ids = torch.empty((64,), dtype=torch.int32)
expert_ids = torch.empty((16,), dtype=torch.int32)
num_post_pad = torch.zeros((1,), dtype=torch.int32)
cumsum_buf = torch.zeros((9,), dtype=torch.int32)

qo_indptr = torch.tensor([0, 128, 256], dtype=torch.int32)
kv_indptr = torch.tensor([0, 8, 16], dtype=torch.int32)
kv_indices = torch.arange(16, dtype=torch.int32)
last_page_len = torch.tensor([16, 16], dtype=torch.int32)
seq_lens = torch.tensor([128, 128], dtype=torch.int32)

with rt.context(record_stats=True, record_events=True) as stats:
    assert stats is not None and stats.clock is not None
    # 1. sgl_kernel: rmsnorm, fused_add_rmsnorm, silu_and_mul, fp8_scaled_mm
    x = torch.randn((256, 2560), device="cuda", dtype=torch.bfloat16)
    res = torch.randn((256, 2560), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((2560,), device="cuda", dtype=torch.bfloat16)
    h = sgl_kernel.rmsnorm(x, w, 1e-6)
    assert isinstance(h, FakeTensor) and tuple(h.shape) == (256, 2560)
    sgl_kernel.fused_add_rmsnorm(h, res, w, 1e-6)

    gu = torch.randn((256, 19456), device="cuda", dtype=torch.bfloat16)
    act = sgl_kernel.silu_and_mul(gu)
    assert tuple(act.shape) == (256, 9728)

    if hasattr(torch, "float8_e4m3fn"):
        a8 = torch.empty((256, 2560), device="cuda", dtype=torch.float8_e4m3fn)
        b8 = torch.empty((2560, 4096), device="cuda", dtype=torch.float8_e4m3fn)
        sa = torch.ones((256, 1), device="cuda", dtype=torch.float32)
        sb = torch.ones((1, 4096), device="cuda", dtype=torch.float32)
        mm_out = sgl_kernel.fp8_scaled_mm(a8, b8, sa, sb, torch.bfloat16)
        assert tuple(mm_out.shape) == (256, 4096) and mm_out.dtype == torch.bfloat16
        dg_out = torch.empty((256, 4096), device="cuda", dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt((a8, sa), (b8, sb), dg_out)

    # 2. Real CPU metadata preservation in MoE routing & block alignment
    gating = torch.randn((16, 8), device="cuda", dtype=torch.bfloat16)
    sgl_kernel.topk_softmax(topk_w, topk_ids, gating)
    sgl_kernel.moe_align_block_size(topk_ids, 8, 4, sorted_ids, expert_ids, num_post_pad, cumsum_buf)
    from metaops import pause_meta_modes
    with pause_meta_modes():
        assert int(topk_ids.min().item()) >= 0 and int(topk_ids.max().item()) < 8
        assert int(num_post_pad.item()) >= 32 and int(num_post_pad.item()) % 4 == 0

    # 3. FlashInfer stateful Prefill + Decode + MLA wrappers
    ws = torch.empty(1024, device="cuda", dtype=torch.uint8)
    k_cache = torch.empty((16, 16, 8, 128), device="cuda", dtype=torch.bfloat16)
    v_cache = torch.empty((16, 16, 8, 128), device="cuda", dtype=torch.bfloat16)
    q_pf = torch.empty((256, 32, 128), device="cuda", dtype=torch.bfloat16)
    pf = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
    pf.plan(qo_indptr, kv_indptr, kv_indices, last_page_len, 32, 8, 128, 16, causal=True)
    pf_out, pf_lse = pf.forward_return_lse(q_pf, (k_cache, v_cache))
    assert tuple(pf_out.shape) == (256, 32, 128) and tuple(pf_lse.shape) == (256, 32)

    q_dec = torch.empty((2, 32, 128), device="cuda", dtype=torch.bfloat16)
    dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
    dec.plan(kv_indptr, kv_indices, last_page_len, 32, 8, 128, 16)
    dec_out = dec.run(q_dec, (k_cache, v_cache))
    assert tuple(dec_out.shape) == (2, 32, 128)

    # 4. vLLM _custom_ops + DeepEP AllToAll
    v_out = torch.empty_like(x)
    vops.rms_norm(v_out, x, w, 1e-6)
    vops.paged_attention_v1(q_dec, q_dec, k_cache, v_cache, 8, 0.088, kv_indices, seq_lens, 16, 128)
    vops.custom_all_reduce(x, world_size=4)
    ep = deep_ep.Buffer(group=None)
    ep.group_size = 4
    rx, *_ = ep.dispatch(x, topk_idx=topk_ids, topk_weights=topk_w)
    assert tuple(rx.shape) == tuple(x.shape)
    cx, _, _ = ep.combine(rx)
    assert tuple(cx.shape) == tuple(x.shape)

    # 5. Clock-backed CUDA Event timing & CUDAGraph capture/replay
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _ = torch.mm(x, torch.empty((2560, 2560), device="cuda", dtype=torch.bfloat16))
    ev1.record()
    cap_ms = ev0.elapsed_time(ev1)
    assert cap_ms > 0.0
    before_replay = stats.clock.total_sim_us
    g.replay()
    assert stats.clock.total_sim_us > before_replay

    # Export Chrome trace
    stats.clock.export_chrome_trace({str(trace_path)!r})
    sim = stats.clock.summary()
    assert sim["total_ops"] >= 10
    assert sim["total_sim_ms"] > 0.0
    assert sim["total_comm_gb"] > 0.0

trace = json.loads(open({str(trace_path)!r}).read())
assert len(trace["traceEvents"]) >= 10
"""
    )


def test_gpudirect_kv_mflashkv_cufile_and_nixl_real_disk_io(tmp_path: Path) -> None:
    kv_file = tmp_path / "mflash_kv.bin"
    cu_file = tmp_path / "cufile_kv.bin"
    nixl_file = tmp_path / "nixl_gds.bin"
    _run_py_isolated(
        f"""
from pathlib import Path
import torch
from torch._subclasses.fake_tensor import FakeTensor
from metaops import ClockMode, MetaOpsConfig, MetaOpsRuntime

rt = MetaOpsRuntime(
    MetaOpsConfig(
        gpu_profile="h20",
        clock_mode=ClockMode.VIRTUAL,
        ring_mib=4,
        save_pattern="fast",
        enable_kernel_patches=("gpudirect_kv",),
    )
)
rt.install()

import kvikio
import mflashkv
import nixl

with rt.context(record_stats=True) as stats:
    assert stats is not None and stats.clock is not None
    # Zero-VRAM logical 1 GiB KV pool on Meta/FakeTensor!
    fake_kv = torch.empty((4096, 16, 8, 128), device="cuda", dtype=torch.bfloat16)
    assert isinstance(fake_kv, FakeTensor)

    # 1. kvikio.CuFile GDS pwrite + pread from FakeTensor hits REAL disk!
    with kvikio.CuFile({str(cu_file)!r}, "w+") as cf:
        chunk = fake_kv[:4]  # 4 * 16 * 8 * 128 * 2 = 131,072 bytes
        w_n = cf.pwrite(chunk, file_offset=0).get()
        assert w_n == 131072
        r_n = cf.pread(chunk, file_offset=0).get()
        assert r_n == 131072
    assert Path({str(cu_file)!r}).stat().st_size == 131072

    # 2. MFlashKV 4 KiB sparse async KV block write + read + verification!
    with mflashkv.MFlashKVClient({str(kv_file)!r}, block_bytes=4096, io_threads=4, verify_blocks=True) as mf:
        blocks = [0, 3, 7, 15, 31, 63]
        wf = mf.submit_write_batch(fake_kv, blocks, layer_id=5)
        assert wf.get() == len(blocks) * 4096
        rf = mf.submit_read_batch(fake_kv, blocks, layer_id=5)
        assert rf.get() == len(blocks) * 4096
        assert mf.stats.verified_blocks == len(blocks)
        assert mf.stats.sim_gds_ms > 0.0
    assert Path({str(kv_file)!r}).stat().st_size >= 64 * 4096

    # 3. NIXL GDS FILE write/read + RDMA VRAM-to-VRAM transfer
    agent = nixl.nixl_agent("prefill_0")
    h_file = agent.initialize_xfer("WRITE", [(fake_kv[:1], 32768, 0)], [({str(nixl_file)!r}, 32768, 0)])
    assert agent.transfer(h_file) == "DONE"
    assert Path({str(nixl_file)!r}).stat().st_size == 32768

    h_rdma = agent.initialize_xfer("WRITE", [(fake_kv[:2], 65536, 0)], [("remote_vram_ptr", 65536, 0)], "decode_0")
    assert agent.transfer(h_rdma) == "DONE"

    sim = stats.clock.summary()
    assert sim["total_pcie_gb"] > 0.0
    assert sim["total_comm_gb"] > 0.0
"""
    )


def test_triton_meta_interceptor_metadata_and_compute() -> None:
    _run_py_isolated(
        """
import torch
from metaops import ClockMode, MetaOpsConfig, MetaOpsRuntime, register_builtin_triton_meta_kernels
from metaops.interceptors.triton_hook import get_registered_triton_kernels

rt = MetaOpsRuntime(
    MetaOpsConfig(gpu_profile="h20", clock_mode=ClockMode.VIRTUAL, enable_triton_hook=True)
)
rt.install()
names = register_builtin_triton_meta_kernels()
assert "create_flashinfer_kv_indices_triton" in names

# Verify exact CPU metadata execution of create_flashinfer_kv_indices_triton
handler = get_registered_triton_kernels()["create_flashinfer_kv_indices_triton"]
req_to_token = torch.arange(100, dtype=torch.int32).reshape(5, 20)
req_pool_indices = torch.tensor([1, 3], dtype=torch.int32)
page_kernel_lens = torch.tensor([4, 3], dtype=torch.int32)
kv_indptr = torch.tensor([0, 4, 7], dtype=torch.int32)
kv_indices = torch.zeros(7, dtype=torch.int32)

with rt.context(record_stats=True) as stats:
    handler((2,), req_to_token, req_pool_indices, page_kernel_lens, kv_indptr, None, kv_indices, 20)
    assert stats is not None and stats.clock is not None and stats.clock.total_ops >= 1
assert kv_indices.tolist() == [20, 21, 22, 23, 60, 61, 62]
"""
    )


def test_roofline_hardware_scaling_and_calibration_lut(tmp_path: Path) -> None:
    h20 = get_hardware_profile("h20")
    h100 = get_hardware_profile("h100")
    gemm_cost = OpCost(
        op_name="aten.mm.default",
        category="gemm",
        dtype="bfloat16",
        flops=2.0 * 4096 * 4096 * 4096,
        hbm_read_bytes=float((4096 * 4096 * 2) * 2),
        hbm_write_bytes=float(4096 * 4096 * 2),
        lut_key="gemm_bfloat16",
        lut_features=(4096.0, 4096.0, 4096.0),
    )
    t_h20, _ = RooflineEstimator(h20).estimate_us(gemm_cost)
    t_h100, _ = RooflineEstimator(h100).estimate_us(gemm_cost)
    # H100 has ~6.7x higher BF16 TensorCore TFLOP/s than H20 -> large GEMM must be much faster on H100
    assert t_h20 > t_h100 * 4.0

    # Calibration LUT round-trip & k-NN interpolation
    cal = CalibrationProfile(hardware_name="h20", device_name="NVIDIA H20")
    cal.samples["gemm_bfloat16"] = [
        CalibrationSample((1024.0, 4096.0, 4096.0), us=320.0, flops=2.0 * 1024 * 4096 * 4096, hbm_bytes=50e6, category="gemm"),
        CalibrationSample((4096.0, 4096.0, 4096.0), us=1250.0, flops=2.0 * 4096 * 4096 * 4096, hbm_bytes=100e6, category="gemm"),
    ]
    cal.fit_roofline(h20)
    p = cal.save(tmp_path / "cal.json")
    loaded = CalibrationProfile.load(p)
    est = RooflineEstimator(h20, loaded)
    pred, src = est.estimate_us(gemm_cost)
    assert src == "lut"
    assert abs(pred - 1250.0) < 1e-3


def test_cuda_redirect_pep604_generator_tied_weights_and_training_ops() -> None:
    _run_py_isolated(
        """
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensor
from metaops import (
    ALL_KERNEL_LIBRARIES,
    install_meta_compute_hooks,
    meta_compute_context,
    meta_flash_attn_func,
    meta_fused_cross_entropy,
    meta_swiglu,
)

install_meta_compute_hooks(world_size=2, local_rank=0, enable_kernel_patches=ALL_KERNEL_LIBRARIES)
assert (torch.Generator | None) is not None
assert (torch.cuda.device | None) is not None

from liger_kernel.transformers import LigerRMSNorm
import flash_attn

with meta_compute_context(record_stats=True, record_op_counts=True) as stats:
    gen = torch.Generator("cuda")
    assert isinstance(gen, torch.Generator)
    q = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = flash_attn.flash_attn_func(q, k, v, causal=True)
    assert isinstance(out, FakeTensor)
    norm = LigerRMSNorm(32).to("cuda", dtype=torch.bfloat16)
    y = meta_swiglu(norm(out), out)
    logits = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 128, (8,), device="cuda", dtype=torch.int64)
    loss = meta_fused_cross_entropy(logits, targets) + y.float().mean()
    loss.backward()
    assert q.grad is not None and logits.grad is not None
    assert stats is not None and stats.clock is not None and stats.clock.total_sim_us > 0
"""
    )


def test_custom_meta_op_registry_with_cost() -> None:
    @meta_op(
        "metaops_test::fused_bias_gelu",
        cost_fn=lambda x, b: OpCost(op_name="metaops_test::fused_bias_gelu", category="elementwise", flops=float(4 * x.numel())),
    )
    def _fake_bias_gelu(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    register_meta_op("metaops_test::noop", lambda x: torch.empty_like(x))
    reg = get_registered_meta_ops()
    assert "metaops_test::fused_bias_gelu" in reg
    assert "metaops_test::noop" in reg


def test_multirank_fsdp2_dcp_and_2d_mesh_on_cpu(tmp_path: Path) -> None:
    script = tmp_path / "worker_fsdp2_dcp.py"
    ckpt_dir = tmp_path / "dcp_out"
    script.write_text(
        f"""
import os
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.distributed.device_mesh as dm
from torch.distributed.fsdp import fully_shard
from metaops import install_meta_compute_hooks, meta_compute_context

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
install_meta_compute_hooks(world_size=world, local_rank=rank, ring_mib=4, save_pattern="zero")

with meta_compute_context():
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)
    mesh = dm.init_device_mesh("cuda", (world,), mesh_dim_names=("dp",))
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(128, 64, bias=False),
    ).to("cuda", dtype=torch.bfloat16)
    fully_shard(model, mesh=mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
    loss = model(x).float().mean()
    loss.backward()
    opt.step()

    state = {{"model": model.state_dict(), "opt": opt.state_dict()}}
    dcp.save(state, checkpoint_id={str(ckpt_dir)!r})
    dcp.load(state, checkpoint_id={str(ckpt_dir)!r})
    dist.barrier()
    dist.destroy_process_group()
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_COMPILE_DISABLE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", str(script)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (ckpt_dir / ".metadata").is_file()
    assert (ckpt_dir / "__0_0.distcp").stat().st_size > 0
    assert (ckpt_dir / "__1_0.distcp").stat().st_size > 0
