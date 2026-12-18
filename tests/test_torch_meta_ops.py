"""Comprehensive unit and multi-rank distributed tests for torch-meta-ops."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch

from torch_meta_ops import (
    MetaOperatorRuntime,
    MetaOpsConfig,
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


def test_cuda_redirect_tied_weights_fused_adamw_and_stats() -> None:
    _run_py_isolated(
        """
import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensor
from torch_meta_ops import install_meta_compute_hooks, meta_compute_context

class TiedMiniLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.proj(self.embed(input_ids)))
        return self.lm_head(h)

install_meta_compute_hooks(world_size=4, local_rank=1, ring_mib=4, save_pattern="zero")
with meta_compute_context(record_stats=True, record_op_counts=True) as stats:
    assert stats is not None
    assert torch.cuda.is_available() is True
    assert torch.cuda.device_count() == 4
    assert torch.cuda.current_device() == 1
    assert torch.cuda.get_device_name() == "NVIDIA H20"

    # Virtual Stream, Event, Generator (including PEP 604 Union and isinstance)
    _gen_union = torch.Generator | None
    assert _gen_union is not None
    _dev_union = torch.cuda.device | None
    assert _dev_union is not None
    stream = torch.cuda.Stream()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with stream:
        ev0.record(stream)
        gen = torch.Generator("cuda")
        assert isinstance(gen, torch.Generator)
        gen.manual_seed(42)
        ev1.record(stream)
    assert ev0.elapsed_time(ev1) == 0.0

    # pin_memory stripping
    pinned = torch.empty((4, 4), pin_memory=True)
    assert isinstance(pinned, FakeTensor)
    assert pinned.pin_memory() is pinned

    model = TiedMiniLM().to("cuda", dtype=torch.bfloat16)
    assert isinstance(model.embed.weight, FakeTensor) or isinstance(model.embed.weight.data, FakeTensor)
    assert model.lm_head.weight is model.embed.weight

    # Unmodified fused=True AdamW works seamlessly on CPU FakeTensors
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    ids = torch.randint(0, 128, (2, 8), device="cuda:0")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids)
        loss = logits.float().mean()
    assert isinstance(loss, FakeTensor)
    assert loss.item() == 1.0
    assert torch.equal(logits, logits) is True

    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    summary = stats.summary()
    assert summary["cuda_redirects"] > 0
    assert summary["pin_memory_stripped"] >= 2
    assert summary["scalar_resolutions"] >= 1
    assert summary["equal_resolutions"] >= 1
    assert summary["total_dispatched_ops"] > 0
"""
    )


def test_builtin_gpu_meta_kernels_and_module_shims() -> None:
    _run_py_isolated(
        """
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch_meta_ops import (
    install_builtin_custom_op_shims,
    install_meta_compute_hooks,
    meta_compute_context,
    meta_flash_attn_func,
    meta_flash_attn_kvpacked_func,
    meta_flash_attn_qkvpacked_func,
    meta_flash_attn_varlen_func,
    meta_flash_attn_with_kvcache,
    meta_fused_cross_entropy,
    meta_rms_norm,
    meta_rotary_emb,
    meta_swiglu,
)

install_meta_compute_hooks(world_size=1, local_rank=0, enable_custom_op_shims=True)
shimmed = install_builtin_custom_op_shims(force_override=True)
assert set(shimmed) == {"flash_attn", "liger_kernel", "apex", "transformer_engine"}

import flash_attn
from apex.normalization import FusedRMSNorm
from liger_kernel.transformers import LigerRMSNorm, liger_rotary_pos_emb
import transformer_engine.pytorch as te

with meta_compute_context():
    # 1. FlashAttention standard + backward + return_attn_probs
    q = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(2, 16, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = flash_attn.flash_attn_func(q, k, v, causal=True)
    assert isinstance(out, FakeTensor) and tuple(out.shape) == (2, 16, 4, 32)
    out.float().mean().backward()
    assert q.grad is not None and tuple(q.grad.shape) == (2, 16, 4, 32)
    assert k.grad is not None and v.grad is not None

    out2, lse, sdmask = meta_flash_attn_func(q, k, v, return_attn_probs=True)
    assert tuple(lse.shape) == (2, 4, 16) and lse.dtype == torch.float32
    assert tuple(sdmask.shape) == (2, 4, 16, 16)

    # 2. FlashAttention varlen + qkvpacked + kvpacked + kvcache
    vq = torch.randn(20, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vk = torch.randn(20, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vv = torch.randn(20, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cu = torch.tensor([0, 8, 20], dtype=torch.int32, device="cuda")
    vout = meta_flash_attn_varlen_func(vq, vk, vv, cu, cu, 12, 12, causal=True)
    assert tuple(vout.shape) == (20, 4, 32)
    vout.float().mean().backward()
    assert vq.grad is not None and tuple(vq.grad.shape) == (20, 4, 32)

    qkv = torch.randn(2, 16, 3, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    pout = meta_flash_attn_qkvpacked_func(qkv)
    assert tuple(pout.shape) == (2, 16, 4, 32)
    pout.float().mean().backward()
    assert qkv.grad is not None and tuple(qkv.grad.shape) == (2, 16, 3, 4, 32)

    kv = torch.randn(2, 16, 2, 4, 32, device="cuda", dtype=torch.bfloat16)
    kpout = meta_flash_attn_kvpacked_func(q.detach(), kv)
    assert tuple(kpout.shape) == (2, 16, 4, 32)

    kcout, kclse = meta_flash_attn_with_kvcache(q.detach(), k.detach(), v.detach(), return_softmax_lse=True)
    assert tuple(kcout.shape) == (2, 16, 4, 32) and tuple(kclse.shape) == (2, 4, 16)

    # 3. Fused RMSNorm, SwiGLU, RoPE, CrossEntropy, Apex/Liger/TE modules
    x = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    norm1 = LigerRMSNorm(64).to("cuda", dtype=torch.bfloat16)
    norm2 = FusedRMSNorm(64).to("cuda", dtype=torch.bfloat16)
    te_lin = te.Linear(64, 128).to("cuda", dtype=torch.bfloat16)
    h = te_lin(norm2(norm1(x)))
    gate, up = h.chunk(2, dim=-1)
    y = meta_swiglu(gate, up)
    assert tuple(y.shape) == (2, 8, 64)

    cos = torch.ones((1, 16, 1, 32), device="cuda", dtype=torch.bfloat16)
    sin = torch.zeros((1, 16, 1, 32), device="cuda", dtype=torch.bfloat16)
    rq, rk = liger_rotary_pos_emb(q.detach().requires_grad_(True), k.detach().requires_grad_(True), cos, sin)
    assert tuple(rq.shape) == tuple(q.shape) and tuple(rk.shape) == tuple(k.shape)

    logits = torch.randn(16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 256, (16,), device="cuda", dtype=torch.int64)
    ce = meta_fused_cross_entropy(logits, targets)
    assert ce.shape == () and ce.dtype == torch.float32
    (ce + y.float().mean() + rq.float().mean()).backward()
    assert logits.grad is not None and tuple(logits.grad.shape) == (16, 256)
    assert x.grad is not None and tuple(x.grad.shape) == (2, 8, 64)
"""
    )


def test_safetensors_header_proxy_and_staging_ring(tmp_path: Path) -> None:
    st_path = tmp_path / "model.safetensors"
    _run_py_isolated(
        f"""
import io
import safetensors.torch as st_torch
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch_meta_ops import (
    get_staging_tensor,
    install_meta_compute_hooks,
    meta_compute_context,
    pause_meta_modes,
)

install_meta_compute_hooks(world_size=1, local_rank=0, ring_mib=2, save_pattern="fast")
st_path = {str(st_path)!r}
with pause_meta_modes():
    ref = {{
        "w1": torch.arange(128, dtype=torch.float32).reshape(8, 16),
        "w2": torch.ones((4, 8), dtype=torch.bfloat16),
    }}
    st_torch.save_file(ref, st_path)

with meta_compute_context():
    loaded = st_torch.load_file(st_path, device="cpu")
    assert set(loaded.keys()) == {{"w1", "w2"}}
    assert isinstance(loaded["w1"], FakeTensor)
    assert tuple(loaded["w1"].shape) == (8, 16) and loaded["w1"].dtype == torch.float32
    assert isinstance(loaded["w2"], FakeTensor)
    assert tuple(loaded["w2"].shape) == (4, 8) and loaded["w2"].dtype == torch.bfloat16

    with st_torch.safe_open(st_path, framework="pt", device="cpu") as f:
        all_t = f.get_tensors()
        assert isinstance(all_t["w1"], FakeTensor)

# Outside FakeTensorMode, real weights are loaded intact.
real_loaded = st_torch.load_file(st_path, device="cpu")
assert not isinstance(real_loaded["w1"], FakeTensor)
assert torch.equal(real_loaded["w1"], ref["w1"])

# Exact storage nbytes via memoryview + torch.frombuffer prevents torch.save bloat.
buf_a = get_staging_tensor((64, 64), torch.bfloat16)
buf_b = get_staging_tensor((64, 64), torch.bfloat16)
assert buf_a.data_ptr() == buf_b.data_ptr()
assert buf_a.untyped_storage().nbytes() == 64 * 64 * 2
assert int(buf_a.view(torch.uint8).sum().item()) > 0
b1, b2 = io.BytesIO(), io.BytesIO()
torch.save(buf_a, b1)
torch.save(torch.zeros((64, 64), dtype=torch.bfloat16), b2)
assert len(b1.getvalue()) == len(b2.getvalue())
"""
    )


def test_custom_meta_op_registry_and_runtime_wrapper() -> None:
    @meta_op("torch_meta_ops_test::scale_add")
    def _fake_scale_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    register_meta_op("torch_meta_ops_test::noop", lambda x: torch.empty_like(x))
    reg = get_registered_meta_ops()
    assert "torch_meta_ops_test::scale_add" in reg
    assert "torch_meta_ops_test::noop" in reg

    _run_py_isolated(
        """
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch_meta_ops import MetaOperatorRuntime, MetaOpsConfig

class DummyTrainer:
    def __init__(self, rank: int, world_size: int) -> None:
        self.rank = rank
        self.world_size = world_size

    def step(self) -> torch.Tensor:
        x = torch.randn(4, 8, device="cuda", dtype=torch.bfloat16)
        return x * 2.0

rt = MetaOperatorRuntime(MetaOpsConfig(world_size=2, local_rank=0, ring_mib=4))
wrapped = rt.wrap_class_methods(DummyTrainer, ("step",))
assert wrapped == ["step"]
t = DummyTrainer(rank=1, world_size=2)
out = t.step()
assert isinstance(out, FakeTensor)
assert torch.cuda.current_device() == 1
"""
    )


def test_multirank_fsdp2_dcp_save_load_on_cpu(tmp_path: Path) -> None:
    """Spawn 2 CPU ranks under torchrun with FakeTensorMode + FakeProcessGroup + real DCP I/O."""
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
from torch_meta_ops import install_meta_compute_hooks, meta_compute_context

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
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=2",
            str(script),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (ckpt_dir / ".metadata").is_file()
    assert (ckpt_dir / "__0_0.distcp").is_file()
    assert (ckpt_dir / "__1_0.distcp").is_file()
    assert (ckpt_dir / "__0_0.distcp").stat().st_size > 0
    assert (ckpt_dir / "__1_0.distcp").stat().st_size > 0


def test_multirank_2d_device_mesh_on_cpu(tmp_path: Path) -> None:
    """Verify 4-rank 2D DeviceMesh (dp=2, tp=2) backed by FakeProcessGroup on pure CPU."""
    script = tmp_path / "worker_2d_mesh.py"
    script.write_text(
        """
import os
import torch
import torch.distributed as dist
import torch.distributed.device_mesh as dm
from torch_meta_ops import install_meta_compute_hooks, meta_compute_context

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
install_meta_compute_hooks(world_size=world, local_rank=rank)

with meta_compute_context():
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)
    mesh = dm.init_device_mesh("cuda", (2, 2), mesh_dim_names=("dp", "tp"))
    coord = mesh.get_coordinate()
    assert list(coord) == [rank // 2, rank % 2], f"unexpected coord {coord} for rank {rank}"
    assert mesh["dp"].size() == 2
    assert mesh["tp"].size() == 2
    from torch.distributed.tensor import Shard, distribute_tensor
    t = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    dt = distribute_tensor(t, mesh, [Shard(0), Shard(1)])
    assert tuple(dt.to_local().shape) == (8, 16)
    dist.barrier()
    dist.destroy_process_group()
""",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_COMPILE_DISABLE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            str(script),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
