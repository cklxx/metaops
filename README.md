# torch-meta-ops

A pure-CPU **Meta-operator compute library** for running unmodified PyTorch, FSDP2, Megatron, Transformers, and RL training/inference stacks with **zero physical GPUs** and **bounded host memory**.

## Architecture

`torch-meta-ops` separates compute execution from physical GPU memory while preserving exact framework control flow, distributed sharding layouts, and real storage I/O:

1. **Nested PyTorch Dispatch Modes (`torch_meta_ops.modes`)**
   - `FakeTensorMode(allow_non_fake_inputs=True)` — executes standard ATen operators on shape/dtype/autograd metadata without allocating backing tensor storage.
   - `CudaToCpuFunctionMode(TorchFunctionMode)` — transparently redirects CUDA device objects, `.cuda()`, `.to(...)`, `device="cuda:..."`, `pin_memory=True`, and mixed `FakeTensor` list construction to CPU.
   - `FakeScalarDispatchMode(TorchDispatchMode)` — safely resolves data-dependent scalar ops (`aten._local_scalar_dense`, `aten.equal`, `aten._assert_async`, `aten._assert_scalar`) with configurable defaults and optional operator telemetry (`MetaOpStats`).
2. **Meta Operator Registry & Built-in GPU Kernel Kernels (`torch_meta_ops.registry`)**
   - `@meta_op("ns::op")` / `register_meta_op(op_name, fn)` — registers custom `torch.library` fake/meta kernels.
   - Built-in shape/dtype/autograd-preserving meta kernels for common GPU-only LLM/RL libraries when absent or running on CPU:
     - **FlashAttention** (`flash_attn_func`, `flash_attn_varlen_func`, `flash_attn_qkvpacked_func`, `flash_attn_kvpacked_func`, `flash_attn_with_kvcache`) with full backward autograd support.
     - **Fused Norms & Activations** (`meta_rms_norm`, `meta_swiglu`, `meta_fused_cross_entropy`, `meta_rotary_emb`) and optional module shims (`install_builtin_custom_op_shims()` for `flash_attn`, `liger_kernel`, `apex.normalization`, `transformer_engine.pytorch`).
3. **Virtual CUDA Runtime (`torch_meta_ops.cuda_virtual`)**
   - Emulates `torch.cuda.*`, `torch.accelerator.*`, `torch.autocast("cuda")`, `Stream`, `Event`, `GradScaler`, `Generator("cuda")`, and RNG state APIs on CPU-only nodes.
4. **Dual-Backend Distributed Proxy (`torch_meta_ops.distributed`)**
   - Control-plane collectives (`broadcast_object_list`, `all_gather_object`, `gather_object`, `scatter_object_list`) execute on real `gloo`.
   - Tensor collectives and `DeviceMesh("cuda", ...)` execute on cached `FakeProcessGroup` (`backend="fake"`), supporting 1D and N-D meshes (`dp`, `tp`, `pp`, `cp`) while preserving exact host DTensor shard coordinates.
5. **Bounded Zero-Memory Storage Materialization (`torch_meta_ops.storage`)**
   - Thread-local bounded staging ring buffer (`bytearray` + `memoryview[:nbytes]` + `torch.frombuffer`) guaranteeing `tensor.untyped_storage().nbytes() == nbytes` with zero `torch.save` bloat.
   - PyTorch DCP `DefaultSavePlanner.resolve_data` hook, `torch.save`/`torch.load` FakeTensor tree conversion, and header-only `safetensors` (`safe_open` / `load_file` / `get_tensors`) proxy.
6. **Module & Optimizer Lifecycle Guards (`torch_meta_ops.nn_hooks`)**
   - Preserves shared parameter identity (`tie_word_embeddings`) across `nn.Module._apply`.
   - Safe `torch.utils.swap_tensors` for `FakeTensor` `nn.Parameter`.
   - Automatically disables CUDA-only `fused=True` on `Adam` / `AdamW` while keeping full optimizer state and step semantics.

## Quick Start

```python
import torch
import torch.nn as nn
from torch_meta_ops import install_meta_compute_hooks, meta_compute_context

install_meta_compute_hooks(world_size=2, local_rank=0, ring_mib=16, save_pattern="zero")

with meta_compute_context() as stats:
    model = nn.Linear(4096, 4096, bias=False).to("cuda", dtype=torch.bfloat16)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    x = torch.randn(4, 128, 4096, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x).float().mean()
    loss.backward()
    opt.step()
```

### Registering Custom Meta Operators

```python
import torch
from torch_meta_ops import meta_op

@meta_op("my_ext::fused_rmsnorm")
def _fake_fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.empty_like(x)
```

### Using with `ckpt-meta-sim`

`ckpt-meta-sim` integrates `torch-meta-ops` directly as its Meta-operator backend (`ckpt_meta_sim.meta_operator` re-exports the runtime API and `ckpt-sim align-miles` / `--trainer-mode native-meta-op` drive unmodified Miles FSDP2 actors through `torch-meta-ops`).

## Development & Tests

```bash
pip install -e ".[dev]"
pytest -q
```
