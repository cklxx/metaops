# metaops

**纯 CPU 环境的非原生 GPU 算子 Meta 化与 GPU 计算仿真库。**

`metaops` 用于解决 PyTorch 原生 `meta` / `FakeTensorMode` 无法覆盖的核心缺口：现代推理与训练框架（**SGLang、vLLM、Miles、Megatron-LM**）以及新一代 **GPUDirect Storage / KV 链路（MFlashKV、KvikIO/cuFile、NIXL）** 大量直接调用 PyTorch ATen 之外的 C++/CUDA 扩展、Triton Kernel、状态化 Attention 封装器和内核旁路存储驱动。`metaops` 在**无物理 GPU** 的节点上对这些算子完成 **Meta 化（保留完整输入输出、原地修改与控制面元数据语义）**，并结合 **Residual-Roofline + 实机微基准校准 LUT** 精确仿真 GPU 计算与互联耗时。

---

## 1. 项目主旨（Why `metaops`）

在无 GPU 节点上构建真实 AI 链路（RL 训练、长上下文推理、KV Cache / Checkpoint 存储压测）的仿真器时，仅靠 PyTorch 原生 `torch.device("meta")` 或 `FakeTensorMode` 会在五类边界直接崩溃或失真：

1. **框架自带的 C++/CUDA 扩展不在 ATen 分发体系内**：例如 SGLang 的 `sgl_kernel`（113+ 算子）、vLLM 的 `vllm._custom_ops` / `torch.ops._C`、`deep_gemm`、`deep_ep`，直接传 `FakeTensor` 会抛出 `NotImplementedError` 或 CUDA 驱动错误。
2. **状态化 Kernel 封装器强依赖 `.plan()` / `.run()` 契约**：例如 `flashinfer.BatchPrefillWithPagedKVCacheWrapper`、`BatchDecodeWithPagedKVCacheWrapper`、`BatchMLAPagedAttentionWrapper`，需要在 `.plan()` 阶段解析真实请求长度与页表，并在 `.run()` 阶段输出精确形状与 LSE。
3. **Triton `@triton.jit` 算子绕过 PyTorch 调度器**：`kernel[grid](*args, **kwargs)` 直接触发 LLVM/PTX 编译。其中既有负责索引/页表计算的**元数据算子**（如 `create_flashinfer_kv_indices_triton`、`get_num_kv_splits_triton`，必须真算出 CPU 整数结果，否则下游 RadixAttention / PagedAttention 会越界），也有重计算算子（如 `fused_moe_kernel`）。
4. **GPUDirect KV 存储链路（MFlashKV / cuFile / KvikIO / NIXL）**：现代稀疏注意力与 PD 分离系统直接提交 `GPU VRAM ↔ NVMe / RoCE` 异步块读写（如 MFlashKV 的 4 KiB 细粒度异步稀疏 KV 块读写），在无卡节点上既不能崩，还必须**把真实字节流通过有界环形缓冲落盘到存储系统**以发出真实 IOPS/带宽压力。
5. **纯 Meta 零耗时会导致仿真节奏失真**：若算子耗时归零，推理调度、KV 预取重叠（Layer-ahead Prefetch）与存储到达率都会偏离真实集群，因此必须内置可校准的 GPU 计算/通信耗时仿真模型。

---

## 2. 核心设计（Architecture）

> 完整形式化类型规约（遵循 [viba](https://github.com/lixinqi/viba) ADT 与 `viba_lint` 全规则并通过零告警校验）：见 [`spec/metaops.viba.md`](spec/metaops.viba.md)。

`metaops` 采用「**底层 C `LD_PRELOAD` CUDA 运行时拦截 + 上层 Python 非原生算子 Meta 化与校准引擎**」双层互补架构：

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  上层未修改框架：SGLang / vLLM / Miles (FSDP2) / Megatron / MFlashKV / NIXL   │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │
┌───────────────────────────────────────▼──────────────────────────────────────┐
│ 0. 底层 C LD_PRELOAD CUDA 拦截器 (src/metaops/csrc/libmetaops_cuda.so)       │
│  • 零 Python 侵入直接运行未修改 CUDA 版 PyTorch / sgl_kernel / FlashInfer /   │
│    CUTLASS TMA / CUDAGraph / NCCL / cuFile（0 MiB 真实显存、纯 CPU 可跑）     │
│  • 拦截 libcuda / libcudart / libcublasLt / libnccl / libcufile / NVML，并    │
│    劫持 dlopen@GLIBC_2.2.5/2.34 将 libcuda.so.1 等动态加载重定向至本库        │
│  • 混合虚拟显存：<= 4 MiB 走真实 RAM（控制面 H2D/D2H 往返）；> 4 MiB 走       │
│    MAP_NORESERVE 零 RSS 虚拟地址（60 GB 张量仅增 0.00 MiB 物理内存）          │
│  • cuBLASLt 提取真实 (M,N,K,dtype) 算 Roofline 耗时并回灌 cudaEventElapsedTime│
│  • cuFileRead/Write 经 16 MiB 环缓冲执行真实 pread/pwrite 落盘压测 NVMe/EFS   │
├───────────────────────────────────────┬──────────────────────────────────────┤
│ 1. 上层多边界 Python 拦截层 (src/metaops/interceptors/)                       │
│  • FakeTensorMode + CudaToCpuFunctionMode + FakeScalarDispatchMode           │
│    （自动透传真实 CPU 元数据标量，同时安全拦截 FakeTensor 数据依赖标量）        │
│  • Triton 拦截器 (JITFunction/Autotuner.__getitem__[grid])                    │
│  • 虚拟 CUDA 运行时（时钟驱动 Event.elapsed_time、CUDAGraph capture/replay、   │
│    支持 PEP 604 的 Generator 类型代理、autocast 重定向）                       │
│  • 双后端分布式代理（真实 gloo 控制面 + FakeProcessGroup 1D/ND DeviceMesh）     │
│  • 有界存储缓冲（16 MiB ring + torch.frombuffer 精确尺寸、DCP / safetensors）   │
├───────────────────────────────────────┬──────────────────────────────────────┤
│ 2. 非原生算子 Meta 化库 (src/metaops/kernels/)                                │
│  • sgl_kernel_ops : rmsnorm / fused_add_rmsnorm / silu_and_mul / fp8_mm /    │
│                     topk_softmax(合法专家ID) / moe_align_block_size(真实CPU) / │
│                     cutlass_mla_decode / sampling / kvcacheio PCIe 传输       │
│  • vllm_ops       : rms_norm / paged_attention_v1/v2 / reshape_and_cache /   │
│                     cutlass_scaled_mm / scaled_fp8_quant / custom_all_reduce │
│  • flashinfer_ops : BatchPrefill/Decode/MLA Paged/Ragged Wrapper(.plan/.run) │
│  • triton_ops     : create_flashinfer_kv_indices_triton(真实CPU) / fused_moe │
│  • gpudirect_kv_ops: MetaCuFile(kvikio) / MetaMFlashKVClient(4KiB稀疏异步盘IO)│
│                     / MetaNIXLAgent(GDS FILE 真实盘IO + VRAM RDMA)            │
│  • flash_attn_ops / moe_comm_ops (DeepGEMM, DeepEP) / training_ops (Liger/TE)│
├───────────────────────────────────────┬──────────────────────────────────────┤
│ 3. 混合 GPU 计算与传输仿真引擎 (src/metaops/cost_model/)                       │
│  • 硬件规格档案：H20 / H100 / H200 / B200 / A100                              │
│  • Residual-Roofline + Vidur 风格实机微基准校准 LUT：                         │
│      T_sim(x) = T_roofline(x) × kNN_log( T_real / T_roofline )               │
│    在已校准点零误差，对未见形状保持精确的 FLOPs / HBM 字节缩放外推             │
│  • 通信与存储链路模型：NVLink / IB Hockney 模型 + PCIe Gen5 GDS 带宽模型       │
│  • 双时钟模式：VIRTUAL（离散事件零休眠 + Perfetto Trace） / PACED（实墙钟节流） │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 控制面真实计算 vs 数据面 Meta 化原则
- **小规模控制面/元数据张量（CPU 真实执行）**：`req_pool_indices`、`kv_indptr`、`kv_indices`、`seq_lens`、`topk_ids`、`sorted_token_ids`、`num_tokens_post_pad` 保持真实数值，确保 RadixTree、PagedAttention 页表、MoE 路由分块和存储偏移 100% 真实有效。
- **大规模权重/激活/KV 池（Meta / FakeTensor 零显存）**：所有模型权重、激活张量与 GB/TB 级 KV Cache 池位于零内存 `FakeTensor`，当写入 Checkpoint 或通过 `MFlashKV / KvikIO / NIXL` 下刷至 NVMe/EFS 时，经由 16 MiB 线程本地有界环形缓冲按精确字节流式落盘。

---

## 3. 快速上手

### 3.0 零侵入运行未修改 CUDA 程序（底层 C `LD_PRELOAD` 拦截器）

适合已有 CUDA 版 PyTorch / `sgl_kernel` / `FlashInfer` / `cuFile` 环境、希望一行命令在无卡或 0 MiB 真实显存下直接运行：

```bash
# 1. 自动编译 libmetaops_cuda.so（仅需 Linux + gcc）
metaops build-cuda-shim

# 2. 零修改运行任意 CUDA 脚本（默认模拟 8x NVIDIA H20，0 MiB 真实显存）
metaops cuda-run --gpu h20 --num-gpus 8 -- python your_cuda_workload.py
```

在脚本内可直接通过 `get_cuda_interposer_stats()` 读取底层拦截计数与仿真耗时：

```python
from metaops import get_cuda_interposer_stats
print(get_cuda_interposer_stats().to_dict())
```

#### CUDA 13 构建（显式启用）

默认 CLI 构建针对 CUDA 12。CUDA 13 的 Runtime/cuBLAS 使用 `.so.13` 符号版本，
`cudaDeviceProp` 布局也发生了变化，不能仅替换版本脚本中的 `.12`。
在 Linux 上使用 CUDA 13 头文件单独构建：

```bash
# 在当前 Python 环境的 nvidia/cu13/include 中查找头文件；也可用第二个参数指定目录。
bash src/metaops/csrc/build_cuda13.sh "$PWD/build/cuda13" /path/to/cuda-13/include

# 仅在目标 Mock 进程中加载；保留已有的 profiler 等预加载库。
METAOPS_CUDA_PROFILE=h200 METAOPS_CUDA_NUM_GPUS=1 METAOPS_CUDA_PACED=0 \
  LD_PRELOAD="$PWD/build/cuda13/libmetaops_cuda.so${LD_PRELOAD:+:$LD_PRELOAD}" \
  python your_cuda_workload.py
```

安装 wheel 后，可用 `metaops.cuda_interposer.find_csrc_dir()` 定位构建脚本。
请为 CUDA 12 和 CUDA 13 使用不同输出目录；CUDA 13 构建不会更新默认 CLI 缓存，
也不会创建真实 CUDA 库的 SONAME 链接。

此路径已用 PyTorch 2.14.0+cu130 在无卡 Linux 环境验证设备初始化、控制张量往返、
GEMM、SDPA、卷积回退和 43 元素 `torch.sinc` 的 NVRTC 冷缓存执行。
设备属性按 CUDA 13 头文件填写，新增 Runtime 入口保留原 kernel 标识与计数，
不支持的 Driver export table 返回 `CUDA_ERROR_NOT_SUPPORTED` 并清空输出。
cuDNN 仍未被拦截；上述测试在运算前禁用 cuDNN 和 cuDNN SDPA：

```python
torch.backends.cudnn.enabled = False
torch.backends.cuda.enable_cudnn_sdp(False)
```

验证命令（需要 pytest、C 编译器和 CUDA 13 头文件；PyTorch 冒烟测试另需 cu130 构建）：

```bash
CUDA_13_INCLUDE=/path/to/cuda-13/include PYTHONPATH=src \
  python -m pytest -q tests/test_cuda_interposer.py tests/test_cuda13_interposer.py
```

这些检查验证 ABI、调用链和输出形状，不验证 GPU 数值计算、CUDA Graph 回放或 GPU 估时准确度。

### 3.1 拦截 SGLang / FlashInfer / Triton 并仿真 H20 计算耗时

```python
import torch
from metaops import ALL_KERNEL_LIBRARIES, ClockMode, MetaOpsConfig, MetaOpsRuntime

rt = MetaOpsRuntime(
    MetaOpsConfig(
        gpu_profile="h20",                 # 自动加载内置 H20 实机校准文件 profiles/h20_calibrated.json
        clock_mode=ClockMode.VIRTUAL,      # 设为 ClockMode.PACED 可按真实 GPU 节拍休眠发压
        record_events=True,
        enable_triton_hook=True,
        enable_kernel_patches=ALL_KERNEL_LIBRARIES,
    )
)
rt.install()

import sgl_kernel
import flashinfer

with rt.context(record_stats=True) as stats:
    x = torch.randn((512, 2560), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((2560,), device="cuda", dtype=torch.bfloat16)
    h = sgl_kernel.rmsnorm(x, w, 1e-6)
    out = torch.mm(h, torch.randn((2560, 6144), device="cuda", dtype=torch.bfloat16))
    print(stats.clock.summary())
    stats.clock.export_chrome_trace("h20_sim_trace.json")  # Perfetto / chrome://tracing 可直接打开
```

### 3.2 仿真 MFlashKV / KvikIO / NIXL 的 GPUDirect KV 存储链路（零显存 + 真实落盘）

```python
import torch
from metaops import ClockMode, MetaOpsConfig, MetaOpsRuntime

rt = MetaOpsRuntime(
    MetaOpsConfig(gpu_profile="h20", clock_mode=ClockMode.VIRTUAL, enable_kernel_patches=("gpudirect_kv",))
)
rt.install()

import kvikio, mflashkv, nixl

with rt.context(record_stats=True) as stats:
    # 逻辑 1 GiB KV 池，纯 FakeTensor 零显存占用
    fake_kv = torch.empty((4096, 16, 8, 128), device="cuda", dtype=torch.bfloat16)

    # 1. MFlashKV 4 KiB 稀疏异步块读写（真实 os.pwrite / os.pread 压测 NVMe/EFS，支持块头校验）
    with mflashkv.MFlashKVClient("/mnt/nvme/mflash_kv.bin", block_bytes=4096, io_threads=8, verify_blocks=True) as mf:
        mf.submit_write_batch(fake_kv, [0, 3, 7, 15, 31], layer_id=0).get()
        mf.submit_read_batch(fake_kv, [0, 3, 7, 15, 31], layer_id=0).get()

    # 2. KvikIO / cuFile GDS 块读写
    with kvikio.CuFile("/mnt/nvme/cufile_kv.bin", "w+") as cf:
        cf.pwrite(fake_kv[:4], file_offset=0).get()
        cf.pread(fake_kv[:4], file_offset=0).get()

    # 3. NIXL GDS 文件下刷与 PD 分离 VRAM RDMA 传输
    agent = nixl.nixl_agent("prefill_0")
    h = agent.initialize_xfer("WRITE", [(fake_kv[:2], 65536, 0)], [(0x7F000000, 65536, 0)], remote_agent="decode_0")
    agent.transfer(h)
```

### 3.3 注册自定义非原生算子与 Triton 算子

```python
import torch
from metaops import OpCost, meta_op, register_triton_meta

@meta_op(
    "my_ext::fused_bias_gelu",
    cost_fn=lambda x, b: OpCost(op_name="my_ext::fused_bias_gelu", category="elementwise", flops=float(4 * x.numel())),
)
def _fake_bias_gelu(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)

@register_triton_meta("my_custom_index_kernel")
def _meta_index_kernel(grid, src, dst):
    dst.copy_(src)  # 控制面索引内核在 CPU 上执行真实逻辑
```

---

## 4. GPU 实机校准与验证方法

`metaops` 提供完整的实机校准与四层验证闭环（均已在 8x **NVIDIA H20** 实机、`PyTorch 2.11.0+cu129`、`sglang 0.5.13`、`sgl_kernel 0.4.2`、`flashinfer 0.6.11`、`triton 3.6.0` 上完成实测）：

### 4.1 一键实机微基准校准与精度验证 CLI

```bash
# 1. 在目标 GPU 上采集微基准并生成校准档（约 15 秒）
metaops calibrate --gpu h20 --out src/metaops/profiles/h20_calibrated.json --iters 20

# 2. 用未出现在校准网格中的留出形状 + Qwen3-4B 完整层验证仿真误差
metaops validate --gpu h20 --calibration src/metaops/profiles/h20_calibrated.json --iters 20
```

### 4.2 NVIDIA H20 实机对齐数据

1. **14 组留出（未见）形状单算子耗时对齐（`held_out_op_mape_pct = 3.68%`）**

| 留出算子与形状（未在校准网格中） | H20 实机耗时 | `metaops` CPU 仿真 | 比值 | 绝对误差 |
|---|---:|---:|---:|---:|
| `gemm_bf16[8×2560×2560]`（Decode） | 13.82 us | 13.92 us | 1.007x | **0.70%** |
| `gemm_bf16[32×9728×2560]`（Decode） | 28.19 us | 28.98 us | 1.028x | **2.81%** |
| `gemm_bf16[512×4096×4096]`（Prefill） | 156.86 us | 149.46 us | 0.953x | **4.72%** |
| `gemm_bf16[3072×2560×9728]`（Prefill） | 1188.59 us | 1185.78 us | 0.998x | **0.24%** |
| `sgl_kernel.rmsnorm[32×2560]` | 6.75 us | 6.90 us | 1.021x | **2.14%** |
| `sgl_kernel.fused_add_rmsnorm[32×2560]` | 7.17 us | 7.13 us | 0.995x | **0.53%** |
| `sgl_kernel.silu_and_mul[32×9728]` | 7.87 us | 7.76 us | 0.985x | **1.48%** |
| `sgl_kernel.fused_add_rmsnorm[2048×4096]` | 29.52 us | 30.17 us | 1.022x | **2.21%** |
| `sgl_kernel.silu_and_mul[2048×11008]` | 57.74 us | 58.93 us | 1.020x | **2.05%** |

2. **`Qwen3-4B` Transformer 单层逐算子分解对照（`sgl_kernel` + `flashinfer` + 4x BF16 GEMM）**
   - **Prefill（`B=2, S=1024`, `causal=True`）**：
     - `flashinfer` Prefill PagedAttention：H20 `200.45 us` vs `metaops` `201.00 us`（**0.27% 误差**）
     - `sgl_kernel` Norm（`rmsnorm + fused_add_rmsnorm`）：H20 `38.08 us` vs `metaops` `38.40 us`（**0.84% 误差**）
     - 4x GEMM 合计：H20 `3,082.88 us` vs `metaops` `3,345.70 us`（**8.53% 误差**）
     - 单层逐算子合计：H20 `3,374.27 us` vs `metaops` `3,703.82 us`（**1.098x**）
   - **Decode（`B=32, Q=1, KV=1024`）**：
     - `flashinfer` Decode PagedAttention：H20 `99.42 us` vs `metaops` `97.90 us`（**1.53% 误差**）
     - `sgl_kernel` Norm：H20 `13.79 us` vs `metaops` `14.00 us`（**1.52% 误差**）
     - 4x GEMM 合计：H20 `115.97 us` vs `metaops` `116.80 us`（**0.72% 误差**）
     - 单层逐算子合计：H20 `236.96 us` vs `metaops` `259.95 us`（**1.097x**）

3. **未修改真实 `sglang 0.5.13` 零卡运行验证**：
   - 在 `CUDA_VISIBLE_DEVICES=""` 下直接导入 `sglang.srt.layers.layernorm.RMSNorm`、`sglang.srt.layers.activation.SiluAndMul` 及 `@triton.jit` 内核 `create_flashinfer_kv_indices_triton`，实测输出精确 `kv_indices` 与 `FakeTensor` 形状并输出对应 H20 校准耗时。

4. **未修改真实 `miles` `FSDPTrainRayActor` 49.83 GB 全量 `Qwen3-4B` 对齐**：
   - 通过 `ckpt-meta-sim` 接入 `metaops`，在 H20 2 卡实机对比下：`callwatch` Rank 0 `1,627/1,627`、Rank 1 `1,601/1,601`（目标 100% 一致，`stack_jaccard = 0.9980`），全部 `.distcp` 分片与 `rng.pt` **0 B 差**，显存 `38,623 MiB → 0 MiB`。

5. **底层 C `LD_PRELOAD` CUDA 拦截器（`libmetaops_cuda.so`）实机 `callwatch` 栈与时间对齐验证**：
   - 在空闲 **NVIDIA H20（GPU 6）** 与 `CUDA_VISIBLE_DEVICES=""` 下 `metaops cuda-run`（0 MiB 真实显存、零 Python 补丁）对比运行未修改 `Qwen3-4B` Transformer 层（`torch.nn.Linear` + `sgl_kernel` + `flashinfer`）：
     - **`callwatch` 调用栈完全对齐**：同卡数配置下 `targets` **809 / 809 完全一致**，完整调用栈 **2,027 / 2,027**（`stack_jaccard = 1.0000`，**0 处调用次数差异**）；
     - **CUDA Event 逐算子与整层时间对齐**：
       - Prefill（`B=2, S=1024`）：`qkv_proj` `491.87 vs 509.85 us`（`3.66%`）、`flashinfer` FA3 TMA `218.32 vs 207.34 us`（`5.03%`）、`o_proj` `356.02 vs 343.06 us`（`3.64%`）、`fused_add_rmsnorm` `21.28 vs 21.37 us`（`0.42%`）、`gu_proj` `1500.13 vs 1593.93 us`（`6.25%`）、`down_proj` `814.77 vs 801.71 us`（`1.60%`）、**整层 `3,393.71 vs 3,547.22 us`（`1.045x`, 4.52% APE）**；
       - Decode（`B=32, Q=1, KV=1024`）：**整层 `241.12 vs 231.70 us`（`0.961x`, 3.91% APE）**；
     - **墙钟时间对齐（`--paced` 模式）**：连续 20 层 `Qwen3-4B` Prefill 实机墙钟 `67.12 ms`（`3.356 ms/layer`），`metaops cuda-run --paced` 墙钟 **`71.02 ms`**（`3.551 ms/layer`，**`1.058x`**），默认虚拟模式仅 `1.67 ms`；
     - **零显存与 GPUDirect `cuFile` 真实落盘**：60 GB 虚拟 CUDA 张量主机 RSS 增量 **`0.00 MiB`**、`nvidia-smi` **`0 MiB`**；64 MiB `cuFileWrite`/`cuFileRead` 真实落盘 `67,108,864 B`（经 16 MiB 环缓冲 RSS 仅增 `17.72 MiB`）；32 MiB 8-rank `ncclAllReduce` `171.63 us`。

---

## 5. 接入 `ckpt-meta-sim` 与开发测试

`ckpt-meta-sim` 直接以 `metaops` 作为底层 Meta 算子与 GPU 仿真引擎（通过 `pyproject.toml` 依赖或同级 `../metaops` / `METAOPS_HOME` 自动发现）。

```bash
pip install -e ".[dev]"
pytest -v tests/
```
