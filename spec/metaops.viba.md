# `metaops` 形式化类型规约

本文档用 [viba](https://github.com/lixinqi/viba) 代数数据类型（ADT）形式化描述 `metaops` 的核心架构、非原生 GPU 算子 Meta 化契约、MFlashKV / GPUDirect 存储链路、Residual-Roofline GPU 计算仿真模型与实机对齐校验体系。

全篇按「由大到小」的读者顺序组织：先给出顶层仿真会话与总控入口，再展开非原生算子拦截与 GPUDirect 落盘契约，最后落到硬件性能模型与实机验证指标。

## `metaops.viba`

顶层仿真会话把配置、非原生算子分发、GPU 计算时钟与实机对齐报告收束在一个不可变视图下。

### `MetaOpsSession`

一次完整的无卡仿真会话：持有配置、虚拟时钟、上层非原生算子分发函数、可选底层 C `LD_PRELOAD` CUDA 运行时拦截器与验证报告。

```viba
MetaOpsSession =
    Object                                {
                                            一次无卡 GPU 仿真会话
                                          }
  * $config MetaOpsConfig                 {
                                            仿真与拦截全局配置
                                          }
  * $clock SimulationClock                {
                                            虚拟或节流仿真时钟
                                          }
  * $dispatch DispatchOp                  {
                                            非原生算子 Meta 化分发函数
                                          }
  * $c_interposer (CudaInterposer | nil)  {
                                            可选底层 C 拦截器
                                          }
  * $verify VerifyReport                  {
                                            实机 GPU 对齐验收报告
                                          }
```

### `CudaInterposer`

底层 C 动态链接库拦截器（`libmetaops_cuda.so`）：通过 `LD_PRELOAD` 与 `dlopen` 重定向拦截未修改 CUDA 二进制对 Driver、Runtime、cuBLASLt、NCCL、cuFile 与 NVML 的调用。

```viba
CudaInterposer =
    Object                                {
                                            C 级 LD_PRELOAD 拦截器
                                          }
  * $config CudaInterposerConfig          {
                                            底层拦截器与虚拟显存配置
                                          }
  * $alloc_policy CudaVirtualAllocPolicy  {
                                            大小块混合虚拟显存策略
                                          }
  * $stats CudaInterposerStats            {
                                            实时拦截计数与仿真耗时
                                          }
```

### `CudaInterposerConfig`

启动 `metaops cuda-run` 注入 `libmetaops_cuda.so` 时使用的虚拟硬件与缓冲参数。

```viba
CudaInterposerConfig =
    Object                    { C 级 CUDA 拦截器启动配置 }
  * $profile str              { 虚拟 GPU 硬件代号如 h20 }
  * $num_gpus int             { 虚拟可见 GPU 数量 }
  * $small_back_limit int     { 真实 RAM 承载上限字节 }
  * $ring_mib int             { 落盘环形缓冲大小 MiB }
  * $redirect_dlopen bool     {
                                是否重定向 dlopen 到本库
                              }
```

### `CudaVirtualAllocPolicy`

混合虚拟显存分配策略：小块张量走真实主存以保证 H2D/D2H 控制面闭环，大块权重与 KV 池走 `MAP_NORESERVE` 零物理页映射并通过有界环缓冲落盘。

```viba
CudaVirtualAllocPolicy =
    Oneof
  | "small_ram_backed"
  | "large_zero_rss_mmap"
  | "ring_stream_io"
```

### `CudaInterposerStats`

由 `metaops_cuda_get_stats` 通过 `ctypes` 导出的底层拦截统计：涵盖核函数发射、cuBLASLt GEMM、NCCL 集合通信、cuFile 真实落盘与仿真微秒耗时。

```viba
CudaInterposerStats =
    Object                    { 底层 C 拦截器实时统计 }
  * $kernel_launches int      { 拦截的核函数发射次数 }
  * $cublas_gemms int         { 拦截的 cuBLAS 次数 }
  * $nccl_collectives int     { 拦截的 NCCL 通信次数 }
  * $cufile_write_bytes int   { cuFile 真实落盘写入字节 }
  * $cufile_read_bytes int    { cuFile 真实读回字节 }
  * $virtual_peak_bytes int   { 虚拟显存峰值字节 }
  * $sim_total_us float       { 底层累计仿真耗时微秒 }
```

### `MetaOpsConfig`

驱动无卡节点运行未修改 SGLang / vLLM / Miles / MFlashKV 链路所需的全部配置。

```viba
MetaOpsConfig =
    Object                     { MetaOps 运行时配置 }
  * $world_size int            { 虚拟分布式总卡数 }
  * $local_rank int            { 当前进程局部卡号 }
  * $hardware HardwareProfile  { 目标 GPU 硬件规格 }
  * $clock_mode ClockMode      { 时钟推进模式 }
  * $ring_mib int              { 有界环形落盘缓冲 MiB }
  * $suites list[KernelSuite]  { 启用的非原生算子拦截集 }
```

### `KernelSuite`

按框架与链路划分的非原生算子拦截集；每一项对应一个无法由 PyTorch 原生 `meta` 替代的算子库。

```viba
KernelSuite =
    Oneof
  | "sgl_kernel"
  | "vllm"
  | "flashinfer"
  | "triton"
  | "gpudirect_kv"
  | "flash_attn"
  | "moe_comm"
  | "training"
```

### `DispatchOp`

核心分发契约：接收一个非原生算子描述、输入张量规格列表与当前仿真时钟，返回拦截执行结果并推进时钟。

```viba
DispatchOp =
     InterceptResult
  <- $kernel NonNativeKernel
  <- $inputs list[TensorSpec]
  <- $clock SimulationClock
```

### `InterceptResult`

所有非原生算子 Meta 化后的三类输出语义：数据面返回零显存 Meta 张量、控制面执行真实 CPU 元数据逻辑、GPUDirect 链路通过有界缓冲执行真实盘上 I/O。

```viba
InterceptResult =
    Oneof
  | $meta_tensor MetaTensorResult
  | $cpu_metadata CpuMetadataResult
  | $gpudirect_io GpudirectIoResult
```

### `MetaTensorResult`

数据面重计算算子（GEMM、Attention、RMSNorm、SwiGLU）的 Meta 化结果：零显存输出规格加精确耗时工作量。

```viba
MetaTensorResult =
    Object                     { 数据面零显存 Meta 结果 }
  * $outputs list[TensorSpec]  { 精确形状与类型输出规格 }
  * $mutated list[str]         { 原地修改的输入参数名 }
  * $cost OpCost               { 本次算子计算与访存量 }
```

### `CpuMetadataResult`

控制面索引与路由算子（`create_flashinfer_kv_indices_triton`、`moe_align_block_size`、`topk_softmax`）的结果：必须在 CPU 上算出真实整数元数据供下游索引使用。

```viba
CpuMetadataResult =
    Object                      {
                                  控制面真实 CPU 元数据结果
                                }
  * $updated_buffers list[str]  {
                                  已写入真实值的 CPU 缓冲区
                                }
  * $valid_elements int         { 写入的有效整数元素个数 }
  * $cost OpCost                { 对应的 GPU 仿真耗时量 }
```

### `GpudirectIoResult`

GPUDirect Storage / KV 链路（MFlashKV、KvikIO `cuFile`、NIXL）的结果：通过 16 MiB 有界环形缓冲把零显存 `FakeTensor` 的精确字节流落盘到真实存储介质。

```viba
GpudirectIoResult =
    Object                  { GPUDirect 真实落盘结果 }
  * $bytes_transferred int  { 实际下发盘上的字节数 }
  * $blocks_verified int    { 通过块头校验的块数 }
  * $real_io_ms float       { 存储层真实墙钟毫秒 }
  * $cost OpCost            {
                                对应的 PCIe 或 RDMA 仿真量
                              }
```

### `NonNativeKernel`

PyTorch 原生 `meta` / `FakeTensorMode` 无法覆盖的五类非原生 GPU 算子边界。

```viba
NonNativeKernel =
    Oneof
  | $sgl_kernel SglKernelOp
  | $vllm VllmCustomOp
  | $flashinfer FlashInferWrapper
  | $triton TritonKernel
  | $gpudirect_kv GpudirectKvOp
```

### `SglKernelOp`

SGLang `sgl_kernel` C++/CUDA 扩展算子（支持原地修改与 MoE 控制面真实分块）。

```viba
SglKernelOp =
    Object                    {
                                SGLang 非原生 CUDA 算子
                              }
  * $op_name str              {
                                算子名称如 rmsnorm 或 fp8_scaled_mm
                              }
  * $inplace bool             { 是否原地修改输入或残差缓冲 }
  * $preserves_cpu_meta bool  {
                                是否需要产出真实 CPU 整数元数据
                              }
```

### `VllmCustomOp`

vLLM `vllm._custom_ops` / `torch.ops._C` 扩展算子（含 PagedAttention 与自定义 AllReduce）。

```viba
VllmCustomOp =
    Object           { vLLM 非原生 CUDA 算子 }
  * $op_name str     {
                                算子名称如 paged_attention_v1
                              }
  * $out_first bool  { 是否采用输出缓冲置前签名 }
  * $world_size int  { 通信类算子的参与卡数 }
```

### `FlashInferWrapper`

FlashInfer 状态化两阶段 Attention 封装器：`.plan()` 解析真实请求长度与页表，`.run()` 返回精确输出与 LSE。

```viba
FlashInferWrapper =
    Object              {
                                FlashInfer 状态化封装器
                              }
  * $mode str           {
                                prefill 或 decode 或 mla
                              }
  * $q_lens list[int]   { 批内每条请求的真实查询长度 }
  * $kv_lens list[int]  { 批内每条请求的真实 KV 长度 }
  * $num_qo_heads int   { 查询注意力头数 }
  * $num_kv_heads int   { KV 注意力头数 }
  * $head_dim int       { 单头维度 }
  * $causal bool        { 是否启用因果掩码 }
```

### `TritonKernel`

通过 `JITFunction.__getitem__[grid]` 拦截的 `@triton.jit` 内核，区分元数据内核与计算内核。

```viba
TritonKernel =
    Object                    { Triton JIT 内核调用 }
  * $kernel_name str          { 内核函数名或全限定名 }
  * $grid list[int]           { 启动网格三维尺寸 }
  * $is_metadata_kernel bool  { 是否为控制面页表或索引内核 }
```

### `GpudirectKvOp`

面向 MFlashKV、KvikIO `cuFile` 与 NIXL 的 GPU 直连 KV 存储读写算子。

```viba
GpudirectKvOp =
    Object               {
                                GPUDirect KV 存储算子
                              }
  * $backend str         {
                                mflashkv 或 cufile 或 nixl
                              }
  * $direction str       {
                                read 或 write 或 rdma
                              }
  * $block_bytes int     { 单块粒度如 4096 字节 }
  * $num_blocks int      { 本批次提交的稀疏块数量 }
  * $verify_blocks bool  { 是否校验块头标识防错位 }
```

### `TensorSpec`

算子输入或输出张量的元数据描述，显式区分零显存数据面与真实 CPU 控制面。

```viba
TensorSpec =
    Object                { 张量元信息与所属域 }
  * $shape list[int]      { 张量各维度长度 }
  * $dtype str            {
                            数值类型如 bfloat16 或 float8
                          }
  * $domain TensorDomain  { 数据面零显存或控制面真实 CPU }
```

### `TensorDomain`

`metaops` 的核心域划分：大张量留零显存 `meta_fake`，调度与页表元数据留 `cpu_control`。

```viba
TensorDomain = "meta_fake" | "cpu_control"
```

### `SimulationClock`

维护全链路虚拟 GPU 时间轴、分类汇总与可选 Chrome / Perfetto 事件流。

```viba
SimulationClock =
    Object                                   {
                                               GPU 仿真虚拟时钟
                                             }
  * $mode ClockMode                          {
                                               虚拟推进或真实墙钟节流
                                             }
  * $hardware HardwareProfile                {
                                               目标 GPU 规格
                                             }
  * $calibration (CalibrationProfile | nil)  {
                                               可选实机微基准校准表
                                             }
  * $total_sim_us float                      {
                                               累计仿真 GPU 微秒
                                             }
  * $events list[OpEvent]                    {
                                               可选算子时间线事件表
                                             }
```

### `ClockMode`

仿真时钟的三种推进方式：`off` 不计时，`virtual` 零休眠离散事件推进，`paced` 按真实 GPU 节拍休眠发压。

```viba
ClockMode = "off" | "virtual" | "paced"
```

### `EstimateLatency`

混合性能预测函数：先算平滑 Roofline 基准耗时，再用实机校准表插值修正系数。

```viba
EstimateLatency =
     LatencyEstimate
  <- $cost OpCost
  <- $hardware HardwareProfile
  <- $calibration (CalibrationProfile | nil)
```

### `OpEvent`

时间线上的单次算子仿真记录，可直接导出为 Perfetto Trace。

```viba
OpEvent =
    Object                     { 单次算子时间线事件 }
  * $cost OpCost               { 原始算子工作量描述 }
  * $start_us float            { 虚拟起始时间戳微秒 }
  * $estimate LatencyEstimate  { 预测耗时与来源 }
```

### `LatencyEstimate`

单次算子预测结果，标注命中实机校准 LUT 还是回退至 Roofline。

```viba
LatencyEstimate =
    Object                  { 算子耗时预测结果 }
  * $duration_us float      { 预测执行时间微秒 }
  * $source EstimateSource  { 预测来源标签 }
```

### `OpCost`

每个原生 ATen 或非原生 Meta 算子产出的统一计算、访存与互联工作量。

```viba
OpCost =
    Object                  { 统一算子工作量描述符 }
  * $op_name str            { 算子唯一标识 }
  * $category OpCategory    { 算子类别用于效率匹配 }
  * $dtype str              { 主计算精度 }
  * $flops float            { 理论浮点运算次数 }
  * $hbm_read_bytes float   { HBM 读取字节数 }
  * $hbm_write_bytes float  { HBM 写入字节数 }
  * $comm_bytes float       { NVLink 或 IB 集合通信字节 }
  * $pcie_bytes float       {
                              PCIe GPUDirect 传输字节
                            }
```

### `OpCategory`

按硬件瓶颈划分的算子类别，决定 Roofline 算力与带宽效率系数。

```viba
OpCategory =
    Oneof
  | "gemm"
  | "gemm_fp8"
  | "moe_gemm"
  | "attention_prefill"
  | "attention_decode"
  | "mla_decode"
  | "norm"
  | "elementwise"
  | "quant"
  | "sampling"
  | "kv_cache"
  | "collective"
```

### `CalibrationProfile`

Vidur 风格实机微基准校准表：保存实测样本点与拟合得到的启动开销和效率因子。

```viba
CalibrationProfile =
    Object                            {
                                        GPU 实机微基准校准档
                                      }
  * $hardware_name str                {
                                        硬件代号如 h20
                                      }
  * $device_name str                  {
                                        实机设备名如 NVIDIA H20
                                      }
  * $samples list[CalibrationSample]  {
                                        实测算子耗时样本列表
                                      }
  * $fitted_launch_us float           {
                                        拟合基准内核启动微秒
                                      }
```

### `CalibrationSample`

单组算子形状在真实 GPU 上通过 CUDA Event 测得的中位数微秒耗时。

```viba
CalibrationSample =
    Object                 { 单点实机微基准样本 }
  * $lut_key str           { 算子族与精度查找键 }
  * $features list[float]  { 形状特征向量用于对数插值 }
  * $measured_us float     { 实机中位数耗时微秒 }
  * $flops float           { 理论浮点量 }
  * $hbm_bytes float       { 理论 HBM 读写总字节 }
```

### `HardwareProfile`

目标加速卡的峰值算力、HBM 带宽、NVLink / IB / PCIe 互联带宽与 SM 规模。

```viba
HardwareProfile =
    Object                        { GPU 物理硬件规格档案 }
  * $name str                     {
                                    规格简称如 h20 或 h100
                                  }
  * $num_sms int                  { 流多处理器数量 }
  * $hbm_capacity_gib float       { 显存容量 GiB }
  * $hbm_bandwidth_gbps float     { 峰值显存带宽 GB/s }
  * $peak_bf16_tflops float       {
                                    BF16 峰值算力 TFLOP/s
                                  }
  * $peak_fp8_tflops float        {
                                    FP8 峰值算力 TFLOP/s
                                  }
  * $nvlink_bandwidth_gbps float  {
                                    卡间 NVLink 单向带宽 GB/s
                                  }
  * $pcie_bandwidth_gbps float    {
                                    GPUDirect PCIe 有效带宽 GB/s
                                  }
```

### `VerifyReport`

在真实 GPU 节点上对 `metaops` 进行留出单算子、完整层与原生框架端到端验证的汇总报告。

```viba
VerifyReport =
    Object                         {
                                     GPU 实机对齐验证报告
                                   }
  * $hardware str                  {
                                     验证所用 GPU 规格名
                                   }
  * $held_out_mape_pct float       {
                                     留出单算子平均绝对百分比误差
                                   }
  * $ops list[OpTimingComparison]  { 单算子实机与仿真对照表 }
  * $layers list[LayerComparison]  {
                                     Transformer 完整层对照表
                                   }
  * $miles MilesAlignment          {
                                     原生 Miles FSDP2 实机对齐结果
                                   }
```

### `OpTimingComparison`

单个未见形状算子在真实 GPU 与纯 CPU `metaops` 上的耗时误差记录。

```viba
OpTimingComparison =
    Object                  { 单算子实机与仿真耗时对照 }
  * $op_name str            { 算子与形状标识 }
  * $gpu_real_us float      { 实机 CUDA Event 耗时微秒 }
  * $meta_sim_us float      { CPU 仿真耗时微秒 }
  * $ape_pct float          { 绝对百分比误差 }
  * $source EstimateSource  { 预测来源 }
```

### `EstimateSource`

预测来源枚举：优先实机校准 Residual-LUT，未覆盖形状回退至拟合或解析 Roofline。

```viba
EstimateSource =
    Oneof
  | "lut"
  | "calibrated_roofline"
  | "roofline"
```

### `LayerComparison`

完整 Transformer 层（Prefill 或 Decode）逐算子实机耗时与纯 CPU 仿真总耗时的对照。

```viba
LayerComparison =
    Object              { Transformer 单层耗时对照 }
  * $regime str         { prefill 或 decode 场景名 }
  * $gpu_real_us float  { 实机逐算子耗时之和微秒 }
  * $meta_sim_us float  { 仿真总耗时微秒 }
  * $ratio float        { 仿真与实机比值 }
```

### `MilesAlignment`

原生未修改 Miles `FSDPTrainRayActor` 在实机 GPU 与纯 CPU `metaops` 下的白盒与落盘对齐指标。

```viba
MilesAlignment =
    Object                    { 原生 Miles 全链路对齐指标 }
  * $shard_bytes_diff int     { 分片与状态文件体积差字节 }
  * $callwatch_jaccard float  { callwatch 调用栈重合度 }
  * $gpu_peak_mib float       { 实机 GPU 峰值显存 MiB }
  * $meta_peak_mib float      { 纯 CPU 仿真峰值显存 MiB }
```
