# 统一 NVTX 采集与 vLLM 稳态实验

这版将 API 埋点统一放在 metaops 的 C 入口，补齐 82 个已实现 Runtime 和 50 个 Driver 入口的区间、线程内序号和返回值。在完整 vLLM 实验中与独立 JSONL 逐线程交叉验证通过后，移除了独立 JSONL 采集器。vLLM 源码没有修改。

## 验证结论

- 过渡版：3 个测量请求、2 个调用线程，共 **2,396,025 个 Runtime/Driver 区间**；入口、出口一一对应，NVTX 与 JSONL 的次数、原始名称顺序完全一致。整个采集窗口及每个请求分别通过。JSONL 全进程含初始化和预热共 4,036,076 条调用，丢失和写入错误均为 0；498 次未知符号探测，未发生未知函数实际调用。
- 最终版：Runtime/Driver 逐线程序列与过渡版完全一致，3 个请求全部通过；加上库调用共 **2,840,256 个区间和出口**，无配对错误，没有独立 API JSONL 文件。
- 真正的 nsys 全入口测试：两线程各 197 次调用，覆盖全部 132 个 Runtime/Driver 导出、别名转发、函数指针、嵌套回调、失败和字符串返回。4 项 NVTX 测试通过；另 17 项 C 兼容、控制 kernel 和解析测试通过。
- 新增 Python 代码 lint 与 diff 检查通过。既有 CLI/evaluator 的宽泛异常等 lint 问题仍有 46 项，相对 main 无新增。

## 真实与最终 Mock：每个稳态请求

以下数字在 3 次请求中完全重复，两侧各自的原始 API 序列也保持不变。Runtime 与 Driver 分开计数，出口 marker 不计为 API。

| 线程 / 范围 | 真实 | Mock | Mock − 真实 | 原始顺序 |
| --- | ---: | ---: | ---: | --- |
| 主线程 Runtime | 33 | 33 | 0 | 完全一致 |
| 执行线程 Runtime | 636,948 | 603,354 | −33,594（−5.27%） | 不一致 |
| 主线程 Driver | 7 | 7 | 0 | 完全一致 |
| 执行线程 Driver | 251,660 | 195,281 | −56,379（−22.40%） | 不一致 |

这些是实际进入各侧观察边界的全量调用。采集器一致性验证说明差额不是 NVTX 相对 JSONL 漏采；不能据此声称 Mock 实现了真实 CUDA/库内部的所有路径。

执行线程核心集合（分配/释放、launch、copy、memset、同步、event）为 **49,503 对 39,308**。为与原实验口径对应，核心集合将 `cudaLaunchKernelExC` 合入 launch，将 `cudaEventRecordWithFlags` 合入 event；上表全量 Runtime 没有此合并。

同线程 cuBLAS 区间中直接观察到真实侧额外 5,432 次 launch、3,645 次 memset。通过 GPU kernel correlation 和匹配的 cuDNN 二进制符号，另外识别 1,059 次 launch。共 **10,136 / 10,195（99.42%）核心差额**有直接库内部证据，全部 6,491 次 launch 差额均可归因。Mock 替换库实现，因此不执行这些真实库内部调用。

单独移除已直接识别的库内部事件后，核心计数为 **39,367 对 39,308**，还差 **59 次 memset（0.15%）**，位于 decode，仍保留为未归因。每个请求的 4 个 transformer、192 个 block、1,152 个 attention 区间核心序列全部一致；decode 不一致。完整请求仍有准备阶段 launch 相对控制调用的位置变化，不能宣布全链路顺序一致。1,341 次 copy/同步/event 控制序列完全一致。

全量 Runtime 还包含 getter、错误查询和占用率查询的差异，见 `comparison.json`，这些差额没有因核心集合接近而被抹去。Driver 存在库实现、Runtime 内部及 kernel 名称查询路径差异，本文未对其进行完整来源归因。

## 稳态轨迹

![稳态概览](steady-overview.png)

真实三次请求耗时为 **7,043.194 / 7,040.609 / 7,043.141 ms**；最终 Mock 为 **2,024.296 / 2,037.231 / 2,069.746 ms**。计数和序列稳定，绝对耗时没有对齐。累计曲线按各自请求时长归一化，仅用于观察阶段分布，不能据曲线接近推导时间精度。

![主线程与执行线程轨迹](steady-tracks.png)

图取中间请求。上下分别为主线程、执行线程，左右为真实、Mock，采用独立毫秒轴。点为入口，线段为入口到出口；query 点为绘图抽样，统计使用全量数据。主线程 33 次 Runtime 调用集中在请求末尾，因此在全请求尺度下挤在右端。灰色背景标出相同的 transformer / decode 阶段。

真实侧四个 transformer 阶段各约 **1,312 ms**，Mock 约 **433–442 ms**。执行线程真实同步 API 合计 **1,286.194 ms**，Mock **0.039 ms**；真实同步区间与阶段间空档可见，Mock 几乎立即返回。decode 为 **186.431 对 120.245 ms**。这些是 CPU 观察区间，不是 GPU kernel 时间。

过渡版 Mock 约 **2,930–2,957 ms**，移除 JSONL 后约 **2,024–2,070 ms**，同序列下本轮测得平均下降 **30.5%**。这是带 profiler 的顺序实验，包含日志开销及运行条件差异，不能当作普适性能提升。模拟模式未开启 wall-clock pacing，当前数据不能证明真实 GPU 性能保真。

## 复现实验口径与证据

- 同一台 L20，CUDA 13，torch 2.14.0；完整模型 43 文件、101,282,950,702 字节。2 次预热后连续 3 次相同请求；每次 4 steps。
- 框架 commit `119044e4754673a77f6ea440a6a66027e27298f3`，三次运行均核对 2,717 个文件，无差异。配置、包版本、后端开关、被观察函数字节码、阶段标记顺序、输入驱动哈希一致。
- 纯 C LD_PRELOAD；未使用 Python bootstrap、SmallControlPlaneMode、框架函数替换或 ATen dispatch hook。外部 `sys.setprofile` 观察器只标记阶段，对两侧相同。API 埋点全部在 metaops。
- Mock 只在 CUDA launch 边界按已验证 ABI 计算少量 int64 控制 kernel，使原始上层控制逻辑可以运行；默认关闭，范围和限制见 `../../transparent-cuda-compat.md`。此实现与特定 ATen kernel ABI 有耦合，不能声称支持任意模型的数据依赖。
- 三次运行退出码均为 0。输出完成标志和形状相同，不代表生成内容数值一致。Mock 未打开 `/dev/nvidia*`。
- 相同 nsys 选项：`--sample=none --cpuctxsw=none --trace=cuda,nvtx,osrt,cublas,cudnn --cuda-trace-all-apis=true --capture-range=nvtx --nvtx-capture=NSYS_WINDOW --capture-range-end=stop`。
- 最终库 SHA256：`79ed2a2b46d5d4638ea60c818cd51e56910c6711ac1ec46f7e5ad3bbcf8735af`。本 PR 的 C 源文件逐个与该构建 manifest 一致。
- cuDNN vendor SHA256：`0723ff6f2e611c73b62035b0f9e798f42c91bd3a671bc494139344b605097cf1`，与符号证据匹配。

`crosscheck.json`、`final-validation.json`、`comparison.json` 保留验证结果；脚本消费 nsys 导出的 SQLite 和阶段侧文件，导出的离线 JSONL.gz 只是分析产物，不是已移除的运行时采集器。大型 nsys 原始报告与全部 SQLite 独立归档，未提交进代码仓库。
