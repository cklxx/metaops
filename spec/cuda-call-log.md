# 轻量 CUDA 调用日志

目标是统计 Mock 的 CUDA Runtime/Driver 调用次数，并比较主线程和执行线程各自的
调用顺序。没有 CUPTI Callback/Activity 兼容 ABI，也不修改或合并 `.nsys-rep`。

```sh
metaops cuda-run -- python workload.py
```

加载 Mock 库后默认采集，无需开关。未指定路径或环境变量为空时，在工作进程打开日志时的
当前目录生成 `metaops-cuda-calls-<rank>-<pid>-<随机串>.jsonl`，并在 stderr 输出路径。
每个进程独立创建文件，随机串避免 PID 重用或重跑时文件冲突。
`--call-log`、Python 的 `call_log_path=` 和 `METAOPS_CUDA_CALL_LOG` 仅覆盖输出路径。
例如指定 `--call-log '/tmp/calls-%r-%p.jsonl'`。
现有 `cuda-run`、`--lib-path`、`--soname-shims`、GPU 配置与 pacing 参数保持原义；
没有新增运行模式。原来的 `LD_PRELOAD` 启动方式也直接采集，不需要日志环境变量。
固定 `--lib-path` 时需将该路径的 Mock 库更新到含记录器的版本。
这是替代本地实验性 `--activity-log` / `activity_log_path=` 的新接口。
`%r` 是 RANK（默认 0），`%p` 是 PID。每个进程一个新文件；已有文件拒绝覆盖或追加，
重跑请使用新的目录。每次正常退出写出完整性摘要。

## 记录语义

- 现有 130 个公共 CUDA 入口统一使用包装宏，分 Runtime 81 个、Driver 49 个。
  每次入口立即记录一次；含查询、同步、事件、流、分配、释放、启动 API。
- 私有 helper 之间的转调不产生新事件。例如 `cudaMallocAsync` 不额外记作
  `cudaMalloc`，`cuLaunchKernel` 不额外记作 `cudaLaunchKernel`。
- 保存 API 名称和域、PID、Linux TID、线程实例、线程内序号、进程内序号。
  调用入口的 `CLOCK_MONOTONIC` 时间只用于选择同一工作负载窗口；没有结束时间、
  GPU 时间或耗时保证。跨线程序号代表记录器串行化顺序，不证明业务因果关系。
- 有界 64 KiB 缓冲批量写出；所有线程共用锁。线程结束不丢尾部记录。
  `metaops_cuda_call_log_flush()` 可显式排空，正常退出才有最终摘要。
- fork 前排空父进程缓冲，子进程重置身份和序号。必须使用 `%p` 区分文件。
  异常退出、`_exit`、SIGKILL 无最终摘要，解析器报采集不完整。
- `source=metaops_mock` 明确来源。记录的是进入 Mock 入口的调用，不能补出 Mock
  没有执行的真实 Driver 内部调用，也不覆盖所有 CUDA 入口/私有 `__cuda*` 注册接口。
  动态入口返回现有 wrapper；旧版本别名按实际返回的 wrapper 名记录。
  未实现的动态 Driver 符号仅累计覆盖缺口，解析器拒绝将该日志用于一致性结论。
- 原 `--api-log` / `--trace-log` / NVTX 输出继续兼容旧消费者；本方案只从新日志
  计算 CUDA 次数和序列，不叠加这些旧数据。

## 线程与窗口

主线程是 TID == PID。执行线程可以在它自身开始执行时标记：

```python
import ctypes
lib = ctypes.CDLL(None)  # 在 cuda-run / LD_PRELOAD 启动的进程中
assert lib.metaops_cuda_call_log_set_thread_role(b"execute") == 0
```

或者向 `nsys-timeline` 传入明确的 `--execute-tid`。没有标记时保留 `other`，
不会猜测第二个线程。多执行线程或 TID 重用会拒绝模糊比较。

```sh
nsys-timeline calls-0-123.jsonl --cuda-summary --scope-reference native.sqlite
nsys-timeline calls-0-123.jsonl --execute-tid 456 --window-ns START END \
  --compare native.sqlite
```

START/END 必须来自 Mock 请求两端的 `time.monotonic_ns()`，窗口为 `[START, END)`。
真实 NSYS 端沿用 `request steps=4` 的请求范围、`05 execute` 的执行线程。
只有两边选中相同业务阶段，比较才有意义。不要把 NSYS 相对时间直接当作此日志的
绝对单调时钟。未指定窗口时读取整个进程，包括初始化和退出。

解析器校验完整摘要、全局和线程序号连续、时间单调、线程归属、丢弃计数。
比较保留重复调用，原始报告保留名字；比较时仅去掉 NSYS Runtime 的 `_vNNNN` ABI
后缀（如 `_v3020`），Driver `_v2` 不变。分别报告次数、顺序、首个差异；空日志/缺线程不能
判成一致。NVTX 与 OSRT 不进入该 CUDA 投影，不会重复统计旧 NVTX API 标记。

## 观测范围开关

采集层保留全部已包装入口的原始日志，默认分析口径是 `--cuda-scope nsys`。
为所有线程和真实/Mock 两侧使用同一份 NSYS 基线 API 集合；不取两侧交集，
因此真实侧有、Mock 缺少的调用仍会造成次数和顺序差异。

```sh
# 固定 NSYS 基线生成范围配置，之后所有 Mock 复用它。
nsys-timeline native.sqlite --cuda-summary --write-scope cuda-scope.json
nsys-timeline calls-0-123.jsonl --cuda-summary --scope-profile cuda-scope.json
# 需要扩展分析时，包含原始日志中的全部入口。
nsys-timeline calls-0-123.jsonl --cuda-summary --cuda-scope all
# 对照相同请求；默认从 native.sqlite 定义范围，也可指定已保存的配置。
nsys-timeline calls-0-123.jsonl --execute-tid 456 --window-ns START END \
  --compare native.sqlite --scope-profile cuda-scope.json
```

范围配置包含基线来源、NSYS 版本/过滤元数据、API 集合和校验 ID，禁止无声覆盖。
范围外记录单独列出 `excluded_apis`、`excluded_counts`，原始日志可用 `all` 展开。
未提供 NSYS 基线或配置时，默认 CUDA 统计/比较报错；不会猜测 NSYS 的完整能力。
原始 `timelines` 提取接口不施加此分析过滤。

NSYS 默认可跳过部分 API，`--cuda-trace-all-apis=true` 可以扩大其真实采集范围。
见 [NVIDIA 用户指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-functions-skipped-by-default)。
本实现的 `nsys` 范围准确含义是**指定基线实际观测到的 API 名称集合**；某个 API
未在基线出现，可能是被过滤，也可能是该业务阶段没有调用，不能推断 NSYS 不能采。
所以范围内相同只输出 `equal_within_scope`（兼容字段 `equal` 同义），同时报告
`raw_equal` 和范围外调用；不能据此宣称完整调用路径相同。切换 NSYS 版本或采集
配置后应重新固定基线。扩展模式也只包含 MetaOps 已记录的入口，不能补出真实 GPU 行为。

## 无 GPU 验证

Linux 上只需 C 编译器、Python 和 pytest，无需 CUDA toolkit 或 PyTorch：

```sh
pytest -q tests/test_cuda_call_log.py
```

`examples/cuda_call_order.py` 通过动态库调用执行主线程 9 次和执行线程 13 次 CUDA
调用，覆盖动态函数指针和内部转调。测试还验证多线程批量写出、fork 和覆盖缺口。

`tests/cuda_mock_workload.py` 使用显式调用表，在主线程和执行线程中分别执行全部
130 个当前公共 Mock 入口（81 Runtime、49 Driver）。独立记录预期调用顺序，与编译后
动态库的公共符号表核对，避免从采集实现生成预期答案。检查重复、错误返回、回调重入、
四种 Driver 解析接口及内部 helper 转调；并比较默认路径与指定路径运行时的返回值。
另有 C 程序直接链接 Mock 库，验证 ELF 调用和 Driver 别名指针；并发测试核对 12,000
条记录的次数与各线程序列。旧计数/trace 与新日志同时开启也不会叠加计数。
默认路径测试还验证不设置或留空环境变量均采集、fork 父子文件独立、摘要完整。

通过仅说明这些已执行 Mock 入口没有漏记或重复记录，不代表真实 GPU 与 Mock 路径一致。
未实现的 Driver 查询会增加 `unresolved_driver_symbols`，解析器拒绝将该日志判为完整；
绕开 Mock 动态库的静态 Runtime、私有注册接口和未实现 CUDA API 均不在上述完备性结论内。
