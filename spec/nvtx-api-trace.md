# CUDA API tracing with NVTX

The metaops C interposer emits NVTX ranges at public API entry points.
Frameworks such as vLLM and SGLang need no source changes.

The build looks for `nvtx3/nvToolsExt.h` in the supplied CUDA include directory,
`/usr/local/cuda/include` and system headers. An explicit path takes precedence.
For example, to use the headers shipped with Nsight Systems, run

```bash
metaops build-cuda-shim --nvtx-include-dir /path/to/nvtx/include
```

Without NVTX3 headers the shim builds with tracing disabled. An invalid explicit
path fails the build. Set
`METAOPS_CUDA_NVTX=1` in the workload environment and profile with
`nsys profile --trace=nvtx`. If the variable is unset, the shim follows
`IS_PROCESS_PROFILED_BY_NSYS`. Set `METAOPS_CUDA_NVTX=0` to disable capture.
Apply `LD_PRELOAD` only to the workload, as in the [quick start](../README.md#3-快速上手).

Capture includes every instrumented invocation and its exit marker by default.
Set `METAOPS_CUDA_NVTX_FULL=0` to omit exit markers while keeping all ranges,
including repeated getters. This setting also preserves diagnostic markers.

## Event contract

| NVTX domain | Category | Meaning |
| --- | --- | --- |
| `metaops.runtime` | 1 `api_range` | One complete public Runtime API invocation |
| `metaops.driver` | 1 `api_range` | One complete public Driver API invocation |
| `metaops.library` | 1 `api_range` | Instrumented library operation |
| Same domain | 2 `return_value` | Instantaneous exit marker with integer result |
| Same domain | 3 `return_pointer` | String API exit marker with pointer value |
| `metaops.driver` | 4 `diagnostic` | Unresolved/unsupported symbol diagnostic |

Each range name is the exact public API name. Its uint64 payload is a monotonic
thread-local sequence shared across domains. After `fork()` the child starts a
fresh sequence and creates its own domains on first use. It ignores inherited
exits. If a domain is unavailable, the other domains continue to work.
The matching exit marker is named `exit/<sequence>` and carries an int64 result.
The profiler supplies the process ID, thread ID and range timestamps.
Pair each exit with its range by process, thread, domain and sequence.
Only category 1 represents an invocation. Nested callbacks have their own ranges.
Internal forwarding, including NCCL aliases, emits no extra public call.
For unified captures the SQLite reader keeps the public names in `api_counts`,
including distinct `cuLaunchKernel` and `cudaLaunchKernel` entries.

## Scope

The shim instruments 83 Runtime and 120 Driver exports, including getters,
failed calls and calls through resolved function pointers. It also instruments
77 cuBLAS, cuDNN and NCCL operations. Some library helpers remain uninstrumented.

Durations measure host time inside the interposer. Sequence numbers describe
order within one thread. They carry no cross-thread dependencies, device
completion times or CUPTI correlation IDs. The optional `METAOPS_CUDA_TRACE_LOG`
continues to write a separate legacy log with room for 131,072 events.
