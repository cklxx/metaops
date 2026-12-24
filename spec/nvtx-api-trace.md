# Unified Mock API observation

API observation is implemented in metaops C wrappers. No changes to vLLM or
SGLang sources are required. Real CUDA calls remain observable through Nsight
Systems' CUDA tracing. Mock calls are observable through its NVTX tracing.

Build with the NVTX3 headers shipped with Nsight Systems (or the NVTX package):

```bash
metaops build-cuda-shim --nvtx-include-dir /path/to/nvtx/include
```

Use `--cuda-include-dir /path/to/cuda/include` when matching a CUDA 13 Runtime ABI.
Without NVTX3 headers the shim still builds, but cannot emit NVTX observations.
Set `METAOPS_CUDA_NVTX=1` in the workload environment and profile with
`nsys profile --trace=nvtx ...`. `IS_PROCESS_PROFILED_BY_NSYS=1` also enables
capture unless `METAOPS_CUDA_NVTX=0` explicitly disables it. Use pure C mode (`cuda-run --no-control-plane-cpu`) or apply LD_PRELOAD to
the workload process, keeping the profiler itself outside the shim search path.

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
thread-local sequence shared across domains. The sequence resets after fork.
The matching exit marker is named `exit/<sequence>` and carries an int64 result.
PID/TID and range start/end are supplied by the profiler. Count category-1 ranges
only: exit markers and diagnostics are not additional API calls. Match exits by
process, thread, domain and sequence. Internal forwarding uses private helpers;
a true nested callback invocation creates its own range.

All 82 implemented Runtime and 50 implemented Driver exports are wrapped,
including getters, repeated calls, failures and calls obtained through function
pointers. This is coverage of the supported shim surface, not every API in CUDA.
75 cuBLAS/cuDNN/NCCL status-returning operations are also wrapped. Library helpers
returning strings or void are not claimed as fully covered.

For ordering, preserve raw per-thread API names first. Report normalization or
filtering separately. A timestamp merge across threads is an observation order,
not proof of cross-thread synchronization or GPU happens-before relationships.
Mock range durations measure host execution of the simulation. They are not
real GPU kernel durations and do not imply real CUDA callback/correlation IDs,
stream metadata, asynchronous GPU completion, or CUPTI activity parity.

The independent automatic API JSONL collector is retired only after the paired
transition capture validates count/order per thread and complete entry/exit
ranges. The older opt-in `METAOPS_CUDA_TRACE_LOG` remains a legacy simulated-time
trace; it is not the complete API collector and is not used for this comparison.

The full-model transition and final steady-state results are recorded in
[the vLLM experiment report](experiments/unified-nvtx/README.md).
