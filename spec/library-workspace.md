# Automatic library workspace initialization

The Linux interposer models workspace initialization for dense GEMM and
single forward convolutions. It uses the current operation descriptors,
available scratch and virtual device. No calibration file, shape list or
model-specific switch is required.

## When a clear is needed

An in-place split-K plan updates each output tile in sequence. Its counter
array starts at zero. For tile dimensions `Tm` and `Tn` the clear length is

```text
4 * ceil(M / Tm) * ceil(N / Tn) bytes
```

The K partition count controls whether the counters are needed. It does
not multiply the number of counters. For example, a 137 × 99 output on
64 × 64 tiles has six counters. An in-place plan with three partitions
clears 24 bytes. An unsplit plan needs no counters. An out-of-place
reduction can require a large workspace for partial results while needing
no counter initialization.

The shim calls the public `cudaMemsetAsync` once on the bound stream for
a positive counter extent. It never pads the trace with zero-length calls.
Explicit Runtime calls, including zero-length calls, retain their usual
[NVTX behavior](nvtx-api-trace.md).

## How the virtual device chooses a plan

1. Select a tile before deciding whether to split K. For each supported
   tile (64 × 64 through 256 × 128), estimate resident blocks from SM
   shared memory, registers and thread limits. The virtual kernel uses a
   three-stage pipeline with 32 elements per K step, 128 threads (256
   above 128 × 128), one accumulator register per output and 32 additional
   registers per thread. Reject tiles exceeding the per-block shared-memory,
   register or thread limit, or the corresponding per-SM resources and block
   count. Keep the conservative one-register-per-output model for every
   accumulator type. Among tiles with enough launched blocks to fill the SMs
   and queue one replacement block per SM, minimize A/B panel traffic
   including edge tiles. Count the actual rounded-up grid when checking
   scheduling capacity: a partly filled edge tile still occupies one CTA.
   Small or narrow grids fall back to the smallest feasible tile. If none fit, the heuristic returns no candidate.
2. Compare an unsplit grid with every feasible integer partition count
   up to the SM count. Allow at least two main-loop iterations per
   partition on average. For convolution, split the input channels at
   each filter position. For a filter of volume V, C input channels and
   S slices, the longest slice takes `V * ceil(C / (32 * S))` steps.
3. Estimate waves with one issuing block per SM. Score panel loads,
   arithmetic, pipeline startup and output traffic in byte equivalents.
   A device snapshot supplying memory clock and bus width overrides
   profile bandwidth. The throughput estimate comes from the GPU profile.
4. Evaluate both permitted reductions for each split. In-place reduction
   pays for sequential updates and exposed waits on underfilled grids.
   Independent reduction writes and rereads one partial matrix per slice.
   Compute-precision and output-precision reductions are evaluated separately;
   each must fit **all** its partials in the budget. The counter budget applies
   only to in-place reduction. Having space for two
   matrices does not rule out an in-place plan with three slices. Prefer
   fewer partitions on ties. These scores do not advance the clock.

This is a deterministic simulator policy. Vendor libraries may choose
different kernels, tiles or reductions for the same dimensions. The
counter size is exact for the selected virtual schedule. Actual vendor
calls and byte counts can differ.

## Supported paths

- **cuBLAS** uses the default or tensor-op default `cublasGemmEx` algorithm.
  Bind the workspace after setting the stream. A stream change resets the
  binding.
- **cuBLASLt** rejects invalid heuristic output arguments. Geometry beyond the
  virtual planner (including batching, row-major layouts, mixed types and
  extended attributes) returns success with one tagged simulation-only candidate
  and zero workspace. Some framework paths reject a zero-candidate response even
  when the query succeeds. This fallback tag cannot be decoded as a workspace
  plan, so simulated execution does not invent counter initialization. Invalid
  output arguments and impossible virtual resource limits retain their error
  statuses. Explicit tile configurations are checked
  against virtual device resources before initializing counters. It honors the workspace budget (zero by default) and reduction mask
  of the heuristic search. The returned algorithm is copyable. Its tile ID,
  split count and reduction scheme can be read or updated via
  `cublasLtMatmulAlgoConfigGetAttribute` and
  `cublasLtMatmulAlgoConfigSetAttribute`. Execution recomputes the counter
  extent for the current layouts. A null algorithm selects a plan from the
  execution budget. Foreign opaque algorithms are skipped.
- **cuDNN** validates a single forward convolution with alpha 1, beta 0,
  matching channels and consistent output dimensions. For 2D and 3D
  convolution the implicit GEMM has M equal to batch times output spatial
  volume, N equal to output channels and K equal to input channels times
  filter volume. The model allows unsplit and in-place plans. A zero-size
  external plan with an explicit null workspace uses bounded handle-private
  scratch. Tensor UIDs bind the variant pack independently of order. A
  handle belongs to one host thread. SDPA workspace propagation is unchanged.

The GEMM model supports single-batch column-major FP16, BF16 and FP32
operands of the same type. Workspace must be 256-byte aligned, disjoint
from every operand and within a live allocation on the current device.
The shim validates matrix strides, requested allocation sizes and capacity.
Unsupported geometry, invalid bindings and insufficient storage do not
trigger a clear. The normal virtual-memory backing policy still applies.

## References

- [cuBLASLt reduction schemes](https://docs.nvidia.com/cuda/archive/13.0.0/cublas/index.html#cublasltreductionscheme-t)
- [Matrix tiling and waves](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
- [Implicit GEMM convolution dimensions](https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html)
- [CUTLASS serial split-K convolution workspace](https://github.com/NVIDIA/cutlass/blob/v4.2.1/include/cutlass/conv/device/implicit_gemm_convolution.h#L205-L251)
- [CUTLASS forward convolution channel partitioning](https://github.com/NVIDIA/cutlass/blob/v4.2.1/include/cutlass/conv/conv2d_problem_size.h#L372-L378)
