# Library workspace initialization

A library call can clear scratch memory before starting its computation.
The Linux interposer can model this step for selected `cublasGemmEx`,
`cublasLtMatmul` and cuDNN forward convolution calls. Selection is opt-in.
Set `METAOPS_CUDA_WORKSPACE_PROFILE` to a trusted local file before starting
the workload. Without a profile, library behavior is unchanged.

## Example

For a default build and the H20 profile, this synthetic example selects a
single BF16 GEMM signature with a 512-byte workspace.

```bash
cat > workspace.tsv <<'EOF'
metaops-workspace-v1 12090 9 0 78
EX:17:9:7:0:0:14:14:14:17:7:17:68:0:0:-1:512 S 16 8 2
EOF
METAOPS_CUDA_WORKSPACE_PROFILE="$PWD/workspace.tsv" \
    metaops cuda-run --lib-path ./build/libmetaops_cuda.so -- python workload.py
```

The 17 × 9 output spans four 16 × 8 tiles. Serial split-K uses one
32-bit semaphore per tile, so the shim clears the first 16 bytes on the
handle's stream. The rest of the buffer is untouched. The example is also
covered by `test_workspace_clear_is_nested_inside_gemm`.

## Profile format

The header is `metaops-workspace-v1 CUDART_VERSION SM_MAJOR SM_MINOR SM_COUNT`.
The shim loads the profile once during initialization. An incompatible header,
duplicate key or malformed record disables the profile. There can be up to
4,096 records. Each row contains a colon-separated key and four whitespace-
separated fields. Blank lines and lines beginning with `#` are allowed.

| Record | Meaning |
| --- | --- |
| `key S tile_m tile_n partitions` | Serial split-K GEMM with at least two partitions |
| `key U tile_m tile_n partitions` | Universal GEMM, including an explicit zero-byte call for one partition |
| `key W bytes 0 0` | Forward convolution with a known positive clear length of at most 16 MiB |

Choose policies from a calibration for the intended algorithm, library version
and device. The header checks the Runtime ABI and virtual device, but cannot
identify a vendor algorithm. An absent key never triggers a clear. A missing
device activity alone cannot establish that an API call has zero length.

### GEMM

Use `EX` or `LT` followed by these integer fields in order.

```text
M:N:K:transA:transB:typeA:typeB:typeC:lda:ldb:ldc:compute:scale:epilogue:algorithm:capacity
```

- EX uses zero for scale and epilogue. Bind the workspace with
  `cublasSetWorkspace_v2` after setting the stream. Setting the stream again
  resets the binding.
- LT uses the workspace and stream from the call. Algorithm zero represents
  the heuristic result returned by the shim. Only the latest result pointer
  for that operation descriptor, standard single-batch column-major layouts
  and identical C/D buffers and descriptors are supported.
- The workspace must be 256-byte aligned, disjoint from all operands and fit
  in a live virtual device allocation. The shim also checks the operand
  spans, including strides, on the current device.

### Forward convolution

The `CONV` key includes compute type, mode, spatial rank (2 or 3), dilation,
stride, post-padding and pre-padding. Append the data type, alignment,
dimensions and strides of X, W and Y in that order. Flatten each array into
colon-separated integers. UIDs bind tensors at execution and are omitted
from the key.

Only single forward operations with alpha 1 and beta 0 are eligible. The
variant pack must bind all three tensors and specify a null external
workspace. The execution plan must report zero external workspace. The shim
reuses private device scratch until handle destruction. Use a separate handle
per host thread. A single-partition U rule is also supported for batch-one
pointwise convolutions with unit stride, unit dilation and no padding.

## Observable behavior

A match calls the public `cudaMemsetAsync` once inside its parent operation.
The ordinary [NVTX trace](nvtx-api-trace.md) records the nested Runtime call.
No extra kernel launch or stream synchronization is inserted. The usual
virtual-memory policy applies, including the large-allocation backing limit.
The operation models initialization only. It does not simulate asynchronous
completion, algorithm selection or numerical results.
