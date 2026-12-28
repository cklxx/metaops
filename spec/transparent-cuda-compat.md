# CUDA 12 and 13 compatibility

Use the Linux C interposer alone to keep Python and ATen dispatch unchanged.
Build with the target CUDA headers, then start the workload in a fresh process.

```bash
metaops build-cuda-shim --out-dir ./build --cuda-include-dir /path/to/cuda/include
metaops cuda-run --lib-path ./build/libmetaops_cuda.so --no-control-plane-cpu -- python your_cuda_workload.py
```

The build reads the installed header's Runtime version and `cudaDeviceProp`
size, compiles typed properties, and chooses matching CUDA 12 or CUDA 13 ELF
symbol versions. CUDA 13 launch stubs forward through one public launch entry.
Without `--cuda-include-dir` the build targets CUDA 12. Builds sharing an
output directory use a lock, temporary probes and an atomic library replacement.
Unchanged explicit include paths reuse the cached library. Use `--force`
after changing untracked compiler options or indirect CUDA dependencies.
Use different output directories for concurrent workloads with different ABIs.

## Driver entry points

Driver symbol lookup supports device UUIDs, context flags, the current virtual
context for stream queries and per-allocation `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS`
readback. Copies remain synchronous. Unknown symbols resolve to a compatibility
stub that returns success without filling output arguments. Set
`METAOPS_CUDA_STRICT_DRIVER=1` before startup to return
`CUDA_ERROR_NOT_SUPPORTED` (801) when calling that stub. NVTX records the
unresolved name at lookup and a separate diagnostic when the stub runs.
`cuGetExportTable` explicitly reports unsupported private tables in either mode.

## Optional device settings

- `METAOPS_CUDA_DEVICE_PROPERTIES` points to a binary `cudaDeviceProp` file from the same Runtime ABI.
- `METAOPS_CUDA_DEVICE_ATTRIBUTES` points to a text file of whitespace-separated attribute ID/value pairs.
- `METAOPS_CUDA_DEVICE_TOTAL_MEMORY` sets the device memory size in bytes.

## Experimental control kernels

`METAOPS_CUDA_CONTROL_KERNELS=1` enables bounded CPU evaluation within existing
launches. The initial implementation covers the verified ATen int64 arange,
int64 scalar EQ/NE, contiguous bool-to-int64 cast, and single-output int64 sum
ABI in PyTorch commit `08187d9e0fba026dc8217405802ab5381dc88d90`. The feature
is disabled by default. The shim reads this flag once at initialization.
Kernel names and argument layouts depend on that build. CUDA supplies no
argument count, so callers must provide a valid argument array for the exact
registered signature. The shim checks that signature and the required argument
pointers before interpreting the payload.
The supported operations handle at most 65,536 elements in host-accessible
buffers. Unsupported operations retain timing-only simulation.
