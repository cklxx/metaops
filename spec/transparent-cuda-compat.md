# Transparent CUDA compatibility experiment

This mode keeps framework Python and ATen dispatch unchanged. Build the ELF shim
with `build_cuda_interposer(cuda_include_dir=..., nvtx_include_dir=...)`, then
preload it in a fresh workload process. Do not install `SmallControlPlaneMode`.

The build reads the installed header's Runtime version and `cudaDeviceProp`
size, compiles typed properties, and chooses matching CUDA 12 or CUDA 13 ELF
symbol versions. CUDA 13 launch stubs forward through one public launch entry.

An optional same-device snapshot uses these variables:

- `METAOPS_CUDA_DEVICE_PROPERTIES`: raw property bytes captured with the same ABI.
- `METAOPS_CUDA_DEVICE_ATTRIBUTES`: whitespace-separated attribute ID/value pairs.
- `METAOPS_CUDA_DEVICE_TOTAL_MEMORY`: total device bytes.

`METAOPS_CUDA_CONTROL_KERNELS=1` enables bounded CPU evaluation within existing
launches. The initial implementation covers the verified ATen int64 arange,
int64 scalar EQ/NE, contiguous bool-to-int64 cast, and single-output int64 sum
ABI in torch commit `08187d9e0fba026dc8217405802ab5381dc88d90`. It does not call
any CUDA APIs and does not change the recorded launch count. Unknown kernels
remain timing-only simulations. The default is off. This is not a general CUDA
interpreter and cannot establish fidelity for arbitrary data-dependent models.

Even with equal framework control flow, total Runtime counts need not match:
mocked cuBLAS/cuDNN implementations do not execute the real libraries' internal
Runtime launches. Compare full Runtime traces first, then independently identify
library-internal spans. Never manufacture launches to equalize totals.

The experiment retains the original complete checkpoint, two warmups and three
measured requests, identical engine arguments, and a Python profile callback that
only emits NVTX ranges around existing functions. Record the entire source-file
hash manifest, backend flags, library mappings, and raw per-thread API sequences.
