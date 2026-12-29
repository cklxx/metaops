# cuBLASLt host execution on a Zero-GPU node

Set `METAOPS_CUBLASLT_LIBRARY` to the absolute path of an installed, compatible NVIDIA cuBLASLt shared library. MetaOps forwards its supported cuBLASLt entry points, preserves the library's descriptors and opaque algorithms, and runs the library's CPU planning and dispatch code. The virtual driver records launches and skips GPU execution. Without this variable, the existing virtual planner remains the default.

```bash
METAOPS_CUBLASLT_LIBRARY=/opt/cuda/lib64/libcublasLt.so.12 \
METAOPS_CUDA_DEVICE_ATTRIBUTES=/path/to/attributes.txt \
METAOPS_CUDA_DEVICE_PROPERTIES=/path/to/properties.bin \
LD_PRELOAD=/path/to/libmetaops_cuda.so python workload.py
```

Use matching device snapshots, including the device name, and build against the CUDA headers used by the application. A device's SM count alone does not describe its selection behavior. Matrix layout, alignment, data type, epilogue, workspace budget, library version, and executable resource usage can all affect selection.

The backend reads register counts, static shared memory, and block limits from CUDA ELF images in the library's fatbinaries. It implements the required module, global symbol, occupancy, context, and Runtime export-table contracts. Compressed images require the corresponding system decompressor (`liblz4`, `libzstd`, or `libz`). It does not contain operation-shape exceptions or tables of vendor algorithm IDs. A cuBLAS handle also carries a real cuBLASLt handle, preserving CUDA's documented handle aliasing contract.

Runtime callbacks retain `cudaMemsetAsync` API entries even when their length is zero and no driver operation follows. Driver memory operations apply to virtual CPU-backed memory. Kernel launches retain their names, grid, block, and shared memory; no GPU arithmetic runs. Timing estimates remain simulated.

## Compatibility boundary

This is an opt-in experimental backend. The initial compatibility gate accepts cuBLASLt 12.6.4 (120604) and 13.1.1 (130101), x86-64 Linux, and SM 8.x device descriptions. CPU validation covers Ampere and Ada configurations. This is not physical-device execution or validation of numerical outputs and GPU timings.

The CUDA Runtime's private export tables are not a stable public ABI. They are isolated in `metaops_vendor_runtime.h`; the integrity hashing adaptation and its MIT notice are in `metaops_vendor_integrity.h` and `VENDOR-LICENSE.txt`. Future library versions require explicit ABI validation before extending the gate. Missing vendor symbols and unknown executed driver/export-table operations return errors instead of silently choosing the virtual planner. PTX JIT, cluster occupancy, GPU graphs, peer access, device-side execution, and context reset/destruction are outside this backend's supported contracts. Applications must not destroy modules while their functions are in use.

The optional backend forwards the cuBLASLt APIs exported by MetaOps. cuBLAS GEMM and cuDNN retain their existing virtual implementations. Consequently this mode does not imply that every library family or CUDA API is equivalent to native execution.

## CPU checks

`tests/test_cuda_vendor.py` exercises ELF/fatbinary resource loading, global symbol initialization and lifetime, driver entry-point ABI routing, unsupported-call errors, library forwarding, and cuBLAS/cuBLASLt handle aliasing. These tests use synthetic executable metadata and a tiny test library; they do not require NVIDIA binaries or a GPU. The normal regression suite also checks default-mode behavior.

For an installed compatible library, compare heuristic status, selected opaque configurations, complete launch sequences, and Runtime API entries across independent dimensions and device descriptions. A successful host dispatch is not a numerical correctness test because device code is intentionally skipped.
