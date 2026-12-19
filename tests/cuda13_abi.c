/* ABI regression probe: CUDA 13 headers, no CUDA runtime link or GPU required. */
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <cuda_runtime_api.h>
#include "metaops_cuda.h"

#if CUDART_VERSION < 13000 || CUDART_VERSION >= 14000
#error "CUDA 13 headers required"
#endif

int main(int argc, char **argv) {
    assert(argc == 2);
    void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }

    /* The old 1032-byte write corrupted 24 bytes after the CUDA 13.0 struct. */
    const char *prop_symbols[] = {"cudaGetDeviceProperties", "cudaGetDeviceProperties_v2"};
    for (size_t sym = 0; sym < 2; ++sym) {
        cudaError_t (*get_props)(struct cudaDeviceProp *, int) =
            dlvsym(lib, prop_symbols[sym], "libcudart.so.13");
        assert(get_props);
        for (int device = 0; device < 2; ++device) {
            struct {
                unsigned char before[128];
                struct cudaDeviceProp prop;
                unsigned char after[128];
            } guarded;
            memset(&guarded, 0xa5, sizeof(guarded));
            assert(get_props(&guarded.prop, device) == cudaSuccess);
            for (size_t i = 0; i < 128; ++i) {
                assert(guarded.before[i] == 0xa5 && guarded.after[i] == 0xa5);
            }
            assert(guarded.prop.major == 9 && guarded.prop.minor == 0);
            assert(guarded.prop.multiProcessorCount == 132);
            assert(guarded.prop.l2CacheSize == 50 * 1024 * 1024);
            assert(guarded.prop.totalGlobalMem == (size_t)141 * 1024 * 1024 * 1024);
            assert(guarded.prop.uuid.bytes[0] == 0x4d);
            assert(guarded.prop.uuid.bytes[1] == device);
        }
    }

    const char *versions[] = {"cudaRuntimeGetVersion", "cudaDriverGetVersion", "cuDriverGetVersion"};
    for (size_t i = 0; i < 3; ++i) {
        int (*get_version)(int *) = dlsym(lib, versions[i]);
        int version = 0;
        assert(get_version && get_version(&version) == 0 && version == 13000);
    }
    assert(dlvsym(lib, "cublasGemmEx", "libcublas.so.13"));
    assert(dlvsym(lib, "cublasLtMatmul", "libcublasLt.so.13"));
    assert(!dlvsym(lib, "cudaGetDeviceCount", "libcudart.so.12"));

    /* Compile the seven-argument capture query against the actual public ABI. */
    __typeof__(&cudaStreamGetCaptureInfo) capture_info =
        dlvsym(lib, "cudaStreamGetCaptureInfo", "libcudart.so.13");
    enum cudaStreamCaptureStatus status = cudaStreamCaptureStatusActive;
    unsigned long long id = 0;
    cudaGraph_t graph = (cudaGraph_t)1;
    const cudaGraphNode_t *deps = (const cudaGraphNode_t *)1;
    const cudaGraphEdgeData *edges = (const cudaGraphEdgeData *)1;
    size_t count = 99;
    assert(capture_info);
    assert(capture_info(NULL, &status, &id, &graph, &deps, &edges, &count) == cudaSuccess);
    assert(status == cudaStreamCaptureStatusNone);
    assert(!graph && !deps && !edges && count == 0);
    assert(capture_info(NULL, NULL, NULL, NULL, NULL, NULL, NULL) == cudaSuccess);

    /* Preserve the registered function address and count each launch exactly once. */
    int (*get_kernel)(void **, const void *) = dlvsym(lib, "__cudaGetKernel", "libcudart.so.13");
    int (*launch)(const void *, dim3, dim3, void **, size_t, cudaStream_t) =
        dlvsym(lib, "__cudaLaunchKernel", "libcudart.so.13");
    void (*get_stats)(MetaOpsCudaStats *) = dlsym(lib, "metaops_cuda_get_stats");
    void (*reset_stats)(void) = dlsym(lib, "metaops_cuda_reset_stats");
    assert(get_kernel && launch && get_stats && reset_stats);
    int marker = 0;
    void *kernel = NULL;
    assert(get_kernel(&kernel, &marker) == 0 && kernel == &marker);
    assert(get_kernel(NULL, &marker) == 1);
    assert(get_kernel(&kernel, NULL) == 1);
    reset_stats();
    dim3 grid = {2, 1, 1}, block = {32, 1, 1};
    assert(launch(kernel, grid, block, NULL, 0, NULL) == 0);
    MetaOpsCudaStats stats;
    get_stats(&stats);
    assert(stats.kernel_launches == 1 && stats.sim_kernel_us > 0);

    int (*get_table)(const void **, const void *) = dlsym(lib, "cuGetExportTable");
    unsigned char uuid[16] = {0};
    const void *table = (const void *)1;
    assert(get_table);
    assert(get_table(&table, uuid) == 801 && table == NULL);
    assert(get_table(NULL, uuid) == 1);
    printf("CUDA13_ABI_OK: cudaDeviceProp=%zu bytes, canaries intact\n", sizeof(struct cudaDeviceProp));
    return 0;
}
