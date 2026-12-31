/*
 * metaops_cuda.c — Pure-C LD_PRELOAD CUDA Driver/Runtime/cuBLAS/NCCL/cuFile/NVML interposer.
 *
 * Allows unmodified CUDA-built PyTorch, sgl_kernel, vLLM, FlashAttention, NCCL, and GPUDirect
 * Storage (cuFile/KvikIO/MFlashKV) binaries to execute on CPU-only nodes (or with 0 MiB real GPU
 * VRAM) while:
 *   1. Backing small allocations (<= 4 MiB) in real CPU RAM so H2D/D2H control metadata round-trips.
 *   2. Backing large allocations (> 4 MiB, up to 96+ GiB) with MAP_NORESERVE zero-RSS virtual memory.
 *   3. Skipping untouched zero-memset and streaming large D2H / cuFileWrite via a 16 MiB ring buffer.
 *   4. Computing accurate Roofline / Hockney / PCIe GPU timings in cublasLtMatmul, cublasGemmEx,
 *      ncclAllReduce/AllGather/ReduceScatter/AlltoAll, cuFileRead/Write, and cuLaunchKernel,
 *      directly reflected in cudaEventElapsedTime() and metaops_cuda_get_stats().
 *
 * Build:
 *   gcc -O2 -shared -fPIC -Wall -Wextra \
 *       -Wl,--version-script=metaops_cuda.map \
 *       metaops_cuda.c metaops_nvtx.c -o libmetaops_cuda.so -ldl -lrt -lpthread -lm
 */

#define _GNU_SOURCE
#include "metaops_cuda.h"
#include "metaops_async_engine.h"
#include "metaops_tcp_transport.h"
#include "metaops_api_trace.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <stddef.h>
#include <unistd.h>

#ifndef METAOPS_CUDA_VERSION
#  define METAOPS_CUDA_VERSION 12090
#endif

/* Bypass our public dlsym route when resolving implementation dependencies. */
static pthread_once_t g_dlsym_once = PTHREAD_ONCE_INIT;
static __attribute__((used)) void *(*g_real_dlsym)(void *, const char *);
static void init_real_dlsym(void) {
    g_real_dlsym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
#if defined(__aarch64__)
    if (!g_real_dlsym) g_real_dlsym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17");
#endif
    if (!g_real_dlsym) g_real_dlsym = dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
}
static void *metaops_real_dlsym(void *handle, const char *name) {
    pthread_once(&g_dlsym_once, init_real_dlsym);
    return g_real_dlsym ? g_real_dlsym(handle, name) : NULL;
}
/* --------------------------------------------------------------------------
 * Configuration & Hardware Profile
 * -------------------------------------------------------------------------- */

typedef struct HwSpec {
    const char *name;
    const char *device_name;
    int major;
    int minor;
    int num_sms;
    size_t total_mem_bytes;
    double hbm_bw_gbps;
    double peak_bf16_tflops;
    double peak_fp8_tflops;
    double peak_fp32_tflops;
    double nvlink_bw_gbps;
    double pcie_bw_gbps;
    int l2_cache_bytes;
} HwSpec;

static const HwSpec HW_V100 = {
    "v100", "Tesla V100-SXM2-32GB", 7, 0, 80,
    (size_t)32768 * 1024ULL * 1024ULL,
    900.0, 125.0, 125.0, 15.7, 300.0, 16.0, 6 * 1024 * 1024
};
static const HwSpec HW_H20 = {
    "h20", "NVIDIA H20", 9, 0, 78,
    (size_t)97871 * 1024ULL * 1024ULL,
    4000.0, 148.0, 296.0, 44.0, 450.0, 52.0, 60 * 1024 * 1024
};
static const HwSpec HW_H100 = {
    "h100", "NVIDIA H100 80GB HBM3", 9, 0, 132,
    (size_t)81920 * 1024ULL * 1024ULL,
    3350.0, 989.0, 1979.0, 67.0, 450.0, 52.0, 50 * 1024 * 1024
};
static const HwSpec HW_H200 = {
    "h200", "NVIDIA H200 SXM 141GB", 9, 0, 132,
    (size_t)144384 * 1024ULL * 1024ULL,
    4800.0, 989.0, 1979.0, 67.0, 450.0, 52.0, 50 * 1024 * 1024
};
static const HwSpec HW_B200 = {
    "b200", "NVIDIA B200 192GB", 10, 0, 160,
    (size_t)196608 * 1024ULL * 1024ULL,
    8000.0, 2250.0, 4500.0, 80.0, 900.0, 55.0, 96 * 1024 * 1024
};

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_state_mu = PTHREAD_MUTEX_INITIALIZER;
static HwSpec g_hw;
static int g_num_gpus = 8;
/* Model the printf FIFO limit per primary context without allocating a FIFO. */
static size_t *g_printf_fifo_limit;
static int g_vendor_lt;
static int g_vendor_blas, g_vendor_dnn, g_vendor_driver;
static size_t g_small_limit = 4ULL * 1024ULL * 1024ULL;
static size_t g_ctrl_copy_limit = 64ULL * 1024ULL * 1024ULL;
static size_t g_ring_bytes = 16ULL * 1024ULL * 1024ULL;
static unsigned char *g_ring_buf = NULL;
static int g_trace = 0;
static int g_control_kernels = 0;
static int g_strict_driver = 0;
static int g_paced = 0;
static double g_last_paced_sim_us = 0.0;
static double g_last_paced_wall_us = 0.0;
static MetaOpsCudaStats g_stats;
static unsigned char g_device_prop_snapshot[4096];
static size_t g_device_prop_snapshot_size;
static int g_device_attrs[256], g_device_attr_present[256];
static __thread int t_current_device = 0;
static __thread int t_context_detached = 0;
static __thread int t_last_error = 0;
static __thread int t_capture_mode = 0;

/* Thread-local ring of recent Hopper TMA descriptors (from cuTensorMapEncodeTiled) */
typedef struct TmaDescRecord {
    int dtype;
    uint32_t rank;
    uint64_t dims[5];
} TmaDescRecord;

#define TMA_RING_MAX 8
static __thread TmaDescRecord t_tma_ring[TMA_RING_MAX];
static __thread int t_tma_count = 0;

static double now_monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void maybe_pace_to_sim_clock(void) {
    if (!g_paced) return;
    pthread_mutex_lock(&g_state_mu);
    double now_wall = now_monotonic_us();
    double sim_delta = g_stats.sim_total_us - g_last_paced_sim_us;
    double wall_delta = (g_last_paced_wall_us > 0.0) ? (now_wall - g_last_paced_wall_us) : 0.0;
    g_last_paced_sim_us = g_stats.sim_total_us;
    double sleep_us = sim_delta - wall_delta;
    if (sleep_us > 50.0) {
        pthread_mutex_unlock(&g_state_mu);
        struct timespec req;
        req.tv_sec = (time_t)(sleep_us / 1e6);
        req.tv_nsec = (long)((sleep_us - (double)req.tv_sec * 1e6) * 1e3);
        nanosleep(&req, NULL);
        pthread_mutex_lock(&g_state_mu);
        g_last_paced_wall_us = now_monotonic_us();
    } else {
        g_last_paced_wall_us = now_wall;
    }
    pthread_mutex_unlock(&g_state_mu);
}

/* Whitebox per-API call counter & optional ordered event timeline */
#define API_COUNTER_SLOTS 256
#define API_TRACE_MAX 131072
typedef struct ApiCounterSlot {
    const char *name;
    uint64_t count;
} ApiCounterSlot;
typedef struct ApiTraceEntry {
    double t_us;
    const char *name;
} ApiTraceEntry;
static ApiCounterSlot g_api_counters[API_COUNTER_SLOTS];
static ApiTraceEntry *g_api_trace = NULL;
static size_t g_api_trace_len = 0;
static int g_api_trace_enabled = 0;
static double g_init_t0_us = 0.0;
static pthread_mutex_t g_api_mu = PTHREAD_MUTEX_INITIALIZER;

static void record_api_call(const char *name) {
    if (!name) return;
    pthread_mutex_lock(&g_api_mu);
    if (g_api_trace_enabled && g_api_trace && g_api_trace_len < API_TRACE_MAX) {
        double now = now_monotonic_us();
        g_api_trace[g_api_trace_len].t_us = (g_init_t0_us > 0.0) ? (now - g_init_t0_us) : 0.0;
        g_api_trace[g_api_trace_len].name = name;
        g_api_trace_len++;
    }
    for (int i = 0; i < API_COUNTER_SLOTS; ++i) {
        if (g_api_counters[i].name == name || (g_api_counters[i].name && strcmp(g_api_counters[i].name, name) == 0)) {
            g_api_counters[i].count++;
            pthread_mutex_unlock(&g_api_mu);
            return;
        }
        if (g_api_counters[i].name == NULL) {
            g_api_counters[i].name = name;
            g_api_counters[i].count = 1;
            pthread_mutex_unlock(&g_api_mu);
            return;
        }
    }
    pthread_mutex_unlock(&g_api_mu);
}

static void format_rank_path(char *out_path, size_t out_cap, const char *path_tpl, const char *rank_env) {
    size_t wi = 0;
    for (size_t ri = 0; path_tpl[ri] && wi + 32 < out_cap; ++ri) {
        if (path_tpl[ri] == '%' && path_tpl[ri + 1] == 'r') {
            wi += (size_t)snprintf(out_path + wi, out_cap - wi, "%s", rank_env);
            ri++;
        } else if (path_tpl[ri] == '%' && path_tpl[ri + 1] == 'p') {
            wi += (size_t)snprintf(out_path + wi, out_cap - wi, "%d", (int)getpid());
            ri++;
        } else {
            out_path[wi++] = path_tpl[ri];
        }
    }
    out_path[wi] = '\0';
}

__attribute__((destructor))
static void metaops_dump_api_log(void) {
    const char *path_tpl = getenv("METAOPS_CUDA_API_LOG");
    const char *trace_tpl = getenv("METAOPS_CUDA_TRACE_LOG");
    if ((!path_tpl || path_tpl[0] == '\0') && (!trace_tpl || trace_tpl[0] == '\0')) return;
    if (g_stats.virtual_alloc_calls == 0 && g_stats.kernel_launches == 0 &&
        g_stats.nccl_collectives == 0 && g_stats.cufile_reads == 0 && g_stats.cufile_writes == 0) {
        return; /* Skip parent launcher processes (e.g. torchrun) that did no GPU work */
    }
    const char *rank_env = getenv("RANK");
    if (!rank_env) rank_env = getenv("LOCAL_RANK");
    if (!rank_env) rank_env = "0";
    if (path_tpl && path_tpl[0] != '\0') {
        char out_path[1024];
        format_rank_path(out_path, sizeof(out_path), path_tpl, rank_env);
        FILE *fp = fopen(out_path, "w");
        if (fp) {
            fprintf(fp, "{\n  \"pid\": %d,\n  \"rank\": \"%s\",\n  \"stats\": {\n", (int)getpid(), rank_env);
            fprintf(fp, "    \"kernel_launches\": %llu,\n", (unsigned long long)g_stats.kernel_launches);
            fprintf(fp, "    \"cublas_gemms\": %llu,\n", (unsigned long long)g_stats.cublas_gemms);
            fprintf(fp, "    \"nccl_collectives\": %llu,\n", (unsigned long long)g_stats.nccl_collectives);
            fprintf(fp, "    \"cufile_reads\": %llu,\n", (unsigned long long)g_stats.cufile_reads);
            fprintf(fp, "    \"cufile_writes\": %llu,\n", (unsigned long long)g_stats.cufile_writes);
            fprintf(fp, "    \"virtual_alloc_calls\": %llu,\n", (unsigned long long)g_stats.virtual_alloc_calls);
            fprintf(fp, "    \"virtual_peak_bytes\": %llu,\n", (unsigned long long)g_stats.virtual_peak_bytes);
            fprintf(fp, "    \"h2d_bytes\": %llu,\n", (unsigned long long)g_stats.h2d_bytes);
            fprintf(fp, "    \"d2h_bytes\": %llu,\n", (unsigned long long)g_stats.d2h_bytes);
            fprintf(fp, "    \"sim_gemm_us\": %.3f,\n", g_stats.sim_gemm_us);
            fprintf(fp, "    \"sim_kernel_us\": %.3f,\n", g_stats.sim_kernel_us);
            fprintf(fp, "    \"sim_nccl_us\": %.3f,\n", g_stats.sim_nccl_us);
            fprintf(fp, "    \"sim_cufile_us\": %.3f,\n", g_stats.sim_cufile_us);
            fprintf(fp, "    \"sim_total_us\": %.3f\n  },\n  \"api_counts\": {\n", g_stats.sim_total_us);
            int first = 1;
            for (int i = 0; i < API_COUNTER_SLOTS; ++i) {
                if (!g_api_counters[i].name) break;
                fprintf(fp, "%s    \"%s\": %llu", first ? "" : ",\n", g_api_counters[i].name, (unsigned long long)g_api_counters[i].count);
                first = 0;
            }
            fprintf(fp, "\n  }\n}\n");
            fclose(fp);
        }
    }
    if (trace_tpl && trace_tpl[0] != '\0' && g_api_trace && g_api_trace_len > 0) {
        char trace_path[1024];
        format_rank_path(trace_path, sizeof(trace_path), trace_tpl, rank_env);
        FILE *tfp = fopen(trace_path, "w");
        if (tfp) {
            for (size_t i = 0; i < g_api_trace_len; ++i) {
                fprintf(tfp, "{\"t_us\":%.1f,\"api\":\"%s\"}\n", g_api_trace[i].t_us, g_api_trace[i].name);
            }
            fclose(tfp);
        }
    }
}

static void init_interposer(void) {
    const char *vendor = getenv("METAOPS_CUBLASLT_LIBRARY");
    g_vendor_lt = vendor && *vendor;
    const char *blas = getenv("METAOPS_CUBLAS_LIBRARY");
    const char *dnn = getenv("METAOPS_CUDNN_LIBRARY");
    g_vendor_blas = blas && *blas;
    if (g_vendor_blas) g_vendor_lt = 1; /* cuBLAS owns an aliasable cuBLASLt handle. */
    g_vendor_dnn = dnn && *dnn;
    g_vendor_driver = g_vendor_lt || g_vendor_blas || g_vendor_dnn;
    g_hw = HW_H20;
    const char *prof = getenv("METAOPS_CUDA_PROFILE");
    if (prof) {
        if (strcasecmp(prof, "v100") == 0) g_hw = HW_V100;
        else if (strcasecmp(prof, "h100") == 0) g_hw = HW_H100;
        else if (strcasecmp(prof, "h200") == 0) g_hw = HW_H200;
        else if (strcasecmp(prof, "b200") == 0) g_hw = HW_B200;
    }
    const char *snapshot = getenv("METAOPS_CUDA_DEVICE_PROPERTIES");
    if (snapshot && *snapshot) {
        FILE *fp = fopen(snapshot, "rb");
        if (fp) {
            g_device_prop_snapshot_size = fread(g_device_prop_snapshot, 1,
                                               sizeof(g_device_prop_snapshot), fp);
            fclose(fp);
            if (g_device_prop_snapshot_size >= 256 &&
                memchr(g_device_prop_snapshot, 0, 256))
                g_hw.device_name = (const char *)g_device_prop_snapshot;
        }
    }
    const char *attributes = getenv("METAOPS_CUDA_DEVICE_ATTRIBUTES");
    if (attributes && *attributes) {
        FILE *fp = fopen(attributes, "r");
        if (fp) {
            int attr, value;
            while (fscanf(fp, "%d %d", &attr, &value) == 2) {
                if (attr > 0 && attr < 256) {
                    g_device_attrs[attr] = value;
                    g_device_attr_present[attr] = 1;
                }
            }
            fclose(fp);
        }
        if (g_device_attr_present[75]) g_hw.major = g_device_attrs[75];
        if (g_device_attr_present[76]) g_hw.minor = g_device_attrs[76];
        if (g_device_attr_present[16]) g_hw.num_sms = g_device_attrs[16];
        if (g_device_attr_present[38]) g_hw.l2_cache_bytes = g_device_attrs[38];
    }
    const char *memory = getenv("METAOPS_CUDA_DEVICE_TOTAL_MEMORY");
    if (memory && *memory) g_hw.total_mem_bytes = strtoull(memory, NULL, 10);
    const char *ngpu = getenv("METAOPS_CUDA_NUM_GPUS");
    if (metaops_tcp_enabled() && getenv("METAOPS_VISIBLE_GPUS")) ngpu = getenv("METAOPS_VISIBLE_GPUS");
    if (ngpu && atoi(ngpu) > 0) g_num_gpus = atoi(ngpu);
    g_printf_fifo_limit = calloc((size_t)g_num_gpus, sizeof(*g_printf_fifo_limit));
    const char *slim = getenv("METAOPS_CUDA_SMALL_BACK_LIMIT");
    if (slim && atol(slim) >= 0) g_small_limit = (size_t)atol(slim);
    const char *clim = getenv("METAOPS_CUDA_CTRL_COPY_LIMIT");
    if (clim && atol(clim) >= 0) g_ctrl_copy_limit = (size_t)atol(clim);
    const char *rmib = getenv("METAOPS_CUDA_RING_MIB");
    if (rmib && atoi(rmib) > 0) g_ring_bytes = (size_t)atoi(rmib) * 1024ULL * 1024ULL;
    const char *control = getenv("METAOPS_CUDA_CONTROL_KERNELS");
    g_control_kernels = control && strcmp(control, "1") == 0;
    const char *strict = getenv("METAOPS_CUDA_STRICT_DRIVER");
    g_strict_driver = strict && strcmp(strict, "1") == 0;
    const char *tr = getenv("METAOPS_CUDA_TRACE");
    if (tr && atoi(tr) != 0) g_trace = 1;
    const char *paced = getenv("METAOPS_CUDA_PACED");
    if (!metaops_tcp_enabled() && paced && atoi(paced) != 0) g_paced = 1;
    g_last_paced_sim_us = 0.0;
    g_last_paced_wall_us = 0.0;
    g_init_t0_us = now_monotonic_us();
    const char *trace_tpl = getenv("METAOPS_CUDA_TRACE_LOG");
    if (trace_tpl && trace_tpl[0] != '\0') {
        g_api_trace = (ApiTraceEntry *)calloc(API_TRACE_MAX, sizeof(ApiTraceEntry));
        if (g_api_trace) g_api_trace_enabled = 1;
    }

    g_ring_buf = (unsigned char *)calloc(1, g_ring_bytes > 0 ? g_ring_bytes : 4096);
    memset(&g_stats, 0, sizeof(g_stats));
}

static inline void ensure_init(void) {
    pthread_once(&g_init_once, init_interposer);
}

/* --------------------------------------------------------------------------
 * Hybrid Virtual VRAM Allocator (Small -> real RAM; Large -> zero-RSS mmap)
 * -------------------------------------------------------------------------- */

enum { UNKNOWN, REAL, FILL, VIRTUAL, CONTROL, TENSOR };
typedef struct {
    size_t begin, end;
    int valid, role;
    unsigned char byte;
} Span;

typedef struct VAlloc {
    Span *spans;
    size_t used, cap;
    void *ptr;
    size_t size;
    size_t requested; /* Exclude allocator padding from library workspace checks. */
    int is_large;
    int has_real_data;
    unsigned sync_memops;
    int is_host;
    int device;
    struct VAlloc *next;
} VAlloc;

#define ALLOC_BUCKETS 4096
static VAlloc *g_alloc_buckets[ALLOC_BUCKETS];

static inline size_t ptr_hash(const void *p) {
    uintptr_t v = (uintptr_t)p;
    v ^= v >> 16;
    v *= 0x45d9f3bU;
    v ^= v >> 16;
    return (size_t)(v & (ALLOC_BUCKETS - 1));
}

static void record_alloc_locked(void *ptr, size_t size, size_t requested, int is_large, int is_host, int dev) {
    VAlloc *node = (VAlloc *)malloc(sizeof(VAlloc));
    if (!node) return;
    node->spans = NULL;
    node->used = node->cap = 0;
    node->ptr = ptr;
    node->size = size;
    node->requested = requested;
    node->is_large = is_large;
    node->sync_memops = 0;
    node->has_real_data = is_large ? 0 : 1;
    node->is_host = is_host;
    node->device = dev;
    size_t h = ptr_hash(ptr);
    node->next = g_alloc_buckets[h];
    g_alloc_buckets[h] = node;

    if (!is_host) {
        g_stats.virtual_alloc_calls++;
        g_stats.virtual_alloc_bytes += size;
        g_stats.virtual_live_bytes += size;
        if (g_stats.virtual_live_bytes > g_stats.virtual_peak_bytes) {
            g_stats.virtual_peak_bytes = g_stats.virtual_live_bytes;
        }
        if (!is_large) {
            g_stats.small_backed_bytes += size;
        }
    }
}

static VAlloc *find_alloc_containing_locked(const void *addr) {
    uintptr_t a = (uintptr_t)addr;
    /* Fast exact-match check first */
    size_t h = ptr_hash(addr);
    for (VAlloc *cur = g_alloc_buckets[h]; cur; cur = cur->next) {
        if (cur->ptr == addr) return cur;
    }
    /* Range check for interior tensor pointers inside a CUDACachingAllocator block */
    for (size_t i = 0; i < ALLOC_BUCKETS; ++i) {
        for (VAlloc *cur = g_alloc_buckets[i]; cur; cur = cur->next) {
            uintptr_t base = (uintptr_t)cur->ptr;
            if (a >= base && a < base + cur->size) return cur;
        }
    }
    return NULL;
}

static void *vmem_alloc(size_t size, int is_host) {
    ensure_init();
    if (size > SIZE_MAX - 511) return NULL;
    const size_t requested = size;
    if (size == 0) size = 16;
    size_t aligned = (size + 511ULL) & ~511ULL;
    int is_large = (!is_host && aligned > g_small_limit);
    void *ptr = NULL;
    if (is_large) {
        ptr = mmap(NULL, aligned, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (ptr == MAP_FAILED) ptr = NULL;
    } else {
        if (posix_memalign(&ptr, 512, aligned) != 0) ptr = NULL;
        else memset(ptr, 0, aligned);
    }
    if (!ptr) return NULL;

    pthread_mutex_lock(&g_state_mu);
    record_alloc_locked(ptr, aligned, requested, is_large, is_host, t_current_device);
    pthread_mutex_unlock(&g_state_mu);
    return ptr;
}

static void vmem_free(void *ptr) {
    if (!ptr) return;
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    size_t h = ptr_hash(ptr);
    VAlloc **pp = &g_alloc_buckets[h];
    VAlloc *found = NULL;
    while (*pp) {
        if ((*pp)->ptr == ptr) {
            found = *pp;
            *pp = found->next;
            break;
        }
        pp = &(*pp)->next;
    }
    if (found) {
        if (!found->is_host) {
            if (g_stats.virtual_live_bytes >= found->size)
                g_stats.virtual_live_bytes -= found->size;
            else
                g_stats.virtual_live_bytes = 0;
        }
    }
    pthread_mutex_unlock(&g_state_mu);

    if (found) {
        if (found->is_large) munmap(found->ptr, found->size);
        else free(found->ptr);
        free(found->spans);
        free(found);
    }
}

/* --------------------------------------------------------------------------
 * Roofline / Hockney / PCIe Timing Helpers
 * -------------------------------------------------------------------------- */

static double estimate_gemm_us(int64_t m, int64_t n, int64_t k, int64_t batch, int elem_bytes, int is_fp8) {
    if (m <= 0 || n <= 0 || k <= 0) return 8.0;
    if (batch <= 0) batch = 1;
    double flops = 2.0 * (double)batch * (double)m * (double)n * (double)k;
    double bytes = (double)batch * ((double)m * k + (double)k * n + (double)m * n) * (double)(elem_bytes > 0 ? elem_bytes : 2);
    double peak_tf = is_fp8 ? g_hw.peak_fp8_tflops : (elem_bytes >= 4 ? g_hw.peak_fp32_tflops : g_hw.peak_bf16_tflops);
    double wave = 0.45 + 0.55 * (1.0 - exp(-(double)(m * batch) / 64.0));
    double eff_c = (is_fp8 ? 0.85 : 0.87) * wave;
    double eff_m = 0.73;
    double t_c = flops / (peak_tf * 1e6 * eff_c);
    double t_m = bytes / (g_hw.hbm_bw_gbps * 1e3 * eff_m);
    double p = 4.0;
    double kern = pow(pow(t_c, p) + pow(t_m, p), 1.0 / p);
    return 9.5 + kern;
}

static double estimate_nccl_us(size_t bytes, int nranks, int is_allreduce) {
    if (nranks <= 1) return 1.0;
    double p = (double)nranks;
    double alpha = 8.0 + 1.5 * log2(p);
    double factor = is_allreduce ? (2.0 * (p - 1.0) / p) : ((p - 1.0) / p);
    double bw_b_per_us = g_hw.nvlink_bw_gbps * 0.82 * 1e3;
    return alpha + (factor * (double)bytes) / bw_b_per_us;
}

static double estimate_pcie_us(size_t bytes) {
    double bw_b_per_us = g_hw.pcie_bw_gbps * 1e3;
    return 4.5 + ((double)bytes) / bw_b_per_us;
}

/* --------------------------------------------------------------------------
 * Public MetaOps Telemetry C API
 * -------------------------------------------------------------------------- */

void metaops_cuda_get_stats(MetaOpsCudaStats *out) {
    ensure_init();
    if (!out) return;
    pthread_mutex_lock(&g_state_mu);
    *out = g_stats;
    pthread_mutex_unlock(&g_state_mu);
}

void metaops_cuda_reset_stats(void) {
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    size_t live = g_stats.virtual_live_bytes;
    memset(&g_stats, 0, sizeof(g_stats));
    g_stats.virtual_live_bytes = live;
    g_stats.virtual_peak_bytes = live;
    g_last_paced_sim_us = 0.0;
    g_last_paced_wall_us = 0.0;
    pthread_mutex_unlock(&g_state_mu);
}

double metaops_cuda_get_sim_us(void) {
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    double v = g_stats.sim_total_us;
    pthread_mutex_unlock(&g_state_mu);
    return v;
}

/* --------------------------------------------------------------------------
 * CUDA Runtime API (libcudart.so.12)
 * -------------------------------------------------------------------------- */

typedef int cudaError_t;
typedef void *cudaStream_t;
typedef struct MetaCudaEvent {
    MetaOpsEvent async;
    double recorded_us;
    unsigned int flags;
} MetaCudaEvent;
typedef MetaCudaEvent *cudaEvent_t;

typedef struct dim3 {
    unsigned int x, y, z;
} dim3;

/* A common registry lets Runtime and Driver event/stream handles interoperate.
 * Validate membership before dereferencing caller-provided or destroyed handles. */
typedef struct MetaAsyncResource {
    void *handle;
    int event;
    unsigned flags;
    int priority;
    struct MetaAsyncResource *next;
} MetaAsyncResource;
static MetaAsyncResource *g_async_resources;
static pthread_mutex_t g_async_mu = PTHREAD_MUTEX_INITIALIZER;
static MetaAsyncResource *async_find_locked(void *handle, int event) {
    for (MetaAsyncResource *r = g_async_resources; r; r = r->next)
        if (r->handle == handle && r->event == event) return r;
    return NULL;
}
static int async_stream_valid_locked(void *stream) {
    return (uintptr_t)stream <= 2 || async_find_locked(stream, 0) != NULL;
}
static int async_create(void **out, int event, unsigned flags, int priority) {
    if (!out || (flags & ~(event ? 7u : 1u)) ||
        (event && (flags & 4u) && !(flags & 2u))) return 1;
    *out = NULL;
    MetaAsyncResource *r = calloc(1, sizeof(*r));
    if (!r) return 2;
    r->handle = calloc(1, event ? sizeof(MetaCudaEvent) : 8);
    if (!r->handle) { free(r); return 2; }
    r->event = event; r->flags = flags; r->priority = priority;
    if (event) ((MetaCudaEvent *)r->handle)->flags = flags;
    pthread_mutex_lock(&g_async_mu);
    r->next = g_async_resources; g_async_resources = r;
    pthread_mutex_unlock(&g_async_mu);
    if (event && metaops_tcp_enabled()) metaops_event_add(r->handle);
    *out = r->handle;
    return 0;
}
static int async_destroy(void *handle, int event) {
    pthread_mutex_lock(&g_async_mu);
    MetaAsyncResource **p = &g_async_resources;
    while (*p && ((*p)->handle != handle || (*p)->event != event)) p = &(*p)->next;
    MetaAsyncResource *r = *p;
    if (r) *p = r->next;
    pthread_mutex_unlock(&g_async_mu);
    if (!r) return 400;
    if (!metaops_tcp_enabled()) free(r->handle);
    else if (event) metaops_event_drop(handle);
    else metaops_stream_drop(handle);
    free(r);
    return 0;
}
static int async_validate(void *handle, int event) {
    pthread_mutex_lock(&g_async_mu);
    int valid = event ? async_find_locked(handle, 1) != NULL : async_stream_valid_locked(handle);
    pthread_mutex_unlock(&g_async_mu);
    return valid ? 0 : 400;
}

static void fill_cuda_device_prop(void *prop_raw, int device) {
#ifdef METAOPS_CUDA_DEVICE_PROP_SIZE
    /* Snapshot must have been captured with the same Runtime ABI as this build. */
    if (g_device_prop_snapshot_size >= METAOPS_CUDA_DEVICE_PROP_SIZE) {
        memcpy(prop_raw, g_device_prop_snapshot, METAOPS_CUDA_DEVICE_PROP_SIZE);
        return;
    }
    extern void metaops_fill_typed_device_properties(void *, const char *, int,
                                                     int, int, size_t, int, int);
    metaops_fill_typed_device_properties(prop_raw, g_hw.device_name, g_hw.major,
                                        g_hw.minor, g_hw.num_sms,
                                        g_hw.total_mem_bytes, g_hw.l2_cache_bytes, device);
    return;
#endif
    /* Exact CUDA 12.x struct cudaDeviceProp layout (1032 bytes, verified on CUDA 12.9) */
    unsigned char *b = (unsigned char *)prop_raw;
    memset(b, 0, 1032);
    snprintf((char *)(b + 0), 256, "%s", g_hw.device_name);
    b[256] = (unsigned char)(0x4D); /* deterministic non-zero UUID */
    b[257] = (unsigned char)(device & 0xFF);
    *(size_t *)(b + 288) = g_hw.total_mem_bytes;
    *(size_t *)(b + 296) = 49152;        /* sharedMemPerBlock */
    *(int *)(b + 304) = 65536;           /* regsPerBlock */
    *(int *)(b + 308) = 32;              /* warpSize */
    *(int *)(b + 320) = 1024;            /* maxThreadsPerBlock */
    ((int *)(b + 324))[0] = 1024; ((int *)(b + 324))[1] = 1024; ((int *)(b + 324))[2] = 64;
    ((int *)(b + 336))[0] = 2147483647; ((int *)(b + 336))[1] = 65535; ((int *)(b + 336))[2] = 65535;
    *(int *)(b + 360) = g_hw.major;
    *(int *)(b + 364) = g_hw.minor;
    *(int *)(b + 388) = g_hw.num_sms;
    *(int *)(b + 396) = 0;               /* integrated */
    *(int *)(b + 400) = 1;               /* canMapHostMemory */
    *(int *)(b + 404) = 0;               /* computeMode = Default */
    *(int *)(b + 576) = 1;               /* concurrentKernels */
    *(int *)(b + 584) = device;          /* pciBusID */
    *(int *)(b + 588) = 0;               /* pciDeviceID */
    *(int *)(b + 592) = 0;               /* pciDomainID */
    *(int *)(b + 600) = 5;               /* asyncEngineCount */
    *(int *)(b + 604) = 1;               /* unifiedAddressing */
    *(int *)(b + 612) = 6144;            /* memoryBusWidth */
    *(int *)(b + 616) = g_hw.l2_cache_bytes;
    *(int *)(b + 624) = 2048;            /* maxThreadsPerMultiProcessor */
    *(size_t *)(b + 640) = 233472;       /* sharedMemPerMultiprocessor */
    *(int *)(b + 648) = 65536;           /* regsPerMultiprocessor */
    *(int *)(b + 652) = 1;               /* managedMemory */
    *(size_t *)(b + 696) = 232448;       /* sharedMemPerBlockOptin */
    *(int *)(b + 712) = 32;              /* maxBlocksPerMultiProcessor */
    *(size_t *)(b + 720) = 1024;         /* reservedSharedMemPerBlock */
    *(int *)(b + 744) = 1;               /* memoryPoolsSupported */
}

static int query_device_attr(int attr, int device) {
    (void)device;
    if (attr > 0 && attr < 256 && g_device_attr_present[attr]) return g_device_attrs[attr];
    switch (attr) {
        case 1: return 1024;                 /* MaxThreadsPerBlock */
        case 2: return 1024;                 /* MaxBlockDimX */
        case 3: return 1024;                 /* MaxBlockDimY */
        case 4: return 64;                   /* MaxBlockDimZ */
        case 5: return 2147483647;           /* MaxGridDimX */
        case 6: return 65535;                /* MaxGridDimY */
        case 7: return 65535;                /* MaxGridDimZ */
        case 8: return 49152;                /* MaxSharedMemoryPerBlock */
        case 10: return 32;                  /* WarpSize */
        case 12: return 65536;               /* MaxRegistersPerBlock */
        case 13: return 1980000;             /* ClockRate kHz */
        case 16: return g_hw.num_sms;        /* MultiProcessorCount */
        case 31: return 1;                   /* ConcurrentKernels */
        case 34: return device;              /* PciBusId */
        case 35: return 0;                   /* PciDeviceId */
        case 36: return 2619000;             /* MemoryClockRate */
        case 37: return 6144;                /* GlobalMemoryBusWidth */
        case 38: return g_hw.l2_cache_bytes; /* L2CacheSize */
        case 39: return 2048;                /* MaxThreadsPerMultiProcessor */
        case 41: return 1;                   /* UnifiedAddressing */
        case 50: return 0;                   /* PciDomainId */
        case 75: return g_hw.major;          /* ComputeCapabilityMajor */
        case 76: return g_hw.minor;          /* ComputeCapabilityMinor */
        case 81: return 233472;              /* MaxSharedMemoryPerMultiprocessor */
        case 82: return 65536;               /* MaxRegistersPerMultiprocessor */
        case 83: return 1;                   /* ManagedMemory */
        case 95: return 1;                   /* CooperativeLaunch */
        case 97: return 232448;              /* MaxSharedMemoryPerBlockOptin */
        case 106: return 32;                 /* MaxBlocksPerMultiprocessor */
        case 111: return 1024;               /* ReservedSharedMemoryPerBlock */
        case 112: return 1;                  /* SparseCudaArraySupported */
        case 115: return 1;                  /* MemoryPoolsSupported */
        case 118: return 100;                /* GPUDirectRDMAWritesOrdering */
        case 120: return 1;                  /* ClusterLaunch */
        default: return 1;
    }
}

METAOPS_API(cudaError_t, cudaGetDeviceCount, 2,
    (int *count), (count)) {
    record_api_call("cudaGetDeviceCount");
    ensure_init();
    if (count) *count = g_num_gpus;
    return 0;
}

METAOPS_API(cudaError_t, cudaSetDevice, 2,
    (int device), (device)) {
    record_api_call("cudaSetDevice");
    ensure_init();
    if (device < 0 || device >= g_num_gpus) return 101;
    t_current_device = device;
    t_context_detached = 0;
    return 0;
}

METAOPS_API(cudaError_t, cudaGetDevice, 2,
    (int *device), (device)) {
    record_api_call("cudaGetDevice");
    ensure_init();
    if (device) *device = t_current_device;
    return 0;
}

METAOPS_API(cudaError_t, cudaGetDeviceProperties, 2,
    (void *prop, int device), (prop, device)) {
    ensure_init();
    if (prop) fill_cuda_device_prop(prop, device);
    return 0;
}

METAOPS_API(cudaError_t, cudaGetDeviceProperties_v2, 2,
    (void *prop, int device), (prop, device)) {
    return metaops_impl_cudaGetDeviceProperties(prop, device);
}

METAOPS_API(cudaError_t, cudaDeviceGetAttribute, 2,
    (int *value, int attr, int device), (value, attr, device)) {
    ensure_init();
    if (value) *value = query_device_attr(attr, device);
    return 0;
}

METAOPS_API(cudaError_t, cudaDeviceGetPCIBusId, 2,
    (char *pciBusId, int len, int device), (pciBusId, len, device)) {
    ensure_init();
    if (pciBusId && len > 0) snprintf(pciBusId, (size_t)len, "0000:%02x:00.0", device & 0xFF);
    return 0;
}

METAOPS_API(cudaError_t, cudaDeviceCanAccessPeer, 2,
    (int *canAccessPeer, int device, int peerDevice), (canAccessPeer, device, peerDevice)) {
    (void)device; (void)peerDevice;
    if (canAccessPeer) *canAccessPeer = 1;
    return 0;
}

METAOPS_API(cudaError_t, cudaDeviceEnablePeerAccess, 2,
    (int peerDevice, unsigned int flags), (peerDevice, flags)) {
    (void)peerDevice; (void)flags;
    return 0;
}

METAOPS_API(cudaError_t, cudaDeviceGetStreamPriorityRange, 2,
    (int *leastPriority, int *greatestPriority), (leastPriority, greatestPriority)) {
    if (leastPriority) *leastPriority = 0;
    if (greatestPriority) *greatestPriority = -5;
    return 0;
}

METAOPS_API(cudaError_t, cudaDeviceGetDefaultMemPool, 2,
    (void **memPool, int device), (memPool, device)) {
    if (memPool) *memPool = (void *)(uintptr_t)(0x1000 + (device & 0xFF));
    return 0;
}

METAOPS_API(cudaError_t, cudaDeviceSynchronize, 2,
    (void), ()) {
    record_api_call("cudaDeviceSynchronize");
    ensure_init();
    if (metaops_tcp_enabled()) return metaops_device_sync();
    maybe_pace_to_sim_clock();
    return 0;
}
METAOPS_API(cudaError_t, cudaDriverGetVersion, 2,
    (int *v), (v)) { if (v) *v = METAOPS_CUDA_VERSION; return 0; }
METAOPS_API(cudaError_t, cudaRuntimeGetVersion, 2,
    (int *v), (v)) { if (v) *v = METAOPS_CUDA_VERSION; return 0; }
METAOPS_API(cudaError_t, cudaGetLastError, 2,
    (void), ()) { int e = t_last_error; t_last_error = 0; return e; }
METAOPS_API(cudaError_t, cudaPeekAtLastError, 2,
    (void), ()) { return t_last_error; }
METAOPS_API_STRING(cudaGetErrorName, 2,
    (cudaError_t e), (e)) { return e == 0 ? "cudaSuccess" : "cudaErrorUnknown"; }
METAOPS_API_STRING(cudaGetErrorString, 2,
    (cudaError_t e), (e)) { return e == 0 ? "no error" : "mock cuda error"; }

/* Memory */
METAOPS_API(cudaError_t, cudaMalloc, 2,
    (void **devPtr, size_t size), (devPtr, size)) {
    record_api_call("cudaMalloc");
    if (!devPtr) return 1;
    *devPtr = vmem_alloc(size, 0);
    return *devPtr ? 0 : 2;
}

METAOPS_API(cudaError_t, cudaMallocAsync, 2,
    (void **devPtr, size_t size, cudaStream_t hStream), (devPtr, size, hStream)) {
    record_api_call("cudaMallocAsync");
    (void)hStream;
    return metaops_impl_cudaMalloc(devPtr, size);
}

METAOPS_API(cudaError_t, cudaFree, 2,
    (void *devPtr), (devPtr)) {
    record_api_call("cudaFree");
    if (devPtr && metaops_tcp_enabled() && metaops_device_sync()) return 999;
    vmem_free(devPtr);
    return 0;
}
METAOPS_API(cudaError_t, cudaFreeAsync, 2,
    (void *devPtr, cudaStream_t hStream), (devPtr, hStream)) {
    if (metaops_tcp_enabled()) return metaops_free_async(hStream, devPtr);
    vmem_free(devPtr);
    return 0;
}

METAOPS_API(cudaError_t, cudaHostAlloc, 2,
    (void **pHost, size_t size, unsigned int flags), (pHost, size, flags)) {
    (void)flags;
    if (!pHost) return 1;
    *pHost = vmem_alloc(size, 1);
    return *pHost ? 0 : 2;
}

METAOPS_API(cudaError_t, cudaMallocHost, 2,
    (void **ptr, size_t size), (ptr, size)) { return metaops_impl_cudaHostAlloc(ptr, size, 0); }
METAOPS_API(cudaError_t, cudaFreeHost, 2,
    (void *ptr), (ptr)) { vmem_free(ptr); return 0; }

/* Only live host allocations tracked by the shim have a simulated UVA alias. */
static int has_host_alias(const void *ptr) {
    pthread_mutex_lock(&g_state_mu);
    VAlloc *allocation = find_alloc_containing_locked(ptr);
    int valid = allocation && allocation->is_host;
    pthread_mutex_unlock(&g_state_mu);
    return valid;
}

METAOPS_API(cudaError_t, cudaHostGetDevicePointer, 2,
    (void **device, void *host, unsigned int flags), (device, host, flags)) {
    record_api_call("cudaHostGetDevicePointer");
    if (!device || !host || flags != 0) return 1;
    *device = NULL;
    ensure_init();
    if (!has_host_alias(host)) return 1;
    *device = host;
    return 0;
}

METAOPS_API(cudaError_t, cudaHostRegister, 2,
    (void *ptr, size_t size, unsigned int flags), (ptr, size, flags)) { (void)ptr; (void)size; (void)flags; return 0; }
METAOPS_API(cudaError_t, cudaHostUnregister, 2,
    (void *ptr), (ptr)) { (void)ptr; return 0; }

METAOPS_API(cudaError_t, cudaMemGetInfo, 2,
    (size_t *free_mem, size_t *total_mem), (free_mem, total_mem)) {
    record_api_call("cudaMemGetInfo");
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    size_t live = g_stats.virtual_live_bytes;
    pthread_mutex_unlock(&g_state_mu);
    if (total_mem) *total_mem = g_hw.total_mem_bytes;
    if (free_mem) *free_mem = (live < g_hw.total_mem_bytes) ? (g_hw.total_mem_bytes - live) : (1024ULL * 1024ULL * 1024ULL);
    return 0;
}

static void mark_alloc_has_real_data(const void *ptr) {
    if (!ptr) return;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked(ptr);
    if (a) a->has_real_data = 1;
    pthread_mutex_unlock(&g_state_mu);
}

static inline int looks_like_pickle_blob(const void *src, size_t count) {
    if (!src || count < 2) return 0;
    const unsigned char *b = (const unsigned char *)src;
    return (b[0] == 0x80 && b[1] >= 2 && b[1] <= 5);
}

static void smart_memcpy(void *dst, const void *src, size_t count, int kind) {
    if (!dst || !src || count == 0) return;
    ensure_init();
    int src_large = 0, dst_large = 0;
    int src_has_real = 1;
    int h2d_needs_copy = 1;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *sa = find_alloc_containing_locked(src);
    VAlloc *da = find_alloc_containing_locked(dst);
    src_large = (sa && sa->is_large);
    dst_large = (da && da->is_large);
    src_has_real = (!sa || !sa->is_large || sa->has_real_data);
    if (kind == 4) { /* cudaMemcpyDefault: infer direction from pointer ownership */
        int src_dev = (sa && !sa->is_host);
        int dst_dev = (da && !da->is_host);
        if (!src_dev && dst_dev) kind = 1;
        else if (src_dev && !dst_dev) kind = 2;
        else if (src_dev && dst_dev) kind = 3;
        else kind = 0;
    }
    if (kind == 1) {
        g_stats.h2d_bytes += count;
        if (count >= 4096) g_stats.sim_total_us += estimate_pcie_us(count);
        if (dst_large && count > g_small_limit) {
            h2d_needs_copy = (count <= g_ctrl_copy_limit) && looks_like_pickle_blob(src, count);
        }
        if (da && h2d_needs_copy) da->has_real_data = 1;
    } else if (kind == 2) {
        g_stats.d2h_bytes += count;
        if (count >= 4096) g_stats.sim_total_us += estimate_pcie_us(count);
    } else if (kind == 3) {
        g_stats.d2d_bytes += count;
        if (da && src_has_real && count <= g_ctrl_copy_limit) da->has_real_data = 1;
    }
    pthread_mutex_unlock(&g_state_mu);

    /* Decoupled zero-RSS + zero-page-fault policy:
     *   - Keep 4 MiB vmem_alloc threshold so all 20 MiB+ CUDACachingAllocator segments stay zero-RSS mmap.
     *   - On H2D (kind==1): always copy <= 4 MiB; for 4..64 MiB copy ONLY Python pickle control-plane blobs
     *     (header 0x80 0x02..0x05) so 80B DCP metadata round-trips losslessly while dcp.load() weight shards
     *     never fault millions of anonymous 4 KiB pages into host RAM!
     *   - Drop huge H2D (> 64 MiB) and untouched large D2D/D2H (> 4 MiB with has_real_data==0) zero-RSS. */
    if (kind == 1) {
        if (!h2d_needs_copy) return;
        memcpy(dst, src, count);
        return;
    }
    if (kind == 2) {
        if (src_large && !src_has_real && count > g_small_limit) {
            memset(dst, 0, count);
            return;
        }
        if (src_large && count > g_ctrl_copy_limit) {
            memset(dst, 0, count);
            return;
        }
        memcpy(dst, src, count);
        return;
    }
    /* kind == 3 (D2D) or default */
    if ((dst_large || src_large) && (!src_has_real || count > g_ctrl_copy_limit) && count > g_small_limit) {
        return;
    }
    memcpy(dst, src, count);
}

#include "metaops_intervals.h"

static int async_copy(void *dst, const void *src, size_t count, int kind, void *stream) {
    if (!count) return 0;
    if (!dst || !src || kind < 0 || kind > 4) return 1;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a, *b;
    int from = alloc_validate_range_locked(src, count, &a);
    int to = alloc_validate_range_locked(dst, count, &b);
    int direction = (from == 1 ? 2 : 0) + (to == 1);
    if (kind == 4) kind = direction;
    if (!from || !to || kind != direction) {
        pthread_mutex_unlock(&g_state_mu);
        return 1;
    }
    if (kind == 1) g_stats.h2d_bytes += count;
    if (kind == 2) g_stats.d2h_bytes += count;
    if (kind == 3) g_stats.d2d_bytes += count;
    pthread_mutex_unlock(&g_state_mu);
    if (kind == 1) return metaops_h2d(stream, dst, src, count);
    if (kind == 2) return metaops_d2h(stream, dst, src, count);
    if (kind == 3) return metaops_range(stream, dst, src, count, 0);
    memmove(dst, src, count);
    return 0;
}

METAOPS_API(cudaError_t, cudaMemcpy, 2,
    (void *dst, const void *src, size_t count, int kind), (dst, src, count, kind)) {
    record_api_call("cudaMemcpy");
    if (metaops_tcp_enabled()) return async_copy(dst, src, count, kind, NULL) ?: metaops_stream_status(NULL, 1);
    smart_memcpy(dst, src, count, kind);
    return 0;
}

METAOPS_API(cudaError_t, cudaMemcpyAsync, 2,
    (void *dst, const void *src, size_t count, int kind, cudaStream_t stream), (dst, src, count, kind, stream)) {
    record_api_call("cudaMemcpyAsync");
    if (metaops_tcp_enabled()) return async_copy(dst, src, count, kind, stream);
    (void)stream;
    smart_memcpy(dst, src, count, kind);
    return 0;
}

METAOPS_API(cudaError_t, cudaMemcpyPeerAsync, 2,
    (void *dst, int dstDev, const void *src, int srcDev, size_t count, cudaStream_t stream), (dst, dstDev, src, srcDev, count, stream)) {
    (void)dstDev; (void)srcDev; (void)stream;
    if (metaops_tcp_enabled()) return async_copy(dst, src, count, 3, stream);
    smart_memcpy(dst, src, count, 3);
    return 0;
}

METAOPS_API(cudaError_t, cudaMemcpyToSymbol, 2,
    (const void *symbol, const void *src, size_t count, size_t offset, int kind), (symbol, src, count, offset, kind)) {
    (void)symbol; (void)src; (void)count; (void)offset; (void)kind;
    return 0;
}

static cudaError_t cuda_memset_impl(void *devPtr, int value, size_t count) {
    if (count == 0) return 0;
    if (!devPtr) return 1;
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked(devPtr);
    int is_large = (a && a->is_large);
    int invalid = a && ((uintptr_t)devPtr - (uintptr_t)a->ptr > a->requested ||
        count > a->requested - ((uintptr_t)devPtr - (uintptr_t)a->ptr));
    if (g_vendor_driver && !a) invalid = 1;
    pthread_mutex_unlock(&g_state_mu);
    if (invalid) return 1;
    /* Avoid faulting anonymous zero pages when zeroing large virtual GPU pools */
    if (is_large && count > g_small_limit) return 0;
    memset(devPtr, value, count);
    return 0;
}

METAOPS_API(cudaError_t, cudaMemset, 2,
    (void *devPtr, int value, size_t count), (devPtr, value, count)) {
    record_api_call("cudaMemset");
    if (metaops_tcp_enabled())
        return metaops_range(NULL, devPtr, NULL, count, value & 255) ?: metaops_stream_status(NULL, 1);
    return cuda_memset_impl(devPtr, value, count);
}

METAOPS_API(cudaError_t, cudaMemsetAsync, 2,
    (void *devPtr, int value, size_t count, cudaStream_t stream), (devPtr, value, count, stream)) {
    record_api_call("cudaMemsetAsync");
    if (metaops_tcp_enabled()) return metaops_range(stream, devPtr, NULL, count, value & 255);
    (void)stream;
    return cuda_memset_impl(devPtr, value, count);
}

int metaops_cuda_is_host_accessible(const void *ptr, size_t nbytes) {
    if (!ptr || nbytes == 0 || metaops_tcp_enabled()) return 0;
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked(ptr);
    int ok = 0;
    if (a) {
        uintptr_t base = (uintptr_t)a->ptr;
        uintptr_t addr = (uintptr_t)ptr;
        if (addr >= base && nbytes <= a->size && (addr - base) <= (a->size - nbytes)) {
            ok = 1;
        }
    }
    pthread_mutex_unlock(&g_state_mu);
    return ok;
}

METAOPS_API(cudaError_t, cudaPointerGetAttributes, 2,
    (void *attributes, const void *ptr), (attributes, ptr)) {
    if (!attributes) return 1;
    ensure_init();
    memset(attributes, 0, 24);
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked(ptr);
    int is_dev = (a && !a->is_host);
    int dev = a ? a->device : t_current_device;
    pthread_mutex_unlock(&g_state_mu);
    /* CUDA 12 cudaPointerAttributes: type@0 (1=Host, 2=Device), device@4, devicePointer@8, hostPointer@16 */
    *(int *)((unsigned char *)attributes + 0) = is_dev ? 2 : 1;
    *(int *)((unsigned char *)attributes + 4) = dev;
    *(const void **)((unsigned char *)attributes + 8) = is_dev ? ptr : NULL;
    *(const void **)((unsigned char *)attributes + 16) = is_dev ? NULL : ptr;
    return 0;
}

METAOPS_API(cudaError_t, cudaMemPoolGetAttribute, 2,
    (void *pool, int attr, void *value), (pool, attr, value)) { (void)pool; (void)attr; if (value) *(uint64_t *)value = 0; return 0; }
METAOPS_API(cudaError_t, cudaMemPoolSetAttribute, 2,
    (void *pool, int attr, void *value), (pool, attr, value)) { (void)pool; (void)attr; (void)value; return 0; }
METAOPS_API(cudaError_t, cudaMemPoolSetAccess, 2,
    (void *pool, const void *descList, size_t count), (pool, descList, count)) { (void)pool; (void)descList; (void)count; return 0; }
METAOPS_API(cudaError_t, cudaMemPoolTrimTo, 2,
    (void *pool, size_t minBytesToKeep), (pool, minBytesToKeep)) { (void)pool; (void)minBytesToKeep; return 0; }

/* IPC stubs */
METAOPS_API(cudaError_t, cudaIpcGetMemHandle, 2,
    (void *handle, void *devPtr), (handle, devPtr)) { if (handle) { memset(handle, 0, 64); memcpy(handle, &devPtr, sizeof(devPtr)); } return 0; }
METAOPS_API(cudaError_t, cudaIpcOpenMemHandle, 2,
    (void **devPtr, char handle[64], unsigned int flags), (devPtr, handle, flags)) { (void)flags; if (devPtr) memcpy(devPtr, handle, sizeof(*devPtr)); return 0; }
METAOPS_API(cudaError_t, cudaIpcCloseMemHandle, 2,
    (void *devPtr), (devPtr)) { (void)devPtr; return 0; }
METAOPS_API(cudaError_t, cudaIpcGetEventHandle, 2,
    (void *handle, cudaEvent_t event), (handle, event)) { (void)event; if (handle) memset(handle, 0, 64); return 0; }
METAOPS_API(cudaError_t, cudaIpcOpenEventHandle, 2,
    (cudaEvent_t *event, char handle[64]), (event, handle)) { (void)handle; return async_create((void **)event, 1, 2, 0); }

/* Streams, Events, Graphs */
static int async_status(void *handle, int event, int wait) {
    if (metaops_tcp_enabled() && metaops_forked()) return 999;
    if (wait) ensure_init();
    int rc = async_validate(handle, event);
    if (rc) return rc;
    if (metaops_tcp_enabled())
        return event ? metaops_event_status(handle, wait) : metaops_stream_status(handle, wait);
    if (wait) maybe_pace_to_sim_clock();
    return 0;
}

METAOPS_API(cudaError_t, cudaStreamCreate, 2,
    (cudaStream_t *pStream), (pStream)) { return async_create(pStream, 0, 0, 0); }
METAOPS_API(cudaError_t, cudaStreamCreateWithFlags, 2,
    (cudaStream_t *pStream, unsigned int flags), (pStream, flags)) { return async_create(pStream, 0, flags, 0); }
METAOPS_API(cudaError_t, cudaStreamCreateWithPriority, 2,
    (cudaStream_t *pStream, unsigned int flags, int priority), (pStream, flags, priority)) { return async_create(pStream, 0, flags, priority); }
METAOPS_API(cudaError_t, cudaStreamDestroy, 2,
    (cudaStream_t stream), (stream)) { return async_destroy(stream, 0); }
METAOPS_API(cudaError_t, cudaStreamSynchronize, 2,
    (cudaStream_t stream), (stream)) {
    record_api_call("cudaStreamSynchronize");
    return async_status(stream, 0, 1);
}
METAOPS_API(cudaError_t, cudaStreamQuery, 2,
    (cudaStream_t stream), (stream)) {
    return async_status(stream, 0, 0);
}
METAOPS_API(cudaError_t, cudaStreamWaitEvent, 2,
    (cudaStream_t stream, cudaEvent_t event, unsigned int flags), (stream, event, flags)) {
    record_api_call("cudaStreamWaitEvent");
    if (flags) return 1;
    int rc = async_validate(stream, 0);
    if (rc) return rc;
    return metaops_tcp_enabled() ? metaops_wait_event(stream, (void *)event) : async_validate(event, 1);
}
METAOPS_API(cudaError_t, cudaStreamAddCallback, 2,
    (cudaStream_t stream, void (*cb)(cudaStream_t, cudaError_t, void *), void *userData, unsigned int flags), (stream, cb, userData, flags)) {
    (void)flags;
    if (cb) cb(stream, 0, userData);
    return 0;
}

METAOPS_API(cudaError_t, cudaEventCreate, 2,
    (cudaEvent_t *event), (event)) {
    return async_create((void **)event, 1, 0, 0);
}
METAOPS_API(cudaError_t, cudaEventCreateWithFlags, 2,
    (cudaEvent_t *event, unsigned int flags), (event, flags)) {
    return async_create((void **)event, 1, flags, 0);
}
METAOPS_API(cudaError_t, cudaEventDestroy, 2,
    (cudaEvent_t event), (event)) { return async_destroy(event, 1); }
METAOPS_API(cudaError_t, cudaEventRecord, 2,
    (cudaEvent_t event, cudaStream_t stream), (event, stream)) {
    record_api_call("cudaEventRecord");
    if (metaops_tcp_enabled()) return async_validate(stream, 0) ?: metaops_record((void *)event, stream);
    double now = metaops_cuda_get_sim_us();
    pthread_mutex_lock(&g_async_mu);
    int valid = async_find_locked(event, 1) && async_stream_valid_locked(stream);
    if (valid) event->recorded_us = now;
    pthread_mutex_unlock(&g_async_mu);
    return valid ? 0 : 400;
}
METAOPS_API(cudaError_t, cudaEventRecordWithFlags, 2,
    (cudaEvent_t event, cudaStream_t stream, unsigned int flags), (event, stream, flags)) {
    if (flags) return 801; /* external graph events need graph execution support */
    return metaops_impl_cudaEventRecord(event, stream);
}
METAOPS_API(cudaError_t, cudaEventSynchronize, 2,
    (cudaEvent_t event), (event)) {
    return async_status(event, 1, 1);
}
METAOPS_API(cudaError_t, cudaEventQuery, 2,
    (cudaEvent_t event), (event)) {
    return async_status(event, 1, 0);
}
METAOPS_API(cudaError_t, cudaEventElapsedTime, 2,
    (float *ms, cudaEvent_t start, cudaEvent_t end), (ms, start, end)) {
    record_api_call("cudaEventElapsedTime");
    if (!ms) return 1;
    pthread_mutex_lock(&g_async_mu);
    int valid = async_find_locked(start, 1) && async_find_locked(end, 1);
    if (valid && ((start->flags | end->flags) & 2u)) valid = 0;
    if (metaops_tcp_enabled()) {
        pthread_mutex_unlock(&g_async_mu);
        return valid ? metaops_elapsed(ms, (void *)start, (void *)end) : 400;
    }
    if (valid) {
        double diff_us = end->recorded_us - start->recorded_us;
        *ms = (float)(diff_us > 0.0 ? diff_us / 1000.0 : 0.0);
    }
    pthread_mutex_unlock(&g_async_mu);
    return valid ? 0 : 400;
}

METAOPS_API(cudaError_t, cudaStreamBeginCapture, 2,
    (cudaStream_t stream, int mode), (stream, mode)) { (void)stream; t_capture_mode = (mode ? mode : 1); return 0; }
METAOPS_API(cudaError_t, cudaStreamEndCapture, 2,
    (cudaStream_t stream, void **pGraph), (stream, pGraph)) { (void)stream; t_capture_mode = 0; if (pGraph) *pGraph = malloc(16); return 0; }
METAOPS_API(cudaError_t, cudaStreamIsCapturing, 2,
    (cudaStream_t stream, int *pCaptureStatus), (stream, pCaptureStatus)) { (void)stream; if (pCaptureStatus) *pCaptureStatus = t_capture_mode ? 1 : 0; return 0; }
METAOPS_API(cudaError_t, cudaStreamGetCaptureInfo_v2, 2,
    (cudaStream_t stream, int *status, unsigned long long *id, void **graph, const void **deps, size_t *numDeps), (stream, status, id, graph, deps, numDeps)) {
    (void)stream;
    if (status) *status = t_capture_mode ? 1 : 0;
    if (id) *id = 1;
    if (graph) *graph = NULL;
    if (deps) *deps = NULL;
    if (numDeps) *numDeps = 0;
    return 0;
}
METAOPS_API(cudaError_t, cudaThreadExchangeStreamCaptureMode, 2,
    (int *mode), (mode)) {
    int prev = t_capture_mode;
    if (mode) { t_capture_mode = *mode; *mode = prev; }
    return 0;
}
/* CUDA 13 adds edge data to the unversioned capture query. */
#if METAOPS_CUDA_VERSION >= 13000
METAOPS_API(cudaError_t, cudaStreamGetCaptureInfo, 2,
    (cudaStream_t stream, int *status, unsigned long long *id, void **graph,
     const void **deps, const void **edge, size_t *numDeps),
    (stream, status, id, graph, deps, edge, numDeps)) {
    if (edge) *edge = NULL;
    return metaops_impl_cudaStreamGetCaptureInfo_v2(stream, status, id, graph, deps, numDeps);
}
#else
METAOPS_API(cudaError_t, cudaStreamGetCaptureInfo, 2,
    (cudaStream_t stream, int *status, unsigned long long *id, void **graph,
     const void **deps, size_t *numDeps),
    (stream, status, id, graph, deps, numDeps)) {
    return metaops_impl_cudaStreamGetCaptureInfo_v2(stream, status, id, graph, deps, numDeps);
}
#endif
METAOPS_API(cudaError_t, cudaGraphInstantiateWithFlags, 2,
    (void **pGraphExec, void *graph, unsigned long long flags), (pGraphExec, graph, flags)) { (void)graph; (void)flags; if (pGraphExec) *pGraphExec = malloc(16); return 0; }
METAOPS_API(cudaError_t, cudaGraphLaunch, 2,
    (void *graphExec, cudaStream_t stream), (graphExec, stream)) { (void)graphExec; (void)stream; return 0; }
METAOPS_API(cudaError_t, cudaGraphDestroy, 2,
    (void *graph), (graph)) { free(graph); return 0; }
METAOPS_API(cudaError_t, cudaGraphExecDestroy, 2,
    (void *graphExec), (graphExec)) { free(graphExec); return 0; }
METAOPS_API(cudaError_t, cudaGraphGetNodes, 2,
    (void *graph, void **nodes, size_t *numNodes), (graph, nodes, numNodes)) {
    (void)graph;
    if (nodes && numNodes && *numNodes >= 1) {
        nodes[0] = (void *)(uintptr_t)0x5001;
        *numNodes = 1;
    } else if (numNodes) {
        *numNodes = 1;
    }
    return 0;
}
METAOPS_API(cudaError_t, cudaGraphNodeGetDependencies, 2,
    (void *node, void **pDeps, size_t *pNumDeps), (node, pDeps, pNumDeps)) { (void)node; (void)pDeps; if (pNumDeps) *pNumDeps = 0; return 0; }
METAOPS_API(cudaError_t, cudaGraphDebugDotPrint, 2,
    (void *graph, const char *path, unsigned int flags), (graph, path, flags)) { (void)graph; (void)path; (void)flags; return 0; }

/* Kernel name registry (hostFun / CUfunction -> mangled CUDA kernel name) */
typedef struct KernelRegNode {
    const void *func;
    char *name;
    struct KernelRegNode *next;
} KernelRegNode;

#define KERNEL_BUCKETS 1024
static KernelRegNode *g_kernel_buckets[KERNEL_BUCKETS];

static void register_kernel_name(const void *func, const char *name) {
    if (!func || !name) return;
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    size_t h = ptr_hash(func) & (KERNEL_BUCKETS - 1);
    for (KernelRegNode *n = g_kernel_buckets[h]; n; n = n->next) {
        if (n->func == func) {
            /* Keep published strings alive for concurrent launch readers. */
            if (strcmp(n->name, name) != 0) {
                char *copy = strdup(name);
                if (copy) n->name = copy;
            }
            pthread_mutex_unlock(&g_state_mu);
            return;
        }
    }
    KernelRegNode *node = (KernelRegNode *)malloc(sizeof(KernelRegNode));
    if (node) {
        node->func = func;
        node->name = strdup(name);
        if (!node->name) { free(node); pthread_mutex_unlock(&g_state_mu); return; }
        node->next = g_kernel_buckets[h];
        g_kernel_buckets[h] = node;
    }
    pthread_mutex_unlock(&g_state_mu);
}

static const char *lookup_kernel_name_locked(const void *func) {
    if (!func) return "";
    size_t h = ptr_hash(func) & (KERNEL_BUCKETS - 1);
    for (KernelRegNode *n = g_kernel_buckets[h]; n; n = n->next) {
        if (n->func == func) return n->name;
    }
    return "";
}

/* Thread-local <<<grid, block, sharedMem, stream>>> call-configuration stack */
typedef struct CallConfigFrame {
    dim3 grid;
    dim3 block;
    size_t shared;
    cudaStream_t stream;
} CallConfigFrame;

#define CALL_CFG_MAX 32
static __thread CallConfigFrame t_call_cfg[CALL_CFG_MAX];
static __thread int t_call_cfg_top = 0;

/* Kernel launches & fatbin registration */
void **__cudaRegisterFatBinary(void *fatCubin) { (void)fatCubin; return (void **)calloc(1, sizeof(void *)); }
void __cudaRegisterFatBinaryEnd(void **fatCubinHandle) { (void)fatCubinHandle; }
void __cudaUnregisterFatBinary(void **fatCubinHandle) { free(fatCubinHandle); }
void __cudaRegisterFunction(void **h, const char *hostFun, char *devFun, const char *devName, int tl, void *tid, void *bid, void *bdim, void *gdim, int *w) {
    (void)h; (void)devFun; (void)tl; (void)tid; (void)bid; (void)bdim; (void)gdim; (void)w;
    register_kernel_name((const void *)hostFun, devName ? devName : devFun);
}
void __cudaRegisterVar(void **h, char *hostVar, char *devAddr, const char *devName, int ext, size_t sz, int cst, int glb) {
    (void)h; (void)hostVar; (void)devAddr; (void)devName; (void)ext; (void)sz; (void)cst; (void)glb;
}
unsigned int __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem, cudaStream_t stream) {
    if (t_call_cfg_top < CALL_CFG_MAX) {
        t_call_cfg[t_call_cfg_top].grid = gridDim;
        t_call_cfg[t_call_cfg_top].block = blockDim;
        t_call_cfg[t_call_cfg_top].shared = sharedMem;
        t_call_cfg[t_call_cfg_top].stream = stream;
        t_call_cfg_top++;
    }
    return 0;
}
cudaError_t __cudaPopCallConfiguration(dim3 *gridDim, dim3 *blockDim, size_t *sharedMem, void *stream) {
    if (t_call_cfg_top > 0) {
        t_call_cfg_top--;
        CallConfigFrame f = t_call_cfg[t_call_cfg_top];
        if (gridDim) *gridDim = f.grid;
        if (blockDim) *blockDim = f.block;
        if (sharedMem) *sharedMem = f.shared;
        if (stream) *(void **)stream = f.stream;
    } else {
        if (gridDim) { gridDim->x = 1; gridDim->y = 1; gridDim->z = 1; }
        if (blockDim) { blockDim->x = 1; blockDim->y = 1; blockDim->z = 1; }
        if (sharedMem) *sharedMem = 0;
        if (stream) *(void **)stream = NULL;
    }
    return 0;
}

#include "metaops_control_kernels.h"
#include "metaops_async_kernels.h"

static void record_kernel_launch(double est_us) {
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    g_stats.kernel_launches++;
    g_stats.sim_kernel_us += est_us;
    g_stats.sim_total_us += est_us;
    pthread_mutex_unlock(&g_state_mu);
}

static double estimate_kernel_launch_us(const char *kname, dim3 g, dim3 b, size_t sharedMem, void **args) {
    (void)sharedMem;
    // In async mode only the validated control decoder may inspect argv.
    // Timing estimates based on a name fragment use grid geometry instead.
    if (metaops_tcp_enabled()) args = NULL;
    double gx = (double)(g.x ? g.x : 1);
    double gy = (double)(g.y ? g.y : 1);
    double gz = (double)(g.z ? g.z : 1);
    double bx = (double)(b.x ? b.x : 1);
    double by = (double)(b.y ? b.y : 1);
    double bz = (double)(b.z ? b.z : 1);
    double blocks = gx * gy * gz;
    double threads_per_cta = bx * by * bz;
    double threads = blocks * threads_per_cta;
    double bw_bytes_per_us = g_hw.hbm_bw_gbps * 1e3; /* GB/s * 1e3 = bytes/us */
    double launch_us = 6.5;

    if (kname && kname[0]) {
        /* 1. FusedAddRMSNorm: void FusedAddRMSNormKernel(T* x, T* res, T* w, uint32_t d, ...) */
        if (strstr(kname, "FusedAddRMSNorm") || strstr(kname, "fused_add_rmsnorm")) {
            uint32_t d = 0;
            if (args && args[3]) d = *(const uint32_t *)args[3];
            if (d == 0 || d > 262144) d = (uint32_t)(threads_per_cta * 8.0);
            double bytes = gx * (double)d * 4.0 * 2.0 + (double)d * 2.0;
            return 6.8 + bytes / (bw_bytes_per_us * 0.72);
        }
        /* 2. RMSNorm: void RMSNormKernel(T* x, T* w, T* out, uint32_t d, ...) */
        if (strstr(kname, "RMSNorm") || strstr(kname, "rmsnorm")) {
            uint32_t d = 0;
            if (args && args[3]) d = *(const uint32_t *)args[3];
            if (d == 0 || d > 262144) d = (uint32_t)(threads_per_cta * 8.0);
            double bytes = gx * (double)d * 2.0 * 2.0 + (double)d * 2.0;
            return 6.5 + bytes / (bw_bytes_per_us * 0.50);
        }
        /* 3. SwiGLU / SiLU&Mul: void act_and_mul_kernel(T* out, T* in, int d) */
        if (strstr(kname, "act_and_mul") || strstr(kname, "silu_and_mul")) {
            int d = 0;
            if (args && args[2]) d = *(const int *)args[2];
            if (d <= 0 || d > 262144) d = 4096;
            double bytes = gx * (double)d * 3.0 * 2.0;
            return 7.0 + bytes / (bw_bytes_per_us * 0.65);
        }
        /* 4. FlashInfer BatchDecodeWithPagedKVCacheKernel (args[0] = BatchDecodeParams) */
        if (strstr(kname, "DecodeWithPagedKVCache")) {
            double kv_bytes = 0.0;
            if (args && args[0]) {
                const unsigned char *p = (const unsigned char *)args[0];
                /* paged_kv_t starts at offset 16 inside BatchDecodeParams */
                uint32_t page_size = *(const uint32_t *)(p + 16);
                uint32_t num_kv_heads = *(const uint32_t *)(p + 28);
                uint32_t head_dim = *(const uint32_t *)(p + 32);
                uint32_t batch_size = *(const uint32_t *)(p + 36);
                const int32_t *indptr = *(const int32_t *const *)(p + 80);
                if (page_size >= 1 && page_size <= 1024 &&
                    num_kv_heads >= 1 && num_kv_heads <= 256 &&
                    head_dim >= 32 && head_dim <= 1024 &&
                    batch_size >= 1 && batch_size <= 65536 && indptr != NULL) {
                    pthread_mutex_lock(&g_state_mu);
                    VAlloc *va = find_alloc_containing_locked(indptr);
                    int readable = (va && !va->is_large);
                    pthread_mutex_unlock(&g_state_mu);
                    if (readable) {
                        int32_t total_pages = indptr[batch_size];
                        if (total_pages > 0 && total_pages < 10000000) {
                            /* K + V read (2 tensors * 2B bf16) + Q/O */
                            kv_bytes = (double)total_pages * (double)page_size * (double)num_kv_heads * (double)head_dim * 4.0
                                     + (double)batch_size * (double)num_kv_heads * 4.0 * (double)head_dim * 4.0;
                        }
                    }
                }
            }
            if (kv_bytes <= 0.0) {
                kv_bytes = blocks * 16.0 * 128.0 * 4.0 * 64.0;
            }
            return 14.0 + kv_bytes / (bw_bytes_per_us * 0.40);
        }
        /* 5. FlashInfer Hopper PrefillWithKVCacheKernel (FA3) — uses TMA descriptors! */
        if (strstr(kname, "PrefillWithKVCache") || strstr(kname, "BatchPrefill") || strstr(kname, "FlashAttn")) {
            double total_q = 0.0, h_q = 32.0, d = 128.0, total_kv_tokens = 0.0, h_kv = 8.0;
            if (t_tma_count >= 1) {
                for (int i = 0; i < t_tma_count && i < TMA_RING_MAX; ++i) {
                    TmaDescRecord *r = &t_tma_ring[i];
                    if (r->rank == 3 && r->dims[0] >= 32 && r->dims[0] <= 512) {
                        if (total_q == 0.0) {
                            d = (double)r->dims[0];
                            /* FlashInfer FA3 NHD encodes Q as (d, total_q, h_q) or (d, h_q, total_q) */
                            if (r->dims[2] <= 128 && r->dims[1] >= r->dims[2]) {
                                total_q = (double)r->dims[1];
                                h_q = (double)r->dims[2];
                            } else {
                                h_q = (double)r->dims[1];
                                total_q = (double)r->dims[2];
                            }
                        }
                    } else if (r->rank == 4 && r->dims[0] >= 32 && r->dims[0] <= 512) {
                        d = (double)r->dims[0];
                        h_kv = (double)r->dims[1];
                        total_kv_tokens = (double)r->dims[2] * (double)r->dims[3];
                    }
                }
            }
            t_tma_count = 0;
            if (total_q > 0.0) {
                double avg_seq = total_kv_tokens > 0.0 ? (total_kv_tokens / 2.0) : (total_q >= 1024.0 ? total_q / 2.0 : total_q);
                if (avg_seq < 16.0) avg_seq = total_q;
                /* Causal FlashAttention-3 FLOPs: 2 * total_q * avg_seq * h_q * d */
                double flops = 2.0 * total_q * avg_seq * h_q * d;
                double kv_toks = total_kv_tokens > 0.0 ? total_kv_tokens : total_q;
                double hbm_bytes = (total_q * h_q * d * 2.0 + kv_toks * h_kv * d * 2.0) * 2.0;
                double t_comp = flops / (g_hw.peak_bf16_tflops * 1e6 * 0.62);
                double t_mem = hbm_bytes / (bw_bytes_per_us * 0.65);
                return 12.0 + (t_comp > t_mem ? t_comp : t_mem);
            }
            return 12.0 + (blocks * 128.0 * 128.0 * 128.0 * 4.0) / (g_hw.peak_bf16_tflops * 1e6 * 0.60);
        }
        /* 6. CUTLASS Hopper FP8 / BF16 GEMM kernels using TMA descriptors */
        if (strstr(kname, "cutlass") && (strstr(kname, "Gemm") || strstr(kname, "gemm")) && t_tma_count >= 2) {
            uint64_t k_dim = t_tma_ring[0].dims[0];
            uint64_t m_dim = t_tma_ring[0].dims[1];
            uint64_t n_dim = t_tma_ring[1].dims[1];
            int is_fp8 = (t_tma_ring[0].dtype == 0); /* CU_TENSOR_MAP_DATA_TYPE_UINT8 for FP8 */
            t_tma_count = 0;
            if (m_dim > 0 && n_dim > 0 && k_dim > 0) {
                double flops = 2.0 * (double)m_dim * (double)n_dim * (double)k_dim;
                double bytes = (double)(m_dim * k_dim + k_dim * n_dim) * (is_fp8 ? 1.0 : 2.0) + (double)(m_dim * n_dim) * 2.0;
                double peak = is_fp8 ? g_hw.peak_fp8_tflops : g_hw.peak_bf16_tflops;
                double t_comp = flops / (peak * 1e6 * 0.68);
                double t_mem = bytes / (bw_bytes_per_us * 0.72);
                return 9.0 + (t_comp > t_mem ? t_comp : t_mem);
            }
        }
    }
    return launch_us + (threads * 4.0) / (bw_bytes_per_us * 0.65);
}

METAOPS_API(cudaError_t, cudaLaunchKernel, 2,
    (const void *func, dim3 gridDim, dim3 blockDim, void **args, size_t sharedMem, cudaStream_t stream), (func, gridDim, blockDim, args, sharedMem, stream)) {
    record_api_call("cudaLaunchKernel");
    (void)stream;
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    const char *kname_buf = lookup_kernel_name_locked(func);
    pthread_mutex_unlock(&g_state_mu);
    if (metaops_tcp_enabled()) {
        int rc = launch_ctrl(kname_buf, gridDim, args, stream);
        if (rc) return rc;
    } else emulate_control_kernel(kname_buf, args);
    double est_us = estimate_kernel_launch_us(kname_buf, gridDim, blockDim, sharedMem, args);
    if (g_trace) {
        fprintf(stderr, "[metaops_cuda] cudaLaunchKernel name=%s grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu -> %.2f us\n",
                kname_buf[0] ? kname_buf : "<anon>",
                gridDim.x, gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z, sharedMem, est_us);
    }
    record_kernel_launch(est_us);
    return metaops_tcp_enabled() ? metaops_cuda_compute(stream, est_us) : 0;
}

METAOPS_API(cudaError_t, cudaLaunchKernelExC, 2,
    (const void *config, const void *func, void **args), (config, func, args)) {
    record_api_call("cudaLaunchKernelExC");
    ensure_init();
    dim3 g = {1, 1, 1};
    dim3 b = {1, 1, 1};
    size_t smem = 0;
    if (config) {
        /* CUDA 12 cudaLaunchConfig_t: gridDim@0, blockDim@12, dynamicSmemBytes@24 */
        memcpy(&g, (const unsigned char *)config + 0, sizeof(dim3));
        memcpy(&b, (const unsigned char *)config + 12, sizeof(dim3));
        memcpy(&smem, (const unsigned char *)config + 24, sizeof(size_t));
    }
    pthread_mutex_lock(&g_state_mu);
    const char *kname_buf = lookup_kernel_name_locked(func);
    pthread_mutex_unlock(&g_state_mu);
    void *stream = NULL;
    if (metaops_tcp_enabled() && config) memcpy(&stream, (const char *)config + 32, sizeof(stream));
    if (metaops_tcp_enabled()) {
        int rc = launch_ctrl(kname_buf, g, args, stream);
        if (rc) return rc;
    } else emulate_control_kernel(kname_buf, args);
    double est_us = estimate_kernel_launch_us(kname_buf, g, b, smem, args);
    if (g_trace) {
        fprintf(stderr, "[metaops_cuda] cudaLaunchKernelExC name=%s grid=(%u,%u,%u) block=(%u,%u,%u) smem=%zu -> %.2f us\n",
                kname_buf[0] ? kname_buf : "<anon>",
                g.x, g.y, g.z, b.x, b.y, b.z, smem, est_us);
    }
    record_kernel_launch(est_us);
    return metaops_tcp_enabled() ? metaops_cuda_compute(stream, est_us) : 0;
}

/* CUDA 13 host stubs resolve a kernel handle before issuing a launch. This is
 * one application launch, so forward through the one public logging boundary. */
cudaError_t __cudaGetKernel(void **kernel, const void *func) {
    if (!kernel || !func) return 1;
    *kernel = (void *)func;
    return 0;
}
cudaError_t __cudaLaunchKernel(const void *func, dim3 grid, dim3 block,
                              void **args, size_t shared, cudaStream_t stream) {
    return cudaLaunchKernel(func, grid, block, args, shared, stream);
}

METAOPS_API(cudaError_t, cudaFuncGetAttributes, 2,
    (void *attr, const void *func), (attr, func)) {
    record_api_call("cudaFuncGetAttributes");
    (void)func;
    ensure_init();
    if (attr) {
        memset(attr, 0, 144);
        int arch_ver = g_hw.major * 10 + g_hw.minor; /* e.g., 90 for Hopper H20 */
        *(int *)((unsigned char *)attr + 24) = 1024;     /* maxThreadsPerBlock */
        *(int *)((unsigned char *)attr + 28) = 32;       /* numRegs */
        *(int *)((unsigned char *)attr + 32) = arch_ver; /* ptxVersion (required by CUB) */
        *(int *)((unsigned char *)attr + 36) = arch_ver; /* binaryVersion */
        *(int *)((unsigned char *)attr + 44) = 232448;   /* maxDynamicSharedSizeBytes */
    }
    return 0;
}

static int estimate_max_active_blocks_per_sm(int blockSize, size_t dynSMem) {
    ensure_init();
    int max_threads_per_sm = 2048;
    int max_blocks_per_sm = 32;
    size_t smem_per_sm = 233472;
    size_t reserved_smem = 1024;
    int regs_per_sm = 65536;
    int est_regs_per_thread = 64;

    int bs = (blockSize > 0) ? blockSize : 128;
    int aligned_bs = (bs + 31) & ~31;
    int by_threads = max_threads_per_sm / aligned_bs;
    size_t total_smem = (dynSMem + reserved_smem + 127ULL) & ~127ULL;
    int by_smem = (total_smem > 0) ? (int)(smem_per_sm / total_smem) : max_blocks_per_sm;
    int by_regs = regs_per_sm / (aligned_bs * est_regs_per_thread);

    int n = max_blocks_per_sm;
    if (by_threads < n) n = by_threads;
    if (by_smem < n) n = by_smem;
    if (by_regs < n) n = by_regs;
    if (n < 1) n = 1;
    return n;
}

METAOPS_API(cudaError_t, cudaFuncSetAttribute, 2,
    (const void *func, int attr, int value), (func, attr, value)) { (void)func; (void)attr; (void)value; return 0; }
METAOPS_API(cudaError_t, cudaGetSymbolAddress, 2,
    (void **devPtr, const void *symbol), (devPtr, symbol)) { (void)symbol; if (devPtr) *devPtr = (void *)symbol; return 0; }
METAOPS_API(cudaError_t, cudaOccupancyMaxActiveBlocksPerMultiprocessor, 2,
    (int *numBlocks, const void *func, int blockSize, size_t dynSMem), (numBlocks, func, blockSize, dynSMem)) {
    (void)func;
    if (numBlocks) *numBlocks = estimate_max_active_blocks_per_sm(blockSize, dynSMem);
    return 0;
}
METAOPS_API(cudaError_t, cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, 2,
    (int *numBlocks, const void *func, int blockSize, size_t dynSMem, unsigned int flags), (numBlocks, func, blockSize, dynSMem, flags)) {
    (void)func; (void)flags;
    if (numBlocks) *numBlocks = estimate_max_active_blocks_per_sm(blockSize, dynSMem);
    return 0;
}

/* --------------------------------------------------------------------------
 * CUDA Driver API (libcuda.so.1) + cuGetProcAddress_v2
 * -------------------------------------------------------------------------- */

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef uint64_t CUdeviceptr;

METAOPS_API(CUresult, cuInit, 1,
    (unsigned int Flags), (Flags)) { (void)Flags; ensure_init(); return 0; }
METAOPS_API(CUresult, cuDriverGetVersion, 1,
    (int *v), (v)) { if (v) *v = METAOPS_CUDA_VERSION; return 0; }
#include "metaops_vendor_module.h"
#include "metaops_vendor_runtime.h"
METAOPS_API(CUresult, cuGetExportTable, 1,
    (const void **table, const void *uuid), (table, uuid)) {
    ensure_init();
    if (!table || !uuid) return 1;
    if (g_vendor_driver) return vendor_export(table, uuid);
    *table = NULL;
    return 801; /* CUDA_ERROR_NOT_SUPPORTED: never return a bogus success table. */
}
METAOPS_API(CUresult, cuDeviceGetCount, 1,
    (int *c), (c)) { ensure_init(); if (c) *c = g_num_gpus; return 0; }
METAOPS_API(CUresult, cuDeviceGet, 1,
    (CUdevice *dev, int ordinal), (dev, ordinal)) { if (dev) *dev = ordinal; return 0; }
METAOPS_API(CUresult, cuDeviceGetName, 1,
    (char *name, int len, CUdevice dev), (name, len, dev)) { (void)dev; ensure_init(); if (name && len > 0) snprintf(name, (size_t)len, "%s", g_hw.device_name); return 0; }
METAOPS_API(CUresult, cuDeviceGetUuid, 1,
    (void *uuid, CUdevice dev), (uuid, dev)) {
    ensure_init();
    if (!uuid) return 1;
    if (dev < 0 || dev >= g_num_gpus) return 101;
    /* Use the Runtime UUID, including the optional device snapshot. */
#ifdef METAOPS_CUDA_DEVICE_PROP_SIZE
    if (g_device_prop_snapshot_size >= METAOPS_CUDA_DEVICE_PROP_SIZE) {
        memcpy(uuid, g_device_prop_snapshot + 256, 16);
        return 0;
    }
#endif
    unsigned char id[16] = {0x4d, (unsigned char)dev};
    memcpy(uuid, id, sizeof(id));
    return 0;
}
METAOPS_API(CUresult, cuDeviceGetUuid_v2, 1,
    (void *uuid, CUdevice dev), (uuid, dev)) {
    return metaops_impl_cuDeviceGetUuid(uuid, dev);
}
METAOPS_API(CUresult, cuDeviceGetAttribute, 1,
    (int *pi, int attrib, CUdevice dev), (pi, attrib, dev)) { ensure_init(); if (pi) *pi = query_device_attr(attrib, dev); return 0; }
METAOPS_API(CUresult, cuDeviceTotalMem_v2, 1,
    (size_t *bytes, CUdevice dev), (bytes, dev)) { (void)dev; ensure_init(); if (bytes) *bytes = g_hw.total_mem_bytes; return 0; }
METAOPS_API(CUresult, cuDevicePrimaryCtxRetain, 1,
    (CUcontext *pctx, CUdevice dev), (pctx, dev)) {
    ensure_init();
    if (!pctx) return 1;
    if (dev < 0 || dev >= g_num_gpus) return 101;
    *pctx = (CUcontext)(uintptr_t)(0x2000 + dev);
    return 0;
}
METAOPS_API(CUresult, cuDevicePrimaryCtxRelease, 1,
    (CUdevice dev), (dev)) { (void)dev; return 0; }
METAOPS_API(CUresult, cuDevicePrimaryCtxRelease_v2, 1,
    (CUdevice dev), (dev)) { (void)dev; return 0; }
METAOPS_API(CUresult, cuDevicePrimaryCtxGetState, 1,
    (CUdevice dev, unsigned int *flags, int *active), (dev, flags, active)) { (void)dev; if (flags) *flags = 0; if (active) *active = 1; return 0; }
METAOPS_API(CUresult, cuCtxGetCurrent, 1,
    (CUcontext *pctx), (pctx)) {
    if (!pctx) return 1;
    *pctx = t_context_detached ? NULL : (CUcontext)(uintptr_t)(0x2000 + t_current_device);
    return 0;
}
METAOPS_API(CUresult, cuCtxGetFlags, 1,
    (unsigned int *flags), (flags)) {
    if (!flags) return 1;
    *flags = 0; /* CU_CTX_SCHED_AUTO */
    return 0;
}
METAOPS_API(CUresult, cuStreamGetCtx, 1,
    (cudaStream_t stream, CUcontext *ctx), (stream, ctx)) {
    (void)stream;
    if (!ctx) return 1;
    return metaops_impl_cuCtxGetCurrent(ctx);
}
METAOPS_API(CUresult, cuCtxSetCurrent, 1,
    (CUcontext ctx), (ctx)) {
    ensure_init();
    if (!ctx) { t_context_detached = 1; return 0; }
    if ((uintptr_t)ctx < 0x2000 || (uintptr_t)ctx >= (uintptr_t)(0x2000 + g_num_gpus)) return 201;
    t_current_device = (int)((uintptr_t)ctx - 0x2000);
    t_context_detached = 0;
    return 0;
}
METAOPS_API(CUresult, cuCtxGetDevice, 1,
    (CUdevice *dev), (dev)) { if (!dev) return 1; if (t_context_detached) return 201; *dev = t_current_device; return 0; }
METAOPS_API(CUresult, cuCtxSynchronize, 1,
    (void), ()) { return metaops_tcp_enabled() ? metaops_device_sync() : 0; }
METAOPS_API(CUresult, cuGetErrorString, 1,
    (CUresult error, const char **pStr), (error, pStr)) { if (pStr) *pStr = (error == 0 ? "CUDA_SUCCESS" : "CUDA_ERROR"); return 0; }
METAOPS_API(CUresult, cuGetErrorName, 1,
    (CUresult error, const char **pStr), (error, pStr)) { if (pStr) *pStr = (error == 0 ? "CUDA_SUCCESS" : "CUDA_ERROR"); return 0; }

METAOPS_API(CUresult, cuMemAlloc_v2, 1,
    (CUdeviceptr *dptr, size_t bytesize), (dptr, bytesize)) {
    void *p = vmem_alloc(bytesize, 0);
    if (dptr) *dptr = (CUdeviceptr)(uintptr_t)p;
    return p ? 0 : 2;
}
METAOPS_API(CUresult, cuMemFree_v2, 1,
    (CUdeviceptr dptr), (dptr)) {
    if (metaops_tcp_enabled()) return metaops_impl_cudaFree((void *)(uintptr_t)dptr);
    vmem_free((void *)(uintptr_t)dptr);
    return 0;
}
METAOPS_API(CUresult, cuMemGetInfo_v2, 1,
    (size_t *free_m, size_t *total_m), (free_m, total_m)) { return metaops_impl_cudaMemGetInfo(free_m, total_m); }
METAOPS_API(CUresult, cuMemAddressReserve, 1,
    (CUdeviceptr *ptr, size_t size, size_t align, CUdeviceptr addr, unsigned long long flags), (ptr, size, align, addr, flags)) {
    (void)align; (void)addr; (void)flags;
    return metaops_impl_cuMemAlloc_v2(ptr, size);
}
METAOPS_API(CUresult, cuMemAddressFree, 1,
    (CUdeviceptr ptr, size_t size), (ptr, size)) { (void)size; return metaops_impl_cuMemFree_v2(ptr); }
METAOPS_API(CUresult, cuMemCreate, 1,
    (uint64_t *handle, size_t size, const void *prop, unsigned long long flags), (handle, size, prop, flags)) {
    (void)prop; (void)flags;
    if (handle) *handle = (uint64_t)(size ? size : 4096);
    return 0;
}
METAOPS_API(CUresult, cuMemMap, 1,
    (CUdeviceptr ptr, size_t size, size_t offset, uint64_t handle, unsigned long long flags), (ptr, size, offset, handle, flags)) {
    (void)ptr; (void)size; (void)offset; (void)handle; (void)flags;
    return 0;
}
METAOPS_API(CUresult, cuMemUnmap, 1,
    (CUdeviceptr ptr, size_t size), (ptr, size)) { (void)ptr; (void)size; return 0; }
METAOPS_API(CUresult, cuMemRelease, 1,
    (uint64_t handle), (handle)) { (void)handle; return 0; }
METAOPS_API(CUresult, cuMemRetainAllocationHandle, 1,
    (uint64_t *handle, void *addr), (handle, addr)) { (void)addr; if (handle) *handle = 1; return 0; }
METAOPS_API(CUresult, cuMemSetAccess, 1,
    (CUdeviceptr ptr, size_t size, const void *desc, size_t count), (ptr, size, desc, count)) { (void)ptr; (void)size; (void)desc; (void)count; return 0; }
METAOPS_API(CUresult, cuMemGetAllocationGranularity, 1,
    (size_t *granularity, const void *prop, int option), (granularity, prop, option)) {
    (void)prop; (void)option;
    if (granularity) *granularity = 2ULL * 1024ULL * 1024ULL;
    return 0;
}
METAOPS_API(CUresult, cuMemGetAddressRange_v2, 1,
    (CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr), (pbase, psize, dptr)) {
    ensure_init();
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked((const void *)(uintptr_t)dptr);
    if (pbase) *pbase = a ? (CUdeviceptr)(uintptr_t)a->ptr : dptr;
    if (psize) *psize = a ? a->size : 0;
    pthread_mutex_unlock(&g_state_mu);
    return 0;
}
/* The shim executes copies synchronously. Preserve the requested SYNC_MEMOPS
 * flag on the allocation for clients that read it back through a pointer. */
static CUresult pointer_sync_memops(CUdeviceptr ptr, unsigned *value, int write) {
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked((const void *)(uintptr_t)ptr);
    int status = a ? 0 : 1;
    if (a) {
        if (write) a->sync_memops = *value;
        else *value = a->sync_memops;
    }
    pthread_mutex_unlock(&g_state_mu);
    return status;
}
METAOPS_API(CUresult, cuPointerSetAttribute, 1,
    (const void *value, int attribute, CUdeviceptr ptr), (value, attribute, ptr)) {
    if (!value || attribute != 6) return 1; /* CU_POINTER_ATTRIBUTE_SYNC_MEMOPS */
    unsigned flag = *(const unsigned *)value;
    if (flag > 1) return 1;
    return pointer_sync_memops(ptr, &flag, 1);
}
METAOPS_API(CUresult, cuPointerGetAttribute, 1,
    (void *data, int attribute, CUdeviceptr ptr), (data, attribute, ptr)) {
    if (!data) return 1;
    if (attribute == 6) return pointer_sync_memops(ptr, data, 0);
    *(int *)data = 2; /* CU_MEMORYTYPE_DEVICE */
    return 0;
}
METAOPS_API(CUresult, cuModuleLoad, 1,
    (void **module, const char *fname), (module, fname)) {
    (void)fname;
    ensure_init();
    if (g_vendor_driver) return vendor_load_file(module, fname);
    if (module) *module = malloc(8);
    return 0;
}
METAOPS_API(CUresult, cuModuleLoadData, 1,
    (void **module, const void *image), (module, image)) { ensure_init(); if (g_vendor_driver) return vendor_load_image(module, image);
    (void)image; if (module) *module = malloc(8); return 0; }
METAOPS_API(CUresult, cuModuleLoadDataEx, 1,
    (void **module, const void *image, unsigned int n, void *opts, void **vals), (module, image, n, opts, vals)) { (void)n; (void)opts; (void)vals; return metaops_impl_cuModuleLoadData(module, image); }
METAOPS_API(CUresult, cuModuleUnload, 1,
    (void *hmod), (hmod)) { if (g_vendor_driver) vendor_unload_image(hmod); else free(hmod); return 0; }
METAOPS_API(CUresult, cuModuleGetFunction, 1,
    (void **hfunc, void *hmod, const char *name), (hfunc, hmod, name)) {
    if (g_vendor_driver) return vendor_get_function(hfunc, hmod, name);
    (void)hmod;
    void *fn = calloc(1, 8);
    if (fn && name) register_kernel_name(fn, name);
    if (hfunc) *hfunc = fn;
    return 0;
}
METAOPS_API(CUresult, cuFuncGetAttribute, 1,
    (int *pi, int attrib, void *hfunc), (pi, attrib, hfunc)) {
    if (g_vendor_driver) return vendor_function_attr(pi, attrib, hfunc);
    (void)hfunc;
    if (!pi) return 1;
    switch (attrib) {
        case 0: *pi = 1024; break;   /* CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK */
        case 1: *pi = 0; break;      /* CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES */
        case 2: *pi = 0; break;      /* CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES */
        case 3: *pi = 0; break;      /* CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES */
        case 4: *pi = 32; break;     /* CU_FUNC_ATTRIBUTE_NUM_REGS */
        case 5: *pi = g_hw.major * 10 + g_hw.minor; break; /* PTX_VERSION */
        case 6: *pi = g_hw.major * 10 + g_hw.minor; break; /* BINARY_VERSION */
        case 8: *pi = 232448; break; /* MAX_DYNAMIC_SHARED_SIZE_BYTES */
        default: *pi = 0; break;
    }
    return 0;
}
METAOPS_API(CUresult, cuFuncSetAttribute, 1,
    (void *hfunc, int attrib, int value), (hfunc, attrib, value)) { if (g_vendor_driver) return vendor_function_set(hfunc, attrib, value); (void)hfunc; (void)attrib; (void)value; return 0; }
METAOPS_API(CUresult, cuFuncSetCacheConfig, 1,
    (void *hfunc, int config), (hfunc, config)) { (void)hfunc; (void)config; return 0; }
METAOPS_API(CUresult, cuOccupancyMaxActiveBlocksPerMultiprocessor, 1,
    (int *numBlocks, void *func, int blockSize, size_t dynSMem), (numBlocks, func, blockSize, dynSMem)) {
    if (g_vendor_driver) return vendor_occupancy(numBlocks, func, blockSize, dynSMem);
    (void)func;
    if (numBlocks) *numBlocks = estimate_max_active_blocks_per_sm(blockSize, dynSMem);
    return 0;
}
METAOPS_API(CUresult, cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, 1,
    (int *numBlocks, void *func, int blockSize, size_t dynSMem, unsigned int flags), (numBlocks, func, blockSize, dynSMem, flags)) {
    if (g_vendor_driver) return vendor_occupancy(numBlocks, func, blockSize, dynSMem);
    (void)func; (void)flags;
    if (numBlocks) *numBlocks = estimate_max_active_blocks_per_sm(blockSize, dynSMem);
    return 0;
}
METAOPS_API(CUresult, cuLaunchKernel, 1,
    (void *f, unsigned int gx, unsigned int gy, unsigned int gz,
                        unsigned int bx, unsigned int by, unsigned int bz,
                        unsigned int shared, void *stream, void **params, void **extra), (f, gx, gy, gz, bx, by, bz, shared, stream, params, extra)) {
    (void)extra;
    dim3 g = {gx, gy, gz}, b = {bx, by, bz};
    return metaops_impl_cudaLaunchKernel(f, g, b, params, shared, stream);
}
METAOPS_API(CUresult, cuLaunchCooperativeKernel, 1,
    (void *f, unsigned int gx, unsigned int gy, unsigned int gz,
                                   unsigned int bx, unsigned int by, unsigned int bz,
                                   unsigned int shared, void *stream, void **params), (f, gx, gy, gz, bx, by, bz, shared, stream, params)) {
    dim3 g = {gx, gy, gz}, b = {bx, by, bz};
    return metaops_impl_cudaLaunchKernel(f, g, b, params, shared, stream);
}
METAOPS_API(CUresult, cuLaunchKernelEx, 1,
    (const void *config, void *f, void **params, void **extra), (config, f, params, extra)) {
    if (g_vendor_driver || metaops_tcp_enabled()) {
        struct VendorLaunchConfig {
            unsigned gx, gy, gz, bx, by, bz, shared;
            void *stream;
            void *attributes;
            unsigned count;
        };
        if (!config || !f) return 1;
        const struct VendorLaunchConfig *c = config;
        /* Cluster/event launch attributes need additional driver contracts. */
        if (c->count) return 801;
        return metaops_impl_cuLaunchKernel(f,c->gx,c->gy,c->gz,c->bx,c->by,c->bz,c->shared,c->stream,params,extra);
    }
    (void)config; (void)f; (void)params; (void)extra;
    record_api_call("cuLaunchKernelEx");
    record_kernel_launch(6.0);
    return 0;
}
METAOPS_API(CUresult, cuTensorMapEncodeTiled, 1,
    (
    void *tensorMap, int tensorDataType, uint32_t tensorRank, void *globalAddress,
    const uint64_t *globalDim, const uint64_t *globalStrides, const uint32_t *boxDim,
    const uint32_t *elementStrides, int interleave, int swizzle, int l2Promotion, int oobFill
), (tensorMap, tensorDataType, tensorRank, globalAddress, globalDim, globalStrides, boxDim, elementStrides, interleave, swizzle, l2Promotion, oobFill)) {
    (void)globalAddress; (void)globalStrides; (void)boxDim; (void)elementStrides;
    (void)interleave; (void)swizzle; (void)l2Promotion; (void)oobFill;
    if (tensorMap) memset(tensorMap, 0, 128);
    if (globalDim && tensorRank >= 1 && tensorRank <= 5) {
        int idx = t_tma_count < TMA_RING_MAX ? t_tma_count : (TMA_RING_MAX - 1);
        t_tma_ring[idx].dtype = tensorDataType;
        t_tma_ring[idx].rank = tensorRank;
        for (uint32_t i = 0; i < 5; ++i) {
            t_tma_ring[idx].dims[i] = (i < tensorRank) ? globalDim[i] : 1;
        }
        if (t_tma_count < TMA_RING_MAX) t_tma_count++;
        if (g_trace) {
            fprintf(stderr, "[metaops_cuda] cuTensorMapEncodeTiled dt=%d rank=%u dims=(%lu,%lu,%lu,%lu)\n",
                    tensorDataType, tensorRank,
                    (unsigned long)t_tma_ring[idx].dims[0],
                    (unsigned long)t_tma_ring[idx].dims[1],
                    (unsigned long)t_tma_ring[idx].dims[2],
                    (unsigned long)t_tma_ring[idx].dims[3]);
        }
    }
    return 0;
}
METAOPS_API(CUresult, cuTensorMapEncodeIm2col, 1,
    (
    void *tensorMap, int tensorDataType, uint32_t tensorRank, void *globalAddress,
    const uint64_t *globalDim, const uint64_t *globalStrides, const int *pixelBoxLowerCorner,
    const int *pixelBoxUpperCorner, uint32_t channelsPerPixel, uint32_t pixelsPerColumn,
    const uint32_t *elementStrides, int interleave, int swizzle, int l2Promotion, int oobFill
), (tensorMap, tensorDataType, tensorRank, globalAddress, globalDim, globalStrides, pixelBoxLowerCorner, pixelBoxUpperCorner, channelsPerPixel, pixelsPerColumn, elementStrides, interleave, swizzle, l2Promotion, oobFill)) {
    (void)tensorDataType; (void)tensorRank; (void)globalAddress;
    (void)globalDim; (void)globalStrides; (void)pixelBoxLowerCorner; (void)pixelBoxUpperCorner;
    (void)channelsPerPixel; (void)pixelsPerColumn; (void)elementStrides;
    (void)interleave; (void)swizzle; (void)l2Promotion; (void)oobFill;
    if (tensorMap) memset(tensorMap, 0, 128);
    return 0;
}
METAOPS_API(CUresult, cuTensorMapReplaceAddress, 1,
    (void *tensorMap, void *globalAddress), (tensorMap, globalAddress)) {
    (void)tensorMap; (void)globalAddress;
    return 0;
}

/* Preserve the legacy no-op for unknown auxiliary symbols unless strict mode
 * is requested. Symbol lookup and actual invocation have separate diagnostics. */
static int unsupported_driver_call(void) {
    ensure_init();
    int status = g_strict_driver || g_vendor_driver ? 801 : 0;
    metaops_nvtx_unsupported_call(status);
    return status;
}

#include "metaops_vendor_driver.h"

static void *lookup_driver_symbol(const char *sym) {
    if (!sym) return NULL;
    if (g_vendor_driver || !strncmp(sym, "cuEvent", 7) || !strncmp(sym, "cuStream", 8) ||
        !strncmp(sym, "cuMemcpy", 8) || !strncmp(sym, "cuMemset", 8)) {
        void *fn = vendor_driver_symbol(sym);
        if (fn) return fn;
    }
    if (strcmp(sym, "cuInit") == 0) return (void *)cuInit;
    if (strcmp(sym, "cuDriverGetVersion") == 0) return (void *)cuDriverGetVersion;
    if (strcmp(sym, "cuDeviceGetCount") == 0) return (void *)cuDeviceGetCount;
    if (strcmp(sym, "cuDeviceGet") == 0) return (void *)cuDeviceGet;
    if (strcmp(sym, "cuDeviceGetName") == 0) return (void *)cuDeviceGetName;
    if (strcmp(sym, "cuDeviceGetAttribute") == 0) return (void *)cuDeviceGetAttribute;
    if ((strcmp(sym, "cuDeviceTotalMem") == 0 || strcmp(sym, "cuDeviceTotalMem_v2") == 0)) return (void *)cuDeviceTotalMem_v2;
    if (strcmp(sym, "cuDevicePrimaryCtxRetain") == 0) return (void *)cuDevicePrimaryCtxRetain;
    if ((strcmp(sym, "cuDevicePrimaryCtxRelease") == 0 || strcmp(sym, "cuDevicePrimaryCtxRelease_v2") == 0)) return (void *)cuDevicePrimaryCtxRelease_v2;
    if (strcmp(sym, "cuDevicePrimaryCtxGetState") == 0) return (void *)cuDevicePrimaryCtxGetState;
    if (strcmp(sym, "cuCtxGetCurrent") == 0) return (void *)cuCtxGetCurrent;
    if (strcmp(sym, "cuCtxSetCurrent") == 0) return (void *)cuCtxSetCurrent;
    if (strcmp(sym, "cuCtxGetDevice") == 0) return (void *)cuCtxGetDevice;
    if (strcmp(sym, "cuCtxGetLimit") == 0) return (void *)cuCtxGetLimit;
    if (strcmp(sym, "cuCtxSetLimit") == 0) return (void *)cuCtxSetLimit;
    if (strcmp(sym, "cuCtxSynchronize") == 0) return (void *)cuCtxSynchronize;
    if ((strcmp(sym, "cuMemAlloc") == 0 || strcmp(sym, "cuMemAlloc_v2") == 0)) return (void *)cuMemAlloc_v2;
    if ((strcmp(sym, "cuMemFree") == 0 || strcmp(sym, "cuMemFree_v2") == 0)) return (void *)cuMemFree_v2;
    if ((strcmp(sym, "cuMemGetInfo") == 0 || strcmp(sym, "cuMemGetInfo_v2") == 0)) return (void *)cuMemGetInfo_v2;
    if (strcmp(sym, "cuMemAddressReserve") == 0) return (void *)cuMemAddressReserve;
    if (strcmp(sym, "cuMemAddressFree") == 0) return (void *)cuMemAddressFree;
    if (strcmp(sym, "cuMemCreate") == 0) return (void *)cuMemCreate;
    if (strcmp(sym, "cuMemMap") == 0) return (void *)cuMemMap;
    if (strcmp(sym, "cuMemUnmap") == 0) return (void *)cuMemUnmap;
    if (strcmp(sym, "cuMemRelease") == 0) return (void *)cuMemRelease;
    if (strcmp(sym, "cuMemRetainAllocationHandle") == 0) return (void *)cuMemRetainAllocationHandle;
    if (strcmp(sym, "cuMemSetAccess") == 0) return (void *)cuMemSetAccess;
    if (strcmp(sym, "cuMemGetAllocationGranularity") == 0) return (void *)cuMemGetAllocationGranularity;
    if ((strcmp(sym, "cuMemGetAddressRange") == 0 || strcmp(sym, "cuMemGetAddressRange_v2") == 0)) return (void *)cuMemGetAddressRange_v2;
    if (strcmp(sym, "cuPointerGetAttribute") == 0) return (void *)cuPointerGetAttribute;
    if (strcmp(sym, "cuModuleLoad") == 0) return (void *)cuModuleLoad;
    if (strcmp(sym, "cuModuleLoadData") == 0) return (void *)cuModuleLoadData;
    if (strcmp(sym, "cuModuleLoadDataEx") == 0) return (void *)cuModuleLoadDataEx;
    if (strcmp(sym, "cuModuleUnload") == 0) return (void *)cuModuleUnload;
    if (strcmp(sym, "cuModuleGetFunction") == 0) return (void *)cuModuleGetFunction;
    if (strcmp(sym, "cuFuncGetAttribute") == 0) return (void *)cuFuncGetAttribute;
    if (strcmp(sym, "cuFuncSetAttribute") == 0) return (void *)cuFuncSetAttribute;
    if (strcmp(sym, "cuFuncSetCacheConfig") == 0) return (void *)cuFuncSetCacheConfig;
    if (strcmp(sym, "cuOccupancyMaxActiveBlocksPerMultiprocessor") == 0) return (void *)cuOccupancyMaxActiveBlocksPerMultiprocessor;
    if (strcmp(sym, "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags") == 0) return (void *)cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags;
    if (strcmp(sym, "cuLaunchKernel") == 0) return (void *)cuLaunchKernel;
    if (strcmp(sym, "cuLaunchCooperativeKernel") == 0) return (void *)cuLaunchCooperativeKernel;
    if (strcmp(sym, "cuLaunchKernelEx") == 0) return (void *)cuLaunchKernelEx;
    if (strcmp(sym, "cuTensorMapEncodeTiled") == 0) return (void *)cuTensorMapEncodeTiled;
    if (strcmp(sym, "cuTensorMapEncodeIm2col") == 0) return (void *)cuTensorMapEncodeIm2col;
    if (strcmp(sym, "cuTensorMapReplaceAddress") == 0) return (void *)cuTensorMapReplaceAddress;
    if (strcmp(sym, "cuDeviceGetUuid") == 0) return (void *)cuDeviceGetUuid;
    if (strcmp(sym, "cuDeviceGetUuid_v2") == 0) return (void *)cuDeviceGetUuid_v2;
    if (strcmp(sym, "cuCtxGetFlags") == 0) return (void *)cuCtxGetFlags;
    if (strcmp(sym, "cuStreamGetCtx") == 0) return (void *)cuStreamGetCtx;
    if (strcmp(sym, "cuPointerSetAttribute") == 0) return (void *)cuPointerSetAttribute;
    if (strcmp(sym, "cuGetExportTable") == 0) return (void *)cuGetExportTable;
    if (strcmp(sym, "cuGetErrorString") == 0) return (void *)cuGetErrorString;
    if (strcmp(sym, "cuGetErrorName") == 0) return (void *)cuGetErrorName;
    /* A symbol probe alone does not prove a missing executed call. */
    metaops_nvtx_unresolved_symbol(sym);
    return (void *)unsupported_driver_call;
}

extern CUresult cuGetProcAddress_v2(const char *, void **, int, uint64_t, int *);
METAOPS_API(CUresult, cuGetProcAddress, 1,
    (const char *symbol, void **pfn, int cudaVersion, uint64_t flags), (symbol, pfn, cudaVersion, flags)) {
    ensure_init();
    if (!pfn || !symbol || !*symbol || flags > 2 || cudaVersion < 0 || cudaVersion > METAOPS_CUDA_VERSION) return 1;
    *pfn = NULL;
    if (strcmp(symbol, "cuGetProcAddress") == 0) {
        *pfn = cudaVersion >= 12000 ? (void *)cuGetProcAddress_v2 : (void *)cuGetProcAddress;
        return 0;
    }
    *pfn = lookup_driver_symbol(symbol);
    return *pfn ? 0 : 500;
}

METAOPS_API(CUresult, cuGetProcAddress_v2, 1,
    (const char *symbol, void **pfn, int cudaVersion, uint64_t flags, int *symbolStatus), (symbol, pfn, cudaVersion, flags, symbolStatus)) {
    ensure_init();
    if (!pfn || !symbol || !*symbol || flags > 2 || cudaVersion < 0 || cudaVersion > METAOPS_CUDA_VERSION) return 1;
    *pfn = NULL;
    if (strcmp(symbol, "cuGetProcAddress") == 0) {
        *pfn = cudaVersion >= 12000 ? (void *)cuGetProcAddress_v2 : (void *)cuGetProcAddress;
        if (symbolStatus) *symbolStatus = 0;
        return 0;
    }
    *pfn = lookup_driver_symbol(symbol);
    if (symbolStatus) *symbolStatus = *pfn ? 0 : 1; /* success / symbol not found */
    return 0;
}

METAOPS_API(cudaError_t, cudaGetDriverEntryPoint, 2,
    (const char *symbol, void **funcPtr, unsigned long long flags, int *driverStatus), (symbol, funcPtr, flags, driverStatus)) {
    ensure_init();
    if (!funcPtr || !symbol || !*symbol || flags > 2) return 1;
    *funcPtr = lookup_driver_symbol(symbol);
    if (driverStatus) *driverStatus = *funcPtr ? 0 : 1;
    return 0;
}

METAOPS_API(cudaError_t, cudaGetDriverEntryPointByVersion, 2,
    (const char *symbol, void **funcPtr, unsigned int cudaVersion, unsigned long long flags, int *status), (symbol, funcPtr, cudaVersion, flags, status)) {
    ensure_init();
    if (!funcPtr || !symbol || !*symbol || flags > 2 || cudaVersion > METAOPS_CUDA_VERSION) return 1;
    *funcPtr = lookup_driver_symbol(symbol);
    if (status) *status = *funcPtr ? 0 : 1;
    return 0;
}

/* --------------------------------------------------------------------------
 * cuBLAS & cuBLASLt (Exact M, N, K, dtype Roofline Timing!)
 * -------------------------------------------------------------------------- */

typedef int cublasStatus_t;

typedef struct MetaLtLayout {
    int cuda_dtype;
    uint64_t rows;
    uint64_t cols;
    int64_t ld;
    int batch_count, order;
    int64_t batch_stride;
    int nonstandard;
} MetaLtLayout;

typedef struct MetaLtMatmulDesc {
    int compute_type;
    int scale_type;
    int transa;
    int transb;
    int unsupported;
} MetaLtMatmulDesc;

static int cuda_dtype_bytes(int dt, int *is_fp8) {
    if (is_fp8) *is_fp8 = 0;
    /* cudaDataType_t: R_16F=2, R_32F=0, R_64F=1, R_16BF=14, R_8I=3, R_8F_E4M3=28, R_8F_E5M2=29 */
    if (dt == 28 || dt == 29) { if (is_fp8) *is_fp8 = 1; return 1; }
    if (dt == 3 || dt == 8) { if (is_fp8) *is_fp8 = 1; return 1; }
    if (dt == 2 || dt == 14) return 2;
    if (dt == 1) return 8;
    return 4;
}

#include "metaops_workspace.h"

static void record_cublas_gemm(void *stream, int64_t m, int64_t n, int64_t k, int64_t batch, int dt) {
    ensure_init();
    record_api_call("cublasLtMatmul");
    int is_fp8 = 0;
    int eb = cuda_dtype_bytes(dt, &is_fp8);
    double us = estimate_gemm_us(m, n, k, batch, eb, is_fp8);
    pthread_mutex_lock(&g_state_mu);
    g_stats.cublas_gemms++;
    g_stats.sim_gemm_us += us;
    g_stats.sim_total_us += us;
    pthread_mutex_unlock(&g_state_mu);
    if (metaops_tcp_enabled()) metaops_cuda_compute(stream, us);
}

/* SetStream resets a handle's user workspace, including when selecting
 * the default stream. Lt takes its workspace and stream directly instead. */
typedef struct MetaBlasHandle {
    cudaStream_t stream;
    void *workspace;
    size_t capacity;
    int math_mode, pointer_mode, atomics_mode;
    void *vendor_lt;
    struct MetaBlasHandle *next;
} MetaBlasHandle;
static MetaBlasHandle *g_blas_handles;
static pthread_mutex_t g_blas_handles_mu = PTHREAD_MUTEX_INITIALIZER;
static MetaBlasHandle *blas_find_locked(void *handle) {
    for (MetaBlasHandle *h = g_blas_handles; h; h = h->next)
        if (h == handle) return h;
    return NULL;
}
static int blas_snapshot(void *handle, MetaBlasHandle *out) {
    pthread_mutex_lock(&g_blas_handles_mu);
    MetaBlasHandle *h = blas_find_locked(handle);
    if (h) *out = *h;
    pthread_mutex_unlock(&g_blas_handles_mu);
    return h ? 0 : 7;
}
static void *async_blas_stream(void *handle) {
    MetaBlasHandle state;
    return metaops_tcp_enabled() && !blas_snapshot(handle, &state) ? state.stream : NULL;
}
/* Mark only output cells. Padding may hold unrelated control values. */
static int virtual_gemm(void *stream, void *dst, int64_t rows, int64_t cols,
                        int64_t ld, int64_t stride, int64_t batch, int dtype) {
    if (!metaops_tcp_enabled() || !dst || rows <= 0 || cols <= 0 || batch <= 0) return 0;
    size_t width = cuda_dtype_bytes(dtype, NULL);
    if (ld < rows || stride < 0 || (__int128)(batch - 1) * stride + (__int128)cols * ld > SIZE_MAX / width)
        return 1;
    for (int64_t b = 0; b < batch; b++) {
        char *base = (char *)dst + (size_t)b * stride * width;
        if (ld == rows) {
            if (metaops_range(stream, base, NULL, (size_t)rows * cols * width, -1)) return 1;
        } else {
            for (int64_t j = 0; j < cols; j++)
                if (metaops_range(stream, base + (size_t)j * ld * width, NULL, rows * width, -1)) return 1;
        }
    }
    return 0;
}

static int blas_mode(void *handle, int *mode, int field, int set) {
    if (!mode) return 7;
    pthread_mutex_lock(&g_blas_handles_mu);
    MetaBlasHandle *h = blas_find_locked(handle);
    if (h) {
        int *value = field == 0 ? &h->math_mode : field == 1 ? &h->pointer_mode : &h->atomics_mode;
        if (set) *value = *mode; else *mode = *value;
    }
    pthread_mutex_unlock(&g_blas_handles_mu);
    return h ? 0 : 7;
}


/* CUDA permits a cuBLAS handle wherever a cuBLASLt handle is accepted.
 * Preserve that public contract while cuBLAS itself uses the virtual planner. */
static void *vendor_lt_handle(void *handle) {
    if (!g_vendor_lt) return handle;
    pthread_mutex_lock(&g_blas_handles_mu);
    void *result = handle;
    for (MetaBlasHandle *h = g_blas_handles; h; h = h->next) {
        if (h == handle) { result = h->vendor_lt; break; }
    }
    pthread_mutex_unlock(&g_blas_handles_mu);
    return result;
}

METAOPS_LIBRARY(cublasStatus_t, cublasCreate_v2,
    (void **handle), (handle)) {
    if (!handle) return 7;
    MetaBlasHandle *h = calloc(1, sizeof(*h));
    if (!h) return 3;
    if (g_vendor_lt) {
        int enabled;
        int (*create)(void **) = metaops_vendor_symbol("cublasLtCreate", &enabled);
        int locked = metaops_vendor_lifecycle_enter("cublasLtCreate");
        int rc = create ? create(&h->vendor_lt) : 7;
        metaops_vendor_lifecycle_leave(locked);
        if (rc) { free(h); return rc; }
    }
    pthread_mutex_lock(&g_blas_handles_mu);
    h->next = g_blas_handles;
    g_blas_handles = h;
    pthread_mutex_unlock(&g_blas_handles_mu);
    *handle = h;
    return 0;
}
METAOPS_LIBRARY(cublasStatus_t, cublasDestroy_v2,
    (void *handle), (handle)) {
    if (!handle) return 0;
    MetaBlasHandle *h = handle;
    pthread_mutex_lock(&g_blas_handles_mu);
    MetaBlasHandle **p = &g_blas_handles;
    while (*p && *p != h) p = &(*p)->next;
    int found = *p != NULL;
    if (found) *p = h->next;
    pthread_mutex_unlock(&g_blas_handles_mu);
    if (!found) return 7;
    int rc = 0;
    if (h->vendor_lt) {
        int enabled;
        int (*destroy)(void *) = metaops_vendor_symbol("cublasLtDestroy", &enabled);
        int locked = metaops_vendor_lifecycle_enter("cublasLtDestroy");
        rc = destroy ? destroy(h->vendor_lt) : 7;
        metaops_vendor_lifecycle_leave(locked);
    }
    free(h);
    return rc;
}
METAOPS_LIBRARY(cublasStatus_t, cublasSetStream_v2,
    (void *h, cudaStream_t s), (h, s)) {
    if (async_validate(s, 0)) return 7;
    pthread_mutex_lock(&g_blas_handles_mu);
    MetaBlasHandle *handle = blas_find_locked(h);
    if (handle) {
        handle->stream = s;
        handle->workspace = NULL;
        handle->capacity = 0;
    }
    pthread_mutex_unlock(&g_blas_handles_mu);
    return handle ? 0 : 7;
}
METAOPS_LIBRARY(cublasStatus_t, cublasSetWorkspace_v2,
    (void *h, void *w, size_t sz), (h, w, sz)) {
    pthread_mutex_lock(&g_blas_handles_mu);
    MetaBlasHandle *handle = blas_find_locked(h);
    if (handle) {
        handle->workspace = w;
        handle->capacity = w ? sz : 0;
    }
    pthread_mutex_unlock(&g_blas_handles_mu);
    return handle ? 0 : 7;
}
METAOPS_LIBRARY(cublasStatus_t, cublasSetMathMode,
    (void *h, int mode), (h, mode)) { return mode < 0 ? 7 : blas_mode(h, &mode, 0, 1); }
METAOPS_LIBRARY(cublasStatus_t, cublasGetMathMode,
    (void *h, int *mode), (h, mode)) { return blas_mode(h, mode, 0, 0); }
METAOPS_LIBRARY(cublasStatus_t, cublasSetPointerMode_v2,
    (void *h, int mode), (h, mode)) { return mode < 0 || mode > 1 ? 7 : blas_mode(h, &mode, 1, 1); }
METAOPS_LIBRARY(cublasStatus_t, cublasGetPointerMode_v2,
    (void *h, int *mode), (h, mode)) { return blas_mode(h, mode, 1, 0); }
const char *cublasGetStatusString(cublasStatus_t s) { return s == 0 ? "CUBLAS_STATUS_SUCCESS" : "CUBLAS_STATUS_ERROR"; }

METAOPS_LIBRARY(cublasStatus_t, cublasGemmEx,
    (void *h, int ta, int tb, int m, int n, int k,
                            const void *alpha, const void *A, int Atype, int lda,
                            const void *B, int Btype, int ldb,
                            const void *beta, void *C, int Ctype, int ldc,
                            int computeType, int algo), (h, ta, tb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo)) {
    /* Default and tensor-op default allow the virtual device to pick a schedule. */
    if (h && alpha && beta && (algo == -1 || algo == 99) && Atype == Btype && Btype == Ctype) {
        MetaBlasHandle handle;
        if (blas_snapshot(h, &handle)) return 7;
        WorkspaceGemm g = {m, n, k, ta, tb, Atype, computeType, lda, ldb, ldc, ldc};
        init_gemm_workspace(&g, NULL, A, B, C, C, handle.workspace, handle.capacity, handle.stream);
    }
    void *stream = async_blas_stream(h);
    if (virtual_gemm(stream, C, m, n, ldc, 0, 1, Ctype)) return 13;
    record_cublas_gemm(stream, m, n, k, 1, Atype);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasGemmStridedBatchedEx,
    (void *h, int ta, int tb, int m, int n, int k,
                                          const void *alpha, const void *A, int Atype, int lda, long long strideA,
                                          const void *B, int Btype, int ldb, long long strideB,
                                          const void *beta, void *C, int Ctype, int ldc, long long strideC,
                                          int batchCount, int computeType, int algo), (h, ta, tb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta, C, Ctype, ldc, strideC, batchCount, computeType, algo)) {
    (void)h; (void)ta; (void)tb; (void)alpha; (void)A; (void)lda; (void)strideA;
    (void)B; (void)Btype; (void)ldb; (void)strideB; (void)beta; (void)C; (void)Ctype; (void)ldc; (void)strideC;
    (void)computeType; (void)algo;
    void *stream = async_blas_stream(h);
    if (virtual_gemm(stream, C, m, n, ldc, strideC, batchCount, Ctype)) return 13;
    record_cublas_gemm(stream, m, n, k, batchCount, Atype);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasHgemm,
    (void *h, int ta, int tb, int m, int n, int k,
                           const void *al, const void *A, int lda, const void *B, int ldb,
                           const void *be, void *C, int ldc), (h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc)) {
    (void)h; (void)ta; (void)tb; (void)al; (void)A; (void)lda; (void)B; (void)ldb; (void)be; (void)C; (void)ldc;
    void *stream = async_blas_stream(h);
    if (virtual_gemm(stream, C, m, n, ldc, 0, 1, 2)) return 13;
    record_cublas_gemm(stream, m, n, k, 1, 2);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemm_v2,
    (void *h, int ta, int tb, int m, int n, int k,
                              const float *al, const float *A, int lda, const float *B, int ldb,
                              const float *be, float *C, int ldc), (h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc)) {
    (void)h; (void)ta; (void)tb; (void)al; (void)A; (void)lda; (void)B; (void)ldb; (void)be; (void)C; (void)ldc;
    void *stream = async_blas_stream(h);
    if (virtual_gemm(stream, C, m, n, ldc, 0, 1, 0)) return 13;
    record_cublas_gemm(stream, m, n, k, 1, 0);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemmEx,
    (void *h, int ta, int tb, int m, int n, int k,
                             const float *al, const void *A, int Atype, int lda,
                             const void *B, int Btype, int ldb,
                             const float *be, void *C, int Ctype, int ldc), (h, ta, tb, m, n, k, al, A, Atype, lda, B, Btype, ldb, be, C, Ctype, ldc)) {
    (void)h; (void)ta; (void)tb; (void)al; (void)A; (void)lda; (void)B; (void)Btype; (void)ldb; (void)be; (void)C; (void)Ctype; (void)ldc;
    void *stream = async_blas_stream(h);
    if (virtual_gemm(stream, C, m, n, ldc, 0, 1, Ctype)) return 13;
    record_cublas_gemm(stream, m, n, k, 1, Atype);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemmStridedBatched,
    (void *h, int ta, int tb, int m, int n, int k,
                                         const float *al, const float *A, int lda, long long sA,
                                         const float *B, int ldb, long long sB,
                                         const float *be, float *C, int ldc, long long sC, int batch), (h, ta, tb, m, n, k, al, A, lda, sA, B, ldb, sB, be, C, ldc, sC, batch)) {
    (void)h; (void)ta; (void)tb; (void)al; (void)A; (void)lda; (void)sA; (void)B; (void)ldb; (void)sB; (void)be; (void)C; (void)ldc; (void)sC;
    void *stream = async_blas_stream(h);
    if (virtual_gemm(stream, C, m, n, ldc, sC, batch, 0)) return 13;
    record_cublas_gemm(stream, m, n, k, batch, 0);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasDgemm_v2,
    (void *h, int ta, int tb, int m, int n, int k,
                              const double *al, const double *A, int lda, const double *B, int ldb,
                              const double *be, double *C, int ldc), (h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc)) {
    (void)h; (void)ta; (void)tb; (void)al; (void)A; (void)lda; (void)B; (void)ldb; (void)be; (void)C; (void)ldc;
    void *stream = async_blas_stream(h);
    if (virtual_gemm(stream, C, m, n, ldc, 0, 1, 1)) return 13;
    record_cublas_gemm(stream, m, n, k, 1, 1);
    return 0;
}

/* cuBLASLt */
METAOPS_LIBRARY(size_t, cublasLtGetVersion,
    (void), ()) { return 120900; }
METAOPS_LIBRARY(cublasStatus_t, cublasLtCreate,
    (void **h), (h)) { if (h) *h = malloc(16); return 0; }
METAOPS_LIBRARY(cublasStatus_t, cublasLtDestroy,
    (void *h), (h)) { free(h); return 0; }

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatrixLayoutCreate,
    (void **layout, int type, uint64_t rows, uint64_t cols, int64_t ld), (layout, type, rows, cols, ld)) {
    MetaLtLayout *l = (MetaLtLayout *)calloc(1, sizeof(MetaLtLayout));
    if (!l) return 1;
    l->cuda_dtype = type;
    l->rows = rows;
    l->cols = cols;
    l->ld = ld;
    l->batch_count = 1;
    if (layout) *layout = l;
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatrixLayoutDestroy,
    (void *layout), (layout)) { free(layout); return 0; }
METAOPS_LIBRARY(cublasStatus_t, cublasLtMatrixLayoutSetAttribute,
    (void *layout, int attr, const void *buf, size_t sizeInBytes), (layout, attr, buf, sizeInBytes)) {
    if (layout && buf && attr == 5 && sizeInBytes >= sizeof(int)) { /* CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5 */
        ((MetaLtLayout *)layout)->batch_count = *(const int *)buf;
    } else if (layout) {
        MetaLtLayout *l = layout;
        l->nonstandard = 1;
        if (attr == 1 && buf && sizeInBytes == sizeof(int)) memcpy(&l->order, buf, sizeof(int));
        if (attr == 6 && buf && sizeInBytes == sizeof(int64_t))
            memcpy(&l->batch_stride, buf, sizeof(int64_t));
    }
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulDescCreate,
    (void **desc, int computeType, int scaleType), (desc, computeType, scaleType)) {
    MetaLtMatmulDesc *d = (MetaLtMatmulDesc *)calloc(1, sizeof(MetaLtMatmulDesc));
    if (!d) return 1;
    d->compute_type = computeType;
    d->scale_type = scaleType;
    if (desc) *desc = d;
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulDescDestroy,
    (void *desc), (desc)) { free(desc); return 0; }
METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulDescSetAttribute,
    (void *desc, int attr, const void *buf, size_t sizeInBytes), (desc, attr, buf, sizeInBytes)) {
    if (desc) {
        MetaLtMatmulDesc *d = desc;
        if (!buf || sizeInBytes < sizeof(int)) {
            d->unsupported = 1;
            return 0;
        }
        if (attr == 3) d->transa = *(const int *)buf; /* CUBLASLT_MATMUL_DESC_TRANSA */
        else if (attr == 4) d->transb = *(const int *)buf; /* CUBLASLT_MATMUL_DESC_TRANSB */
        else if (attr != 7 && attr != 8) d->unsupported = 1; /* Epilogue and bias leave the grid unchanged. */
    }
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulPreferenceCreate,
    (void **pref), (pref)) {
    if (!pref) return 7;
    MetaLtPreference *p = calloc(1, sizeof(*p));
    if (!p) return 3;
    p->reductions = REDUCTION_ALL; /* default workspace budget is zero */
    *pref = p;
    return 0;
}
METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulPreferenceDestroy,
    (void *pref), (pref)) { free(pref); return 0; }
METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulPreferenceSetAttribute,
    (void *pref, int attr, const void *buf, size_t sz), (pref, attr, buf, sz)) {
    MetaLtPreference *p = pref;
    if (!p || !buf) return 7;
    if (attr == 1) { /* MAX_WORKSPACE_BYTES */
        if (sz != sizeof(p->max_workspace)) return 7;
        memcpy(&p->max_workspace, buf, sz);
    } else if (attr == 3) { /* REDUCTION_SCHEME_MASK */
        if (sz != sizeof(p->reductions)) return 7;
        memcpy(&p->reductions, buf, sz);
    }
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulAlgoConfigGetAttribute,
    (const void *algo, int attr, void *buf, size_t sz, size_t *written), (algo, attr, buf, sz, written)) {
    WorkspacePlan plan;
    if (!lt_read_plan(algo, &plan)) return 15;
    uint32_t value;
    switch (attr) {
        case 1: value = plan.tile_id; break;
        case 2: value = plan.slices; break;
        case 3: value = plan.reduction; break;
        default: return 15;
    }
    if (!sz && !written) return 7;
    if (sz && (!buf || sz != sizeof(value))) return 7;
    if (sz) memcpy(buf, &value, sz);
    if (written) *written = sizeof(value);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulAlgoConfigSetAttribute,
    (void *algo, int attr, const void *buf, size_t sz), (algo, attr, buf, sz)) {
    MetaLtAlgo record = {.tag = METAOPS_LT_ALGO};
    if (!lt_read_plan(algo, &record.plan)) return 15;
    uint32_t value;
    if (!buf || sz != sizeof(value)) return 7;
    memcpy(&value, buf, sz);
    switch (attr) {
        case 1:
            if (!workspace_tile(value)) return 15;
            record.plan.tile_id = value;
            break;
        case 2:
            if (!value || value > INT_MAX) return 7;
            record.plan.slices = value;
            break;
        case 3:
            if (value != 0 && value != 1 && value != 2 && value != 4) return 7;
            record.plan.reduction = value;
            break;
        default: return 15;
    }
    memcpy(algo, &record, sizeof(record));
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulAlgoGetHeuristic,
    (void *lightHandle, void *opDesc, void *Adesc, void *Bdesc,
                                              void *Cdesc, void *Ddesc, void *pref, int requestedAlgoCount,
                                              void *heuristicResultsArray, int *returnAlgoCount), (vendor_lt_handle(lightHandle), opDesc, Adesc, Bdesc, Cdesc, Ddesc, pref, requestedAlgoCount, heuristicResultsArray, returnAlgoCount)) {
    if (returnAlgoCount) *returnAlgoCount = 0;
    if (requestedAlgoCount <= 0 || !heuristicResultsArray || !returnAlgoCount) return 7;
    /* CUDA 12/13 cublasLtMatmulHeuristicResult_t. Geometry outside the virtual
     * planner gets an explicit simulation-only candidate: some framework paths
     * require a candidate even when the status is success. Its separate tag
     * prevents interpreting it as a workspace plan or a vendor algorithm. */
    memset(heuristicResultsArray, 0, 96);
    WorkspaceGemm g;
    if (!lightHandle) return 15;
    if (!lt_geometry(opDesc, Adesc, Bdesc, Cdesc, Ddesc, &g)) {
        MetaLtAlgo fallback = {.tag = METAOPS_LT_FALLBACK};
        memcpy(heuristicResultsArray, &fallback, sizeof(fallback));
        *returnAlgoCount = 1;
        return 0;
    }
    const MetaLtPreference *p = pref;
    size_t budget = p ? p->max_workspace : 0;
    MetaLtAlgo record = {.tag = METAOPS_LT_ALGO};
    record.plan = plan_workspace(g.m, g.n, g.k, 1, gemm_element_bytes(g.type),
                                 accumulator_bytes(g.compute), budget, p ? p->reductions : 0);
    if (!record.plan.tile_id) return 15;
    size_t bytes = lt_workspace_bytes(record.plan, &g, budget);
    memcpy(heuristicResultsArray, &record, sizeof(record));
    memcpy((char *)heuristicResultsArray + 64, &bytes, sizeof(bytes));
    *returnAlgoCount = 1;
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmul,
    (void *lightHandle, void *computeDesc,
                              const void *alpha, const void *A, void *Adesc,
                              const void *B, void *Bdesc, const void *beta,
                              const void *C, void *Cdesc, void *D, void *Ddesc,
                              const void *algo, void *workspace, size_t workspaceSizeInBytes,
                              cudaStream_t stream), (vendor_lt_handle(lightHandle), computeDesc, alpha, A, Adesc, B, Bdesc, beta, C, Cdesc, D, Ddesc, algo, workspace, workspaceSizeInBytes, stream)) {
    MetaLtLayout *la = (MetaLtLayout *)Adesc;
    MetaLtLayout *lb = (MetaLtLayout *)Bdesc;
    MetaLtLayout *ld = (MetaLtLayout *)Ddesc;
    MetaLtMatmulDesc *md = (MetaLtMatmulDesc *)computeDesc;
    int64_t m = ld ? (int64_t)ld->rows : (la ? (int64_t)la->rows : 1);
    int64_t n = ld ? (int64_t)ld->cols : (lb ? (int64_t)lb->cols : 1);
    int64_t k = 1;
    if (la) {
        k = (md && md->transa) ? (int64_t)la->rows : (int64_t)la->cols;
    }
    int64_t batch = (ld && ld->batch_count > 1) ? ld->batch_count : (la ? la->batch_count : 1);
    int dt = la ? la->cuda_dtype : 14;
    WorkspaceGemm g;
    WorkspacePlan plan;
    if (lightHandle && alpha && beta && workspace && lt_geometry(md, la, lb, Cdesc, ld, &g) &&
        (!algo || lt_read_plan(algo, &plan))) {
        init_gemm_workspace(&g, algo ? &plan : NULL, A, B, C, D, workspace, workspaceSizeInBytes, stream);
    }
    if (metaops_tcp_enabled() && ld && D && m > 0 && n > 0) {
        int64_t rows = ld->order == 1 ? n : m, cols = ld->order == 1 ? m : n;
        // Packed orders have no ordinary leading dimension. Model the
        // logical output span instead of skipping the write altogether.
        int64_t pitch = ld->order > 1 || ld->ld < rows ? rows : ld->ld;
        int64_t stride = ld->batch_stride;
        if (batch > 1 && !stride && __builtin_mul_overflow(pitch, cols, &stride)) return 13;
        if (virtual_gemm(stream, D, rows, cols, pitch, stride, batch, ld->cuda_dtype)) return 13;
    }
    record_cublas_gemm(stream, m, n, k, batch, dt);
    return 0;
}

#include "metaops_blas_extensions.h"

/* --------------------------------------------------------------------------
 * NCCL (libnccl.so.2) with Real Cross-Process POSIX SHM Small-Tensor Collectives
 * + Zero-Copy Large-Tensor Hockney Timing
 * -------------------------------------------------------------------------- */

typedef int ncclResult_t;
/* CRITICAL x86-64 ABI: ncclUniqueId is a 128-byte struct passed BY VALUE */
typedef struct ncclUniqueId {
    char internal[128];
} ncclUniqueId;

#define META_NCCL_SHM_DATA_BYTES (64ULL * 1024ULL * 1024ULL)
#define META_NCCL_MAX_RANKS 256
#define META_NCCL_P2P_SLOTS 64
#define META_NCCL_P2P_SLOT_BYTES (4ULL * 1024ULL * 1024ULL)

typedef struct MetaP2PSlot {
    int used;
    int src;
    int dst;
    uint64_t seq;
    size_t bytes;
    unsigned char buf[META_NCCL_P2P_SLOT_BYTES];
} MetaP2PSlot;

typedef struct MetaShmComm {
    volatile int ready;
    int nranks;
    int active_refs;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    uint64_t barrier_gen;
    int barrier_arrived;
    uint64_t p2p_next_seq;
    /* Scalable P2P mailbox queue for up to 256 ranks (O(slots) instead of O(N^2)) */
    MetaP2PSlot p2p_slots[META_NCCL_P2P_SLOTS];
    unsigned char data[META_NCCL_SHM_DATA_BYTES];
} MetaShmComm;

typedef struct PendingRecv {
    struct MetaNcclComm *comm;
    int peer;
    void *recvbuff;
    size_t bytes;
} PendingRecv;

#define MAX_PENDING_RECVS 512
static __thread int t_nccl_group_depth = 0;
static __thread PendingRecv t_pending_recvs[MAX_PENDING_RECVS];
static __thread int t_num_pending_recvs = 0;

typedef struct MetaNcclComm {
    int nranks;
    int rank;
    char shm_name[96];
    MetaShmComm *shm;
    /* Cross-host TCP star-topology transport (auto-enabled for multi-node or METAOPS_NCCL_TCP=1) */
    int is_tcp;
    int tcp_listen_fd;
    int tcp_root_fd;
    int *tcp_peers;
} MetaNcclComm;
typedef MetaNcclComm *ncclComm_t;

static uint64_t g_nccl_uid_seq = 0;

/* Pending TCP listeners created by ncclGetUniqueId (consumed by rank 0 in ncclCommInitRank) */
#define MAX_TCP_LISTENERS 64
typedef struct TcpListenerSlot {
    int port;
    int fd;
} TcpListenerSlot;
static TcpListenerSlot g_tcp_listeners[MAX_TCP_LISTENERS];
static pthread_mutex_t g_tcp_mu = PTHREAD_MUTEX_INITIALIZER;

static int tcp_send_all(int fd, const void *buf, size_t len) {
    const unsigned char *p = (const unsigned char *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int tcp_recv_all(int fd, void *buf, size_t len) {
    unsigned char *p = (unsigned char *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static void tcp_set_nodelay(int fd) {
    int flag = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
}

static int should_use_tcp_nccl(void) {
    const char *env = getenv("METAOPS_NCCL_TCP");
    if (env && atoi(env) != 0) return 1;
    if (env && strcmp(env, "0") == 0) return 0;
    const char *ws = getenv("WORLD_SIZE");
    const char *lws = getenv("LOCAL_WORLD_SIZE");
    if (ws && lws && atoi(ws) > atoi(lws) && atoi(lws) > 0) return 1;
    return 0;
}

static void resolve_advertise_ip(char *out, size_t cap) {
    const char *ip = getenv("METAOPS_NCCL_IF_IP");
    if (!ip || !ip[0]) ip = getenv("MASTER_ADDR");
    if (!ip || !ip[0]) ip = "127.0.0.1";
    struct in_addr addr;
    if (inet_pton(AF_INET, ip, &addr) == 1) {
        snprintf(out, cap, "%s", ip);
        return;
    }
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(ip, NULL, &hints, &res) == 0 && res) {
        struct sockaddr_in *sin = (struct sockaddr_in *)res->ai_addr;
        inet_ntop(AF_INET, &sin->sin_addr, out, (socklen_t)cap);
        freeaddrinfo(res);
        return;
    }
    snprintf(out, cap, "127.0.0.1");
}

static int create_tcp_listener(int *out_port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = 0;
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 1024) != 0) {
        close(fd);
        return -1;
    }
    socklen_t alen = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &alen) != 0) {
        close(fd);
        return -1;
    }
    int port = (int)ntohs(addr.sin_port);
    pthread_mutex_lock(&g_tcp_mu);
    for (int i = 0; i < MAX_TCP_LISTENERS; ++i) {
        if (g_tcp_listeners[i].fd == 0) {
            g_tcp_listeners[i].port = port;
            g_tcp_listeners[i].fd = fd;
            break;
        }
    }
    pthread_mutex_unlock(&g_tcp_mu);
    if (out_port) *out_port = port;
    return fd;
}

static int take_tcp_listener(int port) {
    int fd = -1;
    pthread_mutex_lock(&g_tcp_mu);
    for (int i = 0; i < MAX_TCP_LISTENERS; ++i) {
        if (g_tcp_listeners[i].port == port && g_tcp_listeners[i].fd > 0) {
            fd = g_tcp_listeners[i].fd;
            g_tcp_listeners[i].fd = 0;
            g_tcp_listeners[i].port = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_tcp_mu);
    return fd;
}

static void tcp_barrier(ncclComm_t comm) {
    if (!comm || !comm->is_tcp || comm->nranks <= 1) return;
    unsigned char tok = 1;
    if (comm->rank == 0) {
        for (int r = 1; r < comm->nranks; ++r) {
            if (comm->tcp_peers && comm->tcp_peers[r] >= 0) {
                tcp_recv_all(comm->tcp_peers[r], &tok, 1);
            }
        }
        tok = 2;
        for (int r = 1; r < comm->nranks; ++r) {
            if (comm->tcp_peers && comm->tcp_peers[r] >= 0) {
                tcp_send_all(comm->tcp_peers[r], &tok, 1);
            }
        }
    } else if (comm->tcp_root_fd >= 0) {
        tcp_send_all(comm->tcp_root_fd, &tok, 1);
        tcp_recv_all(comm->tcp_root_fd, &tok, 1);
    }
}

static void init_tcp_comm(MetaNcclComm *c, const char *ip, int port) {
    c->is_tcp = 1;
    c->tcp_listen_fd = -1;
    c->tcp_root_fd = -1;
    if (c->nranks <= 1) {
        int lfd = take_tcp_listener(port);
        if (lfd >= 0) close(lfd);
        return;
    }
    if (c->rank == 0) {
        int lfd = take_tcp_listener(port);
        if (lfd < 0) return;
        c->tcp_listen_fd = lfd;
        c->tcp_peers = (int *)malloc((size_t)c->nranks * sizeof(int));
        if (!c->tcp_peers) return;
        for (int i = 0; i < c->nranks; ++i) c->tcp_peers[i] = -1;
        int accepted = 0;
        while (accepted < c->nranks - 1) {
            int pfd = accept(lfd, NULL, NULL);
            if (pfd < 0) {
                if (errno == EINTR) continue;
                break;
            }
            tcp_set_nodelay(pfd);
            int32_t rrank = -1;
            if (tcp_recv_all(pfd, &rrank, sizeof(rrank)) == 0 && rrank > 0 && rrank < c->nranks) {
                c->tcp_peers[rrank] = pfd;
                accepted++;
            } else {
                close(pfd);
            }
        }
        /* Wait until all ranks finish connecting before releasing */
        tcp_barrier(c);
    } else {
        struct sockaddr_in saddr;
        memset(&saddr, 0, sizeof(saddr));
        saddr.sin_family = AF_INET;
        saddr.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, ip, &saddr.sin_addr);
        for (int retry = 0; retry < 30000; ++retry) {
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) break;
            if (connect(fd, (struct sockaddr *)&saddr, sizeof(saddr)) == 0) {
                tcp_set_nodelay(fd);
                int32_t my_r = (int32_t)c->rank;
                if (tcp_send_all(fd, &my_r, sizeof(my_r)) == 0) {
                    c->tcp_root_fd = fd;
                    tcp_barrier(c);
                    return;
                }
            }
            close(fd);
            usleep(1000);
        }
    }
}

static size_t nccl_dtype_bytes(int dt) {
    /* ncclInt8=0, ncclUint8=1, ncclInt32=2, ncclUint32=3, ncclInt64=4, ncclUint64=5,
       ncclFloat16=6, ncclFloat32=7, ncclFloat64=8, ncclBfloat16=9, ncclFloat8e4m3=10, ncclFloat8e5m2=11 */
    if (dt == 0 || dt == 1 || dt == 10 || dt == 11) return 1;
    if (dt == 6 || dt == 9) return 2;
    if (dt == 4 || dt == 5 || dt == 8) return 8;
    return 4;
}

static MetaShmComm *attach_shm_comm(const char *shm_name, int nranks) {
    if (!shm_name || shm_name[0] != '/' || nranks <= 1) return NULL;
    int fd = shm_open(shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd >= 0) {
        if (ftruncate(fd, (off_t)sizeof(MetaShmComm)) != 0) {
            close(fd);
            return NULL;
        }
        MetaShmComm *s = (MetaShmComm *)mmap(NULL, sizeof(MetaShmComm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (s == MAP_FAILED) return NULL;
        /* Zero control header + slot metadata flags; payload buffers are lazily zero-filled by OS */
        memset(s, 0, offsetof(MetaShmComm, p2p_slots));
        for (int i = 0; i < META_NCCL_P2P_SLOTS; ++i) {
            s->p2p_slots[i].used = 0;
        }
        pthread_mutexattr_t ma;
        pthread_condattr_t ca;
        pthread_mutexattr_init(&ma);
        pthread_mutexattr_setpshared(&ma, PTHREAD_PROCESS_SHARED);
        pthread_condattr_init(&ca);
        pthread_condattr_setpshared(&ca, PTHREAD_PROCESS_SHARED);
        pthread_mutex_init(&s->mu, &ma);
        pthread_cond_init(&s->cv, &ca);
        pthread_mutexattr_destroy(&ma);
        pthread_condattr_destroy(&ca);
        s->nranks = nranks;
        s->active_refs = 1;
        __atomic_store_n(&s->ready, 1, __ATOMIC_RELEASE);
        return s;
    }
    /* Another rank created it first; wait up to 30s for large-scale (64-256 rank) startup */
    for (int retry = 0; retry < 30000; ++retry) {
        fd = shm_open(shm_name, O_RDWR, 0600);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && (size_t)st.st_size >= sizeof(MetaShmComm)) {
                MetaShmComm *s = (MetaShmComm *)mmap(NULL, sizeof(MetaShmComm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                close(fd);
                if (s == MAP_FAILED) return NULL;
                for (int w = 0; w < 30000; ++w) {
                    if (__atomic_load_n(&s->ready, __ATOMIC_ACQUIRE) == 1) {
                        pthread_mutex_lock(&s->mu);
                        s->active_refs++;
                        pthread_mutex_unlock(&s->mu);
                        return s;
                    }
                    usleep(1000);
                }
                munmap(s, sizeof(MetaShmComm));
                return NULL;
            }
            close(fd);
        }
        usleep(1000);
    }
    return NULL;
}

static void shm_barrier(MetaShmComm *s, int nranks) {
    if (!s || nranks <= 1) return;
    pthread_mutex_lock(&s->mu);
    uint64_t gen = s->barrier_gen;
    s->barrier_arrived++;
    if (s->barrier_arrived >= nranks) {
        s->barrier_arrived = 0;
        s->barrier_gen = gen + 1;
        pthread_cond_broadcast(&s->cv);
    } else {
        while (s->barrier_gen == gen) {
            pthread_cond_wait(&s->cv, &s->mu);
        }
    }
    pthread_mutex_unlock(&s->mu);
}

static inline float bf16_to_f32(uint16_t v) {
    uint32_t u = ((uint32_t)v) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return (uint16_t)(u >> 16);
}

static void reduce_shm_slots(void *dst, const unsigned char *slots, size_t count, int nranks, int dt, int op) {
    /* op: ncclSum=0, ncclProd=1, ncclMax=2, ncclMin=3, ncclAvg=4 */
    size_t elem_sz = nccl_dtype_bytes(dt);
    size_t stride = count * elem_sz;
    if (dt == 4) { /* int64 */
        int64_t *out = (int64_t *)dst;
        for (size_t i = 0; i < count; ++i) {
            int64_t acc = ((const int64_t *)slots)[i];
            for (int r = 1; r < nranks; ++r) {
                int64_t v = ((const int64_t *)(slots + (size_t)r * stride))[i];
                if (op == 0 || op == 4) acc += v;
                else if (op == 1) acc *= v;
                else if (op == 2) { if (v > acc) acc = v; }
                else if (op == 3) { if (v < acc) acc = v; }
            }
            if (op == 4 && nranks > 0) acc /= nranks;
            out[i] = acc;
        }
    } else if (dt == 2) { /* int32 */
        int32_t *out = (int32_t *)dst;
        for (size_t i = 0; i < count; ++i) {
            int32_t acc = ((const int32_t *)slots)[i];
            for (int r = 1; r < nranks; ++r) {
                int32_t v = ((const int32_t *)(slots + (size_t)r * stride))[i];
                if (op == 0 || op == 4) acc += v;
                else if (op == 1) acc *= v;
                else if (op == 2) { if (v > acc) acc = v; }
                else if (op == 3) { if (v < acc) acc = v; }
            }
            if (op == 4 && nranks > 0) acc /= nranks;
            out[i] = acc;
        }
    } else if (dt == 7) { /* float32 */
        float *out = (float *)dst;
        for (size_t i = 0; i < count; ++i) {
            float acc = ((const float *)slots)[i];
            for (int r = 1; r < nranks; ++r) {
                float v = ((const float *)(slots + (size_t)r * stride))[i];
                if (op == 0 || op == 4) acc += v;
                else if (op == 1) acc *= v;
                else if (op == 2) { if (v > acc) acc = v; }
                else if (op == 3) { if (v < acc) acc = v; }
            }
            if (op == 4 && nranks > 0) acc /= (float)nranks;
            out[i] = acc;
        }
    } else if (dt == 8) { /* float64 */
        double *out = (double *)dst;
        for (size_t i = 0; i < count; ++i) {
            double acc = ((const double *)slots)[i];
            for (int r = 1; r < nranks; ++r) {
                double v = ((const double *)(slots + (size_t)r * stride))[i];
                if (op == 0 || op == 4) acc += v;
                else if (op == 1) acc *= v;
                else if (op == 2) { if (v > acc) acc = v; }
                else if (op == 3) { if (v < acc) acc = v; }
            }
            if (op == 4 && nranks > 0) acc /= (double)nranks;
            out[i] = acc;
        }
    } else if (dt == 9) { /* bfloat16 */
        uint16_t *out = (uint16_t *)dst;
        for (size_t i = 0; i < count; ++i) {
            float acc = bf16_to_f32(((const uint16_t *)slots)[i]);
            for (int r = 1; r < nranks; ++r) {
                float v = bf16_to_f32(((const uint16_t *)(slots + (size_t)r * stride))[i]);
                if (op == 0 || op == 4) acc += v;
                else if (op == 1) acc *= v;
                else if (op == 2) { if (v > acc) acc = v; }
                else if (op == 3) { if (v < acc) acc = v; }
            }
            if (op == 4 && nranks > 0) acc /= (float)nranks;
            out[i] = f32_to_bf16(acc);
        }
    } else if (dt == 1) { /* uint8 */
        uint8_t *out = (uint8_t *)dst;
        for (size_t i = 0; i < count; ++i) {
            unsigned int acc = slots[i];
            for (int r = 1; r < nranks; ++r) {
                unsigned int v = slots[(size_t)r * stride + i];
                if (op == 0 || op == 4) acc += v;
                else if (op == 1) acc *= v;
                else if (op == 2) { if (v > acc) acc = v; }
                else if (op == 3) { if (v < acc) acc = v; }
            }
            if (op == 4 && nranks > 0) acc /= (unsigned int)nranks;
            out[i] = (uint8_t)acc;
        }
    } else {
        memcpy(dst, slots, stride);
    }
}

static void record_nccl_op(ncclComm_t comm, size_t count, int dt, int is_allreduce) {
    ensure_init();
    int nr = (comm && comm->nranks > 0) ? comm->nranks : g_num_gpus;
    size_t bytes = count * nccl_dtype_bytes(dt);
    double us = estimate_nccl_us(bytes, nr, is_allreduce);
    pthread_mutex_lock(&g_state_mu);
    g_stats.nccl_collectives++;
    g_stats.sim_nccl_us += us;
    g_stats.sim_total_us += us;
    pthread_mutex_unlock(&g_state_mu);
}

#include "metaops_async_reduce.h"

static int async_nccl(ncclComm_t comm, void *stream, int kind, const void *src, void *dst,
                      size_t count, int dtype, int op, int peer) {
    int rank, n;
    size_t bytes;
    if (async_validate(stream, 0) || metaops_info(comm, &rank, &n) || dtype < 0 || dtype > 11 || peer < 0 || peer >= n ||
        (kind <= RECV && peer == rank) || __builtin_mul_overflow(count, nccl_dtype_bytes(dtype), &bytes) ||
        bytes > SIZE_MAX / (size_t)n ||
        (bytes && !src && kind != RECV && (rank == peer || (kind != BROADCAST && kind != SCATTER))) ||
        (bytes && !dst && kind != SEND && (rank == peer || (kind != GATHER && kind != REDUCE)))) return 4;
    Request request = {.stream = stream, .kind = kind, .src = src, .dst = dst, .bytes = bytes,
                       .peer = peer, .dtype = dtype, .reduction = op};
    int rc = metaops_submit(comm, request, t_nccl_group_depth);
    if (!rc) {
        pthread_mutex_lock(&g_state_mu);
        g_stats.nccl_collectives++;
        pthread_mutex_unlock(&g_state_mu);
    }
    return rc;
}

METAOPS_LIBRARY(ncclResult_t, ncclGetVersion,
    (int *version), (version)) { record_api_call("ncclGetVersion"); if (version) *version = 22304; return 0; }
const char *ncclGetErrorString(ncclResult_t r) { return r == 0 ? "ncclSuccess" : "ncclError"; }
const char *ncclGetLastError(ncclComm_t comm) { (void)comm; return ""; }
METAOPS_LIBRARY(ncclResult_t, ncclGetUniqueId,
    (ncclUniqueId *uniqueId), (uniqueId)) {
    record_api_call("ncclGetUniqueId");
    if (metaops_tcp_enabled()) return uniqueId ? metaops_uid(uniqueId->internal) : 4;
    ensure_init();
    if (uniqueId) {
        memset(uniqueId, 0, sizeof(*uniqueId));
        if (should_use_tcp_nccl()) {
            int port = 0;
            if (create_tcp_listener(&port) >= 0 && port > 0) {
                char ip[64] = {0};
                resolve_advertise_ip(ip, sizeof(ip));
                snprintf(uniqueId->internal, sizeof(uniqueId->internal), "tcp://%s:%d", ip, port);
                return 0;
            }
        }
        uint64_t seq = __atomic_add_fetch(&g_nccl_uid_seq, 1, __ATOMIC_RELAXED);
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        snprintf(uniqueId->internal, sizeof(uniqueId->internal), "/mops_n_%d_%llu_%lx",
                 (int)getpid(), (unsigned long long)seq, (unsigned long)(ts.tv_nsec & 0xFFFFF));
    }
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommInitRank,
    (ncclComm_t *comm, int nranks, ncclUniqueId commId, int rank), (comm, nranks, commId, rank)) {
    record_api_call("ncclCommInitRank");
    if (metaops_tcp_enabled()) {
        if (!comm) return 4;
        *comm = metaops_connect(commId.internal, rank, nranks, 0);
        return *comm ? 0 : 5;
    }
    ensure_init();
    MetaNcclComm *c = (MetaNcclComm *)calloc(1, sizeof(MetaNcclComm));
    if (c) {
        c->nranks = nranks > 0 ? nranks : 1;
        c->rank = rank;
        c->tcp_listen_fd = -1;
        c->tcp_root_fd = -1;
        if (strncmp(commId.internal, "tcp://", 6) == 0) {
            char ip[64] = {0};
            int port = 0;
            if (sscanf(commId.internal + 6, "%63[^:]:%d", ip, &port) == 2 && port > 0) {
                init_tcp_comm(c, ip, port);
            }
        } else if (commId.internal[0] == '/') {
            snprintf(c->shm_name, sizeof(c->shm_name), "%.95s", commId.internal);
            c->shm = attach_shm_comm(c->shm_name, c->nranks);
        }
    }
    if (comm) *comm = c;
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommInitRankConfig,
    (ncclComm_t *comm, int nranks, ncclUniqueId commId, int rank, void *cfg), (comm, nranks, commId, rank, cfg)) {
    record_api_call("ncclCommInitRankConfig");
    (void)cfg;
    return metaops_impl_ncclCommInitRank(comm, nranks, commId, rank);
}
METAOPS_LIBRARY(ncclResult_t, ncclCommInitRankScalable,
    (ncclComm_t *comm, int nranks, int myrank, int nId, ncclUniqueId *commIds, void *cfg), (comm, nranks, myrank, nId, commIds, cfg)) {
    record_api_call("ncclCommInitRankScalable");
    if (metaops_tcp_enabled()) {
        if (!comm || !commIds || nId <= 0) return 4;
        *comm = metaops_connect(commIds, myrank, nranks, nId);
        return *comm ? 0 : 2;
    }
    (void)cfg;
    ncclUniqueId id;
    memset(&id, 0, sizeof(id));
    if (nId > 0 && commIds) id = commIds[0];
    return metaops_impl_ncclCommInitRank(comm, nranks, id, myrank);
}
METAOPS_LIBRARY(ncclResult_t, ncclCommInitAll,
    (ncclComm_t *comms, int ndev, const int *devlist), (comms, ndev, devlist)) {
    record_api_call("ncclCommInitAll");
    if (metaops_tcp_enabled()) return 5;
    (void)devlist;
    ncclUniqueId dummy;
    memset(&dummy, 0, sizeof(dummy));
    for (int i = 0; i < ndev; ++i) {
        metaops_impl_ncclCommInitRank(&comms[i], ndev, dummy, i);
    }
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommSplit,
    (ncclComm_t comm, int color, int key, ncclComm_t *newcomm, void *cfg), (comm, color, key, newcomm, cfg)) {
    record_api_call("ncclCommSplit");
    if (metaops_tcp_enabled()) {
        if (!newcomm) return 4;
        void *child = NULL;
        int rc = metaops_split(comm, color, key, &child);
        *newcomm = child;
        return rc;
    }
    (void)key; (void)cfg;
    if (color < 0) {
        if (newcomm) *newcomm = NULL;
        return 0;
    }
    ncclUniqueId child_id;
    memset(&child_id, 0, sizeof(child_id));
    if (comm && comm->shm_name[0] == '/') {
        snprintf(child_id.internal, sizeof(child_id.internal), "%.60s_c%d", comm->shm_name, color);
    }
    return metaops_impl_ncclCommInitRank(newcomm, comm ? comm->nranks : 1, child_id, comm ? comm->rank : 0);
}
METAOPS_LIBRARY(ncclResult_t, ncclCommCount,
    (const ncclComm_t comm, int *count), (comm, count)) {
    if (metaops_tcp_enabled()) return metaops_info(comm, NULL, count);
    if (count) *count = comm ? comm->nranks : 1;
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommUserRank,
    (const ncclComm_t comm, int *rank), (comm, rank)) {
    if (metaops_tcp_enabled()) return metaops_info(comm, rank, NULL);
    if (rank) *rank = comm ? comm->rank : 0;
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommGetAsyncError,
    (ncclComm_t comm, ncclResult_t *err), (comm, err)) {
    if (!err) return metaops_tcp_enabled() ? 4 : 0;
    *err = metaops_tcp_enabled() ? metaops_async_error(comm) : 0;
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommDestroy,
    (ncclComm_t comm), (comm)) {
    record_api_call("ncclCommDestroy");
    if (metaops_tcp_enabled()) { metaops_close(comm, 0); return 0; }
    if (comm) {
        if (comm->is_tcp) {
            if (comm->tcp_peers) {
                for (int r = 1; r < comm->nranks; ++r) {
                    if (comm->tcp_peers[r] >= 0) close(comm->tcp_peers[r]);
                }
                free(comm->tcp_peers);
            }
            if (comm->tcp_listen_fd >= 0) close(comm->tcp_listen_fd);
            if (comm->tcp_root_fd >= 0) close(comm->tcp_root_fd);
        }
        if (comm->shm) {
            int last = 0;
            pthread_mutex_lock(&comm->shm->mu);
            comm->shm->active_refs--;
            if (comm->shm->active_refs <= 0) last = 1;
            pthread_mutex_unlock(&comm->shm->mu);
            munmap(comm->shm, sizeof(MetaShmComm));
            if (last && comm->shm_name[0] == '/') {
                shm_unlink(comm->shm_name);
            }
        }
        free(comm);
    }
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommFinalize,
    (ncclComm_t comm), (comm)) { record_api_call("ncclCommFinalize");
    if (metaops_tcp_enabled()) return metaops_info(comm, NULL, NULL);
    (void)comm; return 0; }
METAOPS_LIBRARY(ncclResult_t, ncclCommAbort,
    (ncclComm_t comm), (comm)) {
    if (metaops_tcp_enabled()) { metaops_close(comm, 1); return 0; }
    return metaops_impl_ncclCommDestroy(comm); }
METAOPS_LIBRARY(ncclResult_t, ncclCommRegister,
    (const ncclComm_t comm, void *buff, size_t size, void **handle), (comm, buff, size, handle)) {
    (void)comm; (void)buff; (void)size;
    if (handle) *handle = (void *)(uintptr_t)0x6001;
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommDeregister,
    (const ncclComm_t comm, void *handle), (comm, handle)) { (void)comm; (void)handle; return 0; }
METAOPS_LIBRARY(ncclResult_t, ncclCommWindowRegister,
    (ncclComm_t comm, void *buff, size_t size, void **win, int flags), (comm, buff, size, win, flags)) {
    (void)comm; (void)buff; (void)size; (void)flags;
    if (win) *win = (void *)(uintptr_t)0x6002;
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclCommWindowDeregister,
    (ncclComm_t comm, void *win), (comm, win)) { (void)comm; (void)win; return 0; }
METAOPS_LIBRARY(ncclResult_t, ncclCommShrink,
    (ncclComm_t comm, int *excludeRanksList, int excludeRanksCount, ncclComm_t *newcomm, void *cfg, int shrinkFlags), (comm, excludeRanksList, excludeRanksCount, newcomm, cfg, shrinkFlags)) {
    if (metaops_tcp_enabled()) return 5;
    (void)excludeRanksList; (void)excludeRanksCount; (void)cfg; (void)shrinkFlags;
    return metaops_impl_ncclCommSplit(comm, 0, 0, newcomm, NULL);
}
METAOPS_LIBRARY(ncclResult_t, ncclRedOpCreatePreMulSum,
    (int *op, void *scalar, int dt, int residence, ncclComm_t comm), (op, scalar, dt, residence, comm)) {
    (void)scalar; (void)dt; (void)residence; (void)comm;
    if (op) *op = 0; /* fallback to ncclSum */
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclRedOpDestroy,
    (int op, ncclComm_t comm), (op, comm)) { (void)op; (void)comm; return 0; }
static int is_small_readable(const void *p) {
    /* Both small posix_memalign buffers and large MAP_NORESERVE mmaps are directly readable/writable
     * in host virtual memory (Linux demand-pages only the touched 4 KiB pages). Callers already
     * bound transfer size via META_NCCL_SHM_DATA_BYTES / META_NCCL_P2P_SLOT_BYTES, so tensors carved
     * out of PyTorch CUDACachingAllocator 20 MiB segments work seamlessly at any model scale! */
    return p != NULL;
}

static void complete_one_p2p_recv(ncclComm_t comm, int peer, void *recvbuff, size_t bytes) {
    if (!comm || comm->nranks <= 1) return;
    int me = comm->rank;
    if (comm->is_tcp) {
        int fd = -1;
        if (me == 0 && peer > 0 && peer < comm->nranks && comm->tcp_peers) {
            fd = comm->tcp_peers[peer];
        } else if (me > 0 && peer == 0) {
            fd = comm->tcp_root_fd;
        }
        if (fd < 0) return;
        uint64_t avail = 0;
        if (tcp_recv_all(fd, &avail, sizeof(avail)) != 0 || avail == 0) return;
        size_t copy_n = bytes < (size_t)avail ? bytes : (size_t)avail;
        if (copy_n > 0 && recvbuff && is_small_readable(recvbuff)) {
            if (tcp_recv_all(fd, recvbuff, copy_n) == 0) {
                mark_alloc_has_real_data(recvbuff);
            }
        } else {
            copy_n = 0;
        }
        /* Drain any trailing bytes to keep the TCP stream framed */
        size_t rem = (size_t)avail - copy_n;
        unsigned char discard[4096];
        while (rem > 0) {
            size_t chunk = rem < sizeof(discard) ? rem : sizeof(discard);
            if (tcp_recv_all(fd, discard, chunk) != 0) break;
            rem -= chunk;
        }
        return;
    }
    if (!comm->shm) return;
    if (me < 0 || me >= META_NCCL_MAX_RANKS || peer < 0 || peer >= META_NCCL_MAX_RANKS) return;
    MetaShmComm *s = comm->shm;
    pthread_mutex_lock(&s->mu);
    int found = -1;
    while (found < 0) {
        uint64_t best_seq = UINT64_MAX;
        for (int i = 0; i < META_NCCL_P2P_SLOTS; ++i) {
            if (s->p2p_slots[i].used && s->p2p_slots[i].src == peer && s->p2p_slots[i].dst == me) {
                if (s->p2p_slots[i].seq < best_seq) {
                    best_seq = s->p2p_slots[i].seq;
                    found = i;
                }
            }
        }
        if (found < 0) {
            pthread_cond_wait(&s->cv, &s->mu);
        }
    }
    size_t avail = s->p2p_slots[found].bytes;
    size_t copy_n = bytes < avail ? bytes : avail;
    if (copy_n > 0 && copy_n <= META_NCCL_P2P_SLOT_BYTES && recvbuff && is_small_readable(recvbuff)) {
        memcpy(recvbuff, s->p2p_slots[found].buf, copy_n);
        mark_alloc_has_real_data(recvbuff);
    }
    s->p2p_slots[found].used = 0;
    pthread_cond_broadcast(&s->cv);
    pthread_mutex_unlock(&s->mu);
}

METAOPS_LIBRARY(ncclResult_t, ncclGroupStart,
    (void), ()) {
    record_api_call("ncclGroupStart");
    t_nccl_group_depth++;
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclGroupEnd,
    (void), ()) {
    record_api_call("ncclGroupEnd");
    if (metaops_tcp_enabled()) {
        if (!t_nccl_group_depth) return 5;
        return --t_nccl_group_depth ? 0 : metaops_group_end();
    }
    if (t_nccl_group_depth > 0) t_nccl_group_depth--;
    if (t_nccl_group_depth == 0 && t_num_pending_recvs > 0) {
        int n = t_num_pending_recvs;
        t_num_pending_recvs = 0;
        for (int i = 0; i < n; ++i) {
            complete_one_p2p_recv(
                t_pending_recvs[i].comm,
                t_pending_recvs[i].peer,
                t_pending_recvs[i].recvbuff,
                t_pending_recvs[i].bytes
            );
        }
    }
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclGroupSimulateEnd,
    (void *simInfo), (simInfo)) {
    if (metaops_tcp_enabled()) { metaops_group_discard(); t_nccl_group_depth = 0; return 0; }
    (void)simInfo; return 0; }
METAOPS_LIBRARY(ncclResult_t, ncclMemAlloc,
    (void **ptr, size_t size), (ptr, size)) { return metaops_impl_cudaMalloc(ptr, size); }
METAOPS_LIBRARY(ncclResult_t, ncclMemFree,
    (void *ptr), (ptr)) { return metaops_impl_cudaFree(ptr); }

METAOPS_LIBRARY(ncclResult_t, ncclAllReduce,
    (const void *sendbuff, void *recvbuff, size_t count, int dt, int op, ncclComm_t comm, cudaStream_t stream), (sendbuff, recvbuff, count, dt, op, comm, stream)) {
    record_api_call("ncclAllReduce");
    if (metaops_tcp_enabled()) return async_nccl(comm, stream, ALLREDUCE, sendbuff, recvbuff, count, dt, op, 0);
    (void)stream;
    size_t bytes = count * nccl_dtype_bytes(dt);
    if (comm && comm->is_tcp && comm->nranks > 1) {
        if (bytes > 0 && bytes * (size_t)comm->nranks <= META_NCCL_SHM_DATA_BYTES && is_small_readable(sendbuff) && is_small_readable(recvbuff)) {
            if (comm->rank == 0) {
                unsigned char *buf = (unsigned char *)malloc(bytes * (size_t)comm->nranks);
                if (buf) {
                    memcpy(buf, sendbuff, bytes);
                    for (int r = 1; r < comm->nranks; ++r) {
                        tcp_recv_all(comm->tcp_peers[r], buf + (size_t)r * bytes, bytes);
                    }
                    reduce_shm_slots(recvbuff, buf, count, comm->nranks, dt, op);
                    mark_alloc_has_real_data(recvbuff);
                    for (int r = 1; r < comm->nranks; ++r) {
                        tcp_send_all(comm->tcp_peers[r], recvbuff, bytes);
                    }
                    free(buf);
                }
            } else if (comm->tcp_root_fd >= 0) {
                tcp_send_all(comm->tcp_root_fd, sendbuff, bytes);
                tcp_recv_all(comm->tcp_root_fd, recvbuff, bytes);
                mark_alloc_has_real_data(recvbuff);
            }
        } else {
            tcp_barrier(comm);
        }
    } else if (comm && comm->shm && comm->nranks > 1) {
        if (bytes > 0 && bytes * (size_t)comm->nranks <= META_NCCL_SHM_DATA_BYTES && is_small_readable(sendbuff) && is_small_readable(recvbuff)) {
            memcpy(comm->shm->data + (size_t)comm->rank * bytes, sendbuff, bytes);
            shm_barrier(comm->shm, comm->nranks);
            reduce_shm_slots(recvbuff, comm->shm->data, count, comm->nranks, dt, op);
            mark_alloc_has_real_data(recvbuff);
            shm_barrier(comm->shm, comm->nranks);
        } else {
            shm_barrier(comm->shm, comm->nranks);
        }
    } else if (sendbuff && recvbuff && sendbuff != recvbuff) {
        smart_memcpy(recvbuff, sendbuff, bytes, 3);
    }
    record_nccl_op(comm, count, dt, 1);
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclAllGather,
    (const void *sendbuff, void *recvbuff, size_t sendcount, int dt, ncclComm_t comm, cudaStream_t stream), (sendbuff, recvbuff, sendcount, dt, comm, stream)) {
    record_api_call("ncclAllGather");
    if (metaops_tcp_enabled()) return async_nccl(comm, stream, ALLGATHER, sendbuff, recvbuff, sendcount, dt, 0, 0);
    (void)stream;
    int nr = (comm && comm->nranks > 0) ? comm->nranks : g_num_gpus;
    size_t send_bytes = sendcount * nccl_dtype_bytes(dt);
    size_t total_bytes = send_bytes * (size_t)nr;
    if (comm && comm->is_tcp && comm->nranks > 1) {
        if (total_bytes > 0 && total_bytes <= META_NCCL_SHM_DATA_BYTES && is_small_readable(sendbuff) && is_small_readable(recvbuff)) {
            if (comm->rank == 0) {
                unsigned char *buf = (unsigned char *)malloc(total_bytes);
                if (buf) {
                    memcpy(buf, sendbuff, send_bytes);
                    for (int r = 1; r < comm->nranks; ++r) {
                        tcp_recv_all(comm->tcp_peers[r], buf + (size_t)r * send_bytes, send_bytes);
                    }
                    memcpy(recvbuff, buf, total_bytes);
                    mark_alloc_has_real_data(recvbuff);
                    for (int r = 1; r < comm->nranks; ++r) {
                        tcp_send_all(comm->tcp_peers[r], buf, total_bytes);
                    }
                    free(buf);
                }
            } else if (comm->tcp_root_fd >= 0) {
                tcp_send_all(comm->tcp_root_fd, sendbuff, send_bytes);
                tcp_recv_all(comm->tcp_root_fd, recvbuff, total_bytes);
                mark_alloc_has_real_data(recvbuff);
            }
        } else {
            tcp_barrier(comm);
        }
    } else if (comm && comm->shm && comm->nranks > 1) {
        if (total_bytes > 0 && total_bytes <= META_NCCL_SHM_DATA_BYTES && is_small_readable(sendbuff) && is_small_readable(recvbuff)) {
            memcpy(comm->shm->data + (size_t)comm->rank * send_bytes, sendbuff, send_bytes);
            shm_barrier(comm->shm, comm->nranks);
            memcpy(recvbuff, comm->shm->data, total_bytes);
            mark_alloc_has_real_data(recvbuff);
            shm_barrier(comm->shm, comm->nranks);
        } else {
            shm_barrier(comm->shm, comm->nranks);
        }
    } else if (sendbuff && recvbuff && send_bytes > 0 && is_small_readable(sendbuff) && is_small_readable(recvbuff)) {
        memcpy(recvbuff, sendbuff, send_bytes);
        mark_alloc_has_real_data(recvbuff);
    }
    record_nccl_op(comm, sendcount * (size_t)nr, dt, 0);
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclReduceScatter,
    (const void *sendbuff, void *recvbuff, size_t recvcount, int dt, int op, ncclComm_t comm, cudaStream_t stream), (sendbuff, recvbuff, recvcount, dt, op, comm, stream)) {
    record_api_call("ncclReduceScatter");
    if (metaops_tcp_enabled()) return async_nccl(comm, stream, REDUCESCATTER, sendbuff, recvbuff, recvcount, dt, op, 0);
    (void)stream;
    int nr = (comm && comm->nranks > 0) ? comm->nranks : g_num_gpus;
    size_t recv_bytes = recvcount * nccl_dtype_bytes(dt);
    size_t total_bytes = recv_bytes * (size_t)nr;
    if (comm && comm->is_tcp && comm->nranks > 1) {
        if (total_bytes > 0 && total_bytes * (size_t)nr <= META_NCCL_SHM_DATA_BYTES && is_small_readable(sendbuff) && is_small_readable(recvbuff)) {
            if (comm->rank == 0) {
                unsigned char *all = (unsigned char *)malloc(total_bytes * (size_t)nr);
                unsigned char *tmp = (unsigned char *)malloc(recv_bytes * (size_t)nr);
                unsigned char *out = (unsigned char *)malloc(recv_bytes);
                if (all && tmp && out) {
                    memcpy(all, sendbuff, total_bytes);
                    for (int r = 1; r < nr; ++r) {
                        tcp_recv_all(comm->tcp_peers[r], all + (size_t)r * total_bytes, total_bytes);
                    }
                    for (int dst_r = 0; dst_r < nr; ++dst_r) {
                        for (int src_r = 0; src_r < nr; ++src_r) {
                            memcpy(tmp + (size_t)src_r * recv_bytes,
                                   all + (size_t)src_r * total_bytes + (size_t)dst_r * recv_bytes,
                                   recv_bytes);
                        }
                        if (dst_r == 0) {
                            reduce_shm_slots(recvbuff, tmp, recvcount, nr, dt, op);
                            mark_alloc_has_real_data(recvbuff);
                        } else {
                            reduce_shm_slots(out, tmp, recvcount, nr, dt, op);
                            tcp_send_all(comm->tcp_peers[dst_r], out, recv_bytes);
                        }
                    }
                }
                free(all); free(tmp); free(out);
            } else if (comm->tcp_root_fd >= 0) {
                tcp_send_all(comm->tcp_root_fd, sendbuff, total_bytes);
                tcp_recv_all(comm->tcp_root_fd, recvbuff, recv_bytes);
                mark_alloc_has_real_data(recvbuff);
            }
        } else {
            tcp_barrier(comm);
        }
    } else if (comm && comm->shm && comm->nranks > 1) {
        if (total_bytes > 0 && total_bytes * (size_t)nr <= META_NCCL_SHM_DATA_BYTES && is_small_readable(sendbuff) && is_small_readable(recvbuff)) {
            /* Copy each rank's full sendbuff and reduce only this rank's slice */
            memcpy(comm->shm->data + (size_t)comm->rank * total_bytes, sendbuff, total_bytes);
            shm_barrier(comm->shm, comm->nranks);
            unsigned char *tmp = (unsigned char *)malloc(recv_bytes * (size_t)nr);
            if (tmp) {
                for (int r = 0; r < nr; ++r) {
                    memcpy(tmp + (size_t)r * recv_bytes,
                           comm->shm->data + (size_t)r * total_bytes + (size_t)comm->rank * recv_bytes,
                           recv_bytes);
                }
                reduce_shm_slots(recvbuff, tmp, recvcount, nr, dt, op);
                mark_alloc_has_real_data(recvbuff);
                free(tmp);
            }
            shm_barrier(comm->shm, comm->nranks);
        } else {
            shm_barrier(comm->shm, comm->nranks);
        }
    } else if (sendbuff && recvbuff && sendbuff != recvbuff) {
        smart_memcpy(recvbuff, sendbuff, recv_bytes, 3);
    }
    record_nccl_op(comm, recvcount * (size_t)nr, dt, 0);
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclBroadcast,
    (const void *sendbuff, void *recvbuff, size_t count, int dt, int root, ncclComm_t comm, cudaStream_t stream), (sendbuff, recvbuff, count, dt, root, comm, stream)) {
    record_api_call("ncclBroadcast");
    if (metaops_tcp_enabled()) return async_nccl(comm, stream, BROADCAST, sendbuff, recvbuff, count, dt, 0, root);
    (void)stream;
    size_t bytes = count * nccl_dtype_bytes(dt);
    if (comm && comm->is_tcp && comm->nranks > 1) {
        if (bytes > 0 && bytes <= META_NCCL_SHM_DATA_BYTES && is_small_readable(recvbuff)) {
            if (comm->rank == 0) {
                unsigned char *buf = (unsigned char *)malloc(bytes);
                if (buf) {
                    if (root == 0 && sendbuff) memcpy(buf, sendbuff, bytes);
                    else if (root > 0 && root < comm->nranks) tcp_recv_all(comm->tcp_peers[root], buf, bytes);
                    memcpy(recvbuff, buf, bytes);
                    mark_alloc_has_real_data(recvbuff);
                    for (int r = 1; r < comm->nranks; ++r) {
                        tcp_send_all(comm->tcp_peers[r], buf, bytes);
                    }
                    free(buf);
                }
            } else if (comm->tcp_root_fd >= 0) {
                if (comm->rank == root && sendbuff) {
                    tcp_send_all(comm->tcp_root_fd, sendbuff, bytes);
                }
                tcp_recv_all(comm->tcp_root_fd, recvbuff, bytes);
                mark_alloc_has_real_data(recvbuff);
            }
        } else {
            tcp_barrier(comm);
        }
    } else if (comm && comm->shm && comm->nranks > 1) {
        if (bytes > 0 && bytes <= META_NCCL_SHM_DATA_BYTES && is_small_readable(recvbuff)) {
            if (comm->rank == root && sendbuff && is_small_readable(sendbuff)) {
                memcpy(comm->shm->data, sendbuff, bytes);
            }
            shm_barrier(comm->shm, comm->nranks);
            memcpy(recvbuff, comm->shm->data, bytes);
            mark_alloc_has_real_data(recvbuff);
            shm_barrier(comm->shm, comm->nranks);
        } else {
            shm_barrier(comm->shm, comm->nranks);
        }
    } else if (sendbuff && recvbuff && sendbuff != recvbuff) {
        smart_memcpy(recvbuff, sendbuff, bytes, 3);
    }
    record_nccl_op(comm, count, dt, 0);
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclBcast,
    (void *buff, size_t count, int dt, int root, ncclComm_t comm, cudaStream_t stream), (buff, count, dt, root, comm, stream)) {
    return metaops_impl_ncclBroadcast(buff, buff, count, dt, root, comm, stream);
}
METAOPS_LIBRARY(ncclResult_t, ncclReduce,
    (const void *sendbuff, void *recvbuff, size_t count, int dt, int op, int root, ncclComm_t comm, cudaStream_t stream), (sendbuff, recvbuff, count, dt, op, root, comm, stream)) {
    record_api_call("ncclReduce");
    if (metaops_tcp_enabled()) return async_nccl(comm, stream, REDUCE, sendbuff, recvbuff, count, dt, op, root);
    (void)stream;
    size_t bytes = count * nccl_dtype_bytes(dt);
    if (comm && comm->is_tcp && comm->nranks > 1) {
        if (bytes > 0 && bytes * (size_t)comm->nranks <= META_NCCL_SHM_DATA_BYTES && is_small_readable(sendbuff)) {
            if (comm->rank == 0) {
                unsigned char *buf = (unsigned char *)malloc(bytes * (size_t)comm->nranks);
                unsigned char *out = (unsigned char *)malloc(bytes);
                if (buf && out) {
                    memcpy(buf, sendbuff, bytes);
                    for (int r = 1; r < comm->nranks; ++r) {
                        tcp_recv_all(comm->tcp_peers[r], buf + (size_t)r * bytes, bytes);
                    }
                    reduce_shm_slots(out, buf, count, comm->nranks, dt, op);
                    if (root == 0 && recvbuff) {
                        memcpy(recvbuff, out, bytes);
                        mark_alloc_has_real_data(recvbuff);
                    } else if (root > 0 && root < comm->nranks) {
                        tcp_send_all(comm->tcp_peers[root], out, bytes);
                    }
                }
                free(buf); free(out);
            } else if (comm->tcp_root_fd >= 0) {
                tcp_send_all(comm->tcp_root_fd, sendbuff, bytes);
                if (comm->rank == root && recvbuff) {
                    tcp_recv_all(comm->tcp_root_fd, recvbuff, bytes);
                    mark_alloc_has_real_data(recvbuff);
                }
            }
        } else {
            tcp_barrier(comm);
        }
    } else if (comm && comm->shm && comm->nranks > 1) {
        if (bytes > 0 && bytes * (size_t)comm->nranks <= META_NCCL_SHM_DATA_BYTES && is_small_readable(sendbuff)) {
            memcpy(comm->shm->data + (size_t)comm->rank * bytes, sendbuff, bytes);
            shm_barrier(comm->shm, comm->nranks);
            if (comm->rank == root && recvbuff && is_small_readable(recvbuff)) {
                reduce_shm_slots(recvbuff, comm->shm->data, count, comm->nranks, dt, op);
                mark_alloc_has_real_data(recvbuff);
            }
            shm_barrier(comm->shm, comm->nranks);
        } else {
            shm_barrier(comm->shm, comm->nranks);
        }
    } else if (sendbuff && recvbuff && sendbuff != recvbuff) {
        smart_memcpy(recvbuff, sendbuff, bytes, 3);
    }
    record_nccl_op(comm, count, dt, 0);
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclScatter,
    (const void *src, void *dst, size_t count, int dt, int root, ncclComm_t comm, cudaStream_t stream),
    (src, dst, count, dt, root, comm, stream)) {
    if (!metaops_tcp_enabled()) return 5;
    return async_nccl(comm, stream, SCATTER, src, dst, count, dt, 0, root);
}

METAOPS_LIBRARY(ncclResult_t, ncclGather,
    (const void *src, void *dst, size_t count, int dt, int root, ncclComm_t comm, cudaStream_t stream),
    (src, dst, count, dt, root, comm, stream)) {
    if (!metaops_tcp_enabled()) return 5;
    return async_nccl(comm, stream, GATHER, src, dst, count, dt, 0, root);
}

METAOPS_LIBRARY(ncclResult_t, ncclAlltoAll,
    (const void *sendbuff, void *recvbuff, size_t count, int dt, ncclComm_t comm, cudaStream_t stream), (sendbuff, recvbuff, count, dt, comm, stream)) {
    record_api_call("ncclAlltoAll");
    if (metaops_tcp_enabled()) return async_nccl(comm, stream, ALLTOALL, sendbuff, recvbuff, count, dt, 0, 0);
    (void)sendbuff; (void)recvbuff; (void)stream;
    int nr = (comm && comm->nranks > 0) ? comm->nranks : g_num_gpus;
    if (comm && comm->is_tcp && comm->nranks > 1) {
        tcp_barrier(comm);
    } else if (comm && comm->shm && comm->nranks > 1) {
        shm_barrier(comm->shm, comm->nranks);
    }
    record_nccl_op(comm, count * (size_t)nr, dt, 0);
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclSend,
    (const void *sendbuff, size_t count, int dt, int peer, ncclComm_t comm, cudaStream_t stream), (sendbuff, count, dt, peer, comm, stream)) {
    record_api_call("ncclSend");
    if (metaops_tcp_enabled()) return async_nccl(comm, stream, SEND, sendbuff, NULL, count, dt, 0, peer);
    (void)stream;
    size_t bytes = count * nccl_dtype_bytes(dt);
    if (comm && comm->is_tcp && comm->nranks > 1) {
        int me = comm->rank;
        int fd = -1;
        if (me == 0 && peer > 0 && peer < comm->nranks && comm->tcp_peers) {
            fd = comm->tcp_peers[peer];
        } else if (me > 0 && peer == 0) {
            fd = comm->tcp_root_fd;
        }
        if (fd >= 0) {
            uint64_t send_n = (bytes > 0 && bytes <= META_NCCL_P2P_SLOT_BYTES && sendbuff && is_small_readable(sendbuff))
                              ? (uint64_t)bytes : 0;
            if (tcp_send_all(fd, &send_n, sizeof(send_n)) == 0 && send_n > 0) {
                tcp_send_all(fd, sendbuff, (size_t)send_n);
            }
        }
    } else if (comm && comm->shm && comm->nranks > 1) {
        int me = comm->rank;
        if (me >= 0 && me < META_NCCL_MAX_RANKS && peer >= 0 && peer < META_NCCL_MAX_RANKS) {
            MetaShmComm *s = comm->shm;
            pthread_mutex_lock(&s->mu);
            int slot = -1;
            while (slot < 0) {
                for (int i = 0; i < META_NCCL_P2P_SLOTS; ++i) {
                    if (!s->p2p_slots[i].used) {
                        slot = i;
                        break;
                    }
                }
                if (slot < 0) {
                    pthread_cond_wait(&s->cv, &s->mu);
                }
            }
            s->p2p_slots[slot].used = 1;
            s->p2p_slots[slot].src = me;
            s->p2p_slots[slot].dst = peer;
            s->p2p_slots[slot].seq = ++s->p2p_next_seq;
            if (bytes > 0 && bytes <= META_NCCL_P2P_SLOT_BYTES && sendbuff && is_small_readable(sendbuff)) {
                memcpy(s->p2p_slots[slot].buf, sendbuff, bytes);
                s->p2p_slots[slot].bytes = bytes;
            } else {
                s->p2p_slots[slot].bytes = 0;
            }
            pthread_cond_broadcast(&s->cv);
            pthread_mutex_unlock(&s->mu);
        }
    }
    record_nccl_op(comm, count, dt, 0);
    return 0;
}
METAOPS_LIBRARY(ncclResult_t, ncclRecv,
    (void *recvbuff, size_t count, int dt, int peer, ncclComm_t comm, cudaStream_t stream), (recvbuff, count, dt, peer, comm, stream)) {
    record_api_call("ncclRecv");
    if (metaops_tcp_enabled()) return async_nccl(comm, stream, RECV, NULL, recvbuff, count, dt, 0, peer);
    (void)stream;
    size_t bytes = count * nccl_dtype_bytes(dt);
    if (comm && (comm->is_tcp || comm->shm) && comm->nranks > 1) {
        if (t_nccl_group_depth > 0 && t_num_pending_recvs < MAX_PENDING_RECVS) {
            t_pending_recvs[t_num_pending_recvs].comm = comm;
            t_pending_recvs[t_num_pending_recvs].peer = peer;
            t_pending_recvs[t_num_pending_recvs].recvbuff = recvbuff;
            t_pending_recvs[t_num_pending_recvs].bytes = bytes;
            t_num_pending_recvs++;
        } else {
            complete_one_p2p_recv(comm, peer, recvbuff, bytes);
        }
    }
    record_nccl_op(comm, count, dt, 0);
    return 0;
}

/* --------------------------------------------------------------------------
 * cuDNN 9 Backend Interception (libcudnn.so.9) for PyTorch Hopper SDPA
 * -------------------------------------------------------------------------- */

typedef int cudnnStatus_t;
typedef struct {
    int64_t uid;
    size_t bytes;
} DnnOutput;
typedef struct MetaCudnnDesc {
    int desc_type;
    int64_t dims[8];
    int num_dims;
    int64_t workspace_size;
    union ConvState *ws;
    int rejected;
    int dtype, has_uid, num_strides;
    int64_t uid, strides[8];
    DnnOutput *outputs;
    size_t num_outputs, binding_count[2];
    void *binding[2];
} MetaCudnnDesc;

#include "metaops_conv_workspace.h"

// Execution plans outlive graph descriptors. Copy only output UIDs and
// extents, and resolve addresses from the current variant pack at execute.
static size_t dnn_tensor_span(const MetaCudnnDesc *d) {
    if (!d->num_dims || !d->has_uid) return 0;
    size_t width;
    switch (d->dtype) {
        case 0: case 4: width = 4; break;
        case 1: case 10: width = 8; break;
        case 2: case 9: width = 2; break;
        case 3: case 6: case 11: case 12: case 13: width = 1; break;
        default: return 0;
    }
    size_t span = width;
    for (int i = d->num_dims - 1; i >= 0; i--) {
        if (d->dims[i] < 1) return 0;
        size_t stride = span;
        if (d->num_strides) {
            if (d->num_strides != d->num_dims || d->strides[i] < 0 ||
                __builtin_mul_overflow(width, d->strides[i], &stride)) return 0;
        }
        size_t extra;
        if (__builtin_mul_overflow(stride, d->dims[i] - 1, &extra) ||
            __builtin_add_overflow(span, extra, &span)) return 0;
    }
    return span;
}
static int dnn_outputs(MetaCudnnDesc *d, const DnnOutput *outputs, size_t n) {
    if (!n) return 0;
    if (n > SIZE_MAX / sizeof(*outputs) - d->num_outputs) return 1;
    DnnOutput *p = reallocarray(d->outputs, d->num_outputs + n, sizeof(*p));
    if (!p) return 1;
    d->outputs = p;
    memcpy(p + d->num_outputs, outputs, n * sizeof(*p));
    d->num_outputs += n;
    return 0;
}
static int dnn_async_attribute(MetaCudnnDesc *d, int id, int type, int64_t n, const void *src) {
    if (d->desc_type == WS_TENSOR) {
        if (id == 901 && type == WS_DTYPE && n == 1) memcpy(&d->dtype, src, sizeof(int));
        if (id == 906 && type == WS_I64 && n == 1) {
            memcpy(&d->uid, src, sizeof(d->uid));
            d->has_uid = 1;
        }
        if (id == 903 && type == WS_I64 && n <= 8) {
            memcpy(d->strides, src, n * sizeof(int64_t));
            d->num_strides = n;
        }
    }
    if (d->desc_type == WS_PACK &&
        ((id == 1000 && type == WS_I64) || (id == 1001 && type == WS_PTR))) {
        int slot = id - 1000;
        void *p = reallocarray(d->binding[slot], n, sizeof(uint64_t));
        if (!p) return 1;
        d->binding[slot] = memcpy(p, src, n * sizeof(uint64_t));
        d->binding_count[slot] = n;
    }
    if (type != WS_DESC) return 0;
    const MetaCudnnDesc *const *children = src;
    switch (id) {
    case 201: case 300: case 401: case 801: case 1300: // graph -> plan
        d->num_outputs = 0;
        for (int64_t i = 0; i < n; ++i) {
            const MetaCudnnDesc *c = children[i];
            if (c && c != d && dnn_outputs(d, c->outputs, c->num_outputs)) return 1;
        }
        break;
    case 705: case 710: case 715: // convolution
    case 753: case 756: case 1522: case 1611: // pointwise, matmul, reduction
    case 2013: case 2109: // normalization
    case 2803: case 2804: case 2859: case 2860: case 2861: // attention
        for (int64_t i = 0; i < n; ++i) {
            const MetaCudnnDesc *t = children[i];
            if (!t || t->desc_type != WS_TENSOR) continue;
            DnnOutput output = {t->uid, dnn_tensor_span(t)};
            if (output.bytes && dnn_outputs(d, &output, 1)) return 1;
        }
        break;
    }
    return 0;
}
static int virtual_dnn(void *stream, const MetaCudnnDesc *plan, const MetaCudnnDesc *pack) {
    if (plan && pack && pack->binding_count[0] == pack->binding_count[1]) {
        const int64_t *ids = pack->binding[0];
        void *const *ptrs = pack->binding[1];
        for (size_t i = 0; i < plan->num_outputs; i++)
            for (size_t j = 0; j < pack->binding_count[0]; j++)
                if (ids[j] == plan->outputs[i].uid && ptrs[j] &&
                    metaops_dev_range_classify(ptrs[j], plan->outputs[i].bytes) &&
                    metaops_range(stream, ptrs[j], NULL, plan->outputs[i].bytes, -1)) return 1;
    }
    return metaops_cuda_compute(stream, 25.0);
}

static int64_t estimate_sdpa_bwd_workspace(const MetaCudnnDesc *q) {
    if (!q || q->num_dims < 4) return 256;
    int64_t b = q->dims[0];
    int64_t hq = q->dims[1];
    int64_t sq = q->dims[2];
    int64_t dh = q->dims[3];
    if (b <= 0 || hq <= 0 || sq <= 0 || dh <= 0) return 256;
    /* Exact cuDNN 9 Hopper FlashAttention backward execution-plan workspace (attr 402):
     * PyTorch cudnn_frontend allocates its own virtual dQ_accum + rowsum buffer
     * (B*Hq*S*D*4 + B*Hq*S*4) and adds attr 402 (B*Hq*S*D*4 + 256) on top,
     * matching Real H20 total workspace allocations to the exact byte across S=28..1024. */
    int64_t bh_s = b * hq * sq;
    return bh_s * dh * 4 + 256;
}

METAOPS_LIBRARY(size_t, cudnnGetVersion,
    (void), ()) { record_api_call("cudnnGetVersion"); return 91701; }
METAOPS_LIBRARY(size_t, cudnnGetCudartVersion,
    (void), ()) { return 12090; }
const char *cudnnGetErrorString(cudnnStatus_t s) { return s == 0 ? "CUDNN_STATUS_SUCCESS" : "CUDNN_STATUS_ERROR"; }
void cudnnGetLastErrorString(char *message, size_t max_size) {
    if (message && max_size > 0) snprintf(message, max_size, "CUDNN_STATUS_SUCCESS");
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnCreate,
    (void **handle), (handle)) {
    record_api_call("cudnnCreate");
    if (handle && !(*handle = calloc(1, sizeof(ConvHandle)))) return 2;
    return 0;
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnDestroy,
    (void *handle), (handle)) {
    record_api_call("cudnnDestroy");
    if (handle) vmem_free(((ConvHandle *)handle)->scratch);
    free(handle);
    return 0;
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnSetStream,
    (void *handle, cudaStream_t stream), (handle, stream)) {
    if (handle) ((ConvHandle *)handle)->stream = stream;
    return 0;
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnGetStream,
    (void *handle, cudaStream_t *stream), (handle, stream)) {
    if (stream) *stream = handle ? ((ConvHandle *)handle)->stream : NULL;
    return 0;
}

METAOPS_LIBRARY(cudnnStatus_t, cudnnBackendCreateDescriptor,
    (int descType, void **desc), (descType, desc)) {
    record_api_call("cudnnBackendCreateDescriptor");
    MetaCudnnDesc *d = (MetaCudnnDesc *)calloc(1, sizeof(MetaCudnnDesc));
    if (d) {
        d->desc_type = descType;
        /* CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR = 41 */
        if (descType == 41) d->workspace_size = 256;
    }
    if (desc) *desc = d;
    return 0;
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnBackendDestroyDescriptor,
    (void *desc), (desc)) {
    record_api_call("cudnnBackendDestroyDescriptor");
    if (desc) {
        MetaCudnnDesc *d = desc;
        free(d->ws);
        free(d->outputs);
        free(d->binding[0]);
        free(d->binding[1]);
    }
    free(desc);
    return 0;
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnBackendSetAttribute,
    (void *desc, int attrName, int attrType, int64_t elemCount, const void *arrayOfElements), (desc, attrName, attrType, elemCount, arrayOfElements)) {
    MetaCudnnDesc *d = (MetaCudnnDesc *)desc;
    if (d && !d->rejected &&
        !conv_attribute(d, attrName, attrType, elemCount, arrayOfElements))
        d->rejected = 1;
    if (!d || !arrayOfElements || elemCount <= 0) return 0;
    if (metaops_tcp_enabled() && dnn_async_attribute(d, attrName, attrType, elemCount, arrayOfElements))
        return 2;
    if (attrName == 902 && attrType == 3 && elemCount <= 8) {
        /* CUDNN_ATTR_TENSOR_DIMENSIONS = 902 */
        d->num_dims = (int)elemCount;
        memcpy(d->dims, arrayOfElements, (size_t)elemCount * sizeof(int64_t));
    } else if (attrName == 2800) {
        /* CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC = 2800 */
        if (d->workspace_size < 256) d->workspace_size = 256;
    } else if (attrName == 2851 && attrType == 15) {
        /* CUDNN_ATTR_OPERATION_SDPA_BWD_QDESC = 2851 */
        const MetaCudnnDesc *q = *(const MetaCudnnDesc *const *)arrayOfElements;
        d->workspace_size = estimate_sdpa_bwd_workspace(q);
    } else if (attrName == 1520 && attrType == 15) {
        /* CUDNN_ATTR_OPERATION_MATMUL_ADESC = 1520 (graph-lowered SDPA) */
        const MetaCudnnDesc *a = *(const MetaCudnnDesc *const *)arrayOfElements;
        if (a && a->num_dims == 4) {
            d->num_dims = 4;
            memcpy(d->dims, a->dims, 4 * sizeof(int64_t));
        }
    } else if (attrName == 801 && attrType == 15) {
        /* CUDNN_ATTR_OPERATIONGRAPH_OPS = 801 */
        const MetaCudnnDesc *const *ops = (const MetaCudnnDesc *const *)arrayOfElements;
        int matmul_cnt = 0;
        const MetaCudnnDesc *first_4d = NULL;
        for (int64_t i = 0; i < elemCount; ++i) {
            if (!ops[i]) continue;
            if (ops[i]->workspace_size > d->workspace_size) {
                d->workspace_size = ops[i]->workspace_size;
            }
            if (ops[i]->desc_type == 19) { /* CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR */
                matmul_cnt++;
                if (!first_4d && ops[i]->num_dims == 4) first_4d = ops[i];
            }
        }
        if (d->workspace_size == 0) {
            if (matmul_cnt >= 3 && first_4d) {
                d->workspace_size = estimate_sdpa_bwd_workspace(first_4d);
            } else if (matmul_cnt == 2 && first_4d) {
                d->workspace_size = 256;
            }
        }
    } else if ((attrName == 201 || attrName == 300 || attrName == 401 || attrName == 1300) && attrType == 15) {
        /* Propagate workspace_size across OPERATIONGRAPH -> ENGINEHEUR/ENGINE -> ENGINECFG -> EXECUTION_PLAN */
        const MetaCudnnDesc *child = *(const MetaCudnnDesc *const *)arrayOfElements;
        if (child && child->workspace_size > d->workspace_size) {
            d->workspace_size = child->workspace_size;
        }
    }
    return 0;
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnBackendFinalize,
    (void *desc), (desc)) {
    record_api_call("cudnnBackendFinalize");
    (void)desc;
    return 0;
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnBackendGetAttribute,
    (void *desc, int attrName, int attrType, int64_t requestedElementCount, int64_t *elementCount, void *arrayOfElements), (desc, attrName, attrType, requestedElementCount, elementCount, arrayOfElements)) {
    const MetaCudnnDesc *d = (const MetaCudnnDesc *)desc;
    if (g_trace) {
        fprintf(stderr, "[metaops_cuda] cudnnBackendGetAttribute attrName=%d attrType=%d req=%lld array=%p ws=%lld\n",
                attrName, attrType, (long long)requestedElementCount, arrayOfElements,
                (long long)(d ? d->workspace_size : 0));
    }
    /* CUDNN_TYPE_BACKEND_DESCRIPTOR = 15 */
    /* CUDNN_ATTR_ENGINEHEUR_RESULTS=202, CUDNN_ATTR_ENGINECFG_ENGINE=300, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE=402,
       CUDNN_ATTR_OPERATIONGRAPH_ENGINE_GLOBAL_COUNT=802, CUDNN_ATTR_ENGINE_GLOBAL_INDEX=1301 */
    if (attrName == 202 || attrName == 300) {
        if (elementCount) *elementCount = 1;
        if (requestedElementCount > 0 && arrayOfElements && attrType == 15) {
            void **arr = (void **)arrayOfElements;
            if (!arr[0]) arr[0] = calloc(1, sizeof(MetaCudnnDesc));
            if (arr[0] && d) {
                MetaCudnnDesc *result = arr[0];
                result->workspace_size = d->workspace_size;
                if (metaops_tcp_enabled() && result != d) {
                    result->num_outputs = 0;
                    if (dnn_outputs(result, d->outputs, d->num_outputs)) return 2;
                }
                if (attrName == 202)
                    conv_heuristic_result(result, d);
            }
        }
        return 0;
    }
    if (attrName == 802) {
        if (elementCount) *elementCount = 1;
        if (requestedElementCount > 0 && arrayOfElements) *(int64_t *)arrayOfElements = 1;
        return 0;
    }
    if (attrName == 402) {
        if (elementCount) *elementCount = 1;
        if (requestedElementCount > 0 && arrayOfElements) {
            *(int64_t *)arrayOfElements = d ? d->workspace_size : 0;
        }
        return 0;
    }
    if (attrName == 1301) {
        if (elementCount) *elementCount = 1;
        if (requestedElementCount > 0 && arrayOfElements) *(int64_t *)arrayOfElements = 0;
        return 0;
    }
    if (attrName == 304) { /* CUDNN_ATTR_ENGINECFG_SHARED_MEMORY_USED (INT32) */
        if (elementCount) *elementCount = 1;
        if (requestedElementCount > 0 && arrayOfElements) *(int32_t *)arrayOfElements = 0;
        return 0;
    }
    if (elementCount) *elementCount = 0;
    return 0;
}
METAOPS_LIBRARY(cudnnStatus_t, cudnnBackendExecute,
    (void *handle, void *executionPlan, void *variantPack), (handle, executionPlan, variantPack)) {
    record_api_call("cudnnBackendExecute");
    init_conv_workspace(handle, executionPlan, variantPack);
    record_kernel_launch(25.0);
    if (metaops_tcp_enabled() &&
        virtual_dnn(handle ? ((ConvHandle *)handle)->stream : NULL, executionPlan, variantPack)) return 2;
    return 0;
}

/* --------------------------------------------------------------------------
 * GPUDirect Storage cuFile API (libcufile.so.0) -> REAL pread / pwrite via 16 MiB ring!
 * -------------------------------------------------------------------------- */

typedef struct CUfileError {
    int err;
    int cu_err;
} CUfileError_t;

typedef struct CUfileDescr {
    int type; /* CU_FILE_HANDLE_TYPE_OPAQUE_FD = 1 */
    union {
        int fd;
        void *handle;
    } handle;
    void *fs_ops;
} CUfileDescr_t;

typedef struct MetaCuFileHandle {
    int fd;
} MetaCuFileHandle;

CUfileError_t cuFileDriverOpen(void) { CUfileError_t e = {0, 0}; ensure_init(); return e; }
CUfileError_t cuFileDriverClose(void) { CUfileError_t e = {0, 0}; return e; }
CUfileError_t cuFileBufRegister(const void *buf, size_t length, int flags) {
    (void)buf; (void)length; (void)flags;
    CUfileError_t e = {0, 0};
    return e;
}
CUfileError_t cuFileBufDeregister(const void *buf) {
    (void)buf;
    CUfileError_t e = {0, 0};
    return e;
}

CUfileError_t cuFileHandleRegister(void **fh, CUfileDescr_t *descr) {
    CUfileError_t e = {0, 0};
    ensure_init();
    MetaCuFileHandle *h = (MetaCuFileHandle *)calloc(1, sizeof(MetaCuFileHandle));
    if (!h) { e.err = -1; return e; }
    h->fd = descr ? descr->handle.fd : -1;
    if (fh) *fh = h;
    return e;
}

void cuFileHandleDeregister(void *fh) { free(fh); }

ssize_t cuFileWrite(void *fh, const void *bufPtr_base, size_t size, off_t file_offset, off_t bufPtr_offset) {
    ensure_init();
    MetaCuFileHandle *h = (MetaCuFileHandle *)fh;
    if (!h || h->fd < 0) return -1;

    int is_large = 0;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked(bufPtr_base);
    is_large = (a && a->is_large);
    pthread_mutex_unlock(&g_state_mu);

    size_t written = 0;
    while (written < size) {
        size_t chunk = size - written;
        const void *src_chunk = NULL;
        if (is_large || !bufPtr_base) {
            if (chunk > g_ring_bytes) chunk = g_ring_bytes;
            src_chunk = g_ring_buf;
        } else {
            src_chunk = (const unsigned char *)bufPtr_base + bufPtr_offset + written;
        }
        ssize_t n = pwrite(h->fd, src_chunk, chunk, file_offset + (off_t)written);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return written > 0 ? (ssize_t)written : -1;
        }
        written += (size_t)n;
    }

    double us = estimate_pcie_us(written);
    pthread_mutex_lock(&g_state_mu);
    g_stats.cufile_writes++;
    g_stats.cufile_write_bytes += written;
    g_stats.sim_cufile_us += us;
    g_stats.sim_total_us += us;
    pthread_mutex_unlock(&g_state_mu);
    return (ssize_t)written;
}

ssize_t cuFileRead(void *fh, void *bufPtr_base, size_t size, off_t file_offset, off_t bufPtr_offset) {
    ensure_init();
    MetaCuFileHandle *h = (MetaCuFileHandle *)fh;
    if (!h || h->fd < 0) return -1;

    int is_large = 0;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked(bufPtr_base);
    is_large = (a && a->is_large);
    pthread_mutex_unlock(&g_state_mu);

    size_t total_read = 0;
    while (total_read < size) {
        size_t chunk = size - total_read;
        void *dst_chunk = NULL;
        if (is_large || !bufPtr_base) {
            if (chunk > g_ring_bytes) chunk = g_ring_bytes;
            dst_chunk = g_ring_buf;
        } else {
            dst_chunk = (unsigned char *)bufPtr_base + bufPtr_offset + total_read;
        }
        ssize_t n = pread(h->fd, dst_chunk, chunk, file_offset + (off_t)total_read);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        total_read += (size_t)n;
    }

    double us = estimate_pcie_us(total_read);
    pthread_mutex_lock(&g_state_mu);
    g_stats.cufile_reads++;
    g_stats.cufile_read_bytes += total_read;
    g_stats.sim_cufile_us += us;
    g_stats.sim_total_us += us;
    pthread_mutex_unlock(&g_state_mu);
    return (ssize_t)total_read;
}

/* --------------------------------------------------------------------------
 * NVML minimal stubs (libnvidia-ml.so.1)
 * -------------------------------------------------------------------------- */

int nvmlInit_v2(void) { record_api_call("nvmlInit_v2"); ensure_init(); return 0; }
int nvmlInit(void) { record_api_call("nvmlInit"); ensure_init(); return 0; }
int nvmlInitWithFlags(unsigned int flags) { record_api_call("nvmlInitWithFlags"); (void)flags; ensure_init(); return 0; }
int nvmlShutdown(void) { return 0; }
int nvmlDeviceGetCount_v2(unsigned int *c) { ensure_init(); if (c) *c = (unsigned int)g_num_gpus; return 0; }
int nvmlDeviceGetHandleByIndex_v2(unsigned int idx, void **dev) { if (dev) *dev = (void *)(uintptr_t)(0x3000 + idx); return 0; }
int nvmlDeviceGetName(void *dev, char *name, unsigned int len) { (void)dev; ensure_init(); if (name && len > 0) snprintf(name, len, "%s", g_hw.device_name); return 0; }
int nvmlDeviceGetCudaComputeCapability(void *dev, int *major, int *minor) {
    (void)dev;
    ensure_init();
    if (!major || !minor) return 2;
    *major = g_hw.major;
    *minor = g_hw.minor;
    return 0;
}
int nvmlDeviceGetMemoryInfo(void *dev, void *mem) {
    (void)dev;
    ensure_init();
    if (mem) {
        uint64_t *m = (uint64_t *)mem;
        m[0] = g_hw.total_mem_bytes; /* total */
        m[1] = g_hw.total_mem_bytes; /* free */
        m[2] = 0;                    /* used */
    }
    return 0;
}
int nvmlDeviceGetIndex(void *dev, unsigned int *index) {
    if (index) *index = (unsigned int)((uintptr_t)dev & 0xFFU);
    return 0;
}
int nvmlDeviceSetCpuAffinity(void *dev) { (void)dev; return 0; }
int nvmlDeviceGetCpuAffinity(void *dev, unsigned int cpuSetSize, unsigned long *cpuSet) {
    (void)dev;
    if (cpuSet && cpuSetSize > 0) {
        memset(cpuSet, 0, cpuSetSize * sizeof(unsigned long));
        cpuSet[0] = 0xFFUL;
    }
    return 0;
}
int nvmlDeviceGetUUID(void *dev, char *uuid, unsigned int len) {
    unsigned int idx = (unsigned int)((uintptr_t)dev & 0xFFU);
    if (uuid && len > 0) snprintf(uuid, len, "GPU-00000000-0000-0000-0000-0000000000%02x", idx);
    return 0;
}
int nvmlDeviceGetPciInfo_v3(void *dev, void *pci) {
    unsigned int idx = (unsigned int)((uintptr_t)dev & 0xFFU);
    if (pci) {
        memset(pci, 0, 128);
        snprintf((char *)pci, 32, "0000:%02x:00.0", idx);
    }
    return 0;
}
int nvmlDeviceGetHandleByUUID(const char *uuid, void **dev) { (void)uuid; if (dev) *dev = (void *)(uintptr_t)0x3000; return 0; }
int nvmlDeviceGetHandleByPciBusId_v2(const char *pciBusId, void **dev) { (void)pciBusId; if (dev) *dev = (void *)(uintptr_t)0x3000; return 0; }
const char *nvmlErrorString(int r) { return r == 0 ? "Success" : "NVML Error"; }

/* --------------------------------------------------------------------------
 * Dynamic-loader interception: redirect dlopen("libcuda.so.1" / "libnvidia-ml.so.1"
 * / "libcudart.so.12" / "libcufile.so.0" / "libnccl.so.2") to self so metaops_real_dlsym(h, ...)
 * resolves into libmetaops_cuda.so even when callers bypass RTLD_DEFAULT.
 * -------------------------------------------------------------------------- */

typedef void *(*metaops_dlopen_fn_t)(const char *, int);
static metaops_dlopen_fn_t g_real_dlopen = NULL;
static char g_self_so_path[4096] = {0};

static pthread_once_t g_loader_once = PTHREAD_ONCE_INIT;
static void init_real_dlopen(void) {
    if (!g_real_dlopen) {
        g_real_dlopen = (metaops_dlopen_fn_t)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.34");
#if defined(__aarch64__)
        if (!g_real_dlopen)
            g_real_dlopen = (metaops_dlopen_fn_t)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.17");
#endif
        if (!g_real_dlopen) {
            g_real_dlopen = (metaops_dlopen_fn_t)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.2.5");
        }
        if (!g_real_dlopen) {
            g_real_dlopen = (metaops_dlopen_fn_t)metaops_real_dlsym(RTLD_NEXT, "dlopen");
        }
    }
    if (g_self_so_path[0] == '\0') {
        Dl_info info;
        if (dladdr((void *)init_real_dlopen, &info) && info.dli_fname) {
            snprintf(g_self_so_path, sizeof(g_self_so_path), "%s", info.dli_fname);
        }
    }
}

static void resolve_real_dlopen(void) { pthread_once(&g_loader_once, init_real_dlopen); }

static int should_redirect_dlopen(const char *filename) {
    if (!filename || filename[0] == '\0') return 0;
    const char *base = strrchr(filename, '/');
    base = base ? (base + 1) : filename;
    if (strncmp(base, "libcuda.so", 10) == 0) return 1;
    if (strncmp(base, "libcudart.so", 12) == 0) return 1;
    if (strncmp(base, "libnvidia-ml.so", 15) == 0) return 1;
    if (strncmp(base, "libcufile.so", 12) == 0) return 1;
    if (strncmp(base, "libnccl.so", 10) == 0) return 1;
    if (strncmp(base, "libcublas.so", 11) == 0 || strncmp(base, "libcublasLt.so", 13) == 0) return 1;
    if (strncmp(base, "libcudnn.so", 10) == 0) return 1;
    if (strncmp(base, "libcudnn", 8) == 0) {
        /* dlopen can precede ensure_init; respect the explicit setting here. */
        const char *vendor = getenv("METAOPS_CUDNN_LIBRARY");
        return !(vendor && *vendor);
    }
    return 0;
}

static void *vendor_dependency_dlopen(const char *filename, int flags);
typedef struct VendorLookupHandle {
    void *handle;
    struct VendorLookupHandle *next;
} VendorLookupHandle;
static VendorLookupHandle *g_vendor_lookup_handles;
static pthread_mutex_t g_vendor_lookup_mu = PTHREAD_MUTEX_INITIALIZER;
static void vendor_track_lookup(void *handle) {
    if (!handle) return;
    pthread_mutex_lock(&g_vendor_lookup_mu);
    for (VendorLookupHandle *h = g_vendor_lookup_handles; h; h = h->next)
        if (h->handle == handle) { pthread_mutex_unlock(&g_vendor_lookup_mu); return; }
    VendorLookupHandle *h = malloc(sizeof(*h));
    if (h) { h->handle = handle; h->next = g_vendor_lookup_handles; g_vendor_lookup_handles = h; }
    pthread_mutex_unlock(&g_vendor_lookup_mu);
}
static __attribute__((used)) void *metaops_public_dlsym(void *handle, const char *name) {
    pthread_mutex_lock(&g_vendor_lookup_mu);
    int tracked = 0;
    for (VendorLookupHandle *h = g_vendor_lookup_handles; h; h = h->next)
        if (h->handle == handle) { tracked = 1; break; }
    pthread_mutex_unlock(&g_vendor_lookup_mu);
    if (tracked && (!strncmp(name, "cublas", 6) || !strncmp(name, "cudnn", 5))) {
        resolve_real_dlopen();
        void *self = g_real_dlopen(g_self_so_path, RTLD_NOW | RTLD_LOCAL);
        void *fn = self ? metaops_real_dlsym(self, name) : NULL;
        Dl_info owner, ours;
        int wrapped = fn && dladdr(fn, &owner) && dladdr(metaops_public_dlsym, &ours) && owner.dli_fbase == ours.dli_fbase;
        if (self) dlclose(self);
        if (wrapped) return fn;
    }
    return metaops_real_dlsym(handle, name);
}
/* glibc resolves RTLD_NEXT and RTLD_DEFAULT using its caller's scope. Tail-jump
 * into real dlsym so an intervening interposer cannot change that caller. */
static __attribute__((used,noinline)) void metaops_prepare_dlsym(void) {
    pthread_once(&g_dlsym_once, init_real_dlsym);
}
#if defined(__x86_64__)
__asm__(".text\n"
        ".globl metaops_dlsym_entry\n"
        ".type metaops_dlsym_entry,@function\n"
        "metaops_dlsym_entry:\n"
        "endbr64\n"
        "test %rdi, %rdi\n"
        "je 1f\n"
        "cmp $-1, %rdi\n"
        "jne metaops_public_dlsym\n"
        "1:\n"
        "push %rdi\n"
        "push %rsi\n"
        "sub $8, %rsp\n"
        "call metaops_prepare_dlsym\n"
        "add $8, %rsp\n"
        "pop %rsi\n"
        "pop %rdi\n"
        "jmp *g_real_dlsym(%rip)\n"
        ".size metaops_dlsym_entry,.-metaops_dlsym_entry\n");
#elif defined(__aarch64__)
__asm__(".text\n"
        ".globl metaops_dlsym_entry\n"
        ".type metaops_dlsym_entry,%function\n"
        "metaops_dlsym_entry:\n"
        "cbz x0, 1f\n"
        "cmn x0, #1\n"
        "b.ne metaops_public_dlsym\n"
        "1:\n"
        "stp x29, x30, [sp, #-32]!\n"
        "stp x0, x1, [sp, #16]\n"
        "bl metaops_prepare_dlsym\n"
        "ldp x0, x1, [sp, #16]\n"
        "ldp x29, x30, [sp], #32\n"
        "adrp x16, g_real_dlsym\n"
        "ldr x16, [x16, :lo12:g_real_dlsym]\n"
        "br x16\n"
        ".size metaops_dlsym_entry,.-metaops_dlsym_entry\n");
#else
void *metaops_dlsym_entry(void *handle, const char *name) { return metaops_public_dlsym(handle, name); }
#endif
#if defined(__aarch64__)
__asm__(".symver metaops_dlsym_entry, dlsym@GLIBC_2.17");
#endif
__asm__(".symver metaops_dlsym_entry, dlsym@GLIBC_2.2.5");
__asm__(".symver metaops_dlsym_entry, dlsym@@GLIBC_2.34");

static void *metaops_dlopen_impl(const char *filename, int flags) {
    resolve_real_dlopen();
    if (!g_real_dlopen) return NULL;
    /* Keep the full vendor symbol table: frameworks can use unwrapped APIs
     * and load dependencies locally before promoting them to global scope. */
    if (filename) {
        const char *base = strrchr(filename, '/');
        base = base ? base + 1 : filename;
        if (!strncmp(base, "libcublas.so", 11) || !strncmp(base, "libcublasLt.so", 13) ||
            (!strncmp(base, "libcudnn.so", 10) && getenv("METAOPS_CUDNN_LIBRARY") && *getenv("METAOPS_CUDNN_LIBRARY")))
            return vendor_dependency_dlopen(filename, flags);
    }
    if (should_redirect_dlopen(filename) && g_self_so_path[0] != '\0') {
        if (g_trace) {
            fprintf(stderr, "[metaops_cuda] dlopen(%s) -> %s\n", filename, g_self_so_path);
        }
        return g_real_dlopen(g_self_so_path, RTLD_NOW | RTLD_GLOBAL);
    }
    return g_real_dlopen(filename, flags);
}

void *metaops_dlopen_225(const char *filename, int flags) {
    return metaops_dlopen_impl(filename, flags);
}

void *metaops_dlopen_234(const char *filename, int flags) {
    return metaops_dlopen_impl(filename, flags);
}

#if defined(__aarch64__)
__asm__(".symver metaops_dlopen_225, dlopen@GLIBC_2.17");
#endif
__asm__(".symver metaops_dlopen_225, dlopen@GLIBC_2.2.5");
__asm__(".symver metaops_dlopen_234, dlopen@@GLIBC_2.34");

static pthread_once_t g_vendor_once = PTHREAD_ONCE_INIT;
static void *g_vendor_handle;
static void *g_vendor_blas_handle, *g_vendor_dnn_handle;
static pthread_once_t g_vendor_blas_once = PTHREAD_ONCE_INIT;
static pthread_once_t g_vendor_dnn_once = PTHREAD_ONCE_INIT;
/* Vendor Runtime context initialization is shared across handles. Serialize
 * lifecycle transitions, including nested BLAS/Lt creation, but not dispatch. */
static pthread_once_t g_vendor_lifecycle_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_vendor_lifecycle_mu;
static void init_vendor_lifecycle(void) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&g_vendor_lifecycle_mu, &attr);
    pthread_mutexattr_destroy(&attr);
}
static int metaops_vendor_lifecycle_enter(const char *name) {
    if (strcmp(name, "cublasCreate_v2") && strcmp(name, "cublasDestroy_v2") &&
        strcmp(name, "cublasLtCreate") && strcmp(name, "cublasLtDestroy") && strcmp(name, "cudnnCreate") &&
        strcmp(name, "cudnnDestroy"))
        return 0;
    pthread_once(&g_vendor_lifecycle_once, init_vendor_lifecycle);
    pthread_mutex_lock(&g_vendor_lifecycle_mu);
    return 1;
}
static void metaops_vendor_lifecycle_leave(int locked) {
    if (locked)
        pthread_mutex_unlock(&g_vendor_lifecycle_mu);
}
static int metaops_vendor_unavailable(const char *name) {
    if (!strcmp(name, "cudnnGetVersion") || !strcmp(name, "cublasLtGetVersion"))
        return 0;
    /* cuDNN 9: NOT_SUPPORTED; cuBLAS: INVALID_VALUE. Never fall back silently. */
    return !strncmp(name, "cudnn", 5) ? 3000 : 7;
}
static void metaops_vendor_completed(const char *name, int status) {
    if (status)
        return;
    if (!strcmp(name, "cudnnBackendExecute")) {
        record_api_call(name);
        return;
    }
    if (strcmp(name, "cublasLtMatmul") && strncmp(name, "cublasGemm", 10) &&
        strncmp(name, "cublasSgemm", 10) && strncmp(name, "cublasDgemm", 10) &&
        strncmp(name, "cublasHgemm", 10))
        return;
    record_api_call(name);
    pthread_mutex_lock(&g_state_mu);
    g_stats.cublas_gemms++;
    pthread_mutex_unlock(&g_state_mu);
}
static void init_vendor_blas(void);
static void init_vendor_library(void) {
    const char *path = getenv("METAOPS_CUBLASLT_LIBRARY");
    resolve_real_dlopen();
    if (path && *path && g_real_dlopen)
        g_vendor_handle = g_real_dlopen(path, RTLD_NOW | RTLD_LOCAL);
    else if (g_vendor_blas) {
        pthread_once(&g_vendor_blas_once, init_vendor_blas);
        /* dlsym searches the actual cuBLAS dependency graph. */
        g_vendor_handle = g_vendor_blas_handle;
    } else
        return;
    if (!g_vendor_handle) {
        fprintf(stderr, "[metaops] Unable to load cuBLASLt host library: %s\n", dlerror());
        return;
    }
    size_t (*version)(void) = metaops_real_dlsym(g_vendor_handle, "cublasLtGetVersion");
    Dl_info target, self;
    if (!version || !dladdr(version, &target) || !dladdr(metaops_vendor_symbol, &self) ||
        target.dli_fbase == self.dli_fbase) {
        g_vendor_handle = NULL;
        return;
    }
    size_t v = version();
    if (g_vendor_blas) {
        pthread_once(&g_vendor_blas_once, init_vendor_blas);
        size_t (*dependency_version)(void) =
            g_vendor_blas_handle ? metaops_real_dlsym(g_vendor_blas_handle, "cublasLtGetVersion") : NULL;
        if (!dependency_version || dependency_version() != v) {
            fprintf(stderr, "[metaops] cuBLAS/cuBLASLt library versions must match\n");
            g_vendor_handle = NULL;
            return;
        }
    }
    /* Private Runtime tables are a versioned ABI, not a stable CUDA interface. */
    if (sizeof(void *) != 8 || (v != 120604 && v != 130101) || g_hw.major != 8) {
        fprintf(stderr, "[metaops] Unsupported cuBLASLt host ABI/device: version=%zu sm=%d%d\n", v,
                g_hw.major, g_hw.minor);
        g_vendor_handle = NULL;
    }
}
/* Reject interposer self-loading before invoking a version function. */
static void *vendor_external_symbol(void *handle, const char *name) {
    void *fn = handle ? metaops_real_dlsym(handle, name) : NULL;
    Dl_info target, self;
    if (!fn || !dladdr(fn, &target) || !dladdr(metaops_vendor_symbol, &self) ||
        target.dli_fbase == self.dli_fbase)
        return NULL;
    return fn;
}
static void *vendor_open(const char *variable, const char *label) {
    const char *path = getenv(variable);
    if (!path || !*path)
        return NULL;
    resolve_real_dlopen();
    void *handle = g_real_dlopen ? g_real_dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
    if (!handle)
        fprintf(stderr, "[metaops] Unable to load %s host library: %s\n", label, dlerror());
    return handle;
}
static void init_vendor_blas(void) {
    void *handle = vendor_open("METAOPS_CUBLAS_LIBRARY", "cuBLAS");
    if (!handle)
        return;
    int (*property)(int, int *) = vendor_external_symbol(handle, "cublasGetProperty");
    int major = 0, minor = 0, patch = 0;
    if (!property || property(0, &major) || property(1, &minor) || property(2, &patch) ||
        !((major == 13 && minor == 1 && patch == 1) || (major == 12 && minor == 6 && patch == 4)) ||
        sizeof(void *) != 8 || g_hw.major != 8) {
        fprintf(stderr, "[metaops] Unsupported cuBLAS host ABI/device: %d.%d.%d sm=%d%d\n", major, minor,
                patch, g_hw.major, g_hw.minor);
        dlclose(handle);
        return;
    }
    g_vendor_blas_handle = handle;
}
static void init_vendor_dnn(void) {
    void *handle = vendor_open("METAOPS_CUDNN_LIBRARY", "cuDNN");
    if (!handle)
        return;
    size_t (*version)(void) = vendor_external_symbol(handle, "cudnnGetVersion");
    size_t v = version ? version() : 0;
    if (v != 92400 || sizeof(void *) != 8 || g_hw.major != 8) {
        fprintf(stderr, "[metaops] Unsupported cuDNN host ABI/device: %zu sm=%d%d\n", v, g_hw.major,
                g_hw.minor);
        dlclose(handle);
        return;
    }
    g_vendor_dnn_handle = handle;
}
static void *metaops_vendor_symbol(const char *name, int *enabled) {
    ensure_init();
    void *handle = NULL;
    if (strncmp(name, "cublasLt", 8) == 0 && g_vendor_lt) {
        *enabled = 1;
        pthread_once(&g_vendor_once, init_vendor_library);
        handle = g_vendor_handle;
    } else if (strncmp(name, "cublas", 6) == 0 && strncmp(name, "cublasLt", 8) != 0 && g_vendor_blas) {
        *enabled = 1;
        pthread_once(&g_vendor_blas_once, init_vendor_blas);
        handle = g_vendor_blas_handle;
    } else if (strncmp(name, "cudnn", 5) == 0 && g_vendor_dnn) {
        *enabled = 1;
        pthread_once(&g_vendor_dnn_once, init_vendor_dnn);
        handle = g_vendor_dnn_handle;
    } else {
        *enabled = 0;
        return NULL;
    }
    void *fn = handle ? metaops_real_dlsym(handle, name) : NULL;
    if (fn) {
        Dl_info target, self;
        if (dladdr(fn, &target) && dladdr(metaops_vendor_symbol, &self) && target.dli_fbase == self.dli_fbase)
            fn = NULL;
    }
    return fn;
}

static void *vendor_dependency_dlopen(const char *filename, int flags) {
    const char *base = strrchr(filename, '/');
    base = base ? base + 1 : filename;
    int lt = !strncmp(base, "libcublasLt.so", 13);
    int dnn = !strncmp(base, "libcudnn.so", 10);
    int enabled;
    void *symbol = metaops_vendor_symbol(dnn  ? "cudnnGetVersion"
                                         : lt ? "cublasLtGetVersion"
                                              : "cublasGetProperty",
                                         &enabled);
    if (!enabled)
        return g_real_dlopen(g_self_so_path, RTLD_NOW | RTLD_GLOBAL);
    Dl_info owner;
    if (!symbol || !dladdr(symbol, &owner) || !owner.dli_fname)
        return NULL;
    void *handle = g_real_dlopen(owner.dli_fname, flags);
    vendor_track_lookup(handle);
    return handle;
}
