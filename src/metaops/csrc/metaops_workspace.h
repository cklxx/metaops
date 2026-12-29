/* A split-K scheduling model for the virtual device. A serial reduction
 * needs one semaphore per output tile, independent of the number of slices.
 * The candidate tile IDs come from cublasLtMatmulTile_t. */
#ifndef METAOPS_WORKSPACE_H
#define METAOPS_WORKSPACE_H

#include <limits.h>

typedef struct { unsigned id, m, n; } WorkspaceTile;
static const WorkspaceTile workspace_tiles[] = {
    {15, 64, 64}, {17, 64, 128}, {18, 128, 64},
    {20, 128, 128}, {23, 128, 256}, {24, 256, 128}
};
#define TILE_COUNT (sizeof(workspace_tiles) / sizeof(workspace_tiles[0]))

enum {
    REDUCTION_NONE = 0, REDUCTION_INPLACE = 1, REDUCTION_COMPUTE = 2,
    REDUCTION_OUTPUT = 4, REDUCTION_ALL = 7
};
typedef struct {
    uint32_t tile_id, slices, reduction;
} WorkspacePlan;

static const WorkspaceTile *workspace_tile(unsigned id) {
    for (size_t i = 0; i < TILE_COUNT; ++i)
        if (workspace_tiles[i].id == id) return &workspace_tiles[i];
    return NULL;
}

static uint64_t ceil_div_u64(uint64_t x, uint64_t y) {
    return x / y + (x % y != 0);
}

/* All geometry passed to the planner is positive and fits in int32. */
static uint64_t output_tiles(int m, int n, const WorkspaceTile *tile) {
    return ceil_div_u64(m, tile->m) * ceil_div_u64(n, tile->n);
}

static size_t semaphore_bytes(WorkspacePlan plan, int m, int n, int k, size_t capacity) {
    if (plan.reduction != REDUCTION_INPLACE || plan.slices <= 1 || plan.slices > (unsigned)k)
        return 0;
    const WorkspaceTile *tile = workspace_tile(plan.tile_id);
    if (!tile) return 0;
    uint64_t count = output_tiles(m, n, tile);
    if (count > capacity / sizeof(int32_t)) return 0;
    return (size_t)count * sizeof(int32_t);
}

/* Prefer independent partials when at least two full output matrices fit.
 * Otherwise a split requires one in-place counter per tile. Compare the
 * eligible schedules with an unsplit grid. One wave runs one block per SM.
 * Costs are byte equivalents and do not advance the simulated clock. */
static WorkspacePlan plan_workspace(int m, int n, int k, unsigned elem, unsigned accum,
                                    size_t capacity, unsigned mask) {
    ensure_init();
    WorkspacePlan best = {0, 1, REDUCTION_NONE};
    if (m <= 0 || n <= 0 || k <= 0 || !elem || !accum || g_hw.num_sms <= 0) return best;
    unsigned sms = (unsigned)g_hw.num_sms;
    uint64_t outputs = (uint64_t)m * n;
    unsigned partial = (mask & REDUCTION_OUTPUT) ? elem : accum;
    uint64_t slots = capacity / partial / outputs;
    int parallel = (mask & (REDUCTION_OUTPUT | REDUCTION_COMPUTE)) && slots >= 2;
    unsigned reduction = parallel ? (mask & REDUCTION_OUTPUT ? REDUCTION_OUTPUT : REDUCTION_COMPUTE)
                                  : REDUCTION_INPLACE;
    double peak = elem == 4 ? g_hw.peak_fp32_tflops : g_hw.peak_bf16_tflops;
    double bytes_per_flop = g_hw.hbm_bw_gbps / (1000.0 * peak);
    unsigned vector = 16 / elem;  /* 128-bit K loads */
    uint64_t vectors = ceil_div_u64(k, vector);
    double best_cost = INFINITY;
    for (size_t i = 0; i < TILE_COUNT; ++i) {
        const WorkspaceTile *tile = &workspace_tiles[i];
        uint64_t grid = output_tiles(m, n, tile);
        uint64_t waves = ceil_div_u64(grid, sms);
        double area = tile->m * tile->n;
        double panel = fmax((tile->m + tile->n) * elem, 2.0 * area * bytes_per_flop);
        uint64_t limit = parallel ? slots : sms;
        if (!(mask & reduction) || grid > capacity / sizeof(int32_t)) limit = 1;
        /* Try powers of two, bounding the search by available SMs and K vectors. */
        for (uint64_t split = 1; split <= limit && split <= sms && split <= vectors; split *= 2) {
            if (grid > UINT64_MAX / split) break;
            uint64_t depth = ceil_div_u64(vectors, split) * vector;
            uint64_t compute_waves = ceil_div_u64(grid * split, sms);
            double cost = compute_waves * panel * depth;
            if (parallel && split > 1) {
                /* Write partials, then read them once and produce the output. */
                cost += area * (partial * (compute_waves + (double)waves * split) + elem * (double)waves);
            } else {
                /* Each subsequent in-place slice reads and updates its tile. */
                cost += waves * area * elem * (2 * split - 1);
            }
            if (cost < best_cost || (cost == best_cost && split < best.slices)) {
                best_cost = cost;
                best = (WorkspacePlan){tile->id, (uint32_t)split,
                                       split == 1 ? REDUCTION_NONE : reduction};
            }
        }
    }
    return best;
}

static int device_workspace(const void *ptr, size_t capacity) {
    if (!ptr || !capacity) return 0;
    pthread_mutex_lock(&g_state_mu);
    VAlloc *a = find_alloc_containing_locked(ptr);
    int valid = a && !a->is_host && a->device == t_current_device && capacity <= a->requested &&
                (uintptr_t)ptr - (uintptr_t)a->ptr <= a->requested - capacity;
    pthread_mutex_unlock(&g_state_mu);
    return valid;
}

/* cuBLAS column-major storage. Reject an alias even if only the tail of
 * a matrix overlaps the workspace. All extent arithmetic is checked. */
static int separate_matrix(const void *ptr, int64_t rows, int64_t cols, int64_t ld, unsigned bytes,
                           const void *work, size_t size) {
    if (!ptr || rows <= 0 || cols <= 0 || ld < rows || !bytes) return 0;
    size_t limit = SIZE_MAX / bytes;
    if ((uint64_t)rows > limit || (uint64_t)(cols - 1) > (limit - (size_t)rows) / (uint64_t)ld) return 0;
    size_t span = ((size_t)(cols - 1) * (size_t)ld + (size_t)rows) * bytes;
    uintptr_t x = (uintptr_t)ptr, y = (uintptr_t)work;
    if ((x % bytes) || span > UINTPTR_MAX - x || size > UINTPTR_MAX - y || !device_workspace(ptr, span))
        return 0;
    return x + span <= y || y + size <= x;
}

typedef struct {
    int m, n, k, ta, tb, type, compute;
    int64_t lda, ldb, ldc, ldd;
} WorkspaceGemm;

static unsigned gemm_element_bytes(int type) {
    return type == 0 ? 4 : (type == 2 || type == 14 ? 2 : 0); /* FP32, FP16, BF16 */
}

static unsigned accumulator_bytes(int compute) {
    switch (compute) {
        case 2: case 64: case 65: return 2; /* CUDA_R_16F and CUBLAS_COMPUTE_16F */
        case 0: case 68: case 69: case 74: case 75: case 77: return 4; /* FP32 */
        default: return 0;
    }
}

static size_t lt_workspace_bytes(WorkspacePlan plan, const WorkspaceGemm *g, size_t capacity) {
    if (plan.reduction == REDUCTION_OUTPUT || plan.reduction == REDUCTION_COMPUTE) {
        size_t partial = plan.reduction == REDUCTION_OUTPUT
                             ? gemm_element_bytes(g->type) : accumulator_bytes(g->compute);
        /* The planner already bounded the number of matrices by the budget. */
        return (size_t)g->m * g->n * partial * plan.slices;
    }
    return semaphore_bytes(plan, g->m, g->n, g->k, capacity);
}

static void init_gemm_workspace(const WorkspaceGemm *g, const WorkspacePlan *selected,
                                const void *a, const void *b, const void *c, const void *d,
                                void *workspace, size_t capacity, cudaStream_t stream) {
    unsigned elem = gemm_element_bytes(g->type);
    if (!elem || !workspace || ((uintptr_t)workspace & 255u) || capacity < sizeof(int32_t) ||
        g->m <= 0 || g->n <= 0 || g->k <= 0 || (unsigned)g->ta > 1 || (unsigned)g->tb > 1)
        return;
    WorkspacePlan plan = selected ? *selected
                                  : plan_workspace(g->m, g->n, g->k, elem, accumulator_bytes(g->compute),
                                                   capacity, REDUCTION_ALL);
    size_t bytes = semaphore_bytes(plan, g->m, g->n, g->k, capacity);
    if (!bytes || !device_workspace(workspace, capacity) ||
        !separate_matrix(a, g->ta ? g->k : g->m, g->ta ? g->m : g->k, g->lda, elem, workspace, capacity) ||
        !separate_matrix(b, g->tb ? g->n : g->k, g->tb ? g->k : g->n, g->ldb, elem, workspace, capacity) ||
        !separate_matrix(c, g->m, g->n, g->ldc, elem, workspace, capacity) ||
        !separate_matrix(d, g->m, g->n, g->ldd, elem, workspace, capacity))
        return;
    (void)cudaMemsetAsync(workspace, 0, bytes, stream);
}

/* cuBLASLt returns a copyable 64-byte opaque algorithm followed by the
 * workspace size, status, waves and reserved fields. Only decode our own
 * algorithm records. Native vendor algorithms are opaque to the shim. */
typedef struct {
    uint64_t max_workspace;
    uint32_t reductions;
} MetaLtPreference;

typedef struct {
    uint32_t tag;
    WorkspacePlan plan;
} MetaLtAlgo;

enum { METAOPS_LT_ALGO = 0x4d4c5401 };

static int lt_read_plan(const void *algo, WorkspacePlan *plan) {
    MetaLtAlgo record;
    if (!algo) return 0;
    memcpy(&record, algo, sizeof(record));
    if (record.tag != METAOPS_LT_ALGO) return 0;
    *plan = record.plan;
    return 1;
}

static int lt_geometry(const MetaLtMatmulDesc *op, const MetaLtLayout *a, const MetaLtLayout *b,
                       const MetaLtLayout *c, const MetaLtLayout *d, WorkspaceGemm *g) {
    if (!op || op->unsupported || !accumulator_bytes(op->compute_type) ||
        (unsigned)op->transa > 1 || (unsigned)op->transb > 1 ||
        !a || !b || !c || !d || !gemm_element_bytes(a->cuda_dtype)) return 0;
    const MetaLtLayout *layouts[] = {a, b, c, d};
    for (unsigned i = 0; i < 4; ++i) {
        const MetaLtLayout *l = layouts[i];
        if (l->batch_count != 1 || l->nonstandard || l->cuda_dtype != a->cuda_dtype ||
            !l->rows || !l->cols || l->rows > INT_MAX || l->cols > INT_MAX || l->ld < (int64_t)l->rows)
            return 0;
    }
    uint64_t k = op->transa ? a->rows : a->cols;
    if ((op->transa ? a->cols : a->rows) != d->rows ||
        (op->transb ? b->cols : b->rows) != k || (op->transb ? b->rows : b->cols) != d->cols ||
        c->rows != d->rows || c->cols != d->cols) return 0;
    *g = (WorkspaceGemm){(int)d->rows, (int)d->cols, (int)k, op->transa, op->transb,
                         a->cuda_dtype, op->compute_type, a->ld, b->ld, c->ld, d->ld};
    return 1;
}

#endif
