/*
 * Internal workspace models, included after the Runtime API definitions.
 * A calibration describes algorithm choices for operator signatures, never
 * the order, frequency, thread or position of calls in a particular trace.
 * The original behavior is retained when a profile or a safe match is absent.
 */
#ifndef METAOPS_WORKSPACE_H
#define METAOPS_WORKSPACE_H

#include <limits.h>

typedef struct {
    char signature[512];
    union {
        unsigned tile_m;      /* GEMM U/S */
        unsigned clear_bytes; /* measured convolution W */
    };
    unsigned tile_n, partitions;
    char policy;
} MetaWorkspaceRule;

static MetaWorkspaceRule *workspace_rules;
static size_t workspace_count;
static int has_conv_rules;

static int workspace_compare(const void *a, const void *b) {
    const MetaWorkspaceRule *x = a, *y = b;
    return strcmp(x->signature, y->signature);
}

static int workspace_uint(const char *s, unsigned *out) {
    if (!s || *s < '0' || *s > '9') return 0;
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    if (*end || errno || v > UINT_MAX) return 0;
    *out = (unsigned)v;
    return 1;
}

/* Reject malformed keys even if another record in the file would match.
 * GEMM has 16 fields. Convolution vectors depend on the spatial rank. */
static int workspace_key_valid(const char *key, int conv) {
    const char *p = strchr(key, ':');
    int expected = conv ? 0 : 16;
    int fields = 0;
    while (p && *p == ':') {
        ++p;
        ++fields;
        if (*p == '-' && !conv && fields == 15) ++p; /* EX default algorithm */
        if (*p < '0' || *p > '9') return 0;
        char *end;
        errno = 0;
        unsigned long long value = strtoull(p, &end, 10);
        if (errno || value > INT64_MAX) return 0;
        if (conv && fields == 3) {
            if (value != 2 && value != 3) return 0;
            expected = 21 + 10 * (int)value;
        }
        p = end;
    }
    return p && !*p && fields == expected;
}

static void load_workspace_rules(void) {
    const char *path = getenv("METAOPS_CUDA_WORKSPACE_PROFILE");
    if (!path || !*path) return;
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "[metaops] cannot open workspace profile, disabled\n");
        return;
    }
    MetaWorkspaceRule *rules = NULL;
    size_t count = 0, capacity = 0;
    int conv = 0;
    char line[768], header[128];
    snprintf(header, sizeof header, "metaops-workspace-v1 %d %d %d %d", METAOPS_CUDA_VERSION, g_hw.major,
             g_hw.minor, g_hw.num_sms);
    if (!fgets(line, sizeof line, f)) goto reject;
    line[strcspn(line, "\r\n")] = 0;
    if (strcmp(header, line)) goto reject;
    while (fgets(line, sizeof line, f)) {
        if (!strchr(line, '\n') && !feof(f)) goto reject;
        if (line[0] == '#' || line[0] == '\n') continue;
        char *save = NULL;
        const char *space = " \t\r\n";
        char *key = strtok_r(line, space, &save);
        char *kind = strtok_r(NULL, space, &save);
        MetaWorkspaceRule r = {0};
        if (!key || strlen(key) >= sizeof r.signature || !kind || strlen(kind) != 1 ||
            !workspace_uint(strtok_r(NULL, space, &save), &r.tile_m) ||
            !workspace_uint(strtok_r(NULL, space, &save), &r.tile_n) ||
            !workspace_uint(strtok_r(NULL, space, &save), &r.partitions) || strtok_r(NULL, space, &save))
            goto reject;
        r.policy = kind[0];
        if (!strncmp(key, "LT:", 3) || !strncmp(key, "EX:", 3)) {
            /* U: universal GEMM with workspace, S: serial split-K only. */
            if ((r.policy != 'U' && r.policy != 'S') || !r.tile_m || !r.tile_n || !r.partitions ||
                (r.policy == 'S' && r.partitions == 1))
                goto reject;
        } else if (!strncmp(key, "CONV:", 5)) {
            conv = 1;
            if (r.policy == 'W') {
                if (!r.tile_m || r.tile_m > (1u << 24) || r.tile_n || r.partitions) goto reject;
            } else if (r.policy != 'U' || !r.tile_m || !r.tile_n || r.partitions != 1)
                goto reject;
        } else
            goto reject;
        if (!workspace_key_valid(key, !strncmp(key, "CONV:", 5))) goto reject;
        strcpy(r.signature, key);
        if (count == capacity) {
            if (capacity >= 4096) goto reject;
            capacity = capacity ? capacity * 2 : 32;
            MetaWorkspaceRule *next = realloc(rules, capacity * sizeof *next);
            if (!next) goto reject;
            rules = next;
        }
        rules[count++] = r;
    }
    if (ferror(f) || !count) goto reject;
    qsort(rules, count, sizeof *rules, workspace_compare);
    for (size_t i = 1; i < count; ++i)
        if (!workspace_compare(&rules[i - 1], &rules[i])) goto reject;
    fclose(f);
    workspace_rules = rules;
    workspace_count = count;
    has_conv_rules = conv;
    return;
reject:
    free(rules);
    fclose(f);
    fprintf(stderr, "[metaops] incompatible or malformed workspace profile, disabled\n");
}

static int workspace_enabled(void) {
    ensure_init();
    return workspace_count != 0;
}

static const MetaWorkspaceRule *workspace_find(const char *key) {
    MetaWorkspaceRule q;
    if (!workspace_count || strlen(key) >= sizeof q.signature) return NULL;
    strcpy(q.signature, key);
    return bsearch(&q, workspace_rules, workspace_count, sizeof *workspace_rules, workspace_compare);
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
    int64_t m, n, k;
    int ta, tb, at, bt, ct;
    int64_t lda, ldb, ldc;
    int compute, scale, epilogue, algorithm;
} WorkspaceGemm;

/* Only model a measured algorithm class. Parallel split-K with a
 * separate reduction kernel must not initialize a semaphore array. */
static int gemm_workspace_bytes(const WorkspaceGemm *g, int lt, size_t capacity, size_t *result) {
    if (!capacity || g->m <= 0 || g->n <= 0 || g->k <= 0 || (unsigned)g->ta > 1 ||
        (unsigned)g->tb > 1)
        return 0;
    char key[512];
    int len = snprintf(key, sizeof key, "%s:%lld:%lld:%lld:%d:%d:%d:%d:%d:%lld:%lld:%lld:%d:%d:%d:%d:%zu",
                       lt ? "LT" : "EX", (long long)g->m, (long long)g->n, (long long)g->k, g->ta, g->tb,
                       g->at, g->bt, g->ct, (long long)g->lda, (long long)g->ldb, (long long)g->ldc,
                       g->compute, g->scale, g->epilogue, g->algorithm, capacity);
    if (len < 0 || (size_t)len >= sizeof key) return 0;
    const MetaWorkspaceRule *r = workspace_find(key);
    if (!r || r->partitions > (uint64_t)g->k) return 0;
    /* Universal GEMM initializes a supplied semaphore pointer even when
     * there is just one K partition. In that case the required size is
     * zero. Other policies require more than one K partition. */
    if (r->partitions == 1) {
        *result = 0;
        return r->policy == 'U';
    }
    size_t tm = 1 + ((uint64_t)g->m - 1) / r->tile_m;
    size_t tn = 1 + ((uint64_t)g->n - 1) / r->tile_n;
    if (tm > capacity / sizeof(int32_t) / tn) return 0;
    *result = tm * tn * sizeof(int32_t);
    return 1;
}

/* The timing model has a fallback width for unknown types. Never use an
 * estimated width to authorize a write to a possibly overlapping buffer. */
static unsigned workspace_element_bytes(int type) {
    switch (type) {
        case 0: case 1: case 2: case 3: case 8: case 14: case 28: case 29:
            return cuda_dtype_bytes(type, NULL);
        default: return 0;
    }
}

static void init_gemm_workspace(const WorkspaceGemm *g, int lt, const void *a, const void *b, const void *c,
                                void *workspace, size_t capacity, cudaStream_t stream) {
    size_t bytes;
    if (!workspace || ((uintptr_t)workspace & 255u) || !a || !b || !c ||
        !gemm_workspace_bytes(g, lt, capacity, &bytes))
        return;
    if (!device_workspace(workspace, capacity) ||
        !separate_matrix(a, g->ta ? g->k : g->m, g->ta ? g->m : g->k, g->lda, workspace_element_bytes(g->at),
                         workspace, capacity) ||
        !separate_matrix(b, g->tb ? g->n : g->k, g->tb ? g->k : g->n, g->ldb, workspace_element_bytes(g->bt),
                         workspace, capacity) ||
        !separate_matrix(c, g->m, g->n, g->ldc, workspace_element_bytes(g->ct), workspace, capacity))
        return;
    /* Exactly one normal Runtime entry, including its real backing-store effect.
     * Never emit a synthetic NVTX range, take a stream lock, or force sync. */
    (void)cudaMemsetAsync(workspace, 0, bytes, stream);
}

#endif
