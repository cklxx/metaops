/* cuDNN 9 backend subset. Propagate *values*, not descriptor pointers:
 * plans can outlive the temporary graph, operation and tensor descriptors. */
#ifndef METAOPS_CONV_WORKSPACE_H
#define METAOPS_CONV_WORKSPACE_H

enum {
    WS_CONV = 1,
    WS_CONFIG = 3,
    WS_HEUR = 4,
    WS_PLAN = 5,
    WS_FWD = 10,
    WS_GRAPH = 15,
    WS_PACK = 16,
    WS_TENSOR = 17,
    WS_DTYPE = 1,
    WS_I64 = 3,
    WS_FLOAT = 4,
    WS_PTR = 6,
    WS_MODE = 7,
    WS_DESC = 15
};
typedef struct {
    int64_t data[7][5];
    int count[7];
} ConvAttrs;
typedef struct {
    ConvAttrs conv, tensor[3]; /* x, w, y */
    float alpha, beta;
    unsigned present;
} ForwardConv;
typedef struct {
    int64_t uid[3];
    void *ptr[3], *workspace;
    unsigned present;
} ConvBinding;
/* Only descriptors involved in a forward convolution need this storage.
 * Keep ordinary descriptors and SDPA workspace propagation independent. */
union ConvState {
    ConvAttrs attrs;
    ForwardConv fwd;
    ConvBinding binding;
};

static int ensure_conv_state(MetaCudnnDesc *d) {
    if (!d->ws) d->ws = calloc(1, sizeof(*d->ws));
    return d->ws != NULL;
}

static void conv_heuristic_result(MetaCudnnDesc *result, const MetaCudnnDesc *heur) {
    result->desc_type = WS_CONFIG;
    result->rejected = heur->desc_type != WS_HEUR || heur->rejected || !heur->ws || !ensure_conv_state(result);
    if (!result->rejected) result->ws->fwd = heur->ws->fwd;
}

static int save_conv_attr(ConvAttrs *a, int idx, int type, int64_t count, const void *src) {
    if (!src || count < 1 || count > 5) return 0;
    if (type == WS_I64)
        memcpy(a->data[idx], src, (size_t)count * sizeof(int64_t));
    else {
        if (count != 1 || (type != WS_MODE && type != WS_DTYPE)) return 0;
        int32_t val;
        memcpy(&val, src, sizeof val);
        a->data[idx][0] = val;
    }
    a->count[idx] = (int)count;
    return 1;
}

static int conv_attribute(MetaCudnnDesc *d, int id, int type, int64_t count, const void *src) {
    if (!src || count < 1) return 0;
    switch (d->desc_type) {
        case WS_CONV: case WS_HEUR: case WS_PLAN: case WS_FWD:
        case WS_GRAPH: case WS_PACK: case WS_TENSOR:
            if (!ensure_conv_state(d)) return 0;
            break;
        default: return 0;
    }
    if (d->desc_type == WS_TENSOR) {
        /* alignment, dtype, dimensions, strides and unique ID */
        if (!((id >= 900 && id <= 903) || id == 906)) return 0;
        return type == (id == 901 ? WS_DTYPE : WS_I64) &&
               save_conv_attr(&d->ws->attrs, id - 900, type, count, src);
    }
    if (d->desc_type == WS_CONV) {
        /* compute type, mode, dilation, stride, post/pre padding and rank */
        if (id < 100 || id > 106) return 0;
        return type == (id == 100 ? WS_DTYPE : (id == 101 ? WS_MODE : WS_I64)) &&
               save_conv_attr(&d->ws->attrs, id - 100, type, count, src);
    }
    if (d->desc_type == WS_PACK) {
        ConvBinding *b = &d->ws->binding;
        if (id == 1000 && type == WS_I64 && count == 3)
            memcpy(b->uid, src, sizeof b->uid);
        else if (id == 1001 && type == WS_PTR && count == 3)
            memcpy(b->ptr, src, sizeof b->ptr);
        else if (id == 1003 && type == WS_PTR && count == 1)
            memcpy(&b->workspace, src, sizeof b->workspace);
        else
            return 0;
        b->present |= 1u << (id - 1000);
        return 1;
    }
    if (d->desc_type == WS_FWD && (id == 700 || id == 701)) {
        if (type != WS_FLOAT || count != 1) return 0;
        memcpy(id == 700 ? &d->ws->fwd.alpha : &d->ws->fwd.beta, src, sizeof(float));
        d->ws->fwd.present |= 1u << (id - 700);
        return 1;
    }
    if ((d->desc_type == WS_GRAPH && id == 800) || (d->desc_type == WS_HEUR && id == 200) ||
        (d->desc_type == WS_PLAN && id == 400))
        return 1; /* handle / heuristic mode */
    if (type != WS_DESC || count != 1) return 0;
    if (!((d->desc_type == WS_FWD && id >= 702 && id <= 705) ||
          (d->desc_type == WS_GRAPH && id == 801) || (d->desc_type == WS_HEUR && id == 201) ||
          (d->desc_type == WS_PLAN && id == 401))) return 0;
    MetaCudnnDesc *child = NULL;
    memcpy(&child, src, sizeof child);
    if (!child || child->rejected || !child->ws) return 0;
    if (d->desc_type == WS_FWD) {
        if (id == 702 && child->desc_type == WS_CONV)
            d->ws->fwd.conv = child->ws->attrs;
        else if (id >= 703 && id <= 705 && child->desc_type == WS_TENSOR)
            d->ws->fwd.tensor[id == 704 ? 0 : (id == 703 ? 1 : 2)] = child->ws->attrs;
        else
            return 0;
        d->ws->fwd.present |= 1u << (id - 700);
        return 1;
    }
    if ((d->desc_type == WS_GRAPH && id == 801 && child->desc_type == WS_FWD) ||
        (d->desc_type == WS_HEUR && id == 201 && child->desc_type == WS_GRAPH) ||
        (d->desc_type == WS_PLAN && id == 401 && child->desc_type == WS_CONFIG)) {
        d->ws->fwd = child->ws->fwd;
        return 1;
    }
    return 0;
}

/* Fold dense forward convolution into a virtual GEMM without im2col:
 * M = batch * output spatial volume, N = output channels,
 * K = input channels * filter volume. Grouped/fused plans are excluded. */
static size_t conv_clear_bytes(const MetaCudnnDesc *d) {
    if (!d || !d->ws || d->rejected || d->desc_type != WS_PLAN || d->workspace_size) return 0;
    const ForwardConv *f = &d->ws->fwd;
    if (f->present != 63 || f->alpha != 1.0f || f->beta != 0.0f) return 0;
    const ConvAttrs *conv = &f->conv;
    int64_t rank = conv->data[6][0];
    if (rank != 2 && rank != 3) return 0;
    for (int i = 0; i < 7; ++i)
        if (conv->count[i] != (i >= 2 && i <= 5 ? rank : 1)) return 0;
    int64_t type = f->tensor[0].data[1][0];
    unsigned elem = type == 0 ? 4 : (type == 2 || type == 9 ? 2 : 0);
    int64_t compute = conv->data[0][0];
    unsigned accum = compute == 0 ? 4 : (compute == 2 ? 2 : 0);
    if (!elem || !accum) return 0;
    for (int i = 0; i < 3; ++i) {
        const ConvAttrs *t = &f->tensor[i];
        if (t->count[0] != 1 || t->count[1] != 1 || t->data[1][0] != type ||
            t->count[2] != rank + 2 || t->count[3] != rank + 2 || t->count[6] != 1) return 0;
        for (int j = 0; j < rank + 2; ++j)
            if (t->data[2][j] <= 0 || t->data[2][j] > INT_MAX) return 0;
    }
    const int64_t *x = f->tensor[0].data[2], *w = f->tensor[1].data[2], *y = f->tensor[2].data[2];
    if (x[0] != y[0] || x[1] != w[1] || y[1] != w[0]) return 0;
    int64_t m = y[0], n = y[1], k = w[1];
    for (int i = 0; i < rank; ++i) {
        int64_t dilation = conv->data[2][i], stride = conv->data[3][i];
        int64_t post = conv->data[4][i], pre = conv->data[5][i];
        if (dilation <= 0 || dilation > INT_MAX || stride <= 0 || stride > INT_MAX ||
            post < 0 || post > INT_MAX || pre < 0 || pre > INT_MAX) return 0;
        int64_t extent = x[i + 2] + pre + post - 1 - dilation * (w[i + 2] - 1);
        if (extent < 0 || extent / stride + 1 != y[i + 2]) return 0;
        m *= y[i + 2];
        k *= w[i + 2];
        if (m > INT_MAX || k > INT_MAX) return 0;
    }
    WorkspacePlan plan = plan_workspace((int)m, (int)n, (int)w[1], (unsigned)(k / w[1]),
                                        elem, accum, g_small_limit, REDUCTION_INPLACE);
    return semaphore_bytes(plan, (int)m, (int)n, (int)k, g_small_limit);
}

/* Never change the execution plan's externally reported workspace size.
 * The real extent of that workspace is not observed. Use handle-private
 * MetaOps device storage for just the modeled initialization. cuDNN handles
 * are owned by the calling thread. No execution-plan state is mutated. */
typedef struct {
    cudaStream_t stream;
    void *scratch;
    size_t capacity;
    int device;
} ConvHandle;

static int conv_bound(const ConvBinding *b, const ForwardConv *f) {
    /* Explicit null workspace is valid for a zero-byte external plan.
     * Never use a caller buffer whose length was not requested by the shim. */
    if (b->present != 11 || b->workspace) return 0;
    unsigned used = 0;
    for (int i = 0; i < 3; i++) {
        const ConvAttrs *t = &f->tensor[i];
        int j = 0;
        while (j < 3 && b->uid[j] != t->data[6][0])
            j++;
        if (j == 3 || (used & (1u << j))) return 0;
        used |= 1u << j;
        int64_t dt = t->data[1][0];
        size_t elem = dt == 0 ? 4 : ((dt == 9 || dt == 2) ? 2 : 0);
        if (!elem) return 0;
        size_t span = elem;
        for (int k = 0; k < t->count[2]; k++) {
            int64_t n = t->data[2][k], step = t->data[3][k];
            if (n <= 0 || step <= 0 || (uint64_t)(n - 1) > (SIZE_MAX - span) / elem / (uint64_t)step)
                return 0;
            span += (size_t)(n - 1) * step * elem;
        }
        int64_t alignment = t->data[0][0];
        if (alignment <= 0 || (uintptr_t)b->ptr[j] % (uint64_t)alignment ||
            !device_workspace(b->ptr[j], span)) return 0;
    }
    return 1;
}

static void init_conv_workspace(void *handle, const MetaCudnnDesc *plan, const MetaCudnnDesc *pack) {
    if (!handle || !pack || !pack->ws || pack->rejected || pack->desc_type != WS_PACK) return;
    ensure_init();
    size_t bytes = conv_clear_bytes(plan);
    if (!bytes || !conv_bound(&pack->ws->binding, &plan->ws->fwd)) return;
    ConvHandle *h = handle;
    if (h->device != t_current_device || h->capacity < bytes) {
        void *buffer = vmem_alloc(bytes, 0);
        if (!buffer) return;
        vmem_free(h->scratch);
        h->device = t_current_device;
        h->scratch = buffer;
        h->capacity = bytes;
    }
    if (device_workspace(h->scratch, bytes)) (void)cudaMemsetAsync(h->scratch, 0, bytes, h->stream);
}
#endif
