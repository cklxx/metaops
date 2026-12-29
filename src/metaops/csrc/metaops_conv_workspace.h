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
/* Only descriptors involved in a profiled convolution need this storage.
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

static int conv_field(char *key, size_t size, size_t *pos, const ConvAttrs *a, int idx, int n) {
    if (a->count[idx] != n) return 0;
    for (int i = 0; i < n; ++i) {
        int len = snprintf(key + *pos, size - *pos, ":%lld", (long long)a->data[idx][i]);
        if (len <= 0 || (size_t)len >= size - *pos) return 0;
        *pos += (size_t)len;
    }
    return 1;
}

/* Generic, versioned selection by dense forward-convolution descriptor.
 * Never treat all convolutions or every use of the backend as a memset. */
static int conv_clear(const MetaCudnnDesc *d, size_t *bytes) {
    if (!d || !d->ws || d->rejected || d->desc_type != WS_PLAN || d->workspace_size) return 0;
    const ForwardConv *f = &d->ws->fwd;
    if (f->present != 63 || f->alpha != 1.0f || f->beta != 0.0f) return 0;
    char key[512] = "CONV";
    size_t pos = 4;
    const int fields[] = {0, 1, 6, 2, 3, 4, 5};
    int64_t rank = f->conv.data[6][0];
    if (rank != 2 && rank != 3) return 0;
    for (int i = 0; i < 7; ++i)
        if (!conv_field(key, sizeof key, &pos, &f->conv, fields[i], i < 3 ? 1 : (int)rank)) return 0;
    for (int i = 0; i < 3; ++i) {
        const ConvAttrs *t = &f->tensor[i];
        if (t->count[6] != 1 || !conv_field(key, sizeof key, &pos, t, 1, 1) ||
            !conv_field(key, sizeof key, &pos, t, 0, 1) ||
            !conv_field(key, sizeof key, &pos, t, 2, (int)rank + 2) ||
            !conv_field(key, sizeof key, &pos, t, 3, (int)rank + 2))
            return 0;
    }
    const MetaWorkspaceRule *r = workspace_find(key);
    if (!r) return 0;
    if (r->policy == 'W') {
        *bytes = r->clear_bytes; /* calibrated extent, not the entire vendor workspace */
        return 1;
    }
    /* A unit-stride pointwise convolution can dispatch to a direct GEMM.
     * Model only the explicitly selected single-partition universal path. */
    const int64_t *x = f->tensor[0].data[2], *w = f->tensor[1].data[2], *y = f->tensor[2].data[2];
    if (r->policy != 'U' || r->partitions != 1 || x[0] != 1 || y[0] != 1 ||
        w[0] != y[1] || w[1] != x[1]) return 0;
    for (int i = 0; i < rank; ++i)
        if (w[2 + i] != 1 || x[2 + i] != y[2 + i] || f->conv.data[2][i] != 1 ||
            f->conv.data[3][i] != 1 || f->conv.data[4][i] || f->conv.data[5][i])
            return 0;
    *bytes = 0;
    return 1;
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
    size_t bytes;
    if (!handle || !pack || !pack->ws || pack->rejected || pack->desc_type != WS_PACK || !conv_clear(plan, &bytes))
        return;
    if (!conv_bound(&pack->ws->binding, &plan->ws->fwd)) return;
    ConvHandle *h = handle;
    /* Non-null base even for a one-partition universal GEMM. */
    size_t required = bytes ? bytes : sizeof(int32_t);
    if (h->device != t_current_device || h->capacity < required) {
        void *buffer = vmem_alloc(required, 0);
        if (!buffer) return;
        vmem_free(h->scratch);
        h->device = t_current_device;
        h->scratch = buffer;
        h->capacity = required;
    }
    if (device_workspace(h->scratch, required)) (void)cudaMemsetAsync(h->scratch, 0, bytes, h->stream);
}
#endif
