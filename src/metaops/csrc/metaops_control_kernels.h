/* Bounded host execution of control kernels at the CUDA launch boundary.
 * These layouts describe ATen CUDA kernels, not Python/framework dispatch.
 * Unsupported kernels retain the normal timing-only simulation behavior.
 */
#ifndef METAOPS_CONTROL_KERNELS_H
#define METAOPS_CONTROL_KERNELS_H

#include <stddef.h>

typedef struct {
    int element_size, inputs, outputs, step_input, step_output, ctas;
    int input_mult[3], output_mult[2], width, height, threads;
    unsigned char vectorize;
    int output_vec;
} ControlReduceConfig;
typedef struct { uint32_t divisor, magic, shift; } ControlDivider;
typedef struct { int dims; ControlDivider sizes[25]; uint32_t strides[25]; } ControlOffset1;
typedef struct { int dims; ControlDivider sizes[25]; uint32_t strides[25][2]; } ControlOffset2;
typedef struct {
    unsigned char ops;
    int64_t ident;
    ControlReduceConfig config;
    ControlOffset1 input;
    ControlOffset2 output;
    const unsigned char *src;
    unsigned char *dst[2];
    void *acc_buf, *cta_buf, *semaphores;
    int64_t base_idx;
    unsigned char accumulate, final_output;
    int noutputs;
} ControlSumLong;
_Static_assert(sizeof(ControlReduceConfig) == 64, "ATen ReduceConfig ABI");
_Static_assert(offsetof(ControlSumLong, src) == 992, "ATen ReduceOp ABI");

static int control_span(const void *p, size_t n) {
    return n > 0 && n <= 1024 * 1024 && metaops_cuda_is_host_accessible(p, n);
}

static int control_sum_long(const ControlSumLong *r) {
    const int n = r->config.inputs;
    if (n < 1 || n > 65536 || r->config.outputs != 1 || r->noutputs != 1 ||
        r->config.ctas != 1 || r->accumulate || !r->final_output ||
        r->input.dims != 1 || r->input.sizes[0].divisor != (uint32_t)n ||
        r->input.strides[0] != sizeof(int64_t) || r->output.dims != 0 ||
        !control_span(r->src, (size_t)n * sizeof(int64_t)) ||
        !control_span(r->dst[0], sizeof(int64_t))) return 0;
    /* Unsigned addition provides the same modulo-2^64 behavior without UB. */
    uint64_t sum = (uint64_t)r->ident;
    for (int i = 0; i < n; ++i) {
        uint64_t v;
        memcpy(&v, r->src + (size_t)i * 8, 8);
        sum += v;
    }
    memcpy(r->dst[0], &sum, sizeof(sum));
    return 1;
}

static int emulate_control_kernel(const char *name, void **args) {
    const char *enabled = getenv("METAOPS_CUDA_CONTROL_KERNELS");
    if (!enabled || strcmp(enabled, "1") || !args || !name) return 0;
    /* The concrete int64 arange instantiation used by the frozen torch wheel.
     * lambda = {int64_t start, int64_t step}; args = {int N, lambda, T*}.
     * Other instantiations must not be guessed from the operation name alone.
     */
    if (strstr(name, "RangeFactories_cu") &&
        strstr(name, "elementwise_kernel_with_indexIi") &&
        strstr(name, "arange_cuda_out") &&
        strstr(name, "ENKUlvE2_clEvEUllE_")) {
        int n = *(const int *)args[0];
        if (n < 1 || n > 65536) return 0;
        int64_t *dst = *(int64_t **)args[2];
        if (!control_span(dst, (size_t)n * sizeof(*dst))) return 0;
        uint64_t start, step;
        memcpy(&start, args[1], 8);
        memcpy(&step, (const char *)args[1] + 8, 8);
        for (int i = 0; i < n; ++i) {
            uint64_t value = start + step * (uint64_t)i;
            memcpy(dst + i, &value, sizeof(value));
        }
        return 1;
    }
    if (strstr(name, "vectorized_elementwise_kernel") &&
        strstr(name, "AUnaryFunctorIllb") && strstr(name, "CompareEqFunctorIl") &&
        strstr(name, "St5arrayIPcLm2")) {
        int n = *(const int *)args[0], op;
        int64_t scalar;
        memcpy(&op, args[1], sizeof(op));
        memcpy(&scalar, (const char *)args[1] + 8, sizeof(scalar));
        void **data = (void **)args[2];
        if (n < 1 || n > 65536 || (op != 0 && op != 1) ||
            !control_span(data[0], (size_t)n) ||
            !control_span(data[1], (size_t)n * 8)) return 0;
        for (int i = 0; i < n; ++i) {
            int64_t v;
            memcpy(&v, (const char *)data[1] + (size_t)i * 8, 8);
            ((unsigned char *)data[0])[i] = op == 0 ? v == scalar : v != scalar;
        }
        return 1;
    }
    if (strstr(name, "unrolled_elementwise_kernel") &&
        strstr(name, "direct_copy_kernel_cuda") &&
        strstr(name, "ENKUlvE2_clEvEUllE_") &&
        strstr(name, "TrivialOffsetCalculatorILi1Ej") &&
        strstr(name, "LoadWithCastILi1") && strstr(name, "StoreWithCastILi1")) {
        int n = *(const int *)args[0];
        void **data = (void **)args[2];
        uint32_t in_size, out_size;
        memcpy(&in_size, (const char *)args[5] + 4, 4);
        memcpy(&out_size, (const char *)args[6] + 4, 4);
        /* c10 ScalarType Bool=11, Long=4. Only this exact cast is supported. */
        if (*(const unsigned char *)args[5] != 11 || *(const unsigned char *)args[6] != 4 ||
            in_size != 1 || out_size != 8 || n < 1 || n > 65536 ||
            !control_span(data[0], (size_t)n * 8) || !control_span(data[1], (size_t)n)) return 0;
        for (int i = 0; i < n; ++i) {
            int64_t v = ((const unsigned char *)data[1])[i] != 0;
            memcpy((char *)data[0] + (size_t)i * 8, &v, 8);
        }
        return 1;
    }
    if (strstr(name, "reduce_kernel") && strstr(name, "ReduceOpIl") &&
        strstr(name, "sum_functorIlll") && strstr(name, "EEjlLi4ELi4E"))
        return control_sum_long((const ControlSumLong *)args[0]);
    return 0;
}

#endif
