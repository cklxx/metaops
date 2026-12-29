/* Additional public cuBLAS/Lt call forms. All vendor calls use the same routing. */

METAOPS_LIBRARY(cublasStatus_t, cublasGemmBatchedEx,
                (void *handle, int transa, int transb, int m, int n, int k, const void *alpha,
                 const void *const Aarray[], int Atype, int lda, const void *const Barray[], int Btype,
                 int ldb, const void *beta, void *const Carray[], int Ctype, int ldc, int batchCount,
                 int computeType, int algo),
                (handle, transa, transb, m, n, k, alpha, Aarray, Atype, lda, Barray, Btype, ldb, beta, Carray,
                 Ctype, ldc, batchCount, computeType, algo)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)Aarray;
    (void)Atype;
    (void)lda;
    (void)Barray;
    (void)Btype;
    (void)ldb;
    (void)beta;
    (void)Carray;
    (void)Ctype;
    (void)ldc;
    (void)batchCount;
    (void)computeType;
    (void)algo;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, Atype);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasGemmBatchedEx_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const void *alpha,
                 const void *const Aarray[], int Atype, int64_t lda, const void *const Barray[], int Btype,
                 int64_t ldb, const void *beta, void *const Carray[], int Ctype, int64_t ldc,
                 int64_t batchCount, int computeType, int algo),
                (handle, transa, transb, m, n, k, alpha, Aarray, Atype, lda, Barray, Btype, ldb, beta, Carray,
                 Ctype, ldc, batchCount, computeType, algo)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)Aarray;
    (void)Atype;
    (void)lda;
    (void)Barray;
    (void)Btype;
    (void)ldb;
    (void)beta;
    (void)Carray;
    (void)Ctype;
    (void)ldc;
    (void)batchCount;
    (void)computeType;
    (void)algo;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, Atype);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasGemmEx_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const void *alpha,
                 const void *A, int Atype, int64_t lda, const void *B, int Btype, int64_t ldb,
                 const void *beta, void *C, int Ctype, int64_t ldc, int computeType, int algo),
                (handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc,
                 computeType, algo)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)Atype;
    (void)lda;
    (void)B;
    (void)Btype;
    (void)ldb;
    (void)beta;
    (void)C;
    (void)Ctype;
    (void)ldc;
    (void)computeType;
    (void)algo;
    if (m < 0 || n < 0 || k < 0)
        return 7;
    record_cublas_gemm(m, n, k, 1, Atype);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasGemmStridedBatchedEx_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const void *alpha,
                 const void *A, int Atype, int64_t lda, long long int strideA, const void *B, int Btype,
                 int64_t ldb, long long int strideB, const void *beta, void *C, int Ctype, int64_t ldc,
                 long long int strideC, int64_t batchCount, int computeType, int algo),
                (handle, transa, transb, m, n, k, alpha, A, Atype, lda, strideA, B, Btype, ldb, strideB, beta,
                 C, Ctype, ldc, strideC, batchCount, computeType, algo)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)Atype;
    (void)lda;
    (void)strideA;
    (void)B;
    (void)Btype;
    (void)ldb;
    (void)strideB;
    (void)beta;
    (void)C;
    (void)Ctype;
    (void)ldc;
    (void)strideC;
    (void)batchCount;
    (void)computeType;
    (void)algo;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, Atype);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasHgemmBatched,
                (void *handle, int transa, int transb, int m, int n, int k, const uint16_t *alpha,
                 const uint16_t *const Aarray[], int lda, const uint16_t *const Barray[], int ldb,
                 const uint16_t *beta, uint16_t *const Carray[], int ldc, int batchCount),
                (handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc,
                 batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)Aarray;
    (void)lda;
    (void)Barray;
    (void)ldb;
    (void)beta;
    (void)Carray;
    (void)ldc;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 2);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasHgemmBatched_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const uint16_t *alpha,
                 const uint16_t *const Aarray[], int64_t lda, const uint16_t *const Barray[], int64_t ldb,
                 const uint16_t *beta, uint16_t *const Carray[], int64_t ldc, int64_t batchCount),
                (handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc,
                 batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)Aarray;
    (void)lda;
    (void)Barray;
    (void)ldb;
    (void)beta;
    (void)Carray;
    (void)ldc;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 2);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasHgemmStridedBatched,
                (void *handle, int transa, int transb, int m, int n, int k, const uint16_t *alpha,
                 const uint16_t *A, int lda, long long int strideA, const uint16_t *B, int ldb,
                 long long int strideB, const uint16_t *beta, uint16_t *C, int ldc, long long int strideC,
                 int batchCount),
                (handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc,
                 strideC, batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)strideA;
    (void)B;
    (void)ldb;
    (void)strideB;
    (void)beta;
    (void)C;
    (void)ldc;
    (void)strideC;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 2);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasHgemmStridedBatched_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const uint16_t *alpha,
                 const uint16_t *A, int64_t lda, long long int strideA, const uint16_t *B, int64_t ldb,
                 long long int strideB, const uint16_t *beta, uint16_t *C, int64_t ldc, long long int strideC,
                 int64_t batchCount),
                (handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc,
                 strideC, batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)strideA;
    (void)B;
    (void)ldb;
    (void)strideB;
    (void)beta;
    (void)C;
    (void)ldc;
    (void)strideC;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 2);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasHgemm_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const uint16_t *alpha,
                 const uint16_t *A, int64_t lda, const uint16_t *B, int64_t ldb, const uint16_t *beta,
                 uint16_t *C, int64_t ldc),
                (handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)B;
    (void)ldb;
    (void)beta;
    (void)C;
    (void)ldc;
    if (m < 0 || n < 0 || k < 0)
        return 7;
    record_cublas_gemm(m, n, k, 1, 2);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemmBatched,
                (void *handle, int transa, int transb, int m, int n, int k, const float *alpha,
                 const float *const Aarray[], int lda, const float *const Barray[], int ldb,
                 const float *beta, float *const Carray[], int ldc, int batchCount),
                (handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc,
                 batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)Aarray;
    (void)lda;
    (void)Barray;
    (void)ldb;
    (void)beta;
    (void)Carray;
    (void)ldc;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 0);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemmBatched_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const float *alpha,
                 const float *const Aarray[], int64_t lda, const float *const Barray[], int64_t ldb,
                 const float *beta, float *const Carray[], int64_t ldc, int64_t batchCount),
                (handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc,
                 batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)Aarray;
    (void)lda;
    (void)Barray;
    (void)ldb;
    (void)beta;
    (void)Carray;
    (void)ldc;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 0);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemmStridedBatched_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const float *alpha,
                 const float *A, int64_t lda, long long int strideA, const float *B, int64_t ldb,
                 long long int strideB, const float *beta, float *C, int64_t ldc, long long int strideC,
                 int64_t batchCount),
                (handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc,
                 strideC, batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)strideA;
    (void)B;
    (void)ldb;
    (void)strideB;
    (void)beta;
    (void)C;
    (void)ldc;
    (void)strideC;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 0);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemm_v2_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const float *alpha,
                 const float *A, int64_t lda, const float *B, int64_t ldb, const float *beta, float *C,
                 int64_t ldc),
                (handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)B;
    (void)ldb;
    (void)beta;
    (void)C;
    (void)ldc;
    if (m < 0 || n < 0 || k < 0)
        return 7;
    record_cublas_gemm(m, n, k, 1, 0);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasDgemmBatched,
                (void *handle, int transa, int transb, int m, int n, int k, const double *alpha,
                 const double *const Aarray[], int lda, const double *const Barray[], int ldb,
                 const double *beta, double *const Carray[], int ldc, int batchCount),
                (handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc,
                 batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)Aarray;
    (void)lda;
    (void)Barray;
    (void)ldb;
    (void)beta;
    (void)Carray;
    (void)ldc;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 1);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasDgemmBatched_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const double *alpha,
                 const double *const Aarray[], int64_t lda, const double *const Barray[], int64_t ldb,
                 const double *beta, double *const Carray[], int64_t ldc, int64_t batchCount),
                (handle, transa, transb, m, n, k, alpha, Aarray, lda, Barray, ldb, beta, Carray, ldc,
                 batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)Aarray;
    (void)lda;
    (void)Barray;
    (void)ldb;
    (void)beta;
    (void)Carray;
    (void)ldc;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 1);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasDgemmStridedBatched,
                (void *handle, int transa, int transb, int m, int n, int k, const double *alpha,
                 const double *A, int lda, long long int strideA, const double *B, int ldb,
                 long long int strideB, const double *beta, double *C, int ldc, long long int strideC,
                 int batchCount),
                (handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc,
                 strideC, batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)strideA;
    (void)B;
    (void)ldb;
    (void)strideB;
    (void)beta;
    (void)C;
    (void)ldc;
    (void)strideC;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 1);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasDgemmStridedBatched_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const double *alpha,
                 const double *A, int64_t lda, long long int strideA, const double *B, int64_t ldb,
                 long long int strideB, const double *beta, double *C, int64_t ldc, long long int strideC,
                 int64_t batchCount),
                (handle, transa, transb, m, n, k, alpha, A, lda, strideA, B, ldb, strideB, beta, C, ldc,
                 strideC, batchCount)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)strideA;
    (void)B;
    (void)ldb;
    (void)strideB;
    (void)beta;
    (void)C;
    (void)ldc;
    (void)strideC;
    (void)batchCount;
    if (m < 0 || n < 0 || k < 0 || batchCount < 0)
        return 7;
    record_cublas_gemm(m, n, k, batchCount, 1);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasDgemm_v2_64,
                (void *handle, int transa, int transb, int64_t m, int64_t n, int64_t k, const double *alpha,
                 const double *A, int64_t lda, const double *B, int64_t ldb, const double *beta, double *C,
                 int64_t ldc),
                (handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)) {
    (void)handle;
    (void)transa;
    (void)transb;
    (void)m;
    (void)n;
    (void)k;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)B;
    (void)ldb;
    (void)beta;
    (void)C;
    (void)ldc;
    if (m < 0 || n < 0 || k < 0)
        return 7;
    record_cublas_gemm(m, n, k, 1, 1);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemv_v2,
                (void *handle, int trans, int m, int n, const float *alpha, const float *A, int lda,
                 const float *x, int incx, const float *beta, float *y, int incy),
                (handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy)) {
    (void)handle;
    (void)trans;
    (void)m;
    (void)n;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)x;
    (void)incx;
    (void)beta;
    (void)y;
    (void)incy;
    if (m < 0 || n < 0 || !incx || !incy)
        return 7;
    record_cublas_gemm(m, 1, n, 1, 0);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSgemv_v2_64,
                (void *handle, int trans, int64_t m, int64_t n, const float *alpha, const float *A,
                 int64_t lda, const float *x, int64_t incx, const float *beta, float *y, int64_t incy),
                (handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy)) {
    (void)handle;
    (void)trans;
    (void)m;
    (void)n;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)x;
    (void)incx;
    (void)beta;
    (void)y;
    (void)incy;
    if (m < 0 || n < 0 || !incx || !incy)
        return 7;
    record_cublas_gemm(m, 1, n, 1, 0);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasDgemv_v2,
                (void *handle, int trans, int m, int n, const double *alpha, const double *A, int lda,
                 const double *x, int incx, const double *beta, double *y, int incy),
                (handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy)) {
    (void)handle;
    (void)trans;
    (void)m;
    (void)n;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)x;
    (void)incx;
    (void)beta;
    (void)y;
    (void)incy;
    if (m < 0 || n < 0 || !incx || !incy)
        return 7;
    record_cublas_gemm(m, 1, n, 1, 1);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasDgemv_v2_64,
                (void *handle, int trans, int64_t m, int64_t n, const double *alpha, const double *A,
                 int64_t lda, const double *x, int64_t incx, const double *beta, double *y, int64_t incy),
                (handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy)) {
    (void)handle;
    (void)trans;
    (void)m;
    (void)n;
    (void)alpha;
    (void)A;
    (void)lda;
    (void)x;
    (void)incx;
    (void)beta;
    (void)y;
    (void)incy;
    if (m < 0 || n < 0 || !incx || !incy)
        return 7;
    record_cublas_gemm(m, 1, n, 1, 1);
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasGetStream_v2, (void *handle, void **streamId), (handle, streamId)) {
    MetaBlasHandle state;
    if (!streamId || blas_snapshot(handle, &state)) return 7;
    *streamId = state.stream;
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasGetVersion_v2, (void *handle, int *version), (handle, version)) {
    (void)handle;
    if (!version)
        return 7;
    *version = 120900;
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasGetProperty, (int type, int *value), (type, value)) {
    if (!value || type < 0 || type > 2)
        return 7;
    const int version[3] = {12, 9, 0};
    *value = version[type];
    return 0;
}

METAOPS_LIBRARY(cublasStatus_t, cublasSetAtomicsMode, (void *handle, int mode), (handle, mode)) {
    return mode < 0 || mode > 1 ? 7 : blas_mode(handle, &mode, 2, 1);
}

METAOPS_LIBRARY(cublasStatus_t, cublasGetAtomicsMode, (void *handle, int *mode), (handle, mode)) {
    return blas_mode(handle, mode, 2, 0);
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatrixLayoutGetAttribute,
                (void *matLayout, int attr, void *buf, size_t sizeInBytes, size_t *sizeWritten),
                (matLayout, attr, buf, sizeInBytes, sizeWritten)) {
    (void)matLayout;
    (void)attr;
    (void)buf;
    (void)sizeInBytes;
    (void)sizeWritten;
    return 15; /* No virtual descriptor/algorithm contract for this entry. */
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulDescGetAttribute,
                (void *matmulDesc, int attr, void *buf, size_t sizeInBytes, size_t *sizeWritten),
                (matmulDesc, attr, buf, sizeInBytes, sizeWritten)) {
    (void)matmulDesc;
    (void)attr;
    (void)buf;
    (void)sizeInBytes;
    (void)sizeWritten;
    return 15; /* No virtual descriptor/algorithm contract for this entry. */
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulPreferenceGetAttribute,
                (void *pref, int attr, void *buf, size_t sizeInBytes, size_t *sizeWritten),
                (pref, attr, buf, sizeInBytes, sizeWritten)) {
    (void)pref;
    (void)attr;
    (void)buf;
    (void)sizeInBytes;
    (void)sizeWritten;
    return 15; /* No virtual descriptor/algorithm contract for this entry. */
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulAlgoGetIds,
                (void *lightHandle, int computeType, int scaleType, int Atype, int Btype, int Ctype,
                 int Dtype, int requestedAlgoCount, int algoIdsArray[], int *returnAlgoCount),
                (vendor_lt_handle(lightHandle), computeType, scaleType, Atype, Btype, Ctype, Dtype,
                 requestedAlgoCount, algoIdsArray, returnAlgoCount)) {
    (void)lightHandle;
    (void)computeType;
    (void)scaleType;
    (void)Atype;
    (void)Btype;
    (void)Ctype;
    (void)Dtype;
    (void)requestedAlgoCount;
    (void)algoIdsArray;
    (void)returnAlgoCount;
    return 15; /* No virtual descriptor/algorithm contract for this entry. */
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulAlgoInit,
                (void *lightHandle, int computeType, int scaleType, int Atype, int Btype, int Ctype,
                 int Dtype, int algoId, void *algo),
                (vendor_lt_handle(lightHandle), computeType, scaleType, Atype, Btype, Ctype, Dtype, algoId,
                 algo)) {
    (void)lightHandle;
    (void)computeType;
    (void)scaleType;
    (void)Atype;
    (void)Btype;
    (void)Ctype;
    (void)Dtype;
    (void)algoId;
    (void)algo;
    return 15; /* No virtual descriptor/algorithm contract for this entry. */
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulAlgoCheck,
                (void *lightHandle, void *operationDesc, void *Adesc, void *Bdesc, void *Cdesc, void *Ddesc,
                 const void *algo, void *result),
                (vendor_lt_handle(lightHandle), operationDesc, Adesc, Bdesc, Cdesc, Ddesc, algo, result)) {
    (void)lightHandle;
    (void)operationDesc;
    (void)Adesc;
    (void)Bdesc;
    (void)Cdesc;
    (void)Ddesc;
    (void)algo;
    (void)result;
    return 15; /* No virtual descriptor/algorithm contract for this entry. */
}

METAOPS_LIBRARY(cublasStatus_t, cublasLtMatmulAlgoCapGetAttribute,
                (const void *algo, int attr, void *buf, size_t sizeInBytes, size_t *sizeWritten),
                (algo, attr, buf, sizeInBytes, sizeWritten)) {
    (void)algo;
    (void)attr;
    (void)buf;
    (void)sizeInBytes;
    (void)sizeWritten;
    return 15; /* No virtual descriptor/algorithm contract for this entry. */
}
