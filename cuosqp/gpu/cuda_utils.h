#ifndef GPU_CUDA_UTILS_H
#define GPU_CUDA_UTILS_H

#include <cuda_runtime.h>
#include <cusparse.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include "cuda_config.h"   /* cuda_float, DFLOAT — needed by the wrappers below */

#define CUOSQP_CHECK(err)                              \
    do {                                               \
        cudaError_t _e = (err);                        \
        if (_e != cudaSuccess) {                       \
            fprintf(stderr, "[CUDA ERROR] %s:%d %s\n", \
                    __FILE__, __LINE__,                 \
                    cudaGetErrorString(_e));            \
            abort();                                   \
        }                                              \
    } while(0)

#define CUBLAS_CHECK(err)                              \
    do {                                               \
        cublasStatus_t _e = (err);                     \
        if (_e != CUBLAS_STATUS_SUCCESS) {             \
            fprintf(stderr, "[cuBLAS ERROR] %s:%d %d\n",\
                    __FILE__, __LINE__, (int)_e);       \
            abort();                                   \
        }                                              \
    } while(0)

#define CUSPARSE_CHECK(err)                            \
    do {                                               \
        cusparseStatus_t _e = (err);                   \
        if (_e != CUSPARSE_STATUS_SUCCESS) {           \
            fprintf(stderr, "[cuSPARSE ERROR] %s:%d %d\n",\
                    __FILE__, __LINE__, (int)_e);       \
            abort();                                   \
        }                                              \
    } while(0)

typedef struct {
    cublasHandle_t   cublas;
    cusparseHandle_t cusparse;
    int              device_id;
} CudaContext;

#ifdef __cplusplus
extern "C" {
#endif

extern CudaContext g_cuda_ctx;

void cuda_context_create(CudaContext* ctx);
void cuda_context_destroy(CudaContext* ctx);

#ifdef __cplusplus
}
#endif

/* Precision-agnostic cuBLAS wrappers. cuda_float is float under DFLOAT and
 * double otherwise, so one call site compiles for both precisions. Use these
 * instead of the cublasS_ / cublasD_ primitives so the GPU path supports double. */
static inline cublasStatus_t
cublas_axpy(cublasHandle_t h, int n, const cuda_float* alpha,
            const cuda_float* x, int incx,
            cuda_float* y, int incy) {
#ifdef DFLOAT
    return cublasSaxpy(h, n, alpha, x, incx, y, incy);
#else
    return cublasDaxpy(h, n, alpha, x, incx, y, incy);
#endif
}
static inline cublasStatus_t
cublas_scal(cublasHandle_t h, int n, const cuda_float* alpha,
            cuda_float* x, int incx) {
#ifdef DFLOAT
    return cublasSscal(h, n, alpha, x, incx);
#else
    return cublasDscal(h, n, alpha, x, incx);
#endif
}
static inline cublasStatus_t
cublas_dot(cublasHandle_t h, int n, const cuda_float* x, int incx,
           const cuda_float* y, int incy, cuda_float* result) {
#ifdef DFLOAT
    return cublasSdot(h, n, x, incx, y, incy, result);
#else
    return cublasDdot(h, n, x, incx, y, incy, result);
#endif
}
static inline cublasStatus_t
cublas_nrm2(cublasHandle_t h, int n, const cuda_float* x, int incx,
            cuda_float* result) {
#ifdef DFLOAT
    return cublasSnrm2(h, n, x, incx, result);
#else
    return cublasDnrm2(h, n, x, incx, result);
#endif
}
static inline cublasStatus_t
cublas_iamax(cublasHandle_t h, int n, const cuda_float* x, int incx,
             int* result) {
#ifdef DFLOAT
    return cublasIsamax(h, n, x, incx, result);
#else
    return cublasIdamax(h, n, x, incx, result);
#endif
}
static inline cublasStatus_t
cublas_asum(cublasHandle_t h, int n, const cuda_float* x, int incx,
            cuda_float* result) {
#ifdef DFLOAT
    return cublasSasum(h, n, x, incx, result);
#else
    return cublasDasum(h, n, x, incx, result);
#endif
}

#endif
