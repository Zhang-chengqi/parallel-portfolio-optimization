#ifndef CUBLAS_WRAPPERS_H
#define CUBLAS_WRAPPERS_H

#include <cublas_v2.h>
#include "cuda_config.h"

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

#endif /* CUBLAS_WRAPPERS_H */