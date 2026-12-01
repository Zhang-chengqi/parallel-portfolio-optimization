/**
 *  cuosqp_1 - CUDA vector primitives implementation
 *
 *  Low-level device vector operations. All operate on raw device pointers.
 *  Uses CUDA kernels/Thrust for norms, dot products, and element-wise ops.
 *  This also avoids cuBLAS alignment restrictions on offset vector views.
 *
 *  Key improvement over cuOSQP: cuda_vec_add_scaled and cuda_vec_add_scaled3
 *  are implemented as single fused kernels (one pass, no temporaries),
 *  instead of multiple cublasTaxpy calls.
 */
#include "cuda_vec.h"
#include "../cuda_config.h"
#include "../cuda_utils.h"
#include "../memory.h"
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define THREADS_PER_BLOCK 256
#define REDUCE_BLOCKS 256

static __device__ __forceinline__ c_float abs_value_dev(c_float x) {
    return x < 0 ? -x : x;
}

/* NaN-propagating max: fmaxf-style semantics (fmaxf(NaN, y) == y) silently
 * drop NaNs, which made norm_inf report 0 over NaN vectors and let PCG
 * "converge" on a NaN solution. */
static __device__ __forceinline__ c_float max_value_dev(c_float a, c_float b) {
    return (a != a) ? a : ((b != b) ? b : (a > b ? a : b));
}

static __device__ __forceinline__ c_float load_scalar(const c_float *base,
                                                       c_int index) {
    c_float value;
    const volatile unsigned char *src =
        reinterpret_cast<const unsigned char *>(base)
        + static_cast<size_t>(index) * sizeof(c_float);
    volatile unsigned char *dst = reinterpret_cast<unsigned char *>(&value);
    #pragma unroll
    for (size_t k = 0; k < sizeof(c_float); ++k) dst[k] = src[k];
    return value;
}

static __device__ __forceinline__ void store_scalar(c_float *base,
                                                     c_int index,
                                                     c_float value) {
    volatile unsigned char *dst =
        reinterpret_cast<unsigned char *>(base)
        + static_cast<size_t>(index) * sizeof(c_float);
    const volatile unsigned char *src =
        reinterpret_cast<const unsigned char *>(&value);
    #pragma unroll
    for (size_t k = 0; k < sizeof(c_float); ++k) dst[k] = src[k];
}

static bool is_aligned16(const void *ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 0xF) == 0;
}

__global__ void byte_copy_kernel(unsigned char *dst,
                                 const unsigned char *src,
                                 size_t bytes) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    volatile unsigned char *vdst = dst;
    const volatile unsigned char *vsrc = src;
    for (; i < bytes; i += stride) vdst[i] = vsrc[i];
}

static void copy_device_bytes(void *dst, const void *src, size_t bytes) {
    if (bytes == 0) return;
    int bs = THREADS_PER_BLOCK;
    int nb = (int)((bytes + bs - 1) / bs);
    byte_copy_kernel<<<nb, bs>>>(
        reinterpret_cast<unsigned char *>(dst),
        reinterpret_cast<const unsigned char *>(src),
        bytes);
    CUOSQP_CHECK(cudaGetLastError());
}

__global__ void reduce_norm_inf_partial_kernel(const c_float *x,
                                                c_float *partials,
                                                c_int n) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    c_int tid = threadIdx.x;
    c_float local = 0.0f;
    for (c_int i = blockIdx.x * blockDim.x + tid;
         i < n;
         i += blockDim.x * gridDim.x) {
        local = max_value_dev(local, abs_value_dev(x[i]));
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] = max_value_dev(sh[tid], sh[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sh[0];
}

__global__ void reduce_sum_partial_kernel(const c_float *x,
                                          c_float *partials,
                                          c_int n) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    c_int tid = threadIdx.x;
    c_float local = 0.0f;
    for (c_int i = blockIdx.x * blockDim.x + tid;
         i < n;
         i += blockDim.x * gridDim.x) {
        local += x[i];
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sh[0];
}

__global__ void reduce_norm_1_partial_kernel(const c_float *x,
                                              c_float *partials,
                                              c_int n) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    c_int tid = threadIdx.x;
    c_float local = 0.0f;
    for (c_int i = blockIdx.x * blockDim.x + tid;
         i < n;
         i += blockDim.x * gridDim.x) {
        local += abs_value_dev(x[i]);
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sh[0];
}

__global__ void reduce_dot_partial_kernel(const c_float *a,
                                          const c_float *b,
                                          c_float *partials,
                                          c_int n) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    c_int tid = threadIdx.x;
    c_float local = 0.0f;
    for (c_int i = blockIdx.x * blockDim.x + tid;
         i < n;
         i += blockDim.x * gridDim.x) {
        local += a[i] * b[i];
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sh[0];
}

__global__ void reduce_sum_final_kernel(const c_float *partials,
                                        c_int count,
                                        c_float *out) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    c_int tid = threadIdx.x;
    c_float local = 0.0f;
    for (c_int i = tid; i < count; i += blockDim.x) local += partials[i];
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[0] = sh[0];
}

__global__ void reduce_max_final_kernel(const c_float *partials,
                                        c_int count,
                                        c_float *out) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    c_int tid = threadIdx.x;
    c_float local = 0.0f;
    for (c_int i = tid; i < count; i += blockDim.x) {
        local = max_value_dev(local, partials[i]);
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] = max_value_dev(sh[tid], sh[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) out[0] = sh[0];
}

static int reduction_blocks(c_int n) {
    int blocks = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    if (blocks < 1) blocks = 1;
    if (blocks > REDUCE_BLOCKS) blocks = REDUCE_BLOCKS;
    return blocks;
}

static void reduce_device(const c_float *d_x,
                          const c_float *d_y,
                          c_int n,
                          int mode,
                          c_float *h_res) {
    int blocks = reduction_blocks(n);
    // Solver-owned vectors are already aligned; only copy unaligned views.
    const c_float *d_x_aligned = d_x;
    const c_float *d_y_aligned = d_y;
    c_float *d_x_copy = nullptr;
    c_float *d_y_copy = nullptr;
    if (!is_aligned16(d_x)) {
        d_x_copy = (c_float*)gpu_alloc(n * sizeof(c_float));
        copy_device_bytes(d_x_copy, d_x, n * sizeof(c_float));
        d_x_aligned = d_x_copy;
    }
    if (d_y && !is_aligned16(d_y)) {
        d_y_copy = (c_float*)gpu_alloc(n * sizeof(c_float));
        copy_device_bytes(d_y_copy, d_y, n * sizeof(c_float));
        d_y_aligned = d_y_copy;
    }
    c_float *d_partials = (c_float*)gpu_alloc(blocks * sizeof(c_float));
    c_float *d_out = (c_float*)gpu_alloc(sizeof(c_float));
    if (mode == 0) {
        reduce_norm_inf_partial_kernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_x_aligned, d_partials, n);
        CUOSQP_CHECK(cudaGetLastError());
        reduce_max_final_kernel<<<1, THREADS_PER_BLOCK>>>(
            d_partials, blocks, d_out);
    } else if (mode == 1) {
        reduce_norm_1_partial_kernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_x_aligned, d_partials, n);
        CUOSQP_CHECK(cudaGetLastError());
        reduce_sum_final_kernel<<<1, THREADS_PER_BLOCK>>>(
            d_partials, blocks, d_out);
    } else if (mode == 2) {
        reduce_sum_partial_kernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_x_aligned, d_partials, n);
        CUOSQP_CHECK(cudaGetLastError());
        reduce_sum_final_kernel<<<1, THREADS_PER_BLOCK>>>(
            d_partials, blocks, d_out);
    } else {
        reduce_dot_partial_kernel<<<blocks, THREADS_PER_BLOCK>>>(
            d_x_aligned, d_y_aligned, d_partials, n);
        CUOSQP_CHECK(cudaGetLastError());
        reduce_sum_final_kernel<<<1, THREADS_PER_BLOCK>>>(
            d_partials, blocks, d_out);
    }
    CUOSQP_CHECK(cudaGetLastError());
    CUOSQP_CHECK(cudaMemcpy(h_res, d_out, sizeof(c_float),
                            cudaMemcpyDeviceToHost));
    if (d_x_copy) gpu_free(d_x_copy);
    if (d_y_copy) gpu_free(d_y_copy);
    gpu_free(d_partials);
    gpu_free(d_out);
}

/* ════════════════════════════════════════════════════════════
 *  Memory copy
 * ════════════════════════════════════════════════════════════ */

void cuda_vec_copy_d2d(c_float *dst, const c_float *src, c_int n) {
    if (n > 0) CUOSQP_CHECK(cudaMemcpy(dst, src, n * sizeof(c_float), cudaMemcpyDeviceToDevice));
}
void cuda_vec_copy_h2d(c_float *dst, const c_float *src, c_int n) {
    if (n > 0) CUOSQP_CHECK(cudaMemcpy(dst, src, n * sizeof(c_float), cudaMemcpyHostToDevice));
}
void cuda_vec_copy_d2h(c_float *dst, const c_float *src, c_int n) {
    if (n > 0) CUOSQP_CHECK(cudaMemcpy(dst, src, n * sizeof(c_float), cudaMemcpyDeviceToHost));
}
void cuda_vec_int_copy_d2d(c_int *dst, const c_int *src, c_int n) {
    if (n > 0) CUOSQP_CHECK(cudaMemcpy(dst, src, n * sizeof(c_int), cudaMemcpyDeviceToDevice));
}
void cuda_vec_int_copy_h2d(c_int *dst, const c_int *src, c_int n) {
    if (n > 0) CUOSQP_CHECK(cudaMemcpy(dst, src, n * sizeof(c_int), cudaMemcpyHostToDevice));
}
void cuda_vec_int_copy_d2h(c_int *dst, const c_int *src, c_int n) {
    if (n > 0) CUOSQP_CHECK(cudaMemcpy(dst, src, n * sizeof(c_int), cudaMemcpyDeviceToHost));
}

/* ════════════════════════════════════════════════════════════
 *  Set / multiply scalar
 * ════════════════════════════════════════════════════════════ */

__global__ void set_sc_kernel(c_float *x, c_float sc, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_scalar(x, i, sc);
}

void cuda_vec_set_sc(c_float *d_x, c_float sc, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK;
    int nb = (n + bs - 1) / bs;
    set_sc_kernel<<<nb, bs>>>(d_x, sc, n);
    CUOSQP_CHECK(cudaGetLastError());
}

__global__ void mult_sc_kernel(c_float *x, c_float sc, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_scalar(x, i, load_scalar(x, i) * sc);
}

void cuda_vec_mult_sc(c_float *d_x, c_float sc, c_int n) {
    if (n <= 0 || sc == 1.0f) return;
    int bs = THREADS_PER_BLOCK;
    int nb = (n + bs - 1) / bs;
    c_float *out = d_x;
    c_float *tmp = nullptr;
    if (!is_aligned16(d_x)) {
        tmp = (c_float*)gpu_alloc(n * sizeof(c_float));
        out = tmp;
    }
    mult_sc_kernel<<<nb, bs>>>(out, sc, n);
    CUOSQP_CHECK(cudaGetLastError());
    if (tmp) {
        copy_device_bytes(d_x, tmp, n * sizeof(c_float));
        gpu_free(tmp);
    }
}

/* ════════════════════════════════════════════════════════════
 *  Fused add: x = sca*a + scb*b (single kernel — cuosqp_1 improvement)
 * ════════════════════════════════════════════════════════════ */

__global__ void add_scaled_kernel(c_float *x, const c_float *a, const c_float *b,
                                    c_float sca, c_float scb, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c_float av = load_scalar(a, i);
        c_float bv = load_scalar(b, i);
        /* Handle aliasing: if x == a and sca == 1, use in-place update */
        if (x == a && sca == 1.0f) {
            store_scalar(x, i, av + scb * bv);
        } else {
            store_scalar(x, i, sca * av + scb * bv);
        }
    }
}

void cuda_vec_add_scaled(c_float *d_x, const c_float *d_a, const c_float *d_b,
                          c_float sca, c_float scb, c_int n) {
    if (n <= 0) return;
    /* Handle special case: scb == 0 (just scale a) */
    if (scb == 0.0f && d_x == d_a && sca == 1.0f) return;
    if (getenv("CUOSQP_DEBUG_ALIGN")) {
        uintptr_t px = (uintptr_t)d_x;
        uintptr_t pa = (uintptr_t)d_a;
        uintptr_t pb = (uintptr_t)d_b;
        fprintf(stderr,
                "[add_scaled] n=%d x=0x%llx(%llu) "
                "a=0x%llx(%llu) b=0x%llx(%llu)\n",
                (int)n,
                (unsigned long long)px, (unsigned long long)(px % 16),
                (unsigned long long)pa, (unsigned long long)(pa % 16),
                (unsigned long long)pb, (unsigned long long)(pb % 16));
    }
    int bs = THREADS_PER_BLOCK;
    int nb = (n + bs - 1) / bs;
    c_float *out = d_x;
    c_float *tmp = nullptr;
    if (!is_aligned16(d_x)) {
        tmp = (c_float*)gpu_alloc(n * sizeof(c_float));
        out = tmp;
    }
    add_scaled_kernel<<<nb, bs>>>(out, d_a, d_b, sca, scb, n);
    CUOSQP_CHECK(cudaGetLastError());
    if (tmp) {
        copy_device_bytes(d_x, tmp, n * sizeof(c_float));
        gpu_free(tmp);
    }
}

/* ════════════════════════════════════════════════════════════
 *  Fused add3: x = sca*a + scb*b + scc*c (single kernel)
 * ════════════════════════════════════════════════════════════ */

__global__ void add_scaled3_kernel(c_float *x, const c_float *a, const c_float *b,
                                     const c_float *c, c_float sca, c_float scb, c_float scc,
                                     c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c_float av = load_scalar(a, i);
        c_float bv = load_scalar(b, i);
        c_float cv = load_scalar(c, i);
        if (x == a && sca == 1.0f) {
            store_scalar(x, i, av + scb * bv + scc * cv);
        } else {
            store_scalar(x, i, sca * av + scb * bv + scc * cv);
        }
    }
}

void cuda_vec_add_scaled3(c_float *d_x, const c_float *d_a, const c_float *d_b,
                           const c_float *d_c, c_float sca, c_float scb, c_float scc,
                           c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK;
    int nb = (n + bs - 1) / bs;
    c_float *out = d_x;
    c_float *tmp = nullptr;
    if (!is_aligned16(d_x)) {
        tmp = (c_float*)gpu_alloc(n * sizeof(c_float));
        out = tmp;
    }
    add_scaled3_kernel<<<nb, bs>>>(out, d_a, d_b, d_c, sca, scb, scc, n);
    CUOSQP_CHECK(cudaGetLastError());
    if (tmp) {
        copy_device_bytes(d_x, tmp, n * sizeof(c_float));
        gpu_free(tmp);
    }
}

/* ════════════════════════════════════════════════════════════
 *  Element-wise ops
 * ════════════════════════════════════════════════════════════ */

__global__ void ew_prod_kernel(c_float *x, const c_float *a, const c_float *b, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_scalar(x, i, load_scalar(a, i) * load_scalar(b, i));
}
void cuda_vec_ew_prod(c_float *d_x, const c_float *d_a, const c_float *d_b, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    c_float *out = d_x;
    c_float *tmp = nullptr;
    if (!is_aligned16(d_x)) {
        tmp = (c_float*)gpu_alloc(n * sizeof(c_float));
        out = tmp;
    }
    ew_prod_kernel<<<nb, bs>>>(out, d_a, d_b, n);
    CUOSQP_CHECK(cudaGetLastError());
    if (tmp) {
        copy_device_bytes(d_x, tmp, n * sizeof(c_float));
        gpu_free(tmp);
    }
}

__global__ void recip_kernel(c_float *x, const c_float *a, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 1.0f / a[i];
}
void cuda_vec_reciprocal(c_float *d_x, const c_float *d_a, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    recip_kernel<<<nb, bs>>>(d_x, d_a, n);
    CUOSQP_CHECK(cudaGetLastError());
}

__global__ void sqrt_kernel(c_float *x, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = sqrtf(x[i]);
}
void cuda_vec_sqrt(c_float *d_x, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    sqrt_kernel<<<nb, bs>>>(d_x, n);
    CUOSQP_CHECK(cudaGetLastError());
}

__global__ void max_kernel(c_float *x, const c_float *a, const c_float *b, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fmaxf(a[i], b[i]);
}
void cuda_vec_max(c_float *d_x, const c_float *d_a, const c_float *d_b, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    max_kernel<<<nb, bs>>>(d_x, d_a, d_b, n);
    CUOSQP_CHECK(cudaGetLastError());
}

__global__ void min_kernel(c_float *x, const c_float *a, const c_float *b, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fminf(a[i], b[i]);
}
void cuda_vec_min(c_float *d_x, const c_float *d_a, const c_float *d_b, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    min_kernel<<<nb, bs>>>(d_x, d_a, d_b, n);
    CUOSQP_CHECK(cudaGetLastError());
}

/* ════════════════════════════════════════════════════════════
 *  Norms and reductions (custom CUDA kernels)
 * ════════════════════════════════════════════════════════════ */

void cuda_vec_norm_inf(const c_float *d_x, c_int n, c_float *h_res) {
    if (n <= 0) { *h_res = 0.0f; return; }
    reduce_device(d_x, nullptr, n, 0, h_res);
}

void cuda_vec_norm_1(const c_float *d_x, c_int n, c_float *h_res) {
    if (n <= 0) { *h_res = 0.0f; return; }
    reduce_device(d_x, nullptr, n, 1, h_res);
}

__global__ void scaled_kernel(c_float *out, const c_float *S, const c_float *v, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = abs_value_dev(S[i] * v[i]);
}

void cuda_vec_scaled_norm_inf(const c_float *d_S, const c_float *d_v, c_int n, c_float *h_res) {
    if (n <= 0) { *h_res = 0.0f; return; }
    /* Allocate temp, compute |S .* v|, then inf-norm */
    cuda_float *d_tmp = (cuda_float*)gpu_alloc(n * sizeof(cuda_float));
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    scaled_kernel<<<nb, bs>>>(d_tmp, d_S, d_v, n);
    CUOSQP_CHECK(cudaGetLastError());
    cuda_vec_norm_inf(d_tmp, n, h_res);
    gpu_free(d_tmp);
}

__global__ void diff_kernel(c_float *out, const c_float *a, const c_float *b, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = abs_value_dev(a[i] - b[i]);
}

void cuda_vec_diff_norm_inf(const c_float *d_a, const c_float *d_b, c_int n, c_float *h_res) {
    if (n <= 0) { *h_res = 0.0f; return; }
    cuda_float *d_tmp = (cuda_float*)gpu_alloc(n * sizeof(cuda_float));
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    diff_kernel<<<nb, bs>>>(d_tmp, d_a, d_b, n);
    CUOSQP_CHECK(cudaGetLastError());
    cuda_vec_norm_inf(d_tmp, n, h_res);
    gpu_free(d_tmp);
}

/* ════════════════════════════════════════════════════════════
 *  Reductions (custom CUDA kernels)
 * ════════════════════════════════════════════════════════════ */

void cuda_vec_sum(const c_float *d_x, c_int n, c_float *h_res) {
    if (n <= 0) { *h_res = 0.0f; return; }
    reduce_device(d_x, nullptr, n, 2, h_res);
}

void cuda_vec_mean(const c_float *d_x, c_int n, c_float *h_res) {
    if (n <= 0) { *h_res = 0.0f; return; }
    cuda_float s;
    cuda_vec_sum(d_x, n, &s);
    *h_res = s / n;
}

/* Dot product with optional sign: sign=1 uses max(b,0), sign=-1 uses min(b,0), else normal */
__global__ void signed_prod_kernel(c_float *out, const c_float *a, const c_float *b,
                                     c_int sign, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c_float bv = b[i];
        if (sign == 1)       bv = bv > 0.0f ? bv : 0.0f;
        else if (sign == -1) bv = bv < 0.0f ? bv : 0.0f;
        out[i] = a[i] * bv;
    }
}

void cuda_vec_prod(const c_float *d_a, const c_float *d_b, c_int n, c_float *h_res) {
    if (n <= 0) { *h_res = 0.0f; return; }
    reduce_device(d_a, d_b, n, 3, h_res);
}

void cuda_vec_prod_signed(const c_float *d_a, const c_float *d_b, c_int sign,
                           c_int n, c_float *h_res) {
    if (n <= 0) { *h_res = 0.0f; return; }
    if (sign != 1 && sign != -1) {
        cuda_vec_prod(d_a, d_b, n, h_res);
        return;
    }
    /* Compute temp = a * sign(b), then sum temp */
    c_float *d_tmp = (c_float*)gpu_alloc(n * sizeof(c_float));
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    signed_prod_kernel<<<nb, bs>>>(d_tmp, d_a, d_b, sign, n);
    CUOSQP_CHECK(cudaGetLastError());
    cuda_vec_sum(d_tmp, n, h_res);
    gpu_free(d_tmp);
}

/* ════════════════════════════════════════════════════════════
 *  Comparison: all_leq
 * ════════════════════════════════════════════════════════════ */

__global__ void leq_reduce_kernel(const c_float *l, const c_float *u, c_int *flag, c_int n) {
    extern __shared__ c_int s[];
    c_int tid = threadIdx.x;
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    c_int local = 1;
    if (i < n) {
        if (l[i] > u[i]) local = 0;
    }
    s[tid] = local;
    __syncthreads();
    for (c_int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) s[tid] = s[tid] && s[tid + off];
        __syncthreads();
    }
    if (tid == 0) atomicAnd(flag, s[0]);
}

void cuda_vec_leq(const c_float *d_l, const c_float *d_u, c_int n, c_int *h_res) {
    if (n <= 0) { *h_res = 1; return; }
    c_int *d_flag = (c_int*)gpu_alloc(sizeof(c_int));
    c_int one = 1;
    CUOSQP_CHECK(cudaMemcpy(d_flag, &one, sizeof(c_int), cudaMemcpyHostToDevice));
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    leq_reduce_kernel<<<nb, bs, bs * sizeof(c_int)>>>(d_l, d_u, d_flag, n);
    CUOSQP_CHECK(cudaGetLastError());
    CUOSQP_CHECK(cudaMemcpy(h_res, d_flag, sizeof(c_int), cudaMemcpyDeviceToHost));
    gpu_free(d_flag);
}

/* ════════════════════════════════════════════════════════════
 *  Bounding: x = min(max(z, l), u)
 * ════════════════════════════════════════════════════════════ */

__global__ void bound_kernel(c_float *x, const c_float *z, const c_float *l,
                              const c_float *u, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fminf(fmaxf(z[i], l[i]), u[i]);
}

void cuda_vec_bound(c_float *d_x, const c_float *d_z, const c_float *d_l,
                    const c_float *d_u, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    bound_kernel<<<nb, bs>>>(d_x, d_z, d_l, d_u, n);
    CUOSQP_CHECK(cudaGetLastError());
}

/* ════════════════════════════════════════════════════════════
 *  Recession cone
 * ════════════════════════════════════════════════════════════ */

__global__ void polar_reccone_kernel(c_float *y, const c_float *l, const c_float *u,
                                       c_float infval, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (u[i] > infval) {
            if (l[i] < -infval) y[i] = 0.0f;
            else                y[i] = fminf(y[i], 0.0f);
        } else if (l[i] < -infval) {
            y[i] = fmaxf(y[i], 0.0f);
        }
    }
}

void cuda_vec_project_polar_reccone(c_float *d_y, const c_float *d_l, const c_float *d_u,
                                     c_float infval, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    polar_reccone_kernel<<<nb, bs>>>(d_y, d_l, d_u, infval, n);
    CUOSQP_CHECK(cudaGetLastError());
}

__global__ void in_reccone_kernel(const c_float *y, const c_float *l, const c_float *u,
                                    c_float infval, c_float tol, c_int *flag, c_int n) {
    extern __shared__ c_int s[];
    c_int tid = threadIdx.x;
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    c_int local = 1;
    if (i < n) {
        int ok = 1;
        if (u[i] < infval && y[i] > tol) ok = 0;
        if (l[i] > -infval && y[i] < -tol) ok = 0;
        local = ok;
    }
    s[tid] = local;
    __syncthreads();
    for (c_int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) s[tid] = s[tid] && s[tid + off];
        __syncthreads();
    }
    if (tid == 0) atomicAnd(flag, s[0]);
}

void cuda_vec_in_reccone(const c_float *d_y, const c_float *d_l, const c_float *d_u,
                          c_float infval, c_float tol, c_int n, c_int *h_res) {
    if (n <= 0) { *h_res = 1; return; }
    c_int *d_flag = (c_int*)gpu_alloc(sizeof(c_int));
    c_int one = 1;
    CUOSQP_CHECK(cudaMemcpy(d_flag, &one, sizeof(c_int), cudaMemcpyHostToDevice));
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    in_reccone_kernel<<<nb, bs, bs * sizeof(c_int)>>>(d_y, d_l, d_u, infval, tol, d_flag, n);
    CUOSQP_CHECK(cudaGetLastError());
    CUOSQP_CHECK(cudaMemcpy(h_res, d_flag, sizeof(c_int), cudaMemcpyDeviceToHost));
    gpu_free(d_flag);
}

/* ════════════════════════════════════════════════════════════
 *  Set scalar conditional
 * ════════════════════════════════════════════════════════════ */

__global__ void set_sc_cond_kernel(c_float *x, const c_int *test,
                                     c_float sc_neg, c_float sc_zero, c_float sc_pos,
                                     c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (test[i] == 0)      x[i] = sc_zero;
        else if (test[i] > 0)  x[i] = sc_pos;
        else                   x[i] = sc_neg;
    }
}

void cuda_vec_set_sc_cond(c_float *d_x, const c_int *d_test,
                           c_float sc_if_neg, c_float sc_if_zero, c_float sc_if_pos,
                           c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    set_sc_cond_kernel<<<nb, bs>>>(d_x, d_test, sc_if_neg, sc_if_zero, sc_if_pos, n);
    CUOSQP_CHECK(cudaGetLastError());
}

__global__ void set_sc_if_lt_kernel(c_float *x, const c_float *z, c_float testval,
                                      c_float newval, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (z[i] < testval) ? newval : z[i];
}

void cuda_vec_set_sc_if_lt(c_float *d_x, const c_float *d_z, c_float testval,
                            c_float newval, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    set_sc_if_lt_kernel<<<nb, bs>>>(d_x, d_z, testval, newval, n);
    CUOSQP_CHECK(cudaGetLastError());
}

__global__ void set_sc_if_gt_kernel(c_float *x, const c_float *z, c_float testval,
                                      c_float newval, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (z[i] > testval) ? newval : z[i];
}

void cuda_vec_set_sc_if_gt(c_float *d_x, const c_float *d_z, c_float testval,
                            c_float newval, c_int n) {
    if (n <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    set_sc_if_gt_kernel<<<nb, bs>>>(d_x, d_z, testval, newval, n);
    CUOSQP_CHECK(cudaGetLastError());
}

/* ════════════════════════════════════════════════════════════
 *  Bounds type (returns 1 if any value changed)
 * ════════════════════════════════════════════════════════════ */

__global__ void bounds_type_kernel(c_int *iseq, const c_float *l, const c_float *u,
                                     c_float infval, c_float tol, c_int *changed, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c_int old = iseq[i];
        c_int newv;
        if (l[i] < -infval && u[i] > infval)       newv = -1;
        else if (u[i] - l[i] < tol)                 newv = 1;
        else                                        newv = 0;
        if (newv != old) atomicOr(changed, 1);
        iseq[i] = newv;
    }
}

void cuda_vec_bounds_type(c_int *d_iseq, const c_float *d_l, const c_float *d_u,
                           c_float infval, c_float tol, c_int n, c_int *h_has_changed) {
    if (n <= 0) { *h_has_changed = 0; return; }
    c_int *d_changed = (c_int*)gpu_alloc(sizeof(c_int));
    c_int zero = 0;
    CUOSQP_CHECK(cudaMemcpy(d_changed, &zero, sizeof(c_int), cudaMemcpyHostToDevice));
    int bs = THREADS_PER_BLOCK, nb = (n + bs - 1) / bs;
    bounds_type_kernel<<<nb, bs>>>(d_iseq, d_l, d_u, infval, tol, d_changed, n);
    CUOSQP_CHECK(cudaGetLastError());
    CUOSQP_CHECK(cudaMemcpy(h_has_changed, d_changed, sizeof(c_int), cudaMemcpyDeviceToHost));
    gpu_free(d_changed);
}

/* ════════════════════════════════════════════════════════════
 *  Segmented sum (for preconditioner)
 * ════════════════════════════════════════════════════════════ */

__global__ void segmented_sum_kernel(c_float *res, const c_float *val,
                                       const c_int *keys, c_int nnz) {
    c_int idx = threadIdx.x + blockDim.x * blockIdx.x;
    c_int grid_size = blockDim.x * gridDim.x;
    for (c_int i = idx; i < nnz; i += grid_size) {
        atomicAdd(&res[keys[i]], val[i]);
    }
}

void cuda_vec_segmented_sum(const c_float *d_vals, const c_int *d_keys,
                             c_float *d_res, c_int num_segments, c_int num_elements) {
    if (num_segments > 0) {
        CUOSQP_CHECK(cudaMemset(d_res, 0, num_segments * sizeof(c_float)));
    }
    if (num_elements <= 0) return;
    int bs = THREADS_PER_BLOCK;
    int nb = (num_elements + bs - 1) / bs;
    segmented_sum_kernel<<<nb, bs>>>(d_res, d_vals, d_keys, num_elements);
    CUOSQP_CHECK(cudaGetLastError());
}

/* ════════════════════════════════════════════════════════════
 *  Gather
 * ════════════════════════════════════════════════════════════ */

__global__ void gather_kernel(c_float *out, const c_float *y, const c_int *idx, c_int nnz) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nnz) out[i] = y[idx[i]];
}

void cuda_vec_gather(c_int nnz, const c_float *d_y, c_float *d_xVal, const c_int *d_idx) {
    if (nnz <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (nnz + bs - 1) / bs;
    gather_kernel<<<nb, bs>>>(d_xVal, d_y, d_idx, nnz);
    CUOSQP_CHECK(cudaGetLastError());
}
