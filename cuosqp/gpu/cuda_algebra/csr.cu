/**
 *  cuosqp_1 - CSR matrix CUDA implementation
 *
 *  CSR matrices stored entirely in GPU device memory.
 *  SpMV uses cuSPARSE generic API (CUDA 13+ compatible).
 */
#include "csr.h"
#include "../cuda_config.h"
#include "../cuda_utils.h"
#include "../memory.h"
#include "cuda_vec.h"
#include "glob_opts.h"
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cublas_v2.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#if defined(DLONG)
#define CUOSQP_CUSPARSE_INDEX_TYPE CUSPARSE_INDEX_64I
#else
#define CUOSQP_CUSPARSE_INDEX_TYPE CUSPARSE_INDEX_32I
#endif

/* ────────────────────────────────────────────────────────────
 *  Lifecycle
 * ──────────────────────────────────────────────────────────── */

csr* csr_alloc(c_int m, c_int n, c_int nnz) {
    csr *A = (csr*)c_calloc(1, sizeof(csr));
    if (!A) return NULL;
    A->m = m; A->n = n; A->nnz = nnz;
    A->row_ptr = NULL; A->row_ind = NULL; A->col_ind = NULL; A->val = NULL;
    A->spMatDescr = NULL; A->buffer = NULL; A->bufferSizeInBytes = 0;

    if (nnz > 0) {
        A->col_ind = (c_int*)gpu_alloc(nnz * sizeof(c_int));
        A->val     = (c_float*)gpu_alloc(nnz * sizeof(c_float));
        if (!A->col_ind || !A->val) { csr_free(A); return NULL; }
    }
    A->row_ptr = (c_int*)gpu_alloc((m + 1) * sizeof(c_int));
    if (!A->row_ptr) { csr_free(A); return NULL; }
    return A;
}

void csr_free(csr *A) {
    if (!A) return;
    if (A->row_ptr)    gpu_free(A->row_ptr);
    if (A->col_ind)    gpu_free(A->col_ind);
    if (A->row_ind)    gpu_free(A->row_ind);
    if (A->val)        gpu_free(A->val);
    if (A->spMatDescr) cusparseDestroySpMat(A->spMatDescr);
    if (A->buffer)     cudaFree(A->buffer);
    c_free(A);
}

/* Initialize cuSPARSE descriptor and allocate SpMV buffer.
 * Must be called after row_ptr/col_ind/val are uploaded. */
static void csr_init_cusparse(csr *A) {
    cuda_float one = 1.0f, zero = 0.0f;
    cusparseDnVecDescr_t vecX, vecY;

    if (A->spMatDescr) { cusparseDestroySpMat(A->spMatDescr); A->spMatDescr = NULL; }
    if (A->buffer)     { cudaFree(A->buffer); A->buffer = NULL; }

    CUSPARSE_CHECK(cusparseCreateCsr(
        &A->spMatDescr, A->m, A->n, A->nnz,
        A->row_ptr, A->col_ind, A->val,
        CUOSQP_CUSPARSE_INDEX_TYPE, CUOSQP_CUSPARSE_INDEX_TYPE,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_DATA_TYPE));

    /* Use dummy vectors for buffer size query (lengths must match A->n and A->m) */
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecX, A->n, A->val, CUDA_DATA_TYPE));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecY, A->m, A->val, CUDA_DATA_TYPE));

    CUSPARSE_CHECK(cusparseSpMV_bufferSize(g_cuda_ctx.cusparse,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &one, A->spMatDescr, vecX, &zero, vecY,
        CUDA_DATA_TYPE, CUSPARSE_SPMV_ALG_DEFAULT, &A->bufferSizeInBytes));

    if (A->bufferSizeInBytes > 0) {
        A->buffer = gpu_malloc(A->bufferSizeInBytes);
    }

    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
}

/* ────────────────────────────────────────────────────────────
 *  Initialization from host arrays
 * ──────────────────────────────────────────────────────────── */

csr* csr_init_from_host(c_int m, c_int n, c_int nnz,
                        const c_int *h_row_ptr,
                        const c_int *h_col_ind,
                        const c_int *h_row_ind,
                        const c_float *h_val) {
    csr *A = csr_alloc(m, n, nnz);
    if (!A) return NULL;

    if (h_row_ptr) {
        CUOSQP_CHECK(cudaMemcpy(A->row_ptr, h_row_ptr, (m + 1) * sizeof(c_int), cudaMemcpyHostToDevice));
    } else {
        CUOSQP_CHECK(cudaMemset(A->row_ptr, 0, (m + 1) * sizeof(c_int)));
    }

    if (nnz > 0) {
        if (h_col_ind) {
            CUOSQP_CHECK(cudaMemcpy(A->col_ind, h_col_ind, nnz * sizeof(c_int), cudaMemcpyHostToDevice));
        }
        if (h_val) {
            CUOSQP_CHECK(cudaMemcpy(A->val, h_val, nnz * sizeof(c_float), cudaMemcpyHostToDevice));
        } else {
            CUOSQP_CHECK(cudaMemset(A->val, 0, nnz * sizeof(c_float)));
        }
        if (h_row_ind) {
            A->row_ind = (c_int*)gpu_alloc(nnz * sizeof(c_int));
            if (!A->row_ind) { csr_free(A); return NULL; }
            CUOSQP_CHECK(cudaMemcpy(A->row_ind, h_row_ind, nnz * sizeof(c_int), cudaMemcpyHostToDevice));
        }
    }

    csr_init_cusparse(A);
    return A;
}

/* ────────────────────────────────────────────────────────────
 *  CSR from CSC (regular matrix, e.g. A)
 * ──────────────────────────────────────────────────────────── */

csr* csr_from_csc(c_int m, c_int n,
                  const c_int *csc_col_ptr,
                  const c_int *csc_row_idx,
                  const c_float *csc_val,
                  c_int csc_nnz) {
    /* Build CSR on host then upload.
     * CSR row_ptr = CSC col_ptr (with length m+1, but CSC col_ptr is size n+1).
     * We need to invert: for each (row_idx[k], col j), the CSR has entry (row_idx[k], j). */
    c_int *h_row_ptr = (c_int*)c_calloc(m + 1, sizeof(c_int));
    c_int *h_col_idx = (c_int*)c_malloc(csc_nnz * sizeof(c_int));
    c_int *h_row_ind = (c_int*)c_malloc(csc_nnz * sizeof(c_int));
    c_float *h_vals  = (c_float*)c_malloc(csc_nnz * sizeof(c_float));

    if (!h_row_ptr || !h_col_idx || !h_row_ind || !h_vals) {
        c_free(h_row_ptr); c_free(h_col_idx); c_free(h_row_ind); c_free(h_vals);
        return NULL;
    }

    /* Count row lengths */
    for (c_int j = 0; j < n; j++) {
        for (c_int k = csc_col_ptr[j]; k < csc_col_ptr[j+1]; k++) {
            c_int row = csc_row_idx[k];
            h_row_ptr[row + 1]++;
        }
    }
    for (c_int i = 1; i <= m; i++) h_row_ptr[i] += h_row_ptr[i-1];

    /* Fill entries */
    c_int *cur = (c_int*)c_malloc(m * sizeof(c_int));
    memcpy(cur, h_row_ptr, m * sizeof(c_int));
    for (c_int j = 0; j < n; j++) {
        for (c_int k = csc_col_ptr[j]; k < csc_col_ptr[j+1]; k++) {
            c_int row = csc_row_idx[k];
            c_int pos = cur[row]++;
            h_col_idx[pos] = j;
            h_row_ind[pos] = row;
            h_vals[pos]    = csc_val[k];
        }
    }
    c_free(cur);

    csr *A = csr_init_from_host(m, n, csc_nnz, h_row_ptr, h_col_idx, h_row_ind, h_vals);
    c_free(h_row_ptr); c_free(h_col_idx); c_free(h_row_ind); c_free(h_vals);
    return A;
}

/* ────────────────────────────────────────────────────────────
 *  Full symmetric CSR from upper-triangular CSC (P matrix)
 * ──────────────────────────────────────────────────────────── */

csr* csr_from_csc_triu(c_int n,
                       const c_int *csc_col_ptr,
                       const c_int *csc_row_idx,
                       const c_float *csc_val,
                       c_int csc_nnz,
                       c_int **d_diag_ind_out,
                       c_int **d_triu_to_full_ind_out,
                       c_int **d_full_to_triu_ind_out) {
    /* Count total nnz for full symmetric matrix.
     * For each off-diagonal (i, j) with i != j, mirror to (j, i). */
    c_int full_nnz = csc_nnz;
    for (c_int j = 0; j < n; j++) {
        for (c_int k = csc_col_ptr[j]; k < csc_col_ptr[j+1]; k++) {
            if (csc_row_idx[k] != j) full_nnz++;
        }
    }

    c_int *h_row_ptr = (c_int*)c_calloc(n + 1, sizeof(c_int));
    c_int *h_col_idx = (c_int*)c_malloc(full_nnz * sizeof(c_int));
    c_int *h_row_ind = (c_int*)c_malloc(full_nnz * sizeof(c_int));
    c_float *h_vals  = (c_float*)c_malloc(full_nnz * sizeof(c_float));
    c_int *h_diag_idx = (c_int*)c_malloc(n * sizeof(c_int));
    c_int *h_triu_to_full = (c_int*)c_malloc(csc_nnz * sizeof(c_int));
    c_int *h_full_to_triu = (c_int*)c_malloc(full_nnz * sizeof(c_int));

    if (!h_row_ptr || !h_col_idx || !h_row_ind || !h_vals || !h_diag_idx ||
        !h_triu_to_full || !h_full_to_triu) {
        c_free(h_row_ptr); c_free(h_col_idx); c_free(h_row_ind);
        c_free(h_vals); c_free(h_diag_idx); c_free(h_triu_to_full);
        c_free(h_full_to_triu);
        return NULL;
    }
    for (c_int k = 0; k < full_nnz; k++) h_full_to_triu[k] = -1;
    for (c_int k = 0; k < n; k++) h_diag_idx[k] = -1;

    /* First pass: count row lengths */
    for (c_int j = 0; j < n; j++) {
        for (c_int k = csc_col_ptr[j]; k < csc_col_ptr[j+1]; k++) {
            c_int i = csc_row_idx[k];
            h_row_ptr[i+1]++;
            if (i != j) h_row_ptr[j+1]++;
        }
    }
    for (c_int i = 1; i <= n; i++) h_row_ptr[i] += h_row_ptr[i-1];

    /* Second pass: fill entries, tracking triu indices */
    c_int *cur = (c_int*)c_malloc(n * sizeof(c_int));
    memcpy(cur, h_row_ptr, n * sizeof(c_int));
    c_int triu_idx = 0;

    for (c_int j = 0; j < n; j++) {
        for (c_int k = csc_col_ptr[j]; k < csc_col_ptr[j+1]; k++) {
            c_int i = csc_row_idx[k];
            c_float val = csc_val[k];

            /* (i, j) entry */
            c_int pos1 = cur[i]++;
            h_col_idx[pos1] = j;
            h_row_ind[pos1] = i;
            h_vals[pos1]    = val;
            h_triu_to_full[triu_idx] = pos1;
            h_full_to_triu[pos1] = triu_idx;
            if (i == j) h_diag_idx[i] = pos1;

            /* (j, i) mirrored entry (only for off-diagonal) */
            if (i != j) {
                c_int pos2 = cur[j]++;
                h_col_idx[pos2] = i;
                h_row_ind[pos2] = j;
                h_vals[pos2]    = val;
                h_full_to_triu[pos2] = triu_idx;
            }
            triu_idx++;
        }
    }
    c_free(cur);

    csr *A = csr_init_from_host(n, n, full_nnz, h_row_ptr, h_col_idx, h_row_ind, h_vals);

    /* Upload diag_idx and triu_to_full to device */
    if (d_diag_ind_out) {
        c_int *d_diag = (c_int*)gpu_alloc(n * sizeof(c_int));
        CUOSQP_CHECK(cudaMemcpy(d_diag, h_diag_idx, n * sizeof(c_int), cudaMemcpyHostToDevice));
        *d_diag_ind_out = d_diag;
    }
    if (d_triu_to_full_ind_out) {
        c_int *d_perm = (c_int*)gpu_alloc(csc_nnz * sizeof(c_int));
        CUOSQP_CHECK(cudaMemcpy(d_perm, h_triu_to_full,
                                csc_nnz * sizeof(c_int),
                                cudaMemcpyHostToDevice));
        *d_triu_to_full_ind_out = d_perm;
    }
    if (d_full_to_triu_ind_out) {
        c_int *d_perm = (c_int*)gpu_alloc(full_nnz * sizeof(c_int));
        CUOSQP_CHECK(cudaMemcpy(d_perm, h_full_to_triu,
                                full_nnz * sizeof(c_int),
                                cudaMemcpyHostToDevice));
        *d_full_to_triu_ind_out = d_perm;
    }

    c_free(h_row_ptr); c_free(h_col_idx); c_free(h_row_ind);
    c_free(h_vals); c_free(h_diag_idx); c_free(h_triu_to_full);
    c_free(h_full_to_triu);
    return A;
}

/* ────────────────────────────────────────────────────────────
 *  Transpose (returns new CSR)
 * ──────────────────────────────────────────────────────────── */

csr* csr_transpose(const csr *A) {
    c_int m = A->m, n = A->n, nnz = A->nnz;

    /* Download row_ptr and col_ind to host */
    c_int *h_row_ptr = (c_int*)c_malloc((m + 1) * sizeof(c_int));
    c_int *h_col_idx = (c_int*)c_malloc(nnz * sizeof(c_int));
    c_float *h_vals  = (c_float*)c_malloc(nnz * sizeof(c_float));
    CUOSQP_CHECK(cudaMemcpy(h_row_ptr, A->row_ptr, (m + 1) * sizeof(c_int), cudaMemcpyDeviceToHost));
    CUOSQP_CHECK(cudaMemcpy(h_col_idx, A->col_ind, nnz * sizeof(c_int), cudaMemcpyDeviceToHost));
    CUOSQP_CHECK(cudaMemcpy(h_vals,    A->val,     nnz * sizeof(c_float), cudaMemcpyDeviceToHost));

    /* Build transpose on host */
    c_int *t_row_ptr = (c_int*)c_calloc(n + 1, sizeof(c_int));
    for (c_int i = 0; i < m; i++) {
        for (c_int k = h_row_ptr[i]; k < h_row_ptr[i+1]; k++) {
            t_row_ptr[h_col_idx[k] + 1]++;
        }
    }
    for (c_int i = 1; i <= n; i++) t_row_ptr[i] += t_row_ptr[i-1];

    c_int *t_col_idx = (c_int*)c_malloc(nnz * sizeof(c_int));
    c_int *t_row_ind = (c_int*)c_malloc(nnz * sizeof(c_int));
    c_float *t_vals  = (c_float*)c_malloc(nnz * sizeof(c_float));
    c_int *cur = (c_int*)c_malloc(n * sizeof(c_int));
    memcpy(cur, t_row_ptr, n * sizeof(c_int));

    for (c_int i = 0; i < m; i++) {
        for (c_int k = h_row_ptr[i]; k < h_row_ptr[i+1]; k++) {
            c_int j = h_col_idx[k];
            c_int pos = cur[j]++;
            t_col_idx[pos] = i;
            t_row_ind[pos] = j;
            t_vals[pos]    = h_vals[k];
        }
    }
    c_free(cur);

    csr *At = csr_init_from_host(n, m, nnz, t_row_ptr, t_col_idx, t_row_ind, t_vals);
    c_free(h_row_ptr); c_free(h_col_idx); c_free(h_vals);
    c_free(t_row_ptr); c_free(t_col_idx); c_free(t_row_ind); c_free(t_vals);
    return At;
}

/* ────────────────────────────────────────────────────────────
 *  SpMV: y = alpha * A * x + beta * y (all device pointers)
 * ──────────────────────────────────────────────────────────── */

void csr_spmv(const csr *A,
              const c_float *d_x,
              c_float *d_y,
              c_float alpha,
              c_float beta) {
    if (A->m == 0 || A->nnz == 0) {
        if (A->m > 0 && beta == 0.0f) {
            CUOSQP_CHECK(cudaMemset(d_y, 0, A->m * sizeof(c_float)));
        }
        return;
    }

    cusparseDnVecDescr_t vecX, vecY;
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecX, A->n, (void*)d_x, CUDA_DATA_TYPE));
    CUSPARSE_CHECK(cusparseCreateDnVec(&vecY, A->m, (void*)d_y, CUDA_DATA_TYPE));

    CUSPARSE_CHECK(cusparseSpMV(g_cuda_ctx.cusparse,
        CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, A->spMatDescr, vecX, &beta, vecY, CUDA_DATA_TYPE,
        CUSPARSE_SPMV_ALG_DEFAULT, A->buffer));

    cusparseDestroyDnVec(vecX);
    cusparseDestroyDnVec(vecY);
}

/* ────────────────────────────────────────────────────────────
 *  Value updates
 * ──────────────────────────────────────────────────────────── */

void csr_update_values(csr *A, const c_float *h_new_val) {
    if (A->nnz > 0) {
        CUOSQP_CHECK(cudaMemcpy(A->val, h_new_val, A->nnz * sizeof(c_float), cudaMemcpyHostToDevice));
    }
}

/* Scatter kernel: out[i] = src[perm[i]] */
__global__ void permute_vals_kernel(c_float *dst, const c_float *src,
                                     const c_int *perm, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[perm[i]];
}

void csr_update_values_permuted(csr *A,
                                 const c_float *d_triu_val,
                                 const c_int *d_perm) {
    if (A->nnz == 0) return;
    int bs = 256;
    int nb = (A->nnz + bs - 1) / bs;
    permute_vals_kernel<<<nb, bs>>>(A->val, d_triu_val, d_perm, A->nnz);
    CUOSQP_CHECK(cudaGetLastError());
}

void csr_permute_values(csr *A, const c_float *d_src, const c_int *d_perm) {
    csr_update_values_permuted(A, d_src, d_perm);
}

/* ────────────────────────────────────────────────────────────
 *  Diagonal extraction
 * ──────────────────────────────────────────────────────────── */

__global__ void extract_diag_kernel(const c_float *val, c_float *out,
                                     const c_int *diag_ind, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c_int idx = diag_ind[i];
        out[i] = (idx >= 0) ? val[idx] : 0.0f;
    }
}

void csr_extract_diag(const csr *A, c_float *d_out, const c_int *d_diag_ind) {
    int bs = 256;
    int nb = (A->m + bs - 1) / bs;
    extract_diag_kernel<<<nb, bs>>>(A->val, d_out, d_diag_ind, A->m);
    CUOSQP_CHECK(cudaGetLastError());
}

/* ────────────────────────────────────────────────────────────
 *  Diagonal multiply (left/right)
 * ──────────────────────────────────────────────────────────── */

/* A = A * diag(d): each entry in column j gets multiplied by d[j] */
__global__ void rmult_diag_kernel(c_float *val, const c_int *col_ind,
                                   const c_float *d, c_int nnz) {
    c_int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nnz) val[k] *= d[col_ind[k]];
}

void csr_rmult_diag(csr *A, const c_float *d_diag) {
    if (A->nnz == 0) return;
    int bs = 256;
    int nb = (A->nnz + bs - 1) / bs;
    rmult_diag_kernel<<<nb, bs>>>(A->val, A->col_ind, d_diag, A->nnz);
    CUOSQP_CHECK(cudaGetLastError());
}

/* A = diag(d) * A: each entry in row i gets multiplied by d[i] */
__global__ void lmult_diag_kernel(c_float *val, const c_int *row_ind,
                                   const c_float *d, c_int nnz) {
    c_int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nnz) val[k] *= d[row_ind[k]];
}

void csr_lmult_diag(csr *A, const c_float *d_diag) {
    if (A->nnz == 0) return;
    /* For symmetric P (no row_ind), we need a different approach.
     * However, for P we always have row_ind populated by csr_from_csc_triu. */
    if (A->row_ind) {
        int bs = 256;
        int nb = (A->nnz + bs - 1) / bs;
        lmult_diag_kernel<<<nb, bs>>>(A->val, A->row_ind, d_diag, A->nnz);
        CUOSQP_CHECK(cudaGetLastError());
    } else {
        /* Fallback: use row_ptr to determine row of each entry */
        /* This is slower; should not happen in our use case */
        fprintf(stderr, "[csr_lmult_diag] WARNING: row_ind is NULL, falling back not implemented\n");
    }
}

/* ────────────────────────────────────────────────────────────
 *  Scale
 * ──────────────────────────────────────────────────────────── */

void csr_mult_scalar(csr *A, c_float sc) {
    if (A->nnz == 0 || sc == 1.0f) return;
    cuda_vec_mult_sc(A->val, sc, A->nnz);
}

/* ────────────────────────────────────────────────────────────
 *  Diagonal indices (host-side helper, returns device array)
 * ──────────────────────────────────────────────────────────── */

c_int* csr_get_diag_indices_device(const csr *A) {
    c_int n = A->m;
    c_int *h_diag = (c_int*)c_malloc(n * sizeof(c_int));
    c_int *h_row_ptr = (c_int*)c_malloc((n + 1) * sizeof(c_int));
    c_int *h_col_idx = (c_int*)c_malloc(A->nnz * sizeof(c_int));

    CUOSQP_CHECK(cudaMemcpy(h_row_ptr, A->row_ptr, (n + 1) * sizeof(c_int), cudaMemcpyDeviceToHost));
    CUOSQP_CHECK(cudaMemcpy(h_col_idx, A->col_ind, A->nnz * sizeof(c_int), cudaMemcpyDeviceToHost));

    for (c_int i = 0; i < n; i++) {
        h_diag[i] = -1;
        for (c_int k = h_row_ptr[i]; k < h_row_ptr[i+1]; k++) {
            if (h_col_idx[k] == i) { h_diag[i] = k; break; }
        }
    }

    c_int *d_diag = (c_int*)gpu_alloc(n * sizeof(c_int));
    CUOSQP_CHECK(cudaMemcpy(d_diag, h_diag, n * sizeof(c_int), cudaMemcpyHostToDevice));

    c_free(h_diag); c_free(h_row_ptr); c_free(h_col_idx);
    return d_diag;
}
