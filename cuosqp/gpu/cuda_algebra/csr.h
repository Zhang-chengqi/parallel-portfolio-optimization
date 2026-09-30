/**
 *  cuosqp_1 - CSR matrix type (CUDA)
 *
 *  CSR matrix stored entirely in GPU device memory.
 *  Uses cuSPARSE generic API (CUDA 13+ compatible) for SpMV.
 */
#ifndef CUDA_ALGEBRA_CSR_H
#define CUDA_ALGEBRA_CSR_H

/* C++ headers (cusparse) must be outside extern "C" blocks, otherwise
 * their operator overloads trigger "more than one instance has C linkage" */
#include <cusparse.h>
#include "osqp_api_types.h"   /* c_int, c_float */

#ifdef __cplusplus
extern "C" {
#endif

struct csr_t {
    c_int                  m;                 /* number of rows */
    c_int                  n;                 /* number of columns */
    c_int                  nnz;               /* number of non-zero entries */
    c_int                 *row_ptr;           /* row pointers (size m+1) - device */
    c_int                 *row_ind;           /* uncompressed row indices (size nnz) - device; NULL if not needed */
    c_int                 *col_ind;           /* column indices (size nnz) - device */
    c_float               *val;               /* numerical values (size nnz) - device */

    cusparseSpMatDescr_t   spMatDescr;        /* cuSPARSE sparse matrix descriptor */
    void                  *buffer;            /* external buffer for cusparseSpMV - device */
    size_t                 bufferSizeInBytes;
};

typedef struct csr_t csr;

/* ── Lifecycle ── */
csr* csr_alloc(c_int m, c_int n, c_int nnz);
void csr_free(csr *A);

/* ── Initialization from host arrays ── */
/* All variants upload host data to device and initialize cuSPARSE descriptor. */
csr* csr_init_from_host(c_int m, c_int n, c_int nnz,
                        const c_int *h_row_ptr,
                        const c_int *h_col_ind,
                        const c_int *h_row_ind,   /* optional, may be NULL */
                        const c_float *h_val);

/* Build CSR from CSC (host). A is regular (non-symmetric). */
csr* csr_from_csc(c_int m, c_int n,
                  const c_int *csc_col_ptr,
                  const c_int *csc_row_idx,
                  const c_float *csc_val,
                  c_int csc_nnz);

/* Build full symmetric CSR from upper-triangular CSC (host).
 * Also returns: d_diag_ind (indices of diagonal in full CSR),
 *               d_triu_to_full_ind (size triu_nnz, triu -> full),
 *               d_full_to_triu_ind (size full_nnz, full -> triu).
 * The triu values are uploaded to d_triu_val separately by caller. */
csr* csr_from_csc_triu(c_int n,
                       const c_int *csc_col_ptr,
                       const c_int *csc_row_idx,
                       const c_float *csc_val,
                       c_int csc_nnz,
                       c_int **d_diag_ind_out,
                       c_int **d_triu_to_full_ind_out,
                       c_int **d_full_to_triu_ind_out);

/* ── Transpose (returns new CSR) ── */
csr* csr_transpose(const csr *A);

/* ── SpMV: y = alpha * A * x + beta * y (all device pointers) ── */
void csr_spmv(const csr *A,
              const c_float *d_x,
              c_float *d_y,
              c_float alpha,
              c_float beta);

/* ── Update values (keep sparsity pattern) ── */
void csr_update_values(csr *A, const c_float *h_new_val);

/* ── Update values via triu-to-full permutation (for P) ── */
/* Reads triu values from d_triu_val and builds full CSR values. */
void csr_update_values_permuted(csr *A,
                                 const c_float *d_triu_val,
                                 const c_int *d_perm);

/* ── Permute values in-place: out[i] = src[perm[i]] ── */
void csr_permute_values(csr *A, const c_float *d_src, const c_int *d_perm);

/* ── Diagonal extraction ── */
/* Extracts diagonal entries of A using d_diag_ind (size n) into d_out (size n). */
void csr_extract_diag(const csr *A, c_float *d_out, const c_int *d_diag_ind);

/* ── Right-multiply by diagonal: A = A * diag(d) ──
 * Each column j gets multiplied by d[j]. */
void csr_rmult_diag(csr *A, const c_float *d_diag);

/* ── Left-multiply by diagonal: A = diag(d) * A ──
 * Each row i gets multiplied by d[i]. */
void csr_lmult_diag(csr *A, const c_float *d_diag);

/* ── Scale: A = sc * A ── */
void csr_mult_scalar(csr *A, c_float sc);

/* ── Get diagonal indices (host-side helper) ── */
/* Returns device array of size n with indices of diagonal entries in row_ptr-sorted CSR.
 * Caller must free with csr_free_diag_ind. */
c_int* csr_get_diag_indices_device(const csr *A);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_ALGEBRA_CSR_H */
