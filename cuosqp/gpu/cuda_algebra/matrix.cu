/**
 *  cuosqp_1 - OSQPMatrix CUDA implementation
 *
 *  Implements the OSQP algebra matrix API with CSR matrices stored
 *  in GPU device memory. P is stored as a full symmetric CSR matrix
 *  (built from upper-triangular CSC input); A is stored as regular CSR.
 *  Both P and At (transpose of A) are kept for efficient SpMV in both
 *  directions.
 */
#include "algebra_types.h"
#include "algebra_vector.h"   /* must come before algebra_matrix.h (provides OSQPVectorf typedef) */
#include "algebra_matrix.h"   /* OSQP API header */
#include "csr.h"
#include "cuda_vec.h"
#include "../cuda_config.h"
#include "../cuda_utils.h"
#include "../memory.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define THREADS_PER_BLOCK 256

/* ════════════════════════════════════════════════════════════
 *  Logical test
 * ════════════════════════════════════════════════════════════ */

c_int OSQPMatrix_is_eq(OSQPMatrix *A, OSQPMatrix *B, c_float tol) {
    if (A->symmetric != B->symmetric) return 0;
    if (A->S->m != B->S->m || A->S->n != B->S->n || A->S->nnz != B->S->nnz) return 0;
    /* Compare values with tolerance (download to host) */
    c_float *h_a = (c_float*)c_malloc(A->S->nnz * sizeof(c_float));
    c_float *h_b = (c_float*)c_malloc(B->S->nnz * sizeof(c_float));
    CUOSQP_CHECK(cudaMemcpy(h_a, A->S->val, A->S->nnz * sizeof(c_float), cudaMemcpyDeviceToHost));
    CUOSQP_CHECK(cudaMemcpy(h_b, B->S->val, B->S->nnz * sizeof(c_float), cudaMemcpyDeviceToHost));
    c_int eq = 1;
    for (c_int k = 0; k < A->S->nnz; k++) {
        if (fabsf(h_a[k] - h_b[k]) > tol) { eq = 0; break; }
    }
    c_free(h_a); c_free(h_b);
    return eq;
}

/* ════════════════════════════════════════════════════════════
 *  Construction / destruction
 * ════════════════════════════════════════════════════════════ */

OSQPMatrix* OSQPMatrix_new_from_csc(const csc *A, c_int is_triu) {
    OSQPMatrix *out = (OSQPMatrix*)c_calloc(1, sizeof(OSQPMatrix));
    if (!out) return OSQP_NULL;

    if (is_triu) {
        /* P: build full symmetric CSR, store diag indices and triu->full perm */
        out->symmetric = 1;
        out->P_triu_nnz = A->p[A->n];
        out->S = csr_from_csc_triu(A->n, A->p, A->i, A->x, A->p[A->n],
                                    &out->d_P_diag_ind,
                                    &out->d_P_triu_to_full_ind,
                                    &out->d_P_full_to_triu_ind);
        /* Save a device copy of triu values for later updates */
        out->d_P_triu_val = (c_float*)gpu_alloc(out->P_triu_nnz * sizeof(c_float));
        CUOSQP_CHECK(cudaMemcpy(out->d_P_triu_val, A->x,
                                 out->P_triu_nnz * sizeof(c_float), cudaMemcpyHostToDevice));
        out->At = NULL;
        out->d_A_to_At_ind = NULL;
    } else {
        /* A: regular CSR + transpose */
        out->symmetric = 0;
        out->P_triu_nnz = 0;
        out->S = csr_from_csc(A->m, A->n, A->p, A->i, A->x, A->p[A->n]);
        out->At = csr_transpose(out->S);
        out->d_A_to_At_ind = NULL;  /* could compute for updates */
        out->d_P_triu_val = NULL;
        out->d_P_diag_ind = NULL;
        out->d_P_triu_to_full_ind = NULL;
        out->d_P_full_to_triu_ind = NULL;
    }

    if (!out->S) {
        c_free(out);
        return OSQP_NULL;
    }
    return out;
}

void OSQPMatrix_free(OSQPMatrix *M) {
    if (!M) return;
    if (M->S) csr_free(M->S);
    if (M->At) csr_free(M->At);
    if (M->d_A_to_At_ind) gpu_free(M->d_A_to_At_ind);
    if (M->d_P_triu_val) gpu_free(M->d_P_triu_val);
    if (M->d_P_diag_ind) gpu_free(M->d_P_diag_ind);
    if (M->d_P_triu_to_full_ind) gpu_free(M->d_P_triu_to_full_ind);
    if (M->d_P_full_to_triu_ind) gpu_free(M->d_P_full_to_triu_ind);
    c_free(M);
}

/* ════════════════════════════════════════════════════════════
 *  Data access
 * ════════════════════════════════════════════════════════════ */

c_int OSQPMatrix_get_m(const OSQPMatrix *M) { return M->S->m; }
c_int OSQPMatrix_get_n(const OSQPMatrix *M) { return M->S->n; }
c_int OSQPMatrix_get_nz(const OSQPMatrix *M) {
    /* For P (triu), returns triu nnz; for A, returns full nnz.
     * This matches the CPU implementation's contract. */
    if (M->symmetric) return M->P_triu_nnz;
    return M->S->nnz;
}

c_float* OSQPMatrix_get_x(const OSQPMatrix *M) {
    /* Returns device pointer for direct access (used by linear solver) */
    return M->S->val;
}
c_int* OSQPMatrix_get_i(const OSQPMatrix *M) { return M->S->col_ind; }
c_int* OSQPMatrix_get_p(const OSQPMatrix *M) { return M->S->row_ptr; }

/* ════════════════════════════════════════════════════════════
 *  Value updates
 * ════════════════════════════════════════════════════════════ */

void OSQPMatrix_update_values(OSQPMatrix *M, const c_float *Mx_new,
                               const c_int *Mx_new_idx, c_int M_new_n) {
    if (M_new_n <= 0) return;

    if (M->symmetric) {
        /* P: update triu values, then scatter to full CSR via permutation.
         * Mx_new_idx gives indices into the triu array; Mx_new gives new values.
         * First update our cached d_P_triu_val, then refresh full S->val. */
        /* Update d_P_triu_val at specified indices */
        for (c_int k = 0; k < M_new_n; k++) {
            c_int idx = Mx_new_idx[k];
            CUOSQP_CHECK(cudaMemcpy(M->d_P_triu_val + idx, &Mx_new[k],
                                     sizeof(c_float), cudaMemcpyHostToDevice));
        }
        /* Scatter triu values to full CSR */
        csr_update_values_permuted(
            M->S, M->d_P_triu_val, M->d_P_full_to_triu_ind);
    } else {
        /* A: update both S and At. For now, do a simple host-side approach:
         * download S->val, update entries, upload back. Then rebuild At. */
        c_float *h_vals = (c_float*)c_malloc(M->S->nnz * sizeof(c_float));
        CUOSQP_CHECK(cudaMemcpy(h_vals, M->S->val, M->S->nnz * sizeof(c_float), cudaMemcpyDeviceToHost));
        for (c_int k = 0; k < M_new_n; k++) {
            c_int idx = Mx_new_idx[k];
            if (idx >= 0 && idx < M->S->nnz) h_vals[idx] = Mx_new[k];
        }
        csr_update_values(M->S, h_vals);
        c_free(h_vals);
        /* Rebuild At */
        if (M->At) {
            csr_free(M->At);
            M->At = csr_transpose(M->S);
        }
    }
}

/* ════════════════════════════════════════════════════════════
 *  Scaling
 * ════════════════════════════════════════════════════════════ */

void OSQPMatrix_mult_scalar(OSQPMatrix *A, c_float sc) {
    csr_mult_scalar(A->S, sc);
    if (A->At) csr_mult_scalar(A->At, sc);
    /* For P (symmetric), the triu values cache should also be scaled */
    if (A->symmetric && A->d_P_triu_val) {
        cuda_vec_mult_sc(A->d_P_triu_val, sc, A->P_triu_nnz);
    }
}

void OSQPMatrix_lmult_diag(OSQPMatrix *A, const OSQPVectorf *L) {
    /* A = diag(L) * A — multiply each row i by L[i] */
    csr_lmult_diag(A->S, L->d_val);
    // (L A)^T = A^T L: keep the stored transpose consistent with A.
    if (A->At) csr_rmult_diag(A->At, L->d_val);
    /* For P, also update triu values cache (re-extract from full) */
    if (A->symmetric && A->d_P_triu_val) {
        /* Actually, after lmult_diag the full CSR P has the new values.
         * The triu cache is now stale. Since P is symmetric, both (i,j) and (j,i)
         * got multiplied by D[i]*D[j] / D[i] = D[j] (depending on order).
         * Actually lmult_diag multiplies row i by D[i]. For symmetric P, the
         * original triu entry (i,j) (i<j) appears as both (i,j) and (j,i) in
         * the full CSR. After lmult, (i,j) entry (in row i) becomes D[i]*orig,
         * (j,i) entry (in row j) becomes D[j]*orig. They differ, so P is no
         * longer symmetric after just lmult.
         *
         * In OSQP's scaling.c, lmult_diag is followed by rmult_diag, which
         * multiplies column j by D[j]. Combined: (i,j) entry becomes D[i]*D[j]*orig,
         * (j,i) entry becomes D[j]*D[i]*orig — symmetric again.
         *
         * For our triu cache to remain valid, we need to refresh it after BOTH
         * lmult and rmult. Simplest: re-extract triu from full CSR using the
         * inverse permutation. But the perm is full->triu (or triu->full?).
         *
         * Actually we stored d_P_triu_to_full_ind which is the mapping
         * triu_idx -> full_idx. So full[full_idx] = triu[triu_idx] originally.
         * To refresh triu: triu[triu_idx] = full[full_idx]. This is a gather
         * from full to triu using the same perm.
         *
         * For now, we refresh triu after each combined scale operation in
         * scaling.c. The simplest approach: refresh after every lmult/rmult.
         * The cost is one gather, which is cheap.
         */
        cuda_vec_gather(A->P_triu_nnz, A->S->val, A->d_P_triu_val, A->d_P_triu_to_full_ind);
    }
}

void OSQPMatrix_rmult_diag(OSQPMatrix *A, const OSQPVectorf *R) {
    /* A = A * diag(R) — multiply each column j by R[j] */
    csr_rmult_diag(A->S, R->d_val);
    if (A->At) csr_lmult_diag(A->At, R->d_val);
    if (A->symmetric && A->d_P_triu_val) {
        cuda_vec_gather(A->P_triu_nnz, A->S->val, A->d_P_triu_val, A->d_P_triu_to_full_ind);
    }
}

/* ════════════════════════════════════════════════════════════
 *  Matrix-vector products
 * ════════════════════════════════════════════════════════════ */

void OSQPMatrix_Axpy(const OSQPMatrix *A, const OSQPVectorf *x,
                      OSQPVectorf *y, c_float alpha, c_float beta) {
    /* y = alpha * A * x + beta * y
     * For P (symmetric), S is full symmetric, so A*x uses S directly.
     * For A (regular), same. */
    csr_spmv(A->S, x->d_val, y->d_val, alpha, beta);
}

void OSQPMatrix_Atxpy(const OSQPMatrix *A, const OSQPVectorf *x,
                      OSQPVectorf *y, c_float alpha, c_float beta) {
    /* y = alpha * A^T * x + beta * y
     * For P (symmetric), A^T = A, so use S.
     * For A (regular), use At. */
    if (A->symmetric) {
        csr_spmv(A->S, x->d_val, y->d_val, alpha, beta);
    } else {
        csr_spmv(A->At, x->d_val, y->d_val, alpha, beta);
    }
}

/* ════════════════════════════════════════════════════════════
 *  Quad form: 0.5 * x' P x  (P symmetric)
 * ════════════════════════════════════════════════════════════ */

c_float OSQPMatrix_quad_form(const OSQPMatrix *P, const OSQPVectorf *x) {
    if (!P->symmetric) return -1.0;
    /* Compute y = P * x (full symmetric CSR), then 0.5 * x' * y */
    c_int n = P->S->n;
    if (n <= 0) return 0.0;

    c_float *d_y = (c_float*)gpu_alloc(n * sizeof(c_float));
    cuda_float zero = 0.0f, one = 1.0f;
    csr_spmv(P->S, x->d_val, d_y, one, zero);

    c_float dot;
    cuda_vec_prod(x->d_val, d_y, n, &dot);
    gpu_free(d_y);
    return 0.5 * dot;
}

/* ════════════════════════════════════════════════════════════
 *  Norms (for scaling)
 * ════════════════════════════════════════════════════════════ */

/* Column-wise inf-norm of M (size n) — for CSR, this is the max abs in each column.
 * Implementation: for each nnz, atomicMax into d_E[col_ind[k]]. */
__global__ void col_norm_inf_kernel(c_float *E, const c_int *col_ind,
                                      const c_float *val, c_int nnz) {
    c_int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nnz) {
        c_float a = fabs(val[k]);
        /* Positive IEEE values preserve order as unsigned integer bits.
         * The atomic width must match the configured scalar precision. */
#ifdef DFLOAT
        atomicMax((unsigned int*)(E + col_ind[k]), __float_as_uint(a));
#else
        atomicMax((unsigned long long*)(E + col_ind[k]),
                  (unsigned long long)__double_as_longlong(a));
#endif
    }
}

void OSQPMatrix_col_norm_inf(const OSQPMatrix *M, OSQPVectorf *E) {
    /* E[j] = max over i of |M[i,j]| — column-wise inf norm */
    CUOSQP_CHECK(cudaMemset(E->d_val, 0, E->length * sizeof(c_float)));
    if (M->S->nnz <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (M->S->nnz + bs - 1) / bs;
    col_norm_inf_kernel<<<nb, bs>>>(E->d_val, M->S->col_ind, M->S->val, M->S->nnz);
    CUOSQP_CHECK(cudaGetLastError());
}

/* Row-wise inf-norm of M (size m).
 * For CSR, this is easy: for each row, max abs in [row_ptr[i], row_ptr[i+1]). */
__global__ void row_norm_inf_kernel(c_float *E, const c_int *row_ptr,
                                      const c_float *val, c_int m) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        c_float mx = 0.0f;
        for (c_int k = row_ptr[i]; k < row_ptr[i+1]; k++) {
            c_float a = fabs(val[k]);
            if (a > mx) mx = a;
        }
        E[i] = mx;
    }
}

void OSQPMatrix_row_norm_inf(const OSQPMatrix *M, OSQPVectorf *E) {
    if (M->S->m <= 0) return;
    int bs = THREADS_PER_BLOCK, nb = (M->S->m + bs - 1) / bs;
    row_norm_inf_kernel<<<nb, bs>>>(E->d_val, M->S->row_ptr, M->S->val, M->S->m);
    CUOSQP_CHECK(cudaGetLastError());
}

/* ════════════════════════════════════════════════════════════
 *  Submatrix by rows (used by polishing; rarely called)
 * ════════════════════════════════════════════════════════════ */

OSQPMatrix* OSQPMatrix_submatrix_byrows(const OSQPMatrix *A, const OSQPVectori *rows) {
    /* Not commonly used; fall back to host-side computation for simplicity. */
    if (A->symmetric) return OSQP_NULL;

    /* Download row_ptr, col_ind, val, and rows selection */
    c_int *h_row_ptr = (c_int*)c_malloc((A->S->m + 1) * sizeof(c_int));
    c_int *h_col_ind = (c_int*)c_malloc(A->S->nnz * sizeof(c_int));
    c_float *h_val   = (c_float*)c_malloc(A->S->nnz * sizeof(c_float));
    c_int *h_rows    = (c_int*)c_malloc(rows->length * sizeof(c_int));
    CUOSQP_CHECK(cudaMemcpy(h_row_ptr, A->S->row_ptr, (A->S->m + 1) * sizeof(c_int), cudaMemcpyDeviceToHost));
    CUOSQP_CHECK(cudaMemcpy(h_col_ind, A->S->col_ind, A->S->nnz * sizeof(c_int), cudaMemcpyDeviceToHost));
    CUOSQP_CHECK(cudaMemcpy(h_val,     A->S->val,     A->S->nnz * sizeof(c_float), cudaMemcpyDeviceToHost));
    CUOSQP_CHECK(cudaMemcpy(h_rows,    rows->d_val,   rows->length * sizeof(c_int), cudaMemcpyDeviceToHost));

    /* Build new CSR with selected rows */
    c_int new_m = rows->length;
    c_int *new_row_ptr = (c_int*)c_calloc(new_m + 1, sizeof(c_int));
    c_int new_nnz = 0;
    for (c_int i = 0; i < new_m; i++) {
        c_int r = h_rows[i];
        new_row_ptr[i+1] = new_row_ptr[i] + (h_row_ptr[r+1] - h_row_ptr[r]);
    }
    new_nnz = new_row_ptr[new_m];
    c_int *new_col_ind = (c_int*)c_malloc(new_nnz * sizeof(c_int));
    c_float *new_val   = (c_float*)c_malloc(new_nnz * sizeof(c_float));
    for (c_int i = 0; i < new_m; i++) {
        c_int r = h_rows[i];
        c_int dst_start = new_row_ptr[i];
        c_int src_start = h_row_ptr[r];
        c_int len = h_row_ptr[r+1] - h_row_ptr[r];
        memcpy(new_col_ind + dst_start, h_col_ind + src_start, len * sizeof(c_int));
        memcpy(new_val + dst_start,     h_val + src_start,     len * sizeof(c_float));
    }

    OSQPMatrix *out = (OSQPMatrix*)c_calloc(1, sizeof(OSQPMatrix));
    out->symmetric = 0;
    out->P_triu_nnz = 0;
    out->S = csr_init_from_host(new_m, A->S->n, new_nnz, new_row_ptr, new_col_ind, NULL, new_val);
    out->At = csr_transpose(out->S);

    c_free(h_row_ptr); c_free(h_col_ind); c_free(h_val); c_free(h_rows);
    c_free(new_row_ptr); c_free(new_col_ind); c_free(new_val);
    return out;
}
