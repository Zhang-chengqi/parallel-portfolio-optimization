/**
 *  cuosqp_1 - PCG interface (replaces pcg_bridge.c)
 *
 *  Thin wrapper that exposes our CUDA PCG solver through OSQP's
 *  LinSysSolver interface. All data stays in device memory;
 *  no host-device bridging.
 *
 *  The CudaLinsys struct starts with the same fields as
 *  `struct linsys_solver` (from types.h), followed by private data.
 */
#include "pcg_interface.h"
#include "pcg_solver.h"
#include "../cuda_algebra/algebra_types.h"
#include "../cuda_algebra/csr.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* CudaLinsys: matches `struct linsys_solver` prefix, then private fields */
typedef struct {
    /* ── LinSysSolver public interface (must match struct linsys_solver) ── */
    enum linsys_solver_type type;
    c_int  (*solve)(LinSysSolver *self, OSQPVectorf *b, c_int admm_iter);
    void   (*warm_start)(LinSysSolver *self, const OSQPVectorf *x);
    void   (*free)(LinSysSolver *self);
    c_int  (*update_matrices)(LinSysSolver *self, const OSQPMatrix *P, const OSQPMatrix *A);
    c_int  (*update_rho_vec)(LinSysSolver *self, const OSQPVectorf *rho_vec, c_float rho);
    c_int  nthreads;

    /* ── Private data ── */
    PcgSolver  *pcg;
    c_int      n;
    c_int      m;
} CudaLinsys;

/* ── solve: b is OSQPVectorf with device pointer d_val (size n+m) ── */
static c_int cuda_solve(LinSysSolver *self, OSQPVectorf *b, c_int admm_iter) {
    CudaLinsys *s = (CudaLinsys*)self;
    c_int pcg_iters = pcg_solve(s->pcg, b->d_val, admm_iter);
    if (getenv("CUOSQP_DEBUG")) {
        c_float prim = s->pcg->scaled_pri_res ? *s->pcg->scaled_pri_res : -1.0;
        c_float dual = s->pcg->scaled_dua_res ? *s->pcg->scaled_dua_res : -1.0;
        fprintf(stderr, "  admm=%lld pcg=%d rho=%.4g prim=%.4g dual=%.4g\n",
                (long long)admm_iter, (int)pcg_iters,
                (double)s->pcg->rho, (double)prim, (double)dual);
    }
    return (c_int)pcg_iters;
}

/* ── warm_start: copy x (device) into PCG's d_x ── */
static void cuda_warm_start(LinSysSolver *self, const OSQPVectorf *x) {
    CudaLinsys *s = (CudaLinsys*)self;
    pcg_warm_start(s->pcg, x ? x->d_val : NULL);
}

/* ── free: destroy PCG solver and the wrapper struct ── */
static void cuda_free(LinSysSolver *self) {
    if (!self) return;
    CudaLinsys *s = (CudaLinsys*)self;
    if (s->pcg) {
        pcg_solver_destroy(s->pcg);
        free(s->pcg);
    }
    free(s);
}

/* ── update_matrices: P or A changed; we just rebuild preconditioner ── */
static c_int cuda_update_matrices(LinSysSolver *self, const OSQPMatrix *P, const OSQPMatrix *A) {
    (void)P; (void)A;
    CudaLinsys *s = (CudaLinsys*)self;
    pcg_update_preconditioner(s->pcg);
    return 0;
}

/* ── update_rho_vec: rho changed (scalar or vector) ── */
static c_int cuda_update_rho_vec(LinSysSolver *self, const OSQPVectorf *rho_vec, c_float rho) {
    CudaLinsys *s = (CudaLinsys*)self;
    if (rho_vec && rho_vec->length > 0) {
        pcg_update_rho_vec(s->pcg, rho_vec->d_val);
    } else {
        pcg_update_rho(s->pcg, rho);
    }
    return 0;
}

/* ── Factory: create PCG solver and wire up interface ── */
LinSysSolver* create_cuda_pcg_solver(const OSQPMatrix *P,
                                      const OSQPMatrix *A,
                                      const OSQPVectorf *rho_vec,
                                      OSQPSettings *settings,
                                      c_float *scaled_pri_res,
                                      c_float *scaled_dua_res) {
    CudaLinsys *s = (CudaLinsys*)calloc(1, sizeof(CudaLinsys));
    if (!s) return NULL;

    s->pcg = (PcgSolver*)malloc(sizeof(PcgSolver));
    if (!s->pcg) { free(s); return NULL; }

    /* Borrow CSR matrices from OSQPMatrix */
    const csr *P_csr = P->S;
    const csr *A_csr = A->S;
    const csr *At_csr = A->At;
    const c_int *d_P_diag_ind = P->d_P_diag_ind;

    if (pcg_solver_create(s->pcg, P_csr->n, A_csr->m,
                          P_csr, A_csr, At_csr, d_P_diag_ind,
                          settings->sigma, settings->rho,
                          scaled_pri_res, scaled_dua_res) != 0) {
        pcg_solver_destroy(s->pcg);
        free(s->pcg); free(s); return NULL;
    }

    /* Initialize rho vector if provided (alias) */
    if (rho_vec && rho_vec->length > 0) {
        pcg_update_rho_vec(s->pcg, rho_vec->d_val);
    }

    s->n = P_csr->n;
    s->m = A_csr->m;
    s->type            = CUDA_PCG_SOLVER;
    s->nthreads        = 1;
    s->solve            = cuda_solve;
    s->warm_start       = cuda_warm_start;
    s->free             = cuda_free;
    s->update_matrices  = cuda_update_matrices;
    s->update_rho_vec   = cuda_update_rho_vec;

    return (LinSysSolver*)s;
}
