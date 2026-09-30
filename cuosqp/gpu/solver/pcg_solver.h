/**
 *  cuosqp_1 - PCG solver header (CUDA algebra version)
 *
 *  PCG solver operates directly on OSQPMatrix (CSR in device memory)
 *  and OSQPVectorf (device pointers). No host-device bridging.
 */
#ifndef PCG_SOLVER_H
#define PCG_SOLVER_H

#include "../cuda_algebra/algebra_types.h"
#include "../cuda_algebra/csr.h"
#include "../cuda_utils.h"
#include "osqp.h"

typedef struct {
    /* Dimensions */
    c_int n;        /* primal variables */
    c_int m;        /* constraints */

    /* Matrix references (owned by OSQPMatrix; not freed by PCG) */
    const csr *P;       /* n x n, full symmetric CSR */
    const csr *A;       /* m x n, regular CSR */
    const csr *At;      /* n x m, transpose of A */

    /* P diagonal indices (for preconditioner) */
    const c_int *d_P_diag_ind;

    /* Work vectors (device memory, owned by PCG) */
    c_float *d_x;       /* n: solution */
    c_float *d_r;       /* n: residual */
    c_float *d_p;       /* n: search direction */
    c_float *d_y;       /* n: preconditioned residual */
    c_float *d_Kp;      /* n: K * p */
    c_float *d_rhs;     /* n: right-hand side */
    c_float *d_z;       /* m: intermediate A*x */
    c_float *d_Ax;      /* m: aligned A*x before copying to an offset view */

    /* Preconditioner (Jacobi: M = diag(sigma + diag(P) + diag(A^T R A))) */
    c_float *d_diag_precond;      /* n */
    c_float *d_diag_precond_inv;  /* n */

    /* GPU-side preconditioner intermediates */
    c_float *d_AtA_diag;     /* n: diag(A^T A), cached for scalar rho updates */
    c_float *d_AtRA_diag;    /* n: diag(A^T R A) */
    c_float *d_At_vals_sq;   /* At.nnz: squared values of A^T */
    c_int   *d_At_row_ind;   /* At.row_ind (alias) */
    c_int    d_AtA_diag_computed; /* 1 once d_AtA_diag has been filled */

    /* Rho management */
    c_float *d_rho_vec;      /* m: per-constraint rho (set by update_rho_vec) */
    c_int    use_rho_vec;    /* 1 if rho_vec is active, 0 if scalar rho */

    /* RESIDUAL_STRATEGY state (matching cuOSQP) */
    c_float  eps_prev;          /* previous tolerance (monotonic decrease) */
    c_float  reduction_factor;  /* starts 0.15, halves when PCG too lazy */
    c_float  tol_min;           /* minimum absolute PCG tolerance */
    c_int    zero_pcg_iters;    /* consecutive 0-iteration PCG solves */
    c_int    max_rounds;        /* true-residual restart rounds */

    /* Scalars on device */
    c_float *d_sigma;
    c_float *d_rho;

    /* Settings (host) */
    c_float sigma;
    c_float rho;
    c_int   max_iter;
    c_int   warm_start;
    c_int   use_preconditioner;
    c_int   polish;          /* 1 if solving polish system (different rho/sigma) */

    /* Status */
    c_int   iterations;
    c_int   converged;

    /* Pointers to OSQP's scaled residuals (for adaptive tolerance) */
    c_float *scaled_pri_res;
    c_float *scaled_dua_res;

} PcgSolver;

#ifdef __cplusplus
extern "C" {
#endif

/* Create PCG solver. P, A, At are borrowed from OSQPMatrix (not owned).
 * d_P_diag_ind is borrowed from OSQPMatrix. */
int  pcg_solver_create(PcgSolver* s, c_int n, c_int m,
                       const csr *P, const csr *A, const csr *At,
                       const c_int *d_P_diag_ind,
                       c_float sigma, c_float rho,
                       c_float *scaled_pri_res, c_float *scaled_dua_res);

void pcg_solver_destroy(PcgSolver* s);

/* Solve K * x = rhs, where K = P + sigma*I + A^T * R * A.
 * d_b is the full RHS (size n+m): first n entries are b1 (x part),
 * last m entries are b2 (z part). PCG computes d_rhs = b1 + A^T * (rho * b2).
 * On return, d_b[0:n] = solution x, d_b[n:n+m] = A*x. */
int  pcg_solve(PcgSolver* s, c_float *d_b, c_int admm_iter);

void pcg_update_preconditioner(PcgSolver* s);

void pcg_update_rho(PcgSolver* s, c_float new_rho);
void pcg_update_rho_vec(PcgSolver* s, const c_float *d_rho_vec);

void pcg_warm_start(PcgSolver* s, const c_float *d_x0);

#ifdef __cplusplus
}
#endif

#endif /* PCG_SOLVER_H */
