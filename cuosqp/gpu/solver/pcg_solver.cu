/**
 *  cuosqp_1 - PCG solver CUDA implementation (CUDA algebra version)
 *
 *  Operates directly on device pointers from OSQPMatrix (csr) and
 *  OSQPVectorf (d_val). No host-device bridging.
 *
 *  Matches cuOSQP's PCG algorithm: RESIDUAL_STRATEGY tolerance,
 *  Jacobi preconditioner, max_iter=20.
 */
#include "pcg_solver.h"
#include "pcg_constants.h"
#include "../cuda_config.h"
#include "../cuda_algebra/cuda_vec.h"
#include "../cuda_algebra/csr.h"
#include "../cuda_utils.h"
#include "../memory.h"
#include <cuda_runtime.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#define THREADS_PER_BLOCK 256

/* ────────────────────────────────────────────────────────────
 *  Adaptive PCG tolerance (RESIDUAL_STRATEGY, matching cuOSQP)
 * ──────────────────────────────────────────────────────────── */
static c_float compute_pcg_tolerance(PcgSolver* s, c_int admm_iter,
                                      c_float rhs_norm_host) {
    /* First ADMM iteration: eps = rhs_norm * reduction_factor, return early */
    if (admm_iter == 1) {
        if (rhs_norm_host < (c_float)PCG_TOL_MIN) s->eps_prev = 1.0;
        else s->eps_prev = rhs_norm_host * s->reduction_factor;
        return s->eps_prev;
    }
    /* If PCG did too many zero-iteration solves, tighten tolerance */
    if (s->zero_pcg_iters >= (c_int)PCG_REDUCTION_THRESH) {
        s->reduction_factor /= 2.0;
        s->zero_pcg_iters = 0;
    }
    /* eps = reduction_factor * sqrt(prim * dual); monotonic decrease */
    c_float prim = s->scaled_pri_res ? *s->scaled_pri_res : 0.0;
    c_float dual = s->scaled_dua_res ? *s->scaled_dua_res : 0.0;
    c_float eps = s->reduction_factor * (c_float)sqrt((double)prim * (double)dual);
    if (eps > s->eps_prev) eps = s->eps_prev;
    if (eps < s->tol_min) eps = s->tol_min;
    s->eps_prev = eps;
    return eps;
}

/* ────────────────────────────────────────────────────────────
 *  pcg_solver_create
 *  Borrows P, A, At, d_P_diag_ind from OSQPMatrix (not owned).
 *  Allocates its own work vectors and preconditioner intermediates.
 * ──────────────────────────────────────────────────────────── */
int pcg_solver_create(PcgSolver* s, c_int n, c_int m,
                       const csr *P, const csr *A, const csr *At,
                       const c_int *d_P_diag_ind,
                       c_float sigma, c_float rho,
                       c_float *scaled_pri_res, c_float *scaled_dua_res) {
    memset(s, 0, sizeof(PcgSolver));
    s->n = n; s->m = m;
    s->P = P; s->A = A; s->At = At;
    s->d_P_diag_ind = d_P_diag_ind;
    s->sigma = sigma; s->rho = rho;
    s->scaled_pri_res = scaled_pri_res;
    s->scaled_dua_res = scaled_dua_res;
    s->max_iter = PCG_MAX_ITER;
    s->warm_start = PCG_WARM_START;
    s->use_preconditioner = 1;
    s->eps_prev = 1.0;
    s->reduction_factor = PCG_REDUCTION_FACTOR;
    s->tol_min = (c_float)PCG_TOL_MIN;
    const char* tol_override = getenv("CUOSQP_PCG_TOL_MIN");
    if (tol_override && tol_override[0]) {
        double value = atof(tol_override);
        if (value > 0.0) {
            s->tol_min = (c_float)value;
        }
    }
    s->max_rounds = 4;
    const char* rounds_override = getenv("CUOSQP_PCG_ROUNDS");
    if (rounds_override && rounds_override[0]) {
        int value = atoi(rounds_override);
        if (value > 0 && value <= 32) {
            s->max_rounds = value;
        }
    }
    s->zero_pcg_iters = 0;

    /* Ensure CUDA context is initialized */
    if (!g_cuda_ctx.cublas) cuda_context_create(&g_cuda_ctx);

    /* Work vectors */
    s->d_x   = (c_float*)gpu_alloc_zero(n * sizeof(c_float));
    s->d_r   = (c_float*)gpu_alloc(n * sizeof(c_float));
    s->d_p   = (c_float*)gpu_alloc(n * sizeof(c_float));
    s->d_y   = (c_float*)gpu_alloc(n * sizeof(c_float));
    s->d_Kp  = (c_float*)gpu_alloc(n * sizeof(c_float));
    s->d_rhs = (c_float*)gpu_alloc(n * sizeof(c_float));
    if (!s->d_x || !s->d_r || !s->d_p || !s->d_y || !s->d_Kp || !s->d_rhs)
        return 1;
    if (m > 0) {
        s->d_z = (c_float*)gpu_alloc(m * sizeof(c_float));
        s->d_Ax = (c_float*)gpu_alloc(m * sizeof(c_float));
        if (!s->d_z || !s->d_Ax) return 1;
    } else {
        s->d_z = NULL;
        s->d_Ax = NULL;
    }

    /* Preconditioner */
    s->d_diag_precond     = (c_float*)gpu_alloc(n * sizeof(c_float));
    s->d_diag_precond_inv = (c_float*)gpu_alloc(n * sizeof(c_float));
    s->d_AtRA_diag        = (c_float*)gpu_alloc(n * sizeof(c_float));
    s->d_AtA_diag         = (c_float*)gpu_alloc(n * sizeof(c_float));
    if (!s->d_diag_precond || !s->d_diag_precond_inv ||
        !s->d_AtRA_diag || !s->d_AtA_diag) return 1;

    /* Cache At values squared (for vector-rho preconditioner updates) */
    if (At && At->nnz > 0) {
        s->d_At_vals_sq = (c_float*)gpu_alloc(At->nnz * sizeof(c_float));
        if (!s->d_At_vals_sq) return 1;
        /* d_At_vals_sq[k] = At.val[k]^2 */
        cuda_vec_ew_prod(s->d_At_vals_sq, At->val, At->val, At->nnz);
    } else {
        s->d_At_vals_sq = NULL;
    }

    /* Scalar device storage */
    s->d_sigma = (c_float*)gpu_alloc(sizeof(c_float));
    s->d_rho   = (c_float*)gpu_alloc(sizeof(c_float));
    if (!s->d_sigma || !s->d_rho) return 1;
    cuda_float sig_val = (cuda_float)sigma, rho_val = (cuda_float)rho;
    CUOSQP_CHECK(cudaMemcpy(s->d_sigma, &sig_val, sizeof(cuda_float), cudaMemcpyHostToDevice));
    CUOSQP_CHECK(cudaMemcpy(s->d_rho,   &rho_val, sizeof(cuda_float), cudaMemcpyHostToDevice));

    s->d_rho_vec = NULL;
    s->use_rho_vec = 0;
    s->d_AtA_diag_computed = 0;

    /* Compute initial preconditioner (also computes d_AtA_diag cache) */
    pcg_update_preconditioner(s);

    return 0;
}

/* ────────────────────────────────────────────────────────────
 *  pcg_solver_destroy
 *  Frees only the memory owned by PCG (work vectors + preconditioner).
 *  Does NOT free P, A, At, d_P_diag_ind (owned by OSQPMatrix).
 * ──────────────────────────────────────────────────────────── */
void pcg_solver_destroy(PcgSolver* s) {
    if (!s) return;
    if (s->d_x)               gpu_free(s->d_x);
    if (s->d_r)               gpu_free(s->d_r);
    if (s->d_p)               gpu_free(s->d_p);
    if (s->d_y)               gpu_free(s->d_y);
    if (s->d_Kp)              gpu_free(s->d_Kp);
    if (s->d_rhs)             gpu_free(s->d_rhs);
    if (s->d_z)               gpu_free(s->d_z);
    if (s->d_Ax)              gpu_free(s->d_Ax);
    if (s->d_diag_precond)    gpu_free(s->d_diag_precond);
    if (s->d_diag_precond_inv)gpu_free(s->d_diag_precond_inv);
    if (s->d_AtRA_diag)       gpu_free(s->d_AtRA_diag);
    if (s->d_AtA_diag)        gpu_free(s->d_AtA_diag);
    if (s->d_At_vals_sq)      gpu_free(s->d_At_vals_sq);
    if (s->d_sigma)           gpu_free(s->d_sigma);
    if (s->d_rho)             gpu_free(s->d_rho);
    /* d_rho_vec is aliased, not owned */
}

/* ────────────────────────────────────────────────────────────
 *  KKT matrix-vector product: y = (P + sigma*I + A^T R A) * x
 *  All vectors in device memory.
 * ──────────────────────────────────────────────────────────── */
static void kkt_matvec(PcgSolver* s, const c_float* d_x, c_float* d_y) {
    c_int n = s->n, m = s->m;

    /* y = sigma * x */
    CUOSQP_CHECK(cudaMemcpy(d_y, d_x, n * sizeof(c_float), cudaMemcpyDeviceToDevice));
    cuda_vec_mult_sc(d_y, s->sigma, n);

    /* y += P * x  (P is full symmetric CSR) */
    csr_spmv(s->P, d_x, d_y, 1.0f, 1.0f);

    if (m == 0) return;

    /* z = rho * A * x  (scalar rho: alpha=rho in one spmv, matching cuOSQP
     * to avoid extra floating point op from separate cublasSscal) */
    if (s->use_rho_vec) {
        csr_spmv(s->A, d_x, s->d_z, 1.0f, 0.0f);
        cuda_vec_ew_prod(s->d_z, s->d_z, s->d_rho_vec, m);
    } else {
        cuda_float rv = (cuda_float)s->rho;
        csr_spmv(s->A, d_x, s->d_z, rv, 0.0f);
    }

    /* y += A^T * z  (At is precomputed CSR) */
    csr_spmv(s->At, s->d_z, d_y, 1.0f, 1.0f);
}

/* ────────────────────────────────────────────────────────────
 *  Compute Jacobi preconditioner: M = sigma + diag(P) + diag(A^T R A)
 *
 *  cuosqp_1 improvement over cuOSQP:
 *    - Cache d_AtA_diag = diag(A^T A) once at create time
 *    - For scalar rho updates, d_AtRA = rho * d_AtA_diag (one scal op)
 *      instead of recomputing segmented_sum every time
 *    - For vector rho, still need segmented_sum (rho varies per row)
 * ──────────────────────────────────────────────────────────── */

/* Kernel: dst[i] = max(src[i], floor) */
__global__ void ew_max_scalar_kernel(c_float *dst, const c_float *src,
                                      c_float floor, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (src[i] > floor) ? src[i] : floor;
}

/* Kernel: combine: diag = sigma + diag_P + AtRA */
__global__ void combine_precond_kernel(c_float *diag, const c_float *diag_P,
                                        const c_float *AtRA, c_float sigma, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) diag[i] = sigma + diag_P[i] + AtRA[i];
}

/* Kernel: inv[i] = 1.0 / src[i] */
__global__ void reciprocal_kernel(c_float *dst, const c_float *src, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 1.0f / src[i];
}

void pcg_update_preconditioner(PcgSolver* s) {
    c_int n = s->n, m = s->m;
    int bs = THREADS_PER_BLOCK;
    int nb = (n + bs - 1) / bs;

    /* 1. Extract diag(P) into d_diag_precond (temporarily) */
    if (s->d_P_diag_ind) {
        csr_extract_diag(s->P, s->d_diag_precond, s->d_P_diag_ind);
    } else {
        cuda_vec_set_sc(s->d_diag_precond, 0.0f, n);
    }

    /* 2. Compute d_AtRA_diag = diag(A^T R A).
     *    Always use segmented_sum (matching cuOSQP) — no d_AtA_diag caching,
     *    to keep identical floating point accumulation order. */
    if (m > 0 && s->At && s->At->nnz > 0) {
        if (s->use_rho_vec) {
            /* Vector rho: gather rho indexed by At.col_ind, multiply by At_vals_sq,
             * then segmented_sum by At.row_ind. */
            c_float *d_tmp = (c_float*)gpu_alloc(s->At->nnz * sizeof(c_float));
            cuda_vec_gather(s->At->nnz, s->d_rho_vec, d_tmp, s->At->col_ind);
            cuda_vec_ew_prod(d_tmp, d_tmp, s->d_At_vals_sq, s->At->nnz);
            cuda_vec_segmented_sum(d_tmp, s->At->row_ind, s->d_AtRA_diag, n, s->At->nnz);
            gpu_free(d_tmp);
        } else {
            /* Scalar rho: tmp[k] = rho * At.val[k]^2, then segmented_sum.
             * (Multiply by rho BEFORE segmented_sum, matching cuOSQP's
             *  cuda_vec_add_scaled(d_AtRA, d_AtA, NULL, rho, 0.0) which
             *  computes rho*AtA_diag via cublas after segmented_sum.
             *  However the accumulation order inside segmented_sum is the
             *  same; only the final rho multiplication differs by order.)
             *  To match exactly: first segmented_sum of At_vals_sq -> d_AtA,
             *  then d_AtRA = rho * d_AtA_diag via cublasSscal. */
            cuda_vec_segmented_sum(s->d_At_vals_sq, s->At->row_ind,
                                    s->d_AtRA_diag, n, s->At->nnz);
            cuda_vec_mult_sc(s->d_AtRA_diag, s->rho, n);
        }
    } else {
        cuda_vec_set_sc(s->d_AtRA_diag, 0.0f, n);
    }

    /* 3. diag_precond = sigma + diag(P) + AtRA_diag */
    combine_precond_kernel<<<nb, bs>>>(s->d_diag_precond, s->d_diag_precond,
                                        s->d_AtRA_diag, (c_float)s->sigma, n);
    CUOSQP_CHECK(cudaGetLastError());

    /* 4. Clamp to >= 1e-8 */
    ew_max_scalar_kernel<<<nb, bs>>>(s->d_diag_precond, s->d_diag_precond, 1e-8f, n);
    CUOSQP_CHECK(cudaGetLastError());

    /* 5. Inverse */
    reciprocal_kernel<<<nb, bs>>>(s->d_diag_precond_inv, s->d_diag_precond, n);
    CUOSQP_CHECK(cudaGetLastError());
}

/* ────────────────────────────────────────────────────────────
 *  pcg_solve: solve K * x = rhs, where K = P + sigma*I + A^T R A
 *
 *  d_b: full RHS (size n+m) — first n entries are b1 (x part),
 *       last m entries are b2 (z part). PCG computes:
 *         d_rhs = b1 + A^T * (rho * b2)
 *       then solves K * x = d_rhs.
 *  On return: d_b[0:n] = solution x, d_b[n:n+m] = A*x.
 * ──────────────────────────────────────────────────────────── */
int pcg_solve(PcgSolver* s, c_float *d_b, c_int admm_iter) {
    // An early failure must never retain a preceding solve's success status.
    s->converged = 0;
    s->iterations = 0;
    c_int n = s->n, m = s->m;

    /* Compute RHS: d_rhs = b1 + A^T * (rho * b2) */
    CUOSQP_CHECK(cudaMemcpy(s->d_rhs, d_b, n * sizeof(c_float), cudaMemcpyDeviceToDevice));
    if (m > 0) {
        /* d_z = b2 */
        CUOSQP_CHECK(cudaMemcpy(s->d_z, d_b + n, m * sizeof(c_float), cudaMemcpyDeviceToDevice));
        /* d_z *= rho (scalar or vector) */
        if (s->use_rho_vec) {
            cuda_vec_ew_prod(s->d_z, s->d_z, s->d_rho_vec, m);
        } else {
            cuda_vec_mult_sc(s->d_z, s->rho, m);
        }
        /* d_rhs += A^T * d_z */
        csr_spmv(s->At, s->d_z, s->d_rhs, 1.0f, 1.0f);
    }

    /* Initial x: warm start or zero */
    if (!s->warm_start || admm_iter == 0) {
        cuda_vec_set_sc(s->d_x, 0.0f, n);
    }
    /* (else: d_x retains previous solution as warm start) */

    /* r = K*x - rhs  (we compute r = K*x, then r -= rhs) */
    kkt_matvec(s, s->d_x, s->d_r);
    cuda_vec_add_scaled(s->d_r, s->d_r, s->d_rhs, 1.0f, -1.0f, n);

    /* r_norm */
    c_float r_norm_host;
    cuda_vec_norm_inf(s->d_r, n, &r_norm_host);
    if (isnan(r_norm_host) || isinf(r_norm_host)) return 1;

    /* rhs_norm for tolerance */
    c_float rhs_norm;
    cuda_vec_norm_inf(s->d_rhs, n, &rhs_norm);

    /* y = M^{-1} * r */
    cuda_vec_ew_prod(s->d_y, s->d_diag_precond_inv, s->d_r, n);

    /* p = -y */
    CUOSQP_CHECK(cudaMemcpy(s->d_p, s->d_y, n * sizeof(c_float), cudaMemcpyDeviceToDevice));
    cuda_vec_mult_sc(s->d_p, -1.0f, n);

    /* rTy = r^T * y */
    c_float rTy_host;
    cuda_vec_prod(s->d_r, s->d_y, n, &rTy_host);

    /* eps */
    c_float eps = compute_pcg_tolerance(s, admm_iter, rhs_norm);

    /* Helper: recompute true residual r = K*x - rhs, sync r/y/p/rTy.
       Used when recursive r appears converged but may have drifted due
       to float precision loss (critical for ill-conditioned KKT at large n).
       This resets p = -y, effectively restarting PCG with a fresh Krylov
       subspace while keeping the current x estimate. */
    #define RECOMPUTE_TRUE_RESIDUAL() do {                                    \
        kkt_matvec(s, s->d_x, s->d_Kp);                                       \
        cuda_vec_add_scaled(s->d_Kp, s->d_Kp, s->d_rhs, 1.0f, -1.0f, n);      \
        cuda_vec_norm_inf(s->d_Kp, n, &r_norm_host);                          \
        cuda_vec_copy_d2d(s->d_r, s->d_Kp, n);                                \
        cuda_vec_ew_prod(s->d_y, s->d_diag_precond_inv, s->d_r, n);           \
        cuda_vec_prod(s->d_r, s->d_y, n, &rTy_host);                          \
        cuda_vec_copy_d2d(s->d_p, s->d_y, n);                                 \
        cuda_vec_mult_sc(s->d_p, -1.0f, n);                                   \
    } while (0)

    /* If initial recursive r_norm already below eps, verify with true residual. */
    if (r_norm_host <= eps && r_norm_host > 0.0f) {
        RECOMPUTE_TRUE_RESIDUAL();
    }

    /* PCG main loop with post-loop true residual verification.
     *
     * cuosqp_1 improvement over cuOSQP:
     *   cuOSQP relies solely on the recursive residual r for convergence
     *   check. In single precision, the recursive r can drift below eps
     *   while the true residual ||Kx - rhs|| remains large (especially for
     *   ill-conditioned KKT systems like Portfolio at n=1e7). cuOSQP avoids
     *   this because its recursive r drifts slower; ours drifts faster due
     *   to subtle floating point differences in the KKT matvec.
     *
     *   Our fix: run PCG uninterrupted (preserve conjugacy), then after the
     *   loop, if PCG "converged" early (iter < max_iter), verify the true
     *   residual. If it's still above eps, restart PCG (reset p = -y) and
     *   run another round. At most 2 rounds total.
     *
     *   This keeps well-conditioned problems (SVM, Control, etc.) as fast as
     *   cuOSQP (1 round, no restart), while rescuing ill-conditioned problems
     *   (Portfolio n=1e7) that would otherwise stagnate. */
    c_int iter = 0;
    c_int round = 0;
    c_int true_converged = 0;

    while (round < s->max_rounds) {
        c_int round_limit = s->max_iter * (round + 1);
        /* Run PCG uninterrupted to preserve Krylov subspace conjugacy */
        while (r_norm_host > eps && iter < round_limit) {
            kkt_matvec(s, s->d_p, s->d_Kp);

            c_float pKp_host;
            cuda_vec_prod(s->d_p, s->d_Kp, n, &pKp_host);

            /* pKp == 0 (p in null space of K) or NaN -> PCG has broken down.
             * Bail out as failed instead of producing alpha = NaN, which
             * would silently poison the whole solution vector. */
            if (isnan(pKp_host) || isinf(pKp_host) || pKp_host <= 0.0f) {
                s->iterations = iter;
                s->converged = 0;
                return 1;
            }
            c_float alpha = rTy_host / pKp_host;
            cuda_vec_add_scaled(s->d_x, s->d_x, s->d_p, 1.0f, alpha, n);
            cuda_vec_add_scaled(s->d_r, s->d_r, s->d_Kp, 1.0f, alpha, n);

            cuda_vec_ew_prod(s->d_y, s->d_diag_precond_inv, s->d_r, n);

            c_float rTy_new;
            cuda_vec_prod(s->d_r, s->d_y, n, &rTy_new);

            c_float beta = rTy_new / rTy_host;
            cuda_vec_mult_sc(s->d_p, beta, n);
            cuda_vec_add_scaled(s->d_p, s->d_p, s->d_y, 1.0f, -1.0f, n);

            rTy_host = rTy_new;
            cuda_vec_norm_inf(s->d_r, n, &r_norm_host);
            if (isnan(r_norm_host) || isinf(r_norm_host)) {
                s->iterations = iter + 1;
                s->converged = 0;
                return 1;
            }
            iter++;
        }

        /* Exhausted this round's iteration budget. */
        if (r_norm_host > eps) {
            break;
        }

        /* Recursive residual converged; verify against the true residual. */
        RECOMPUTE_TRUE_RESIDUAL();
        if (r_norm_host <= eps) {
            true_converged = 1;
            break;
        }
        round++;
    }

    #undef RECOMPUTE_TRUE_RESIDUAL

    s->iterations = iter;
    s->converged = true_converged;
    if (iter == 0) s->zero_pcg_iters++;
    else            s->zero_pcg_iters = 0;

    if (getenv("CUOSQP_VERIFY_PCG")) {
        c_float true_r;
        kkt_matvec(s, s->d_x, s->d_Kp);
        cuda_vec_add_scaled(s->d_Kp, s->d_Kp, s->d_rhs, 1.0f, -1.0f, n);
        cuda_vec_norm_inf(s->d_Kp, n, &true_r);
        fprintf(stderr,
                "    [pcg] admm=%lld iter=%d rec_r=%.4g true_r=%.4g "
                "eps=%.4g rhs=%.4g\n",
                (long long)admm_iter, (int)iter,
                (double)r_norm_host, (double)true_r, (double)eps,
                (double)rhs_norm);
    }

    /* Copy solution x back to d_b[0:n] */
    CUOSQP_CHECK(cudaMemcpy(d_b, s->d_x, n * sizeof(c_float), cudaMemcpyDeviceToDevice));

    /* Compute z = A * x in aligned storage, then copy to the possible
       offset view at d_b[n:n+m].  cuSPARSE may issue 16-byte vector stores,
       while d_b+n is only guaranteed to be naturally aligned for c_float. */
    if (m > 0) {
        csr_spmv(s->A, s->d_x, s->d_Ax, 1.0f, 0.0f);
        CUOSQP_CHECK(cudaMemcpy(d_b + n, s->d_Ax,
                                m * sizeof(c_float),
                                cudaMemcpyDeviceToDevice));
    }

    return (c_int)iter;
}

/* ────────────────────────────────────────────────────────────
 *  pcg_update_rho: scalar rho changed; recompute preconditioner.
 *  Cheap with cached d_AtA_diag (one cublasSscal, no segmented_sum).
 * ──────────────────────────────────────────────────────────── */
void pcg_update_rho(PcgSolver* s, c_float new_rho) {
    s->rho = new_rho;
    cuda_float rv = (cuda_float)new_rho;
    CUOSQP_CHECK(cudaMemcpy(s->d_rho, &rv, sizeof(cuda_float), cudaMemcpyHostToDevice));
    s->use_rho_vec = 0;
    /* d_rho_vec aliased pointer kept but unused */
    pcg_update_preconditioner(s);
}

/* ────────────────────────────────────────────────────────────
 *  pcg_update_rho_vec: switch to vector rho mode.
 *  Aliases d_rho_vec (does not copy; OSQP owns rho_vec).
 * ──────────────────────────────────────────────────────────── */
void pcg_update_rho_vec(PcgSolver* s, const c_float *d_rho_vec) {
    s->d_rho_vec = (c_float *)d_rho_vec;  /* alias, not owned */
    s->use_rho_vec = 1;
    pcg_update_preconditioner(s);
}

/* ────────────────────────────────────────────────────────────
 *  pcg_warm_start: copy initial x into d_x.
 * ──────────────────────────────────────────────────────────── */
void pcg_warm_start(PcgSolver* s, const c_float *d_x0) {
    if (d_x0) {
        CUOSQP_CHECK(cudaMemcpy(s->d_x, d_x0, s->n * sizeof(c_float), cudaMemcpyDeviceToDevice));
    } else {
        cuda_vec_set_sc(s->d_x, 0.0f, s->n);
    }
}
