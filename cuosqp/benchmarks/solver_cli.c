/**
 *  cuosqp CLI — reads QP from binary file, solves, prints result.
 *
 *  Binary format (int32 header, float32/float64 values):
 *   int32: magic, n, m, P_nnz, A_nnz, dtype
 *   dtype=0: float32 values; dtype=1: float64 values
 *   q[n]
 *   P_x[P_nnz], int32 P_i[P_nnz], int32 P_p[n+1]
 *   l[m], u[m]
 *   A_x[A_nnz], int32 A_i[A_nnz], int32 A_p[n+1]
 *
 *  Extended format: if A_nnz == -1, then:
 *   float32: custom_rho, custom_sigma, custom_eps
 *   int32: actual A_nnz, then normal data follows
 *
 *  Output: n wire-precision values + "\nstatus,iter,setup_ms,solve_ms,total_ms"
 */

#include "osqp.h"
#include "types.h"
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <time.h>

#define CUOSQP_CLI_MAGIC 0x43555150

#if defined(IS_WINDOWS) || defined(_WIN32)
    #include <io.h>
    #include <fcntl.h>
    #include <windows.h>
#endif

#ifdef CUDA_SUPPORT
    #include <cuda_runtime.h>
#endif

static double now_ms(void) {
#if defined(IS_WINDOWS) || defined(_WIN32)
    LARGE_INTEGER freq;
    LARGE_INTEGER count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
#endif
}

/* Never pass partially read, uninitialized data to the solver. */
static void rd_exact(FILE *f, void *data, size_t size, size_t count) {
    if (fread(data, size, count, f) != count) {
        fprintf(stderr, "truncated or unreadable problem file\n");
        exit(1);
    }
}
static void *rd_alloc(size_t count, size_t size) {
    if (count > ((size_t)-1) / size) {
        fprintf(stderr, "problem allocation size overflow\n");
        exit(1);
    }
    void *data = malloc(count ? count * size : 1);
    if (!data) {
        fprintf(stderr, "cannot allocate problem data\n");
        exit(1);
    }
    return data;
}
static void rd_i32(FILE *f, int *v) { rd_exact(f, v, 4, 1); }
static void rd_f32(FILE *f, float *v) { rd_exact(f, v, 4, 1); }
/* Read int32 index arrays and widen to c_int. c_int is 64-bit under DLONG
 * (the CPU build default), so returning raw int* would be re-interpreted as
 * 64-bit and cause out-of-bounds access. */
static c_int *rd_i32s(FILE *f, int n) {
    c_int *a = rd_alloc((size_t)n, sizeof(c_int));
    int *tmp = rd_alloc((size_t)n, 4);
    rd_exact(f, tmp, 4, (size_t)n);
    for (int i = 0; i < n; i++) a[i] = (c_int)tmp[i];
    free(tmp);
    return a;
}
/* Convert float32/float64 wire values to the configured c_float type. */
static c_float *rd_vals(FILE *f, int n, int dtype) {
    c_float *a = rd_alloc((size_t)n, sizeof(c_float));
    if (dtype == 1) {
        double *tmp = rd_alloc((size_t)n, 8);
        rd_exact(f, tmp, 8, (size_t)n);
        for (int i = 0; i < n; i++) a[i] = (c_float)tmp[i];
        free(tmp);
    } else {
        float *tmp = rd_alloc((size_t)n, 4);
        rd_exact(f, tmp, 4, (size_t)n);
        for (int i = 0; i < n; i++) a[i] = (c_float)tmp[i];
        free(tmp);
    }
    return a;
}

static void wr_vals(FILE *f, const c_float *a, int n, int dtype) {
    for (int i = 0; i < n; i++) {
        if (dtype == 1) {
            double v = (double)a[i];
            fwrite(&v, sizeof(double), 1, f);
        } else {
            float v = (float)a[i];
            fwrite(&v, sizeof(float), 1, f);
        }
    }
}

int main(int argc, char **argv) {
#ifdef IS_WINDOWS
    _setmode(_fileno(stdout), _O_BINARY);
#elif defined(_WIN32)
    /* Windows: force binary mode for stdout so fwrite of float data
     * is not interrupted by 0x1A (Ctrl-Z) bytes being treated as EOF. */
    _setmode(_fileno(stdout), 0x8000);  /* _O_BINARY = 0x8000 */
    _setmode(_fileno(stdin),  0x8000);
#endif
    if (argc < 2) { fprintf(stderr, "Usage: solver_cli <problem.bin>\n"); return -1; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return -1; }

    int first, n, m, P_nnz, A_nnz, dtype = 0;
    rd_i32(f, &first);
    if (first == CUOSQP_CLI_MAGIC) {
        rd_i32(f, &n); rd_i32(f, &m); rd_i32(f, &P_nnz);
        rd_i32(f, &A_nnz); rd_i32(f, &dtype);
    } else {
        n = first;
        rd_i32(f, &m); rd_i32(f, &P_nnz); rd_i32(f, &A_nnz);
    }
    if (dtype != 0 && dtype != 1) {
        fprintf(stderr, "unsupported value dtype: %d\n", dtype);
        fclose(f);
        return -1;
    }
    if (n <= 0 || n == INT_MAX || m < 0 || P_nnz < 0 || A_nnz < -2) {
        fprintf(stderr, "invalid dimensions in problem file\n");
        fclose(f);
        return 1;
    }

    int has_rho_sigma = 0;
    float custom_rho = 0.1f, custom_sigma = 0.1f;
    int use_prox = 0, n_prox = 0;
    float kappa_dev = 0.0f, kappa_pair = 0.0f;
    c_float *prox_v = NULL;
    float custom_eps = -1.0f;
    if (A_nnz == -1) {
        rd_f32(f, &custom_rho); rd_f32(f, &custom_sigma); rd_f32(f, &custom_eps);
        rd_i32(f, &A_nnz);
        has_rho_sigma = 1;
    }
    else if (A_nnz == -2) {
        rd_i32(f, &use_prox); rd_i32(f, &n_prox);
        rd_f32(f, &kappa_dev); rd_f32(f, &kappa_pair);
        rd_f32(f, &custom_rho); rd_f32(f, &custom_sigma); rd_f32(f, &custom_eps);
        rd_i32(f, &A_nnz);
        has_rho_sigma = 1;
        if (use_prox != 1 || n_prox <= 0 || n_prox > n || n_prox > m) {
            fprintf(stderr, "invalid proximal block dimensions\n");
            fclose(f);
            return 1;
        }
        /* read reference portfolio v (n_prox float32 -> widen to c_float) */
        prox_v = rd_vals(f, n_prox, dtype);
    }

    if (A_nnz < 0) {
        fprintf(stderr, "invalid dimensions in problem file\n");
        fclose(f);
        return 1;
    }

    c_float *q = rd_vals(f, n, dtype);
    c_float *P_x = rd_vals(f, P_nnz, dtype);
    c_int *P_i = rd_i32s(f, P_nnz);
    c_int *P_p = rd_i32s(f, n + 1);
    c_float *l = rd_vals(f, m, dtype);
    c_float *u = rd_vals(f, m, dtype);
    c_float *A_x = rd_vals(f, A_nnz, dtype);
    c_int *A_i = rd_i32s(f, A_nnz);
    c_int *A_p = rd_i32s(f, n + 1);
    fclose(f);

    csc *P = malloc(sizeof(csc)), *A = malloc(sizeof(csc));
    P->m = n; P->n = n; P->nz = P_nnz; P->nzmax = P_nnz;
    P->x = P_x; P->i = P_i; P->p = P_p;
    A->m = m; A->n = n; A->nz = A_nnz; A->nzmax = A_nnz;
    A->x = A_x; A->i = A_i; A->p = A_p;

    OSQPSettings *st = malloc(sizeof(OSQPSettings));
    osqp_set_default_settings(st);
    st->verbose = 0;
    /* When the caller passes rho/sigma (portfolio path), use a tighter
     * tolerance and a shorter adaptive-rho interval so the penalty adapts
     * before the default check at iter 25 misreports convergence; cap
     * max_iter so very large single-precision problems return instead of
     * spinning. eps=1e-4 is ~10x tighter than the OSQP default but stays
     * above the single-precision noise floor. */
    st->max_iter = 20000;
    {
        const char *max_iter_env = getenv("CUOSQP_MAX_ITER");
        if (max_iter_env && max_iter_env[0]) {
            int max_iter = atoi(max_iter_env);
            if (max_iter > 0) st->max_iter = max_iter;
        }
    }
    /* Always disable scaled_termination: the portfolio downside-risk rows
     * are poorly scaled, and scaled residuals report premature convergence. */
    st->scaled_termination = 0;
    if (has_rho_sigma) {
        st->rho = custom_rho; st->sigma = custom_sigma;
        if (custom_eps > 0.0) {
            st->eps_abs = custom_eps;
            st->eps_rel = custom_eps;
        } else {
#ifdef DFLOAT
            st->eps_abs = 1e-4; st->eps_rel = 1e-4;
#else
            st->eps_abs = 1e-6; st->eps_rel = 1e-6;
#endif
        }
        st->adaptive_rho_interval = 10;
    }
    st->check_termination = 5;
    if (use_prox) {
        st->use_prox = 1;
        st->n_prox = n_prox;
        st->kappa_dev = kappa_dev;
        st->kappa_pair = kappa_pair;
        /* Disable scaling and adaptive rho: prox operators operate in
         * the original problem space, so scaling would break the L1 weights. */
        st->scaling = 0;
        st->adaptive_rho = 0;
        c_float prox_eps = (custom_eps > 0.0) ? custom_eps : 1e-4;
        if (kappa_pair > 0) {
            /* SLOPE prox: over-relaxation causes premature convergence,
             * use alpha=1.0 and tighter tolerance */
            st->alpha = 1.0;
            st->eps_abs = prox_eps;
            st->eps_rel = prox_eps;
        } else {
            /* Soft-threshold only: over-relaxation is safe and fast */
            st->alpha = 1.6;
            st->eps_abs = prox_eps;
            st->eps_rel = prox_eps;
        }
    }

#ifdef CUDA_SUPPORT
    st->linsys_solver = CUDA_PCG_SOLVER;
    st->algebra_device = 0;
#else
    st->linsys_solver = QDLDL_SOLVER;
    st->algebra_device = -1;
#endif

    OSQPSolver *sol = NULL;

    /* Ruiz row scaling for prox mode: normalize each row of A so max|entry|=1.
     * Without this, return-contribution rows (coeff ~0.01) are invisible next
     * to weight-bound rows (coeff 1.0), causing constraint violation growth. */
    if (use_prox) {
        c_float *row_max = (c_float*)calloc(m, sizeof(c_float));
        for (int j = 0; j < n; j++)
            for (int k = A->p[j]; k < A->p[j+1]; k++) {
                int row = A->i[k];
                c_float av = fabs(A->x[k]);
                if (av > row_max[row]) row_max[row] = av;
            }
        for (int i = 0; i < m; i++)
            row_max[i] = (row_max[i] > 1e-12) ? 1.0 / row_max[i] : 1.0;
        for (int j = 0; j < n; j++)
            for (int k = A->p[j]; k < A->p[j+1]; k++)
                A->x[k] *= row_max[A->i[k]];
        for (int i = 0; i < m; i++) { l[i] *= row_max[i]; u[i] *= row_max[i]; }
        free(row_max);
    }

    double t_setup0 = now_ms();
    int exit_code = 0;
    int ef = osqp_setup(&sol, P, q, A, l, u, m, n, st);
    double setup_ms = now_ms() - t_setup0;
    if (ef) {
        fprintf(stdout, "\nsetup_failed_%d,0,0.0", ef);
        free(st); free(P); free(A);
        exit_code = 3;
        goto cleanup;
    }

    double t_solve0 = now_ms();

    /* Copy reference portfolio into workspace (setup allocated prox_v) */
    if (use_prox && prox_v && sol->work && sol->work->prox_v) {
        for (int i = 0; i < n_prox; i++) sol->work->prox_v[i] = prox_v[i];
    }

    osqp_solve(sol);
#ifdef CUDA_SUPPORT
    cudaDeviceSynchronize();
#endif
    double solve_ms = now_ms() - t_solve0;
    double total_ms = setup_ms + solve_ms;

    /* Output solution vector FIRST (binary, fixed size) */
    if (sol->solution && sol->solution->x) {
        wr_vals(stdout, sol->solution->x, n, dtype);
    }
    /* Then text status line */
    fprintf(stdout, "\n%s,%d,%.3f,%.3f,%.3f",
            sol->info->status, (int)sol->info->iter,
            setup_ms, solve_ms, total_ms);

    osqp_cleanup(sol);
    free(st); free(P); free(A);

cleanup:
    free(q); free(P_x); free(P_i); free(P_p);
    free(l); free(u); free(A_x); free(A_i); free(A_p);
    if (prox_v) free(prox_v);
    return exit_code;
}
