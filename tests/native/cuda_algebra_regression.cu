/* Small correctness checks; compile against either CUDA precision variant.
 * See tests/README.md for the build and run commands. */
#include "algebra_types.h"
#include "algebra_vector.h"
#include "algebra_matrix.h"
#include "cuda_utils.h"
#include "prox_gpu.h"
#include "pcg_solver.h"
#include <cmath>
#include <cstdio>
#include <cstring>

static int check(const c_float *actual, const c_float *expected, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(actual[i]) || std::fabs(actual[i] - expected[i]) > 1e-5) {
            std::fprintf(stderr, "index %d: got %.12g expected %.12g\n",
                         i, (double)actual[i], (double)expected[i]);
            return 1;
        }
    }
    return 0;
}

static int matrix_check(bool norms) {
    c_int ptr[] = {0, 2, 4}, idx[] = {0, 1, 0, 1};
    c_float values[] = {1, 3, 2, 4};
    csc input = {};
    input.m = input.n = 2;
    input.p = ptr; input.i = idx; input.x = values;
    input.nz = -1; input.nzmax = 4;
    OSQPMatrix *A = OSQPMatrix_new_from_csc(&input, 0);
    c_float ones[] = {1, 1}, left[] = {2, 3}, right[] = {5, 7};
    OSQPVectorf *x = OSQPVectorf_new(ones, 2);
    OSQPVectorf *y = OSQPVectorf_calloc(2);
    OSQPVectorf *L = OSQPVectorf_new(left, 2);
    OSQPVectorf *R = OSQPVectorf_new(right, 2);
    c_float actual[2];
    int failed = 0;
    if (norms) {
        const c_float expected[] = {3, 4};
        OSQPMatrix_col_norm_inf(A, y);
        OSQPVectorf_to_raw(actual, y);
        failed = check(actual, expected, 2);
    } else {
        const c_float forward[] = {76, 258}, transpose[] = {110, 224};
        OSQPMatrix_lmult_diag(A, L);
        OSQPMatrix_rmult_diag(A, R);
        OSQPMatrix_mult_scalar(A, 2);
        OSQPMatrix_Axpy(A, x, y, 1, 0);
        OSQPVectorf_to_raw(actual, y);
        failed = check(actual, forward, 2);
        OSQPMatrix_Atxpy(A, x, y, 1, 0);
        OSQPVectorf_to_raw(actual, y);
        failed |= check(actual, transpose, 2);
    }
    OSQPMatrix_free(A);
    OSQPVectorf_free(x); OSQPVectorf_free(y);
    OSQPVectorf_free(L); OSQPVectorf_free(R);
    return failed;
}

static int prox_check() {
    int failed = 0;
    for (int n = 2; n <= 3; ++n) {
        c_float input[] = {3, -1, 3}, reference[] = {1, 2, 3};
        const c_float expected[] = {2.5, -0.5, 3};
        OSQPVectorf *w = OSQPVectorf_new(input, n);
        const c_float *v = prox_gpu_get_dv(reference, n);
        prox_combined_gpu(OSQPVectorf_data(w), v, n, 0.5, 0, 1);
        c_float actual[3];
        OSQPVectorf_to_raw(actual, w);
        failed |= check(actual, expected, n);
        OSQPVectorf_free(w);
    }
    // Two noncommuting proximal maps require more than one Dykstra sweep.
    prox_gpu_free();
    c_float input[] = {3, -1}, reference[] = {2, -2};
    const c_float expected[] = {1.5, 0.5};
    OSQPVectorf *w = OSQPVectorf_new(input, 2);
    const c_float *v = prox_gpu_get_dv(reference, 2);
    prox_combined_gpu(OSQPVectorf_data(w), v, 2, 0.5, 2, 1);
    c_float actual[2];
    OSQPVectorf_to_raw(actual, w);
    failed |= check(actual, expected, 2);
    OSQPVectorf_free(w);
    prox_gpu_free();
    return failed;
}

static int pcg_check() {
    c_int ptr[] = {0, 1}, idx[] = {0};
    c_float value[] = {1};
    csc input = {};
    input.m = input.n = 1; input.p = ptr; input.i = idx; input.x = value;
    input.nz = -1; input.nzmax = 1;
    OSQPMatrix *P = OSQPMatrix_new_from_csc(&input, 1);
    PcgSolver solver;
    if (pcg_solver_create(&solver, 1, 0, P->S, NULL, NULL,
                          P->d_P_diag_ind, 1, 1, NULL, NULL)) return 1;
    OSQPVectorf *rhs = OSQPVectorf_new(value, 1);
    pcg_solve(&solver, OSQPVectorf_data(rhs), 0);
    int failed = !solver.converged;
    value[0] = NAN;
    OSQPVectorf_from_raw(rhs, value);
    pcg_solve(&solver, OSQPVectorf_data(rhs), 0);
    if (solver.converged || solver.iterations != 0) {
        std::fprintf(stderr, "nonfinite PCG solve retained a previous success\n");
        failed = 1;
    }
    OSQPVectorf_free(rhs);
    pcg_solver_destroy(&solver);
    OSQPMatrix_free(P);
    return failed;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: cuda_algebra_regression scale|norm|prox|pcg\n");
        return 2;
    }
    cuda_context_create(&g_cuda_ctx);
    int failed;
    if (std::strcmp(argv[1], "prox") == 0) failed = prox_check();
    else if (std::strcmp(argv[1], "pcg") == 0) failed = pcg_check();
    else if (std::strcmp(argv[1], "norm") == 0) failed = matrix_check(true);
    else if (std::strcmp(argv[1], "scale") == 0) failed = matrix_check(false);
    else failed = 2;
    CUOSQP_CHECK(cudaDeviceSynchronize());
    cuda_context_destroy(&g_cuda_ctx);
    return failed;
}
