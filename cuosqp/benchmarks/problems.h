/**
 *  cuosqp - Paper Benchmark Problem Generators
 *  7 problem classes from the paper: Control, Equality, Huber, Lasso,
 *  Portfolio, Random, SVM.
 *
 *  These are simplified O(n)-nonzeros stress generators in the seven
 *  problem-family names used by the paper. They are intended for a controlled
 *  CPU/GPU implementation comparison, not as an exact reproduction of the
 *  paper's benchmark instances. m = n for simplicity.
 */
#ifndef BENCH_PROBLEMS_H
#define BENCH_PROBLEMS_H

#include "osqp.h"
#include <stdlib.h>

/*******************************************************************************
 *  Helper: allocate and fill CSC sparse matrix
 *******************************************************************************/

static csc* make_csc(c_int m, c_int n, c_int nnz) {
    csc *M = (csc*)malloc(sizeof(csc));
    M->m = m; M->n = n;
    M->nzmax = nnz;
    M->nz = nnz;
    M->x = (c_float*)malloc(nnz * sizeof(c_float));
    M->i = (c_int*)malloc(nnz * sizeof(c_int));
    M->p = (c_int*)malloc((n + 1) * sizeof(c_int));
    return M;
}

/*******************************************************************************
 *  Helper: banded P matrix (upper triangular, symmetric)
 *  n rows/cols, half_band diagonals each side, diag_val on diagonal
 *******************************************************************************/

static void fill_banded_P(csc *P, c_int n, c_int half_band,
                          c_float diag_val, c_float off_val) {
    c_int idx = 0;
    for (c_int j = 0; j < n; j++) {
        P->p[j] = idx;
        for (c_int d = -half_band; d <= half_band; d++) {
            c_int i = j + d;
            if (i >= 0 && i < n && i <= j) {  /* upper triangle only */
                P->x[idx] = (i == j) ? diag_val : off_val;
                P->i[idx] = i;
                idx++;
            }
        }
    }
    P->p[n] = idx;
    P->nz = idx;
    P->nzmax = idx;
}

/*******************************************************************************
 *  Helper: banded A matrix (column-major CSC)
 *  Each column j has entries at rows: j, j+1, ..., j+width-1 (clamped)
 *******************************************************************************/

static void fill_banded_A(csc *A, c_int m, c_int n, c_int width,
                          c_float val) {
    c_int idx = 0;
    for (c_int j = 0; j < n; j++) {
        A->p[j] = idx;
        for (c_int k = 0; k < width; k++) {
            c_int row = j + k;
            if (row < m) {
                A->x[idx] = val;
                A->i[idx] = row;
                idx++;
            }
        }
    }
    A->p[n] = idx;
    A->nz = idx;
    A->nzmax = idx;
}


/*******************************************************************************
 *  Helper: random double in [-1, 1] from LCG
 *******************************************************************************/
static c_float rand_11(c_int *seed) {
    *seed = (*seed * 1103515245 + 12345) & 0x7fffffff;
    return 2.0 * (c_float)(*seed) / (c_float)0x7fffffff - 1.0;
}

/*******************************************************************************
 *  Helper: banded A with random values in [-1, 1] (replaces fixed +/-1)
 *******************************************************************************/
static void fill_banded_A_random(csc *A, c_int m, c_int n, c_int width,
                                  c_int seed_val) {
    c_int idx = 0;
    c_int seed = seed_val;
    for (c_int j = 0; j < n; j++) {
        A->p[j] = idx;
        for (c_int k = 0; k < width; k++) {
            c_int row = j + k;
            if (row < m) {
                A->x[idx] = rand_11(&seed);
                A->i[idx] = row;
                idx++;
            }
        }
    }
    A->p[n] = idx; A->nz = idx; A->nzmax = idx;
}

/*******************************************************************************
 *  Helper: random sparse A — nnz_per_col nonzeros at random rows, random vals.
 *  Row indices sorted per column; duplicates removed.  Creates global coupling
 *  so that kappa(A^T A) grows with n (unlike banded matrices).
 *******************************************************************************/
static void fill_random_sparse_A(csc *A, c_int m, c_int n, c_int nnz_per_col,
                                  c_int seed_val) {
    c_int idx = 0;
    c_int seed = seed_val;
    c_int *rows = (c_int*)malloc(nnz_per_col * sizeof(c_int));
    for (c_int j = 0; j < n; j++) {
        A->p[j] = idx;
        for (c_int k = 0; k < nnz_per_col; k++) {
            seed = (seed * 1103515245 + 12345) & 0x7fffffff;
            rows[k] = seed % m;
        }
        /* insertion sort (nnz_per_col is small, e.g. 10) */
        for (c_int k = 1; k < nnz_per_col; k++) {
            c_int key = rows[k], l = k - 1;
            while (l >= 0 && rows[l] > key) { rows[l+1] = rows[l]; l--; }
            rows[l+1] = key;
        }
        /* fill, skipping duplicates */
        for (c_int k = 0; k < nnz_per_col; k++) {
            if (k > 0 && rows[k] == rows[k-1]) continue;
            A->x[idx] = rand_11(&seed);
            A->i[idx] = rows[k];
            idx++;
        }
    }
    A->p[n] = idx; A->nz = idx; A->nzmax = idx;
    free(rows);
}

/*******************************************************************************
 *  Helper: banded P with random off-diagonal values in [off_min, off_max]
 *******************************************************************************/
static void fill_banded_P_random(csc *P, c_int n, c_int half_band,
                                  c_float diag_val, c_float off_min,
                                  c_float off_max, c_int seed_val) {
    c_int idx = 0;
    c_int seed = seed_val;
    for (c_int j = 0; j < n; j++) {
        P->p[j] = idx;
        for (c_int d = -half_band; d <= half_band; d++) {
            c_int i = j + d;
            if (i >= 0 && i < n && i <= j) {
                if (i == j) {
                    P->x[idx] = diag_val;
                } else {
                    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
                    c_float t = (c_float)seed / (c_float)0x7fffffff;
                    P->x[idx] = off_min + t * (off_max - off_min);
                }
                P->i[idx] = i;
                idx++;
            }
        }
    }
    P->p[n] = idx; P->nz = idx; P->nzmax = idx;
}

/*******************************************************************************
 *  Problem 1: CONTROL
 *  P: diagonal identity. A: banded (first-order difference). Bounds: [-10, 10]
 *******************************************************************************/

static void gen_control(csc **P, csc **A, c_float **q, c_float **l, c_float **u,
                        c_int n, c_int m) {
    *P = make_csc(n, n, n);
    c_int idx = 0;
    for (c_int j = 0; j < n; j++) {
        (*P)->p[j] = idx;
        (*P)->x[idx] = 1.0; (*P)->i[idx] = j; idx++;
    }
    (*P)->p[n] = idx; (*P)->nz = idx;

    *A = make_csc(m, n, n * 2);
    fill_banded_A(*A, m, n, 2, 1.0);

    *q = (c_float*)calloc(n, sizeof(c_float));
    *l = (c_float*)malloc(m * sizeof(c_float));
    *u = (c_float*)malloc(m * sizeof(c_float));
    for (c_int i = 0; i < m; i++) { (*l)[i] = -10.0; (*u)[i] = 10.0; }
}

/*******************************************************************************
 *  Problem 2: EQUALITY
 *  P: 5-diagonal banded. A: banded. Bounds: equality l = u.
 *******************************************************************************/

static void gen_equality(csc **P, csc **A, c_float **q, c_float **l, c_float **u,
                         c_int n, c_int m) {
    *P = make_csc(n, n, n * 5);
    fill_banded_P(*P, n, 2, 4.0, 1.0);

    *A = make_csc(m, n, n * 2);
    fill_banded_A(*A, m, n, 2, 1.0);

    *q = (c_float*)malloc(n * sizeof(c_float));
    for (c_int i = 0; i < n; i++) (*q)[i] = 1.0;
    *l = (c_float*)malloc(m * sizeof(c_float));
    *u = (c_float*)malloc(m * sizeof(c_float));
    for (c_int i = 0; i < m; i++) { (*l)[i] = i * 1.0; (*u)[i] = i * 1.0; }
}

/*******************************************************************************
 *  Problem 3: HUBER
 *  P: diagonal, varying values. A: banded. Bounds: [-5, 5]
 *******************************************************************************/

static void gen_huber(csc **P, csc **A, c_float **q, c_float **l, c_float **u,
                      c_int n, c_int m) {
    *P = make_csc(n, n, n);
    c_int idx = 0;
    for (c_int j = 0; j < n; j++) {
        (*P)->p[j] = idx;
        (*P)->x[idx] = 0.01 + 0.001 * (j % 10);
        (*P)->i[idx] = j; idx++;
    }
    (*P)->p[n] = idx; (*P)->nz = idx;

    *A = make_csc(m, n, n * 2);
    fill_banded_A(*A, m, n, 2, 1.0);

    *q = (c_float*)calloc(n, sizeof(c_float));
    *l = (c_float*)malloc(m * sizeof(c_float));
    *u = (c_float*)malloc(m * sizeof(c_float));
    for (c_int i = 0; i < m; i++) { (*l)[i] = -5.0; (*u)[i] = 5.0; }
}

/*******************************************************************************
 *  Problem 4: LASSO
 *  P: diagonal (lambda*I, 2*I). A: banded with alternating signs.
 *  Bounds: one-sided l=0, u=large.
 *******************************************************************************/

static void gen_lasso(csc **P, csc **A, c_float **q, c_float **l, c_float **u,
                      c_int n, c_int m) {
    c_int half = n / 2;
    *P = make_csc(n, n, n);
    c_int idx = 0;
    for (c_int j = 0; j < n; j++) {
        (*P)->p[j] = idx;
        (*P)->x[idx] = (j < half) ? 0.01 : 2.0;
        (*P)->i[idx] = j; idx++;
    }
    (*P)->p[n] = idx; (*P)->nz = idx;

    *A = make_csc(m, n, n * 2);
    idx = 0;
    for (c_int j = 0; j < n; j++) {
        (*A)->p[j] = idx;
        c_int sign = (j % 2) ? 1 : -1;
        for (c_int k = 0; k < 2; k++) {
            c_int row = j + k;
            if (row < m) {
                (*A)->x[idx] = sign;
                (*A)->i[idx] = row; idx++;
            }
        }
    }
    (*A)->p[n] = idx; (*A)->nz = idx;

    *q = (c_float*)malloc(n * sizeof(c_float));
    for (c_int i = 0; i < half; i++) (*q)[i] = 0.0;
    for (c_int i = half; i < n; i++) (*q)[i] = 1.0;
    *l = (c_float*)calloc(m, sizeof(c_float));
    *u = (c_float*)malloc(m * sizeof(c_float));
    for (c_int i = 0; i < m; i++) (*u)[i] = 1e10;
}

/*******************************************************************************
 *  Problem 5: PORTFOLIO
 *  P: 5-diagonal banded. A: [1^T; I] (budget + non-negativity).
 *  Bounds: row 0 = [1,1], rows 1.. = [0, inf].
 *******************************************************************************/

static void gen_portfolio(csc **P, csc **A, c_float **q, c_float **l, c_float **u,
                          c_int n, c_int m) {
    *P = make_csc(n, n, n * 5);
    fill_banded_P(*P, n, 2, 0.2, 0.05);

    *A = make_csc(m, n, n * 2);
    c_int idx = 0;
    for (c_int j = 0; j < n; j++) {
        (*A)->p[j] = idx;
        /* row 0: budget constraint (all 1.0) */
        (*A)->x[idx] = 1.0; (*A)->i[idx] = 0; idx++;
        /* row j+1: non-negativity (if within m) */
        if (j + 1 < m) {
            (*A)->x[idx] = 1.0; (*A)->i[idx] = j + 1; idx++;
        }
    }
    (*A)->p[n] = idx; (*A)->nz = idx;

    *q = (c_float*)malloc(n * sizeof(c_float));
    for (c_int i = 0; i < n; i++) (*q)[i] = -0.05;
    *l = (c_float*)malloc(m * sizeof(c_float));
    *u = (c_float*)malloc(m * sizeof(c_float));
    (*l)[0] = 1.0; (*u)[0] = 1.0;
    for (c_int i = 1; i < m; i++) { (*l)[i] = 0.0; (*u)[i] = 1e10; }
}

/*******************************************************************************
 *  Problem 6: RANDOM
 *  P: 5-diagonal banded. A: banded (2 nnz/col, random real values in [-1,1]). Bounds: [-5, 5]
 *******************************************************************************/

static void gen_random(csc **P, csc **A, c_float **q, c_float **l, c_float **u,
                       c_int n, c_int m) {
    *P = make_csc(n, n, n * 5);
    fill_banded_P(*P, n, 2, 1.12, 0.1);

    *A = make_csc(m, n, n * 2);
    fill_banded_A_random(*A, m, n, 2, 47);

    *q = (c_float*)malloc(n * sizeof(c_float));
    for (c_int i = 0; i < n; i++) (*q)[i] = 0.5;
    *l = (c_float*)malloc(m * sizeof(c_float));
    *u = (c_float*)malloc(m * sizeof(c_float));
    for (c_int i = 0; i < m; i++) { (*l)[i] = -5.0; (*u)[i] = 5.0; }
}

/*******************************************************************************
 *  Problem 7: SVM
 *  P: diagonal (lambda*I). A: banded, alternating signs.
 *  Bounds: l=1, u=large (one-sided).
 *******************************************************************************/

static void gen_svm(csc **P, csc **A, c_float **q, c_float **l, c_float **u,
                    c_int n, c_int m) {
    *P = make_csc(n, n, n);
    c_int idx = 0;
    for (c_int j = 0; j < n; j++) {
        (*P)->p[j] = idx;
        (*P)->x[idx] = 0.01; (*P)->i[idx] = j; idx++;
    }
    (*P)->p[n] = idx; (*P)->nz = idx;

    *A = make_csc(m, n, n * 2);
    idx = 0;
    for (c_int j = 0; j < n; j++) {
        (*A)->p[j] = idx;
        c_int sign = ((j % 2) == 0) ? 1 : -1;
        for (c_int k = 0; k < 2; k++) {
            c_int row = j + k;
            if (row < m) {
                (*A)->x[idx] = sign;
                (*A)->i[idx] = row; idx++;
            }
        }
    }
    (*A)->p[n] = idx; (*A)->nz = idx;

    *q = (c_float*)calloc(n, sizeof(c_float));
    *l = (c_float*)malloc(m * sizeof(c_float));
    *u = (c_float*)malloc(m * sizeof(c_float));
    for (c_int i = 0; i < m; i++) { (*l)[i] = 1.0; (*u)[i] = 1e10; }
}

#endif /* BENCH_PROBLEMS_H */
