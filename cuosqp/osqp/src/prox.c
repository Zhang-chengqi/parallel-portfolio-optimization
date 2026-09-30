/**
 *  Proximal operators for L1 penalties in portfolio optimization.
 *  Pure CPU code - called from project() with data copied from GPU.
 */
#include "prox.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define PROX_MAX_DYKSTRA 20
#define PROX_DYKSTRA_TOL 1e-8

/* In-place soft-thresholding: prox of lam * |w - v| */
static void soft_threshold_ip(c_float *w, const c_float *v, c_int n, c_float lam) {
    for (c_int i = 0; i < n; i++) {
        c_float diff = w[i] - v[i];
        c_float ad = fabs(diff);
        if (ad > lam)
            w[i] = v[i] + copysign(ad - lam, diff);
        else
            w[i] = v[i];
    }
}

/* Comparison for qsort (ascending) */
static int cmp_float(const void *a, const void *b) {
    c_float fa = *(const c_float*)a, fb = *(const c_float*)b;
    return (fa > fb) - (fa < fb);
}

/* In-place PAV isotonic regression (non-decreasing) */
static void pav_isotonic_ip(c_float *y, c_int n) {
    if (n <= 1) return;
    c_float *vals = malloc(n * sizeof(c_float));
    c_float *wts  = malloc(n * sizeof(c_float));
    c_int *starts = malloc(n * sizeof(c_int));
    c_int sp = 0;
    for (c_int i = 0; i < n; i++) {
        c_float v = y[i], w = 1.0;
        c_int s = i;
        while (sp > 0 && vals[sp-1] > v) {
            sp--;
            c_float tw = w + wts[sp];
            v = (v * w + vals[sp] * wts[sp]) / tw;
            w = tw;
            s = starts[sp];
        }
        vals[sp] = v; wts[sp] = w; starts[sp] = s; sp++;
    }
    for (c_int j = 0; j < sp; j++) {
        c_int len = (c_int)(wts[j] + 0.5);
        for (c_int k = 0; k < len; k++) y[starts[j]+k] = vals[j];
    }
    free(vals); free(wts); free(starts);
}

/* In-place SLOPE prox: prox of lam * sum_{i<j} |w_i - w_j| */
static void slope_prox_ip(c_float *z, c_int n, c_float lam) {
    if (lam == 0 || n <= 1) return;
    c_int *perm = malloc(n * sizeof(c_int));
    c_float *zs = malloc(n * sizeof(c_float));
    /* argsort */
    for (c_int i = 0; i < n; i++) perm[i] = i;
    /* simple argsort via index array (n <= few thousand) */
    for (c_int i = 1; i < n; i++) {
        c_int key = perm[i]; c_int j = i - 1;
        while (j >= 0 && z[perm[j]] > z[key]) { perm[j+1] = perm[j]; j--; }
        perm[j+1] = key;
    }
    for (c_int i = 0; i < n; i++) zs[i] = z[perm[i]];
    /* target = z_sorted - lam * c_k, where c_k = 2k+1-n */
    for (c_int k = 0; k < n; k++) {
        c_float c = (c_float)(2 * k + 1 - n);
        zs[k] -= lam * c;
    }
    pav_isotonic_ip(zs, n);
    for (c_int i = 0; i < n; i++) z[perm[i]] = zs[i];
    free(perm); free(zs);
}

/* Combined prox via Dykstra. */
void prox_combined(c_float *w, const c_float *v, c_int n,
                   c_float kappa_dev, c_float kappa_pair, c_float rho) {
    c_float ld = kappa_dev / rho;
    c_float lp = kappa_pair / rho;
    if (ld == 0 && lp == 0) return;
    if (lp == 0) { soft_threshold_ip(w, v, n, ld); return; }
    if (ld == 0) { slope_prox_ip(w, n, lp); return; }

    c_float *p = calloc(n, sizeof(c_float));
    c_float *q = calloc(n, sizeof(c_float));
    c_float *t = malloc(n * sizeof(c_float));
    c_float *ts = malloc(n * sizeof(c_float));
    c_float *wp = malloc(n * sizeof(c_float));

    for (int iter = 0; iter < PROX_MAX_DYKSTRA; iter++) {
        memcpy(wp, w, n * sizeof(c_float));
        c_float maxd = 0;
        /* P1: soft-threshold */
        for (c_int i = 0; i < n; i++) t[i] = w[i] + p[i];
        memcpy(ts, t, n * sizeof(c_float));
        soft_threshold_ip(t, v, n, ld);
        for (c_int i = 0; i < n; i++) { p[i] = ts[i] - t[i]; w[i] = t[i]; }
        /* P2: SLOPE */
        for (c_int i = 0; i < n; i++) t[i] = w[i] + q[i];
        memcpy(ts, t, n * sizeof(c_float));
        slope_prox_ip(t, n, lp);
        for (c_int i = 0; i < n; i++) {
            q[i] = ts[i] - t[i]; w[i] = t[i];
            c_float d = fabs(w[i] - wp[i]);
            if (d > maxd) maxd = d;
        }
        if (maxd < PROX_DYKSTRA_TOL) break;
    }
    free(p); free(q); free(t); free(ts); free(wp);
}
