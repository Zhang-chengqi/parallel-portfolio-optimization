#include <stdlib.h>

/* PAV isotonic regression (non-decreasing), C implementation for ctypes.
   y: input array (n doubles), result: output array (n doubles) */
void pav_isotonic_c(const double* y, int n, double* result) {
    if (n <= 0) return;
    if (n == 1) { result[0] = y[0]; return; }
    double* vals = (double*)malloc(n * sizeof(double));
    double* wts  = (double*)malloc(n * sizeof(double));
    int* starts  = (int*)malloc(n * sizeof(int));
    int sp = 0;
    for (int i = 0; i < n; i++) {
        double v = y[i], w = 1.0;
        int s = i;
        while (sp > 0 && vals[sp-1] > v) {
            sp--;
            double tw = w + wts[sp];
            v = (v * w + vals[sp] * wts[sp]) / tw;
            w = tw;
            s = starts[sp];
        }
        vals[sp] = v; wts[sp] = w; starts[sp] = s; sp++;
    }
    for (int j = 0; j < sp; j++) {
        int len = (int)(wts[j] + 0.5);
        for (int k = 0; k < len; k++) result[starts[j]+k] = vals[j];
    }
    free(vals); free(wts); free(starts);
}

/* pair_l1_norm: sum_{i<j} |w_i - w_j| via sorting, O(n log n) */
/* Simple insertion sort + weighted sum (good enough for n up to ~10000) */
void pair_l1_norm_c(const double* w, int n, double* result) {
    if (n <= 1) { *result = 0.0; return; }
    double* s = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) s[i] = w[i];
    /* insertion sort */
    for (int i = 1; i < n; i++) {
        double key = s[i]; int j = i - 1;
        while (j >= 0 && s[j] > key) { s[j+1] = s[j]; j--; }
        s[j+1] = key;
    }
    double sum = 0.0;
    for (int k = 0; k < n; k++) {
        double c = (double)(2*k + 1 - n);
        sum += c * s[k];
    }
    *result = sum;
    free(s);
}
