/**
 *  GPU proximal operators for L1 penalties in portfolio optimization.
 *  GPU kernels with a host-driven Dykstra loop and cached workspace.
 */
#include "prox_gpu.h"
#include "memory.h"
#include <cuda_runtime.h>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <math.h>

#define TPB 256
#define PROX_MAX_DYKSTRA 20
#define PROX_DYKSTRA_TOL 1e-8

/* ---- Persistent workspace (allocated once, reused) ---- */
static c_float *d_vals=NULL, *d_wts=NULL;
static c_int   *d_starts=NULL, *d_perm=NULL;
static c_float *d_zsorted=NULL, *d_target=NULL;
static c_float *d_t1=NULL, *d_t2=NULL;
static c_float *d_p=NULL, *d_q=NULL;
static c_float *d_wp=NULL, *d_maxdiff=NULL;
static c_int   d_max_n = 0;

/* PAV double-precision workspace (pre-allocated, avoids device heap overflow) */
static double *d_pav_dv=NULL, *d_pav_dw=NULL;

/* Device cache for reference portfolio v */
static c_float *d_prox_v_dev = NULL;
static c_int   d_prox_v_dev_n = 0;
static const c_float *last_h_v = NULL;

void prox_gpu_init(c_int max_n) {
    if (d_max_n >= max_n) return;
    prox_gpu_free();
    d_max_n = max_n;
    size_t nf = max_n * sizeof(c_float), ni = max_n * sizeof(c_int);
    d_vals   = (c_float*)gpu_malloc(nf);  d_wts   = (c_float*)gpu_malloc(nf);
    d_starts = (c_int*)gpu_malloc(ni);    d_perm  = (c_int*)gpu_malloc(ni);
    d_zsorted= (c_float*)gpu_malloc(nf);  d_target= (c_float*)gpu_malloc(nf);
    d_t1     = (c_float*)gpu_malloc(nf);  d_t2    = (c_float*)gpu_malloc(nf);
    d_p      = (c_float*)gpu_malloc(nf);  d_q     = (c_float*)gpu_malloc(nf);
    d_wp     = (c_float*)gpu_malloc(nf);
    d_maxdiff= (c_float*)gpu_malloc(sizeof(c_float));
    d_pav_dv = (double*)gpu_malloc(max_n * sizeof(double));
    d_pav_dw = (double*)gpu_malloc(max_n * sizeof(double));
}

void prox_gpu_free(void) {
    cudaFree(d_vals); cudaFree(d_wts); cudaFree(d_starts); cudaFree(d_perm);
    cudaFree(d_zsorted); cudaFree(d_target); cudaFree(d_t1); cudaFree(d_t2);
    cudaFree(d_p); cudaFree(d_q);
    if (d_wp) cudaFree(d_wp);
    if (d_maxdiff) cudaFree(d_maxdiff);
    if (d_pav_dv) cudaFree(d_pav_dv);
    if (d_pav_dw) cudaFree(d_pav_dw);
    if (d_prox_v_dev) cudaFree(d_prox_v_dev);
    d_prox_v_dev=NULL; d_prox_v_dev_n=0; last_h_v=NULL;
    d_pav_dv=d_pav_dw=NULL;
    d_vals=d_wts=d_zsorted=d_target=d_t1=d_t2=d_p=d_q=NULL;
    d_starts=d_perm=NULL; d_max_n=0;
    d_wp=NULL; d_maxdiff=NULL;
}

c_float* prox_gpu_get_dv(const c_float *h_v, c_int n) {
    /* Workspace growth frees the cached v: initialize before returning it. */
    prox_gpu_init(n);
    if (h_v != last_h_v || d_prox_v_dev_n < n) {
        if (d_prox_v_dev_n < n) {
            if (d_prox_v_dev) gpu_free(d_prox_v_dev);
            d_prox_v_dev = (c_float*)gpu_malloc(n * sizeof(c_float));
            d_prox_v_dev_n = n;
        }
        cudaMemcpy(d_prox_v_dev, h_v, n * sizeof(c_float), cudaMemcpyHostToDevice);
        last_h_v = h_v;
    }
    return d_prox_v_dev;
}

/* ---- Kernels ---- */

__global__ void soft_threshold_kern(c_float *out, const c_float *in,
                                     const c_float *v, c_int n, c_float lam) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c_float d = in[i] - v[i];
        c_float ad = fabs(d);
        out[i] = (ad > lam) ? v[i] + copysign(ad - lam, d) : v[i];
    }
}

__global__ void slope_target_kern(c_float *target, const c_float *z_sorted,
                                   c_int n, c_float lam) {
    c_int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) {
        target[k] = (c_float)((double)z_sorted[k] - (double)lam * (double)(2 * k + 1 - n));
    }
}

/* PAV isotonic regression with pre-allocated double workspace.
   dv, dw are device pointers of size n (double), allocated by prox_gpu_init. */
__global__ void pav_kern(c_float *y, c_int n,
                          c_float *vals, c_float *wts, c_int *starts,
                          double *dv, double *dw) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    c_int sp = 0;
    for (c_int i = 0; i < n; i++) {
        double v = (double)y[i], w = 1.0;
        c_int s = i;
        while (sp > 0 && dv[sp-1] > v) {
            sp--;
            double tw = w + dw[sp];
            v = (v * w + dv[sp] * dw[sp]) / tw;
            w = tw; s = starts[sp];
        }
        dv[sp] = v; dw[sp] = w; starts[sp] = s; sp++;
    }
    for (c_int j = 0; j < sp; j++) {
        c_int len = (c_int)(dw[j] + 0.5);
        c_float val = (c_float)dv[j];
        for (c_int k = 0; k < len; k++) y[starts[j]+k] = val;
    }
}

__global__ void scatter_kern(c_float *w, const c_float *sorted,
                              const c_int *perm, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[perm[i]] = sorted[i];
}

__global__ void add_kern(c_float *t, const c_float *a, const c_float *b, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) t[i] = a[i] + b[i];
}

__global__ void sub_kern(c_float *p, const c_float *a, const c_float *b, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = a[i] - b[i];
}

/* Block-reduced max |a - b|; out must be zeroed before launch.
   Preserve nonfinite failures and use integer atomics of the scalar's width. */
__global__ void maxdiff_kern(c_float *out, const c_float *a, const c_float *b, c_int n) {
    __shared__ c_float sh[TPB];
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    c_float d = 0.0f;
    if (i < n) {
        d = fabs(a[i] - b[i]);
        if (d != d) d = 1e30f;  /* NaN sentinel: forces the loop to continue */
    }
    sh[threadIdx.x] = d;
    __syncthreads();
    for (int s = TPB / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && sh[threadIdx.x + s] > sh[threadIdx.x])
            sh[threadIdx.x] = sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
#ifdef DFLOAT
        atomicMax((unsigned int*)out, __float_as_uint(sh[0]));
#else
        atomicMax((unsigned long long*)out,
                  (unsigned long long)__double_as_longlong(sh[0]));
#endif
    }
}

/* ---- Combined prox via Dykstra (host-side loop, GPU kernels) ---- */
void prox_combined_gpu(c_float *d_w, const c_float *d_v, c_int n,
                       c_float kappa_dev, c_float kappa_pair, c_float rho) {
    if (n <= 0) return;
    if (d_max_n < n) prox_gpu_init(n);

    c_float ld = kappa_dev / rho;
    c_float lp = kappa_pair / rho;

    cudaMemset(d_p, 0, n * sizeof(c_float));
    cudaMemset(d_q, 0, n * sizeof(c_float));

    int nb = (n + TPB - 1) / TPB;

    if (lp == 0.0f && ld == 0.0f) return;
    if (lp == 0.0f) {
        add_kern<<<nb, TPB>>>(d_t1, d_w, d_p, n);
        soft_threshold_kern<<<nb, TPB>>>(d_w, d_t1, d_v, n, ld);
        return;
    }

    thrust::device_ptr<c_int> perm_ptr(d_perm);
    thrust::device_ptr<c_float> zsorted_ptr(d_zsorted);

    for (int iter = 0; iter < PROX_MAX_DYKSTRA; iter++) {
        cudaMemcpy(d_wp, d_w, n * sizeof(c_float), cudaMemcpyDeviceToDevice);
        /* P1: soft-threshold */
        add_kern<<<nb, TPB>>>(d_t1, d_w, d_p, n);
        soft_threshold_kern<<<nb, TPB>>>(d_w, d_t1, d_v, n, ld);
        sub_kern<<<nb, TPB>>>(d_p, d_t1, d_w, n);

        /* P2: SLOPE prox */
        add_kern<<<nb, TPB>>>(d_t2, d_w, d_q, n);
        cudaMemcpy(d_zsorted, d_t2, n * sizeof(c_float), cudaMemcpyDeviceToDevice);
        thrust::sequence(perm_ptr, perm_ptr + n, 0);
        thrust::sort_by_key(zsorted_ptr, zsorted_ptr + n, perm_ptr);
        slope_target_kern<<<nb, TPB>>>(d_target, d_zsorted, n, lp);
        pav_kern<<<1, 1>>>(d_target, n, d_vals, d_wts, d_starts, d_pav_dv, d_pav_dw);
        scatter_kern<<<nb, TPB>>>(d_w, d_target, d_perm, n);
        sub_kern<<<nb, TPB>>>(d_q, d_t2, d_w, n);

        /* Same stopping rule as the CPU reference (prox.c). */
        cudaMemset(d_maxdiff, 0, sizeof(c_float));
        maxdiff_kern<<<nb, TPB>>>(d_maxdiff, d_wp, d_w, n);
        c_float maxd = 0.0f;
        cudaMemcpy(&maxd, d_maxdiff, sizeof(c_float), cudaMemcpyDeviceToHost);
        if (maxd < (c_float)PROX_DYKSTRA_TOL) break;
    }
}
