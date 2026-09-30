/**
 *  cuosqp_1 - CUDA vector primitives
 *
 *  Low-level device vector operations used by the OSQPVectorf/OSQPVectori
 *  implementations. All functions operate on raw device pointers.
 */
#ifndef CUDA_VEC_PRIMITIVES_H
#define CUDA_VEC_PRIMITIVES_H

#ifdef __cplusplus
extern "C" {
#endif

#include "osqp_api_types.h"

/* ── Memory copy ── */
void cuda_vec_copy_d2d(c_float *dst, const c_float *src, c_int n);
void cuda_vec_copy_h2d(c_float *dst, const c_float *src, c_int n);
void cuda_vec_copy_d2h(c_float *dst, const c_float *src, c_int n);
void cuda_vec_int_copy_d2d(c_int *dst, const c_int *src, c_int n);
void cuda_vec_int_copy_h2d(c_int *dst, const c_int *src, c_int n);
void cuda_vec_int_copy_d2h(c_int *dst, const c_int *src, c_int n);

/* ── Set / multiply scalar ── */
void cuda_vec_set_sc(c_float *d_x, c_float sc, c_int n);
void cuda_vec_mult_sc(c_float *d_x, c_float sc, c_int n);

/* ── Fused add: x = sca*a + scb*b (cuosqp_1 improvement: single kernel) ── */
void cuda_vec_add_scaled(c_float *d_x, const c_float *d_a, const c_float *d_b,
                          c_float sca, c_float scb, c_int n);

/* ── Fused add3: x = sca*a + scb*b + scc*c (cuosqp_1 improvement: single kernel) ── */
void cuda_vec_add_scaled3(c_float *d_x, const c_float *d_a, const c_float *d_b,
                           const c_float *d_c, c_float sca, c_float scb, c_float scc,
                           c_int n);

/* ── Element-wise ops ── */
void cuda_vec_ew_prod(c_float *d_x, const c_float *d_a, const c_float *d_b, c_int n);
void cuda_vec_reciprocal(c_float *d_x, const c_float *d_a, c_int n);
void cuda_vec_sqrt(c_float *d_x, c_int n);
void cuda_vec_max(c_float *d_x, const c_float *d_a, const c_float *d_b, c_int n);
void cuda_vec_min(c_float *d_x, const c_float *d_a, const c_float *d_b, c_int n);

/* ── Norms ── */
void cuda_vec_norm_inf(const c_float *d_x, c_int n, c_float *h_res);
void cuda_vec_norm_1(const c_float *d_x, c_int n, c_float *h_res);
void cuda_vec_scaled_norm_inf(const c_float *d_S, const c_float *d_v, c_int n, c_float *h_res);
void cuda_vec_diff_norm_inf(const c_float *d_a, const c_float *d_b, c_int n, c_float *h_res);

/* ── Reductions ── */
void cuda_vec_mean(const c_float *d_x, c_int n, c_float *h_res);
void cuda_vec_sum(const c_float *d_x, c_int n, c_float *h_res);
void cuda_vec_prod(const c_float *d_a, const c_float *d_b, c_int n, c_float *h_res);
void cuda_vec_prod_signed(const c_float *d_a, const c_float *d_b, c_int sign,
                           c_int n, c_float *h_res);

/* ── Comparison ── */
void cuda_vec_leq(const c_float *d_l, const c_float *d_u, c_int n, c_int *h_res);

/* ── Bounding ── */
void cuda_vec_bound(c_float *d_x, const c_float *d_z, const c_float *d_l,
                    const c_float *d_u, c_int n);

/* ── Recession cone ── */
void cuda_vec_project_polar_reccone(c_float *d_y, const c_float *d_l, const c_float *d_u,
                                     c_float infval, c_int n);
void cuda_vec_in_reccone(const c_float *d_y, const c_float *d_l, const c_float *d_u,
                          c_float infval, c_float tol, c_int n, c_int *h_res);

/* ── Set scalar conditional ── */
void cuda_vec_set_sc_cond(c_float *d_x, const c_int *d_test,
                           c_float sc_if_neg, c_float sc_if_zero, c_float sc_if_pos,
                           c_int n);
void cuda_vec_set_sc_if_lt(c_float *d_x, const c_float *d_z, c_float testval,
                            c_float newval, c_int n);
void cuda_vec_set_sc_if_gt(c_float *d_x, const c_float *d_z, c_float testval,
                            c_float newval, c_int n);

/* ── Bounds type ── */
void cuda_vec_bounds_type(c_int *d_iseq, const c_float *d_l, const c_float *d_u,
                           c_float infval, c_float tol, c_int n, c_int *h_has_changed);

/* ── Segmented sum (for preconditioner) ── */
/* res[keys[i]] += vals[i] for all i. res is zeroed first. */
void cuda_vec_segmented_sum(const c_float *d_vals, const c_int *d_keys,
                             c_float *d_res, c_int num_segments, c_int num_elements);

/* ── Gather: d_xVal[i] = d_y[d_idx[i]] for i in [0, nnz) ── */
void cuda_vec_gather(c_int nnz, const c_float *d_y, c_float *d_xVal, const c_int *d_idx);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_VEC_PRIMITIVES_H */
