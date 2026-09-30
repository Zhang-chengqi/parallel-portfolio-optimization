/**
 *  cuosqp_1 - OSQPVectorf/OSQPVectori CUDA implementation
 *
 *  Implements the OSQP algebra vector API with device memory.
 *  All vectors live in GPU memory; operations are thin wrappers
 *  around cuda_vec_* primitives.
 */
#include "algebra_types.h"
#include "algebra_vector.h"   /* OSQP API header */
#include "cuda_vec.h"
#include "../cuda_utils.h"
#include "../memory.h"
#include <stdlib.h>

/* ════════════════════════════════════════════════════════════
 *  Constructors / destructors
 * ════════════════════════════════════════════════════════════ */

OSQPVectorf* OSQPVectorf_new(const c_float *a, c_int length) {
    OSQPVectorf *b = OSQPVectorf_malloc(length);
    if (!b) return OSQP_NULL;
    if (length > 0 && a) OSQPVectorf_from_raw(b, a);
    return b;
}

OSQPVectori* OSQPVectori_new(const c_int *a, c_int length) {
    OSQPVectori *b = OSQPVectori_malloc(length);
    if (!b) return OSQP_NULL;
    if (length > 0 && a) OSQPVectori_from_raw(b, a);
    return b;
}

OSQPVectorf* OSQPVectorf_malloc(c_int length) {
    OSQPVectorf *b = (OSQPVectorf*)c_malloc(sizeof(OSQPVectorf));
    if (!b) return OSQP_NULL;
    b->length = length;
    if (length > 0) {
        b->d_val = (c_float*)gpu_alloc(length * sizeof(c_float));
        if (!b->d_val) { c_free(b); return OSQP_NULL; }
    } else {
        b->d_val = OSQP_NULL;
    }
    return b;
}

OSQPVectori* OSQPVectori_malloc(c_int length) {
    OSQPVectori *b = (OSQPVectori*)c_malloc(sizeof(OSQPVectori));
    if (!b) return OSQP_NULL;
    b->length = length;
    if (length > 0) {
        b->d_val = (c_int*)gpu_alloc(length * sizeof(c_int));
        if (!b->d_val) { c_free(b); return OSQP_NULL; }
    } else {
        b->d_val = OSQP_NULL;
    }
    return b;
}

OSQPVectorf* OSQPVectorf_calloc(c_int length) {
    OSQPVectorf *b = (OSQPVectorf*)c_malloc(sizeof(OSQPVectorf));
    if (!b) return OSQP_NULL;
    b->length = length;
    if (length > 0) {
        b->d_val = (c_float*)gpu_alloc_zero(length * sizeof(c_float));
        if (!b->d_val) { c_free(b); return OSQP_NULL; }
    } else {
        b->d_val = OSQP_NULL;
    }
    return b;
}

OSQPVectori* OSQPVectori_calloc(c_int length) {
    OSQPVectori *b = (OSQPVectori*)c_malloc(sizeof(OSQPVectori));
    if (!b) return OSQP_NULL;
    b->length = length;
    if (length > 0) {
        b->d_val = (c_int*)gpu_alloc_zero(length * sizeof(c_int));
        if (!b->d_val) { c_free(b); return OSQP_NULL; }
    } else {
        b->d_val = OSQP_NULL;
    }
    return b;
}

OSQPVectorf* OSQPVectorf_copy_new(const OSQPVectorf *a) {
    OSQPVectorf *b = OSQPVectorf_malloc(a->length);
    if (b) OSQPVectorf_copy(b, a);
    return b;
}

void OSQPVectorf_free(OSQPVectorf *a) {
    if (a) gpu_free(a->d_val);
    c_free(a);
}

void OSQPVectori_free(OSQPVectori *a) {
    if (a) gpu_free(a->d_val);
    c_free(a);
}

OSQPVectorf* OSQPVectorf_view(const OSQPVectorf *a, c_int head, c_int length) {
    OSQPVectorf *view = (OSQPVectorf*)c_malloc(sizeof(OSQPVectorf));
    if (view) {
        view->length = length;
        view->d_val = a->d_val + head;
    }
    return view;
}

void OSQPVectorf_view_free(OSQPVectorf *a) {
    c_free(a);
}

/* ════════════════════════════════════════════════════════════
 *  Accessors
 * ════════════════════════════════════════════════════════════ */

c_int OSQPVectorf_length(const OSQPVectorf *a) { return a->length; }
c_int OSQPVectori_length(const OSQPVectori *a) { return a->length; }

c_float* OSQPVectorf_data(const OSQPVectorf *a) {
    /* Note: returning device pointer is dangerous; used only for legacy code */
    return a->d_val;
}

/* ════════════════════════════════════════════════════════════
 *  Copy / raw conversion
 * ════════════════════════════════════════════════════════════ */

void OSQPVectorf_copy(OSQPVectorf *b, const OSQPVectorf *a) {
    if (a && a->length > 0) cuda_vec_copy_d2d(b->d_val, a->d_val, a->length);
}

void OSQPVectorf_from_raw(OSQPVectorf *b, const c_float *av) {
    if (av && b->length > 0) cuda_vec_copy_h2d(b->d_val, av, b->length);
}

void OSQPVectori_from_raw(OSQPVectori *b, const c_int *av) {
    if (av && b->length > 0) cuda_vec_int_copy_h2d(b->d_val, av, b->length);
}

void OSQPVectorf_to_raw(c_float *bv, const OSQPVectorf *a) {
    if (a && a->length > 0) cuda_vec_copy_d2h(bv, a->d_val, a->length);
}

void OSQPVectori_to_raw(c_int *bv, const OSQPVectori *a) {
    if (a && a->length > 0) cuda_vec_int_copy_d2h(bv, a->d_val, a->length);
}

/* ════════════════════════════════════════════════════════════
 *  Scalar operations
 * ════════════════════════════════════════════════════════════ */

void OSQPVectorf_set_scalar(OSQPVectorf *a, c_float sc) {
    cuda_vec_set_sc(a->d_val, sc, a->length);
}

void OSQPVectorf_set_scalar_conditional(OSQPVectorf *a, const OSQPVectori *test,
                                         c_float sc_if_neg, c_float sc_if_zero,
                                         c_float sc_if_pos) {
    cuda_vec_set_sc_cond(a->d_val, test->d_val, sc_if_neg, sc_if_zero, sc_if_pos, a->length);
}

void OSQPVectorf_mult_scalar(OSQPVectorf *a, c_float sc) {
    if (sc == 1.0f) return;
    cuda_vec_mult_sc(a->d_val, sc, a->length);
}

/* ════════════════════════════════════════════════════════════
 *  Vector arithmetic
 * ════════════════════════════════════════════════════════════ */

void OSQPVectorf_plus(OSQPVectorf *x, const OSQPVectorf *a, const OSQPVectorf *b) {
    cuda_vec_add_scaled(x->d_val, a->d_val, b->d_val, 1.0f, 1.0f, x->length);
}

void OSQPVectorf_minus(OSQPVectorf *x, const OSQPVectorf *a, const OSQPVectorf *b) {
    cuda_vec_add_scaled(x->d_val, a->d_val, b->d_val, 1.0f, -1.0f, x->length);
}

void OSQPVectorf_add_scaled(OSQPVectorf *x, c_float sca, const OSQPVectorf *a,
                             c_float scb, const OSQPVectorf *b) {
    cuda_vec_add_scaled(x->d_val, a->d_val, b->d_val, sca, scb, x->length);
}

void OSQPVectorf_add_scaled3(OSQPVectorf *x, c_float sca, const OSQPVectorf *a,
                              c_float scb, const OSQPVectorf *b, c_float scc,
                              const OSQPVectorf *c) {
    cuda_vec_add_scaled3(x->d_val, a->d_val, b->d_val, c->d_val, sca, scb, scc, x->length);
}

/* ════════════════════════════════════════════════════════════
 *  Norms
 * ════════════════════════════════════════════════════════════ */

c_float OSQPVectorf_norm_inf(const OSQPVectorf *v) {
    c_float r = 0.0;
    if (v->length > 0) cuda_vec_norm_inf(v->d_val, v->length, &r);
    return r;
}

c_float OSQPVectorf_norm_1(const OSQPVectorf *v) {
    c_float r = 0.0;
    if (v->length > 0) cuda_vec_norm_1(v->d_val, v->length, &r);
    return r;
}

c_float OSQPVectorf_scaled_norm_inf(const OSQPVectorf *S, const OSQPVectorf *v) {
    c_float r = 0.0;
    if (v->length > 0) cuda_vec_scaled_norm_inf(S->d_val, v->d_val, v->length, &r);
    return r;
}

c_float OSQPVectorf_norm_inf_diff(const OSQPVectorf *a, const OSQPVectorf *b) {
    c_float r = 0.0;
    if (a->length > 0) cuda_vec_diff_norm_inf(a->d_val, b->d_val, a->length, &r);
    return r;
}

c_float OSQPVectorf_mean(const OSQPVectorf *a) {
    c_float r = 0.0;
    if (a->length > 0) cuda_vec_mean(a->d_val, a->length, &r);
    return r;
}

c_float OSQPVectorf_sum(const OSQPVectorf *a) {
    c_float r = 0.0;
    if (a->length > 0) cuda_vec_sum(a->d_val, a->length, &r);
    return r;
}

/* ════════════════════════════════════════════════════════════
 *  Dot products
 * ════════════════════════════════════════════════════════════ */

c_float OSQPVectorf_dot_prod(const OSQPVectorf *a, const OSQPVectorf *b) {
    c_float r = 0.0;
    if (a->length > 0) cuda_vec_prod(a->d_val, b->d_val, a->length, &r);
    return r;
}

c_float OSQPVectorf_dot_prod_signed(const OSQPVectorf *a, const OSQPVectorf *b, c_int sign) {
    c_float r = 0.0;
    if (a->length > 0) cuda_vec_prod_signed(a->d_val, b->d_val, sign, a->length, &r);
    return r;
}

/* ════════════════════════════════════════════════════════════
 *  Element-wise ops
 * ════════════════════════════════════════════════════════════ */

void OSQPVectorf_ew_prod(OSQPVectorf *c, const OSQPVectorf *a, const OSQPVectorf *b) {
    cuda_vec_ew_prod(c->d_val, a->d_val, b->d_val, c->length);
}

c_int OSQPVectorf_all_leq(OSQPVectorf *l, OSQPVectorf *u) {
    c_int r;
    cuda_vec_leq(l->d_val, u->d_val, l->length, &r);
    return r;
}

void OSQPVectorf_ew_bound_vec(OSQPVectorf *x, const OSQPVectorf *z,
                               const OSQPVectorf *l, const OSQPVectorf *u) {
    cuda_vec_bound(x->d_val, z->d_val, l->d_val, u->d_val, x->length);
}

void OSQPVectorf_project_polar_reccone(OSQPVectorf *y, const OSQPVectorf *l,
                                         const OSQPVectorf *u, c_float infval) {
    cuda_vec_project_polar_reccone(y->d_val, l->d_val, u->d_val, infval, y->length);
}

c_int OSQPVectorf_in_reccone(const OSQPVectorf *y, const OSQPVectorf *l,
                              const OSQPVectorf *u, c_float infval, c_float tol) {
    c_int r;
    cuda_vec_in_reccone(y->d_val, l->d_val, u->d_val, infval, tol, y->length, &r);
    return r;
}

void OSQPVectorf_ew_reciprocal(OSQPVectorf *b, const OSQPVectorf *a) {
    cuda_vec_reciprocal(b->d_val, a->d_val, b->length);
}

void OSQPVectorf_ew_sqrt(OSQPVectorf *a) {
    cuda_vec_sqrt(a->d_val, a->length);
}

void OSQPVectorf_ew_max_vec(OSQPVectorf *c, const OSQPVectorf *a, const OSQPVectorf *b) {
    cuda_vec_max(c->d_val, a->d_val, b->d_val, c->length);
}

void OSQPVectorf_ew_min_vec(OSQPVectorf *c, const OSQPVectorf *a, const OSQPVectorf *b) {
    cuda_vec_min(c->d_val, a->d_val, b->d_val, c->length);
}

c_int OSQPVectorf_ew_bounds_type(OSQPVectori *iseq, const OSQPVectorf *l,
                                  const OSQPVectorf *u, c_float tol, c_float infval) {
    c_int has_changed;
    cuda_vec_bounds_type(iseq->d_val, l->d_val, u->d_val, infval, tol, iseq->length, &has_changed);
    return has_changed;
}

void OSQPVectorf_set_scalar_if_lt(OSQPVectorf *x, const OSQPVectorf *z,
                                   c_float testval, c_float newval) {
    cuda_vec_set_sc_if_lt(x->d_val, z->d_val, testval, newval, x->length);
}

void OSQPVectorf_set_scalar_if_gt(OSQPVectorf *x, const OSQPVectorf *z,
                                   c_float testval, c_float newval) {
    cuda_vec_set_sc_if_gt(x->d_val, z->d_val, testval, newval, x->length);
}

/* ════════════════════════════════════════════════════════════
 *  Permutations (not used by core OSQP but part of API)
 * ════════════════════════════════════════════════════════════ */

void OSQPVectorf_permute(OSQPVectorf *x, const OSQPVectorf *b, const OSQPVectori *p) {
    /* x[j] = b[p[j]] — gather operation */
    cuda_vec_gather(x->length, b->d_val, x->d_val, p->d_val);
}

void OSQPVectorf_ipermute(OSQPVectorf *x, const OSQPVectorf *b, const OSQPVectori *p) {
    /* x[p[j]] = b[j] — scatter operation; not commonly used, simple kernel needed */
    /* For simplicity, download p, do on host — but this is inefficient.
     * TODO: implement scatter kernel if needed. */
    if (x->length <= 0) return;
    c_int *h_p = (c_int*)c_malloc(p->length * sizeof(c_int));
    c_float *h_b = (c_float*)c_malloc(b->length * sizeof(c_float));
    c_float *h_x = (c_float*)c_calloc(x->length, sizeof(c_float));
    cuda_vec_int_copy_d2h(h_p, p->d_val, p->length);
    cuda_vec_copy_d2h(h_b, b->d_val, b->length);
    for (c_int j = 0; j < x->length; j++) h_x[h_p[j]] = h_b[j];
    cuda_vec_copy_h2d(x->d_val, h_x, x->length);
    c_free(h_p); c_free(h_b); c_free(h_x);
}

void OSQPVectori_permute(OSQPVectori *x, const OSQPVectori *b, const OSQPVectori *p) {
    if (x->length <= 0) return;
    /* x[j] = b[p[j]] — int gather */
    /* Not used by OSQP core; leave a simple implementation */
    c_int *h_p = (c_int*)c_malloc(p->length * sizeof(c_int));
    c_int *h_b = (c_int*)c_malloc(b->length * sizeof(c_int));
    c_int *h_x = (c_int*)c_malloc(x->length * sizeof(c_int));
    cuda_vec_int_copy_d2h(h_p, p->d_val, p->length);
    cuda_vec_int_copy_d2h(h_b, b->d_val, b->length);
    for (c_int j = 0; j < x->length; j++) h_x[j] = h_b[h_p[j]];
    cuda_vec_int_copy_h2d(x->d_val, h_x, x->length);
    c_free(h_p); c_free(h_b); c_free(h_x);
}

void OSQPVectori_ipermute(OSQPVectori *x, const OSQPVectori *b, const OSQPVectori *p) {
    if (x->length <= 0) return;
    c_int *h_p = (c_int*)c_malloc(p->length * sizeof(c_int));
    c_int *h_b = (c_int*)c_malloc(b->length * sizeof(c_int));
    c_int *h_x = (c_int*)c_calloc(x->length, sizeof(c_int));
    cuda_vec_int_copy_d2h(h_p, p->d_val, p->length);
    cuda_vec_int_copy_d2h(h_b, b->d_val, b->length);
    for (c_int j = 0; j < x->length; j++) h_x[h_p[j]] = h_b[j];
    cuda_vec_int_copy_h2d(x->d_val, h_x, x->length);
    c_free(h_p); c_free(h_b); c_free(h_x);
}
