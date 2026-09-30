/**
 *  cuosqp_1 - CUDA Algebra Type Definitions
 *
 *  Replaces osqp/algebra/default/algebra_impl.h when CUDA_SUPPORT is ON.
 *  All vector/matrix data lives in GPU device memory.
 */
#ifndef CUDA_ALGEBRA_TYPES_H
#define CUDA_ALGEBRA_TYPES_H

#ifdef __cplusplus
extern "C" {
#endif

#include "osqp_api_types.h"   /* c_int, c_float */

/*********************************************
 *  OSQPVector types (device memory)
 *********************************************/
struct OSQPVectori_ {
    c_int *d_val;     /* device pointer */
    c_int  length;
};

struct OSQPVectorf_ {
    c_float *d_val;   /* device pointer */
    c_int    length;
};

/*********************************************
 *  OSQPMatrix type (CSR in device memory)
 *********************************************/
typedef struct csr_t csr;  /* forward decl */

struct OSQPMatrix_ {
    csr     *S;                   /* CSR device matrix (P as full symmetric, A as regular) */
    csr     *At;                  /* CSR device transpose (only for A; NULL for P) */
    c_int   *d_A_to_At_ind;       /* A->At permutation index (for value updates); NULL for P */
    /* P-specific fields */
    c_float *d_P_triu_val;        /* original triu P values (host-mirrored on device) */
    c_int   *d_P_triu_to_full_ind;/* triu -> full permutation index */
    c_int   *d_P_full_to_triu_ind;/* full -> triu permutation index */
    c_int   *d_P_diag_ind;        /* indices of diagonal entries in full CSR P */
    c_int    P_triu_nnz;          /* number of triu nonzeros */
    c_int    symmetric;           /* 1 if P (triu input), 0 if A (full input) */
};

#ifdef __cplusplus
}
#endif

#endif /* CUDA_ALGEBRA_TYPES_H */
