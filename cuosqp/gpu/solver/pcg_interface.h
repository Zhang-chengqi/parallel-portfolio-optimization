/**
 *  cuosqp_1 - PCG interface header
 *
 *  Declares the factory function that creates a LinSysSolver backed
 *  by our CUDA PCG solver. Called by osqp/src/lin_sys.c.
 */
#ifndef PCG_INTERFACE_H
#define PCG_INTERFACE_H

#include "types.h"
#include "osqp_api_types.h"

#ifdef __cplusplus
extern "C" {
#endif

LinSysSolver* create_cuda_pcg_solver(const OSQPMatrix *P,
                                      const OSQPMatrix *A,
                                      const OSQPVectorf *rho_vec,
                                      OSQPSettings *settings,
                                      c_float *scaled_pri_res,
                                      c_float *scaled_dua_res);

#ifdef __cplusplus
}
#endif

#endif /* PCG_INTERFACE_H */
