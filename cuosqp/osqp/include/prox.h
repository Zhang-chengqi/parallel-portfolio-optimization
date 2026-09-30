#ifndef PROX_H
#define PROX_H

#ifdef __cplusplus
extern "C" {
#endif

#include "osqp_api_types.h"

/* Combined L1 proximal operator for portfolio optimization.
   w: in-place modified (n_prox elements)
   v: reference portfolio (n_prox elements)
   n: number of elements
   kappa_dev, kappa_pair: L1 penalty weights
   rho: ADMM penalty parameter
   Uses Dykstra to compose soft-threshold (|w-v|) and SLOPE (sum|w_i-w_j|). */
void prox_combined(c_float *w, const c_float *v, c_int n,
                   c_float kappa_dev, c_float kappa_pair, c_float rho);

#ifdef __cplusplus
}
#endif

#endif /* PROX_H */
