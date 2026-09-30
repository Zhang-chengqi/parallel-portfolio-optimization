#ifndef PROX_GPU_H
#define PROX_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

#include "osqp_api_types.h"

void prox_gpu_init(c_int max_n);
void prox_gpu_free(void);

/* Get device pointer for reference portfolio v (cached, copies on change) */
c_float* prox_gpu_get_dv(const c_float *h_v, c_int n);

void prox_combined_gpu(c_float *d_w, const c_float *d_v, c_int n,
                       c_float kappa_dev, c_float kappa_pair, c_float rho);

#ifdef __cplusplus
}
#endif

#endif /* PROX_GPU_H */
