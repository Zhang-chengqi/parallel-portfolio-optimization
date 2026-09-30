#include "proj.h"
#include "prox.h"

#ifdef CUDA_SUPPORT
#include "prox_gpu.h"
extern void cuda_vec_bound(c_float *d_x, const c_float *d_z,
                           const c_float *d_l, const c_float *d_u, c_int n);
#endif


void project(OSQPWorkspace *work, OSQPVectorf *z) {

  if (work->use_prox && work->n_prox > 0) {
    c_int n_prox = work->n_prox;
    c_int n_rest = OSQPVectorf_length(z) - n_prox;
    c_float *zd = OSQPVectorf_data(z);
    c_float rho = 1.0 / work->rho_inv;

#ifdef CUDA_SUPPORT
    /* All-GPU prox: get cached device v, then prox on device */
    c_float *d_v = prox_gpu_get_dv(work->prox_v, n_prox);
    prox_combined_gpu(zd, d_v, n_prox,
                      work->kappa_dev, work->kappa_pair, rho);
    /* Box-project the constraint sub-block z[n_prox:] */
    cuda_vec_bound(zd + n_prox, zd + n_prox,
                   OSQPVectorf_data(work->data->l) + n_prox,
                   OSQPVectorf_data(work->data->u) + n_prox, n_rest);
#else
    /* CPU: operate in-place, then box-project constraint sub-block */
    prox_combined(zd, work->prox_v, n_prox,
                  work->kappa_dev, work->kappa_pair, rho);
    c_float *ld = OSQPVectorf_data(work->data->l) + n_prox;
    c_float *ud = OSQPVectorf_data(work->data->u) + n_prox;
    for (c_int i = 0; i < n_rest; i++) {
      c_float v = zd[n_prox + i];
      zd[n_prox + i] = (v < ld[i]) ? ld[i] : (v > ud[i]) ? ud[i] : v;
    }
#endif
    return;
  }

  OSQPVectorf_ew_bound_vec(z,z,work->data->l,work->data->u);

}

void project_polar_reccone(OSQPVectorf      *y,
                           OSQPVectorf      *l,
                           OSQPVectorf      *u,
                           c_float       infval){

  OSQPVectorf_project_polar_reccone(y,l,u,infval);

}


c_int test_in_reccone(const OSQPVectorf *y,
                      const OSQPVectorf *l,
                      const OSQPVectorf *u,
                      c_float        infval,
                      c_float          tol){

  return OSQPVectorf_in_reccone(y,l,u,infval,tol);
  
}

void project_normalcone(OSQPWorkspace *work, OSQPVectorf *z, OSQPVectorf *y) {

  // NB: Use z_prev as temporary vector

  //z_prev = z + y;
  OSQPVectorf_plus(work->z_prev,z,y);

  // z = min(max(z_prev,l),u)
  OSQPVectorf_ew_bound_vec(z, work->z_prev, work->data->l, work->data->u);

  //y = z_prev - z;
  OSQPVectorf_minus(y,work->z_prev,z);
}
