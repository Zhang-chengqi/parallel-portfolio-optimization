#include "lin_sys.h"
#include <stdlib.h>
#include <stdio.h>

const char *LINSYS_SOLVER_NAME[] = { "qdldl", "cuda pcg" };

#ifdef CUDA_SUPPORT
# include "pcg_interface.h"
#else
# include "qdldl_interface.h"
#endif

c_int load_linsys_solver(enum linsys_solver_type linsys_solver) {
    (void)linsys_solver;
    return 0;
}

c_int unload_linsys_solver(enum linsys_solver_type linsys_solver) {
    (void)linsys_solver;
    return 0;
}

#ifdef CUDA_SUPPORT

c_int init_linsys_solver(LinSysSolver **s, const OSQPMatrix *P, const OSQPMatrix *A,
                          const OSQPVectorf *rho_vec, OSQPSettings *settings,
                          c_float *scaled_pri_res, c_float *scaled_dua_res, c_int polish) {
    (void)polish;
    *s = create_cuda_pcg_solver(P, A, rho_vec, settings, scaled_pri_res, scaled_dua_res);
    return *s ? 0 : 1;
}

#else

c_int init_linsys_solver(LinSysSolver **s, const OSQPMatrix *P, const OSQPMatrix *A,
                          const OSQPVectorf *rho_vec, OSQPSettings *settings,
                          c_float *scaled_pri_res, c_float *scaled_dua_res, c_int polish) {
    return init_linsys_solver_qdldl((qdldl_solver**)s, P, A, rho_vec, settings, polish);
}

#endif