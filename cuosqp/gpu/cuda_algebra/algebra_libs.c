/**
 *  cuosqp_1 - CUDA algebra library initialization
 *
 *  Replaces osqp/algebra/default/algebra_libs.c for CUDA builds.
 *  Initializes the global CUDA context (cuBLAS + cuSPARSE handles)
 *  when OSQP sets up, before any matrix/vector allocation.
 */
#include "osqp_api_types.h"
#include "../cuda_utils.h"

extern CudaContext g_cuda_ctx;

c_int osqp_algebra_init_libs(c_int algebra_device) {
    (void)algebra_device;
    /* Create CUDA context (cuBLAS + cuSPARSE) eagerly so that
     * OSQPMatrix_new_from_csc and OSQPVectorf_malloc can use them. */
    if (!g_cuda_ctx.cublas || !g_cuda_ctx.cusparse) {
        cuda_context_create(&g_cuda_ctx);
    }
    return 0;
}

void osqp_algebra_free_libs(void) {
    /* Context is destroyed at program exit; keep it alive for repeated solves. */
    return;
}
