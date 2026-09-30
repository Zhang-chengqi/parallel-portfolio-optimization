#include "cuda_utils.h"

extern "C" {
CudaContext g_cuda_ctx = {0, 0, 0};
}

void cuda_context_create(CudaContext* ctx) {
    ctx->device_id = 0;
    cudaGetDevice(&ctx->device_id);
    CUBLAS_CHECK(cublasCreate(&ctx->cublas));
    CUSPARSE_CHECK(cusparseCreate(&ctx->cusparse));
}

void cuda_context_destroy(CudaContext* ctx) {
    if (ctx->cublas)   { cublasDestroy(ctx->cublas); ctx->cublas = 0; }
    if (ctx->cusparse) { cusparseDestroy(ctx->cusparse); ctx->cusparse = 0; }
}