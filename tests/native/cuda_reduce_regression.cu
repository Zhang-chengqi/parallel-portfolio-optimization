/* Link with --wrap=gpu_malloc to measure GPU allocation volume. */
#include "cuda_utils.h"
#include "cuda_vec.h"
#include "memory.h"
#include <cmath>
#include <cstdio>

static size_t allocated_bytes = 0;
extern "C" void* __real_gpu_malloc(size_t bytes);
extern "C" void* __wrap_gpu_malloc(size_t bytes) {
    allocated_bytes += bytes;
    return __real_gpu_malloc(bytes);
}

int main() {
    cuda_context_create(&g_cuda_ctx);
    const c_int n = 16;
    c_float input[n];
    for (int i = 0; i < n; ++i) input[i] = i + 1;
    c_float *device = (c_float*)gpu_malloc(sizeof(input));
    CUOSQP_CHECK(cudaMemcpy(device, input, sizeof(input), cudaMemcpyHostToDevice));
    int failed = 0;
    c_float result;
    allocated_bytes = 0;
    cuda_vec_norm_inf(device, n, &result);
    std::printf("aligned norm: result=%g allocation_bytes=%zu\n",
                (double)result, allocated_bytes);
    failed |= result != 16 || allocated_bytes >= sizeof(input);
    allocated_bytes = 0;
    cuda_vec_prod(device, device, n, &result);
    std::printf("aligned dot: result=%g allocation_bytes=%zu\n",
                (double)result, allocated_bytes);
    failed |= std::fabs(result - 1496) > 1e-5 || allocated_bytes >= sizeof(input);
    // Offset views keep the existing copy path and must preserve their values.
    cuda_vec_norm_inf(device + 1, 8, &result);
    failed |= result != 9;
    cuda_vec_prod(device + 1, device + 1, 8, &result);
    failed |= std::fabs(result - 284) > 1e-5;
    gpu_free(device);
    cuda_context_destroy(&g_cuda_ctx);
    return failed;
}
