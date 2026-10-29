#include "memory.h"
#include "cuda_utils.h"
#include <chrono>
#include <thread>
#include <time.h>

static void sleep_for_allocation_retry() {
    std::this_thread::sleep_for(std::chrono::seconds(10));
}

/* Shared GPU cards can be occupied by other users' jobs, so cudaMalloc may
 * fail with OOM at any moment. Instead of aborting, wait and retry until
 * memory becomes available (their job ends -> we grab it within seconds).
 * CUOSQP_ALLOC_TIMEOUT_SEC caps the wait; 0/unset = wait forever. */
static void* gpu_malloc_retry(size_t size, int managed, const char *zero_init_tag) {
    double timeout_sec = 0.0;
    const char *env = getenv("CUOSQP_ALLOC_TIMEOUT_SEC");
    if (env && env[0]) timeout_sec = atof(env);

    void *ptr = 0;
    time_t start = time(NULL);
    for (;;) {
        cudaError_t err = managed ? cudaMallocManaged(&ptr, size)
                                  : cudaMalloc(&ptr, size);
        if (err == cudaSuccess) {
            if (zero_init_tag) {
                CUOSQP_CHECK(cudaMemset(ptr, 0, size));
            }
            return ptr;
        }
        if (err != cudaErrorMemoryAllocation) {
            fprintf(stderr, "[CUDA ERROR] memory.cu cudaMalloc(%zu): %s\n",
                    size, cudaGetErrorString(err));
            abort();
        }
        /* Clear the sticky allocation error before retrying. Otherwise a
         * successful retry can leave cudaGetLastError() reporting OOM and
         * abort the next kernel launch. */
        (void)cudaGetLastError();
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        time_t now = time(NULL);
        char ts[32];
        strftime(ts, sizeof(ts), "%H:%M:%S", localtime(&now));
        double elapsed = difftime(time(NULL), start);
        fprintf(stderr,
                "[OOM WAIT] %s need %.1f MB, free %.1f/%.1f MB "
                "(waited %.0fs) - retrying in 10s%s\n",
                ts, size / 1048576.0, free_vram / 1048576.0,
                total_vram / 1048576.0, elapsed,
                timeout_sec > 0.0 ? "" : ", no timeout");
        fflush(stderr);
        if (timeout_sec > 0.0 && elapsed >= timeout_sec) {
            fprintf(stderr, "[OOM WAIT] giving up after %.0fs (timeout)\n",
                    elapsed);
            return 0;
        }
        sleep_for_allocation_retry();
    }
}

void* gpu_malloc(size_t size) {
    return gpu_malloc_retry(size, 0, NULL);
}

void* gpu_calloc(size_t size) {
    return gpu_malloc_retry(size, 0, "zero");
}

void gpu_free(void* ptr) {
    if (ptr) cudaFree(ptr);
}

#if defined(UNIFIED_MEMORY)
void* gpu_managed_malloc(size_t size) {
    return gpu_malloc_retry(size, 1, NULL);
}

void* gpu_managed_calloc(size_t size) {
    return gpu_malloc_retry(size, 1, "zero");
}
#endif
