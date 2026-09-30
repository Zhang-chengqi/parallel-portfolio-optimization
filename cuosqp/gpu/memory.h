#ifndef GPU_MEMORY_H
#define GPU_MEMORY_H

#ifdef __cplusplus
extern "C" {
#endif

void* gpu_malloc(size_t size);
void* gpu_calloc(size_t size);
void  gpu_free(void* ptr);

#if defined(UNIFIED_MEMORY)
  void* gpu_managed_malloc(size_t size);
  void* gpu_managed_calloc(size_t size);
  #define gpu_alloc(n)   gpu_managed_malloc(n)
  #define gpu_alloc_zero(n) gpu_managed_calloc(n)
#else
  #define gpu_alloc(n)   gpu_malloc(n)
  #define gpu_alloc_zero(n) gpu_calloc(n)
#endif

#ifdef __cplusplus
}
#endif

#endif