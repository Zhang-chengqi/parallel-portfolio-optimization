#ifndef CUDA_CONFIG_H
#define CUDA_CONFIG_H

#if defined(DFLOAT)
  typedef float  cuda_float;
  #define CUDA_DATA_TYPE   CUDA_R_32F
#else
  typedef double cuda_float;
  #define CUDA_DATA_TYPE   CUDA_R_64F
#endif

#ifdef __CUDACC__
#define THREADS_PER_BLOCK   256
#define ELEMENTS_PER_THREAD   8
#endif

#endif