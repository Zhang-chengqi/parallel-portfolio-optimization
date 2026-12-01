cmake_minimum_required(VERSION 3.18)
project(cuosqp LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 14)

option(CUDA_SUPPORT "Build with CUDA GPU acceleration" ON)
if(CUDA_SUPPORT)
    option(DFLOAT "Use single precision (float)" ON)
    option(DLONG "Use 64-bit integers" OFF)
else()
    option(DFLOAT "Use single precision (float)" OFF)
    option(DLONG "Use 64-bit integers" ON)
endif()
option(UNIFIED_MEMORY "Enable CUDA unified memory" OFF)
option(PROFILING "Enable solver profiling" ON)
option(PRINTING "Enable solver printing" OFF)
option(CTRLC "Enable Ctrl-C interrupt" ON)

if(CUDA_SUPPORT AND DLONG)
    message(FATAL_ERROR "CUDA backend requires 32-bit indices; set DLONG=OFF")
endif()

# Enable CUDA before defining osqp_core.  The CUDA algebra bridge is a .c file
# that includes cuda_runtime.h, so it needs the toolkit include directory even
# though CMake compiles it with the host C compiler.
if(CUDA_SUPPORT)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    find_package(CUDAToolkit REQUIRED)
    # Several host-compiled .c targets include cuda_runtime.h directly.
    # Apply the toolkit headers globally so every CUDA-enabled target sees them.
    include_directories(SYSTEM ${CUDAToolkit_INCLUDE_DIRS})
endif()

# These definitions are needed by vendored QDLDL sources before they include
# the generated OSQP configuration header. The generated header guards each
# definition with #ifndef to avoid duplicate-definition warnings.
if(DFLOAT)
    add_compile_definitions(DFLOAT)
endif()
if(DLONG)
    add_compile_definitions(DLONG)
endif()
if(PROFILING)
    add_compile_definitions(PROFILING)
endif()
if(CTRLC)
    add_compile_definitions(CTRLC)
endif()

# ── osqp_config.h generation ──
configure_file(configure/osqp_configure.h.in osqp_configure.h)

# Vendored QDLDL headers are configuration outputs.  The top-level build
# compiles QDLDL sources directly, so generate them here instead of relying on
# a previous standalone QDLDL configure step.
if(DFLOAT)
    set(QDLDL_FLOAT_TYPE "float")
else()
    set(QDLDL_FLOAT_TYPE "double")
endif()
if(DLONG)
    set(QDLDL_INT_TYPE "long long")
    set(QDLDL_INT_TYPE_MAX "LLONG_MAX")
else()
    set(QDLDL_INT_TYPE "int")
    set(QDLDL_INT_TYPE_MAX "INT_MAX")
endif()
set(QDLDL_BOOL_TYPE "unsigned char")
set(QDLDL_VERSION_MAJOR "0")
set(QDLDL_VERSION_MINOR "1")
set(QDLDL_VERSION_PATCH "6")

configure_file(
    osqp/solver/qdldl/qdldl_sources/configure/qdldl_types.h.in
    ${CMAKE_BINARY_DIR}/qdldl_types.h
    @ONLY
    NEWLINE_STYLE LF
)
configure_file(
    osqp/solver/qdldl/qdldl_sources/configure/qdldl_version.h.in
    ${CMAKE_BINARY_DIR}/qdldl_version.h
    @ONLY
    NEWLINE_STYLE LF
)

# ═══════════════════════════════════════════════════════════
#  OSQP Core (static library, always built)
# ═══════════════════════════════════════════════════════════

set(OSQP_SRC
    osqp/src/osqp_api.c
    osqp/src/auxil.c
    osqp/src/ctrlc.c
    osqp/src/error.c
    osqp/src/polish.c
    osqp/src/proj.c
    osqp/src/prox.c
    osqp/src/scaling.c
    osqp/src/util.c
    osqp/src/lin_sys.c
)

# Algebra sources depend on whether CUDA is enabled.
# - CPU build: use osqp/algebra/default/{vector.c, matrix.c} (host memory)
# - CUDA build: use gpu/cuda_algebra/{vector.cu, matrix.cu} (device memory)
#   The CUDA algebra implements the same OSQPVectorf_*/OSQPMatrix_* API
#   but stores all data in GPU memory.
if(CUDA_SUPPORT)
    set(OSQP_ALGEBRA_SRC
        gpu/cuda_algebra/algebra_libs.c
        osqp/algebra/csc_tools/csc_math.c
        osqp/algebra/csc_tools/csc_utils.c
    )
else()
    set(OSQP_ALGEBRA_SRC
        osqp/algebra/default/algebra_libs.c
        osqp/algebra/default/matrix.c
        osqp/algebra/default/vector.c
        osqp/algebra/csc_tools/csc_math.c
        osqp/algebra/csc_tools/csc_utils.c
    )
endif()

set(QDLDL_SRC
    osqp/solver/kkt_common/kkt.c
    osqp/solver/qdldl/qdldl_interface.c
    osqp/solver/qdldl/qdldl_sources/src/qdldl.c
    osqp/solver/qdldl/amd/src/amd_1.c
    osqp/solver/qdldl/amd/src/amd_2.c
    osqp/solver/qdldl/amd/src/amd_aat.c
    osqp/solver/qdldl/amd/src/amd_control.c
    osqp/solver/qdldl/amd/src/amd_defaults.c
    osqp/solver/qdldl/amd/src/amd_info.c
    osqp/solver/qdldl/amd/src/amd_order.c
    osqp/solver/qdldl/amd/src/amd_post_tree.c
    osqp/solver/qdldl/amd/src/amd_postorder.c
    osqp/solver/qdldl/amd/src/amd_preprocess.c
    osqp/solver/qdldl/amd/src/amd_valid.c
    osqp/solver/qdldl/amd/src/SuiteSparse_config.c
)

add_library(osqp_core STATIC
    ${OSQP_SRC}
    ${OSQP_ALGEBRA_SRC}
    ${QDLDL_SRC}
)

target_include_directories(osqp_core PRIVATE
    osqp/include
    osqp/algebra/default
    osqp/algebra/csc_tools
    osqp/solver/kkt_common
    osqp/solver/qdldl
    osqp/solver/qdldl/qdldl_sources/include
    osqp/solver/qdldl/qdldl_sources/configure
    osqp/solver/qdldl/amd/include
    ${CMAKE_BINARY_DIR}
)
if(WIN32)
    target_compile_definitions(osqp_core PRIVATE _WIN32 IS_WINDOWS)
endif()
if(UNIX)
    # The CPU algebra and QDLDL use libm functions such as sqrt and fmod.
    target_link_libraries(osqp_core PUBLIC m)
endif()
if(CUDA_SUPPORT)
    target_include_directories(osqp_core PRIVATE
        gpu/solver
        gpu/cuda_algebra
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_compile_definitions(osqp_core PRIVATE CUDA_SUPPORT)
endif()

# ═══════════════════════════════════════════════════════════
#  GPU Backend (static library, optional)
# ═══════════════════════════════════════════════════════════

if(CUDA_SUPPORT)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        message(STATUS "CMAKE_CUDA_ARCHITECTURES not set; using CMake/compiler default")
    endif()

    if(UNIFIED_MEMORY)
        add_compile_definitions(UNIFIED_MEMORY)
        add_compile_definitions($<$<COMPILE_LANGUAGE:CUDA>:UNIFIED_MEMORY>)
    endif()

    set(GPU_SRC
        gpu/memory.cu
        gpu/cuda_utils.cu
        gpu/cuda_algebra/csr.cu
        gpu/cuda_algebra/cuda_vec.cu
        gpu/cuda_algebra/vector.cu
        gpu/cuda_algebra/matrix.cu
        gpu/solver/pcg_solver.cu
        gpu/solver/pcg_interface.cu
        gpu/prox_gpu.cu
    )

    add_library(cuosqp_gpu STATIC ${GPU_SRC})

    target_include_directories(cuosqp_gpu PRIVATE
        gpu
        gpu/solver
        gpu/cuda_algebra
        osqp/include
        osqp/algebra/default
        osqp/algebra/csc_tools
        ${CMAKE_BINARY_DIR}
    )

    target_link_libraries(cuosqp_gpu PRIVATE
        osqp_core
        cusparse cublas cudart
    )
endif()

# ═══════════════════════════════════════════════════════════
#  Benchmarks
# ═══════════════════════════════════════════════════════════

if(CUDA_SUPPORT)
    # GPU normal scale (7 problems x 4 sizes = 28 tests)
    add_executable(bench_gpu benchmarks/gpu_bench.c)
    target_include_directories(bench_gpu PRIVATE
        gpu gpu/solver gpu/cuda_algebra
        osqp/include osqp/algebra/default osqp/algebra/csc_tools
        ${CMAKE_BINARY_DIR}
    )
    target_compile_definitions(bench_gpu PRIVATE USE_GPU=1)
    target_link_libraries(bench_gpu osqp_core cuosqp_gpu cudart)

    # GPU large scale (Control only, 2e7/3e7)
    add_executable(bench_gpu_large benchmarks/gpu_bench.c)
    target_include_directories(bench_gpu_large PRIVATE
        gpu gpu/solver gpu/cuda_algebra
        osqp/include osqp/algebra/default osqp/algebra/csc_tools
        ${CMAKE_BINARY_DIR}
    )
    target_compile_definitions(bench_gpu_large PRIVATE USE_GPU=1 LARGE_SCALE=1)
    target_link_libraries(bench_gpu_large osqp_core cuosqp_gpu cudart)

    # CLI solver
    add_executable(solver_cli benchmarks/solver_cli.c)
    target_include_directories(solver_cli PRIVATE
        gpu gpu/solver gpu/cuda_algebra
        osqp/include osqp/algebra/default osqp/algebra/csc_tools ${CMAKE_BINARY_DIR}
    )
    target_link_libraries(solver_cli osqp_core cuosqp_gpu cudart)

    # Structured full-five-constraint QP solver prototype.
    # x-update: cuosqp PCG on (I + tau P)
    # z-update: CUDA Dykstra projection over affine halfspaces.
    add_executable(full5_gpu_solver benchmarks/full5_gpu_solver.cu)
    target_include_directories(full5_gpu_solver PRIVATE
        gpu gpu/solver gpu/cuda_algebra
        osqp/include osqp/algebra/default osqp/algebra/csc_tools ${CMAKE_BINARY_DIR}
    )
    target_link_libraries(full5_gpu_solver
        osqp_core cuosqp_gpu cusparse cublas cudart
    )
endif()

# CPU-only benchmark (same source, USE_GPU=0)
if(NOT CUDA_SUPPORT)
    add_executable(bench_cpu benchmarks/gpu_bench.c)
    target_include_directories(bench_cpu PRIVATE
        osqp/include osqp/algebra/default osqp/algebra/csc_tools
        ${CMAKE_BINARY_DIR}
    )
    target_compile_definitions(bench_cpu PRIVATE USE_GPU=0)
    target_link_libraries(bench_cpu osqp_core)

    # CPU CLI solver
    add_executable(solver_cli benchmarks/solver_cli.c)
    target_include_directories(solver_cli PRIVATE
        osqp/include osqp/algebra/default osqp/algebra/csc_tools ${CMAKE_BINARY_DIR}
    )
    target_link_libraries(solver_cli osqp_core)
endif()
