/**
 * Structured full-five-constraint QP solver prototype.
 *
 * x-update:
 *   cuosqp PCG solves (I + tau P) x = rhs.
 *
 * z-update:
 *   Decomposition equalities are projected exactly.  For the complete
 *   pairwise-difference graph, H = 3 I + D^T D = (n+3) I - 11^T, so the
 *   projection has a closed-form solution and does not need another PCG
 *   solve.  The remaining affine inequalities, elementwise box bounds, and
 *   nonnegative slacks use independent CUDA Dykstra correction buffers.
 *
 * The executable reads a small binary problem file and writes the final z
 * vector as float32.  This is intentionally a prototype for validating the
 * structured cuosqp decomposition before it is folded into the main CLI.
 */

#include "pcg_solver.h"
#include "csr.h"
#include "cuda_utils.h"
#include "memory.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

#define THREADS_PER_BLOCK 256
#define HALFSPACE_MAX_THREADS 1024
#define FULL5_MAGIC 0x46554C38
#define ROW_PLAN_MAGIC 0x4E4C5052
#define ROW_PLAN_VERSION 1

/* NaN-propagating max: fmaxf(NaN, y) == y silently discards NaNs, which made
 * residual kernels report exact-zero residuals over a NaN solution. */
template <typename T>
__host__ __device__ __forceinline__ T fmax_nan(T a, T b) {
    return (a != a) ? a : ((b != b) ? b : (a > b ? a : b));
}

template <typename T>
__host__ __device__ __forceinline__ T fabs_local(T value) {
    return value < T(0) ? -value : value;
}

template <typename T>
__host__ __device__ __forceinline__ T fmax_local(T a, T b) {
    return a > b ? a : b;
}

template <typename T>
__host__ __device__ __forceinline__ T fmin_local(T a, T b) {
    return a < b ? a : b;
}

static bool read_bytes(std::ifstream& f, void* dst, size_t bytes) {
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    return f.good();
}

template <typename T>
static bool read_vec(std::ifstream& f, std::vector<T>& v) {
    if (v.empty()) return true;
    return read_bytes(f, v.data(), v.size() * sizeof(T));
}

struct RowPlanSegmentInfo {
    int32_t group = -1;
    int32_t count = 0;
    int64_t total_nnz = 0;
    int64_t batch_count = 0;
    std::vector<int32_t> exported;
    std::vector<int32_t> original;
};

struct RowPlanInfo {
    int64_t max_rows_per_batch = 0;
    int64_t row_count = 0;
    std::vector<RowPlanSegmentInfo> segments;
};

static bool read_row_plan(const std::string& path, RowPlanInfo& info) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) return false;
    uint32_t magic = 0;
    int32_t version = 0;
    int32_t n_segments = 0;
    int64_t max_rows_per_batch = 0;
    if (!read_bytes(f, &magic, sizeof(magic)) ||
        !read_bytes(f, &version, sizeof(version)) ||
        !read_bytes(f, &n_segments, sizeof(n_segments)) ||
        !read_bytes(f, &max_rows_per_batch, sizeof(max_rows_per_batch))) {
        return false;
    }
    if (magic != ROW_PLAN_MAGIC || version != ROW_PLAN_VERSION ||
        n_segments < 0 || max_rows_per_batch <= 0) {
        return false;
    }
    info.max_rows_per_batch = max_rows_per_batch;
    info.segments.clear();
    for (int32_t index = 0; index < n_segments; ++index) {
        RowPlanSegmentInfo segment;
        if (!read_bytes(f, &segment.group, sizeof(segment.group)) ||
            !read_bytes(f, &segment.count, sizeof(segment.count)) ||
            !read_bytes(f, &segment.total_nnz, sizeof(segment.total_nnz)) ||
            !read_bytes(f, &segment.batch_count,
                        sizeof(segment.batch_count))) {
            return false;
        }
        if (segment.group < 0 || segment.group > 5 ||
            segment.count < 0 || segment.total_nnz < 0 ||
            segment.batch_count < 0) {
            return false;
        }
        segment.exported.resize(segment.count);
        segment.original.resize(segment.count);
        if (!read_vec(f, segment.exported) ||
            !read_vec(f, segment.original)) {
            return false;
        }
        info.row_count += segment.count;
        info.segments.push_back(segment);
    }
    return f.peek() == std::char_traits<char>::eof();
}

static const char* row_group_name(int32_t code) {
    switch (code) {
        case 0: return "constraints_2";
        case 1: return "constraints_3";
        case 2: return "path_l1";
        case 3: return "pair_l1";
        case 4: return "downside";
        case 5: return "global_budget";
        default: return "other";
    }
}

static bool write_bytes(const std::string& path, const void* src, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f.good()) return false;
    f.write(reinterpret_cast<const char*>(src), static_cast<std::streamsize>(bytes));
    return f.good();
}

__global__ void copy_kernel(c_float* dst, const c_float* src, c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void axpy3_kernel(c_float* out, const c_float* a, const c_float* b,
                             const c_float* c, c_float aa, c_float bb,
                             c_float cc,
                             c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = aa * a[i] + bb * b[i] + cc * c[i];
    }
}

/* Exact projection onto the decomposition equalities.
 *
 * Eliminating s+/- and q+/- from the normal equations of the 5-block
 * orthogonal projection gives
 *
 *   (3 I + D^T D) w = 2 y_w + v + (s+_y - s-_y) + D^T(q+_y - q-_y),
 *
 * where D contains the complete pairwise-difference rows.  For a complete
 * graph, D^T D = n I - 11^T, so 3 I + D^T D = (n+3) I - 11^T.
 */
__global__ void init_eq_rhs_kernel(const c_float* z,
                                   const c_float* corr,
                                   const c_float* v,
                                   c_float* rhs,
                                   int n_assets,
                                   int n_periods,
                                   int off_w,
                                   int off_sp,
                                   int off_sm) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_assets * n_periods;
    if (idx >= total) return;
    int m = idx / n_assets;
    int i = idx - m * n_assets;
    int iw = off_w + idx;
    int isp = off_sp + idx;
    int ism = off_sm + idx;
    c_float yw = z[iw] + corr[iw];
    c_float ysp = z[isp] + corr[isp];
    c_float ysm = z[ism] + corr[ism];
    rhs[iw] = c_float(2.0) * yw + v[i] + ysp - ysm;
}

__global__ void accumulate_pair_rhs_kernel(const c_float* z,
                                           const c_float* corr,
                                           c_float* rhs,
                                           const c_int* pair_i,
                                           const c_int* pair_j,
                                           int n_assets,
                                           int n_periods,
                                           int n_pairs,
                                           int off_w,
                                           int off_qp,
                                           int off_qm) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_pairs * n_periods;
    if (idx >= total) return;
    int m = idx / n_pairs;
    int k = idx - m * n_pairs;
    int i = pair_i[k];
    int j = pair_j[k];
    c_float b0 = (z[off_qp + idx] + corr[off_qp + idx]) -
                 (z[off_qm + idx] + corr[off_qm + idx]);
    atomicAdd(rhs + off_w + m * n_assets + i, b0);
    atomicAdd(rhs + off_w + m * n_assets + j, -b0);
}

__global__ void finish_eq_w_kernel(const c_float* y,
                                   const c_float* corr,
                                   const c_float* w_sol,
                                   c_float* x,
                                   c_float* p_eq,
                                   int n_w,
                                   int off_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_w) return;
    c_float xw = w_sol[idx];
    c_float yw = y[off_w + idx] + corr[off_w + idx];
    p_eq[off_w + idx] = yw - xw;
    x[off_w + idx] = xw;
}

__global__ void finish_eq_s_kernel(const c_float* y,
                                   const c_float* corr,
                                   const c_float* w_sol,
                                   const c_float* v,
                                   c_float* x,
                                   c_float* p_eq,
                                   int n_assets,
                                   int n_periods,
                                   int off_sp,
                                   int off_sm) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_assets * n_periods;
    if (idx >= total) return;
    int m = idx / n_assets;
    int i = idx - m * n_assets;
    int isp = off_sp + idx;
    int ism = off_sm + idx;
    c_float ysp = y[isp] + corr[isp];
    c_float ysm = y[ism] + corr[ism];
    c_float s_sum = ysp + ysm;
    c_float rt = w_sol[idx] - v[i];
    c_float xsp = c_float(0.5) * (s_sum + rt);
    c_float xsm = c_float(0.5) * (s_sum - rt);
    p_eq[isp] = ysp - xsp;
    p_eq[ism] = ysm - xsm;
    x[isp] = xsp;
    x[ism] = xsm;
}

__global__ void finish_eq_q_kernel(const c_float* y,
                                   const c_float* corr,
                                   const c_float* w_sol,
                                   const c_int* pair_i,
                                   const c_int* pair_j,
                                   c_float* x,
                                   c_float* p_eq,
                                   int n_assets,
                                   int n_periods,
                                   int n_pairs,
                                   int off_qp,
                                   int off_qm) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_pairs * n_periods;
    if (idx >= total) return;
    int m = idx / n_pairs;
    int k = idx - m * n_pairs;
    int i = pair_i[k];
    int j = pair_j[k];
    int iqp = off_qp + idx;
    int iqm = off_qm + idx;
    c_float yqp = y[iqp] + corr[iqp];
    c_float yqm = y[iqm] + corr[iqm];
    c_float b_sum = yqp + yqm;
    c_float bt = w_sol[m * n_assets + i] -
                 w_sol[m * n_assets + j];
    c_float xqp = c_float(0.5) * (b_sum + bt);
    c_float xqm = c_float(0.5) * (b_sum - bt);
    p_eq[iqp] = yqp - xqp;
    p_eq[iqm] = yqm - xqm;
    x[iqp] = xqp;
    x[iqm] = xqm;
}

/* Solve ((n+3) I - 11^T) w = rhs independently for each period. */
__global__ void solve_eq_direct_kernel(const c_float* rhs,
                                       c_float* w,
                                       int n_assets,
                                       int n_periods) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    int period = blockIdx.x;
    int tid = threadIdx.x;
    if (period >= n_periods) return;

    c_float local = c_float(0.0);
    for (int i = tid; i < n_assets; i += blockDim.x) {
        local += rhs[period * n_assets + i];
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }

    c_float denominator = c_float(n_assets + 3);
    c_float shift = sh[0] / c_float(3.0);
    for (int i = tid; i < n_assets; i += blockDim.x) {
        int idx = period * n_assets + i;
        w[idx] = (rhs[idx] + shift) / denominator;
    }
}

/* Equality residuals after the inequality/nonnegative projections. */
__global__ void equality_violation_kernel(const c_float* z,
                                          const c_float* v,
                                          const c_int* pair_i,
                                          const c_int* pair_j,
                                          int n_assets,
                                          int n_periods,
                                          int n_pairs,
                                          int off_w,
                                          int off_sp,
                                          int off_sm,
                                          int off_qp,
                                          int off_qm,
                                          c_float* out) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    int tid = threadIdx.x;
    c_float local = c_float(0.0);
    int ns = n_assets * n_periods;
    for (int idx = tid; idx < ns; idx += blockDim.x) {
        int m = idx / n_assets;
        int i = idx - m * n_assets;
        c_float r = z[off_sp + idx] - z[off_sm + idx] -
                    (z[off_w + idx] - v[i]);
        local = fmax_nan(local, fabs_local(r));
    }
    int nq = n_pairs * n_periods;
    for (int idx = tid; idx < nq; idx += blockDim.x) {
        int m = idx / n_pairs;
        int k = idx - m * n_pairs;
        int i = pair_i[k];
        int j = pair_j[k];
        c_float r = z[off_qp + idx] - z[off_qm + idx] -
                    (z[off_w + m * n_assets + i] -
                     z[off_w + m * n_assets + j]);
        local = fmax_nan(local, fabs_local(r));
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] = fmax_nan(sh[tid], sh[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) out[0] = sh[0];
}

/* Return [||x-z||inf, ||z-z_prev||inf/tau, ||x||inf, ||z||inf, ||u||inf]. */
__global__ void residual_stats_kernel(const c_float* x,
                                      const c_float* z,
                                      const c_float* z_prev,
                                      const c_float* u,
                                      c_float tau,
                                      c_float* stats,
                                      c_int n) {
    __shared__ c_float sh[5 * THREADS_PER_BLOCK];
    c_int tid = threadIdx.x;
    c_float primal = c_float(0.0);
    c_float dual = c_float(0.0);
    c_float nx = c_float(0.0);
    c_float nz = c_float(0.0);
    c_float nu = c_float(0.0);
    for (c_int i = tid; i < n; i += blockDim.x) {
        nx = fmax_nan(nx, fabs_local(x[i]));
        nz = fmax_nan(nz, fabs_local(z[i]));
        nu = fmax_nan(nu, fabs_local(u[i]));
        primal = fmax_nan(primal, fabs_local(x[i] - z[i]));
        dual = fmax_nan(dual, fabs_local(z[i] - z_prev[i]) / tau);
    }
    sh[0 * THREADS_PER_BLOCK + tid] = primal;
    sh[1 * THREADS_PER_BLOCK + tid] = dual;
    sh[2 * THREADS_PER_BLOCK + tid] = nx;
    sh[3 * THREADS_PER_BLOCK + tid] = nz;
    sh[4 * THREADS_PER_BLOCK + tid] = nu;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                sh[k * THREADS_PER_BLOCK + tid] = fmax_nan(
                    sh[k * THREADS_PER_BLOCK + tid],
                    sh[k * THREADS_PER_BLOCK + tid + stride]);
            }
        }
        __syncthreads();
    }
    if (tid < 5) {
        stats[tid] = sh[tid * THREADS_PER_BLOCK];
    }
}

/* Dykstra projection onto one halfspace:
 *   y = x + p
 *   x_new = y - ((g'y - h)^+ / ||g||^2) g
 *   p_new = y - x_new
 *
 * One block per halfspace, with an in-kernel reduction so the host does not
 * need to synchronize per halfspace.
 */
__global__ void project_halfspace_kernel(const int32_t* g_ptr,
                                         const int32_t* g_idx,
                                         const c_float* g_val,
                                         const c_float* H,
                                         const c_float* GN,
                                         const c_int* EQ,
                                         c_int j,
                                         c_float* x, c_float* p,
                                         c_int n) {
    __shared__ c_float sh[HALFSPACE_MAX_THREADS];
    c_int tid = threadIdx.x;
    int32_t start = g_ptr[j];
    int32_t end = g_ptr[j + 1];
    c_float h = H[j];
    c_float gn2 = GN[j];
    c_float local = c_float(0.0);
    for (int32_t k = start + tid; k < end; k += blockDim.x) {
        c_int i = (c_int)g_idx[k];
        c_float y = x[i] + p[k];
        local += g_val[k] * y;
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        c_float gx = sh[0];
        /* gn2 == 0 means an all-zero row: the constraint is either trivially
         * satisfied (h >= 0) or infeasible, but never a real projection.
         * Skip instead of dividing by zero and poisoning x with NaN. */
        c_float coef = (gn2 > c_float(0.0))
            ? (
                EQ[j]
                    ? (gx - h) / gn2
                    : fmax_local((gx - h) / gn2, c_float(0.0))
            )
            : c_float(0.0);
        sh[0] = coef;
    }
    __syncthreads();
    c_float coef = sh[0];
    for (int32_t k = start + tid; k < end; k += blockDim.x) {
        c_int i = (c_int)g_idx[k];
        c_float y = x[i] + p[k];
        c_float xn = y - coef * g_val[k];
        p[k] = y - xn;
        x[i] = xn;
    }
}

/* Exact sequential Dykstra sweep in one persistent block.
 *
 * The row order is identical to the host loop around
 * project_halfspace_kernel; only the launch boundary changes.  This keeps the
 * mathematical update exact while removing one host launch per halfspace when
 * FULL5_PERSISTENT=1 is selected for benchmarking.
 */
__global__ void project_halfspaces_sequential_kernel(
        const int32_t* g_ptr,
        const int32_t* g_idx,
        const c_float* g_val,
        const c_float* H,
        const c_float* GN,
        const c_int* EQ,
        c_int nh,
        c_float* x,
        c_float* p,
        c_int n) {
    __shared__ c_float sh[HALFSPACE_MAX_THREADS];
    c_int tid = threadIdx.x;
    for (c_int j = 0; j < nh; ++j) {
        int32_t start = g_ptr[j];
        int32_t end = g_ptr[j + 1];
        c_float h = H[j];
        c_float gn2 = GN[j];
        c_float local = c_float(0.0);
        for (int32_t k = start + tid; k < end; k += blockDim.x) {
            c_int i = (c_int)g_idx[k];
            c_float y = x[i] + p[k];
            local += g_val[k] * y;
        }
        sh[tid] = local;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) sh[tid] += sh[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            c_float gx = sh[0];
            c_float coef = (gn2 > c_float(0.0))
                ? (
                    EQ[j]
                        ? (gx - h) / gn2
                        : fmax_local((gx - h) / gn2, c_float(0.0))
                )
                : c_float(0.0);
            sh[0] = coef;
        }
        __syncthreads();
        c_float coef = sh[0];
        for (int32_t k = start + tid; k < end; k += blockDim.x) {
            c_int i = (c_int)g_idx[k];
            c_float y = x[i] + p[k];
            c_float xn = y - coef * g_val[k];
            p[k] = y - xn;
            x[i] = xn;
        }
        /* The next row reuses sh for its reduction. */
        __syncthreads();
    }
}

/* Read-only row screening. One block per row classifies the final z. */
__global__ void screen_halfspaces_kernel(const c_float* z,
                                         const int32_t* g_ptr,
                                         const int32_t* g_idx,
                                         const c_float* g_val,
                                         const c_float* H,
                                         const c_int* EQ,
                                         c_int nh,
                                         c_float active_tol,
                                         int32_t* flags,
                                         unsigned int* counts) {
    __shared__ c_float sh[HALFSPACE_MAX_THREADS];
    c_int row = blockIdx.x;
    c_int tid = threadIdx.x;
    if (tid == 0 && row < nh) flags[row] = 0;
    if (row >= nh) return;
    if (EQ[row]) return;

    c_float local = c_float(0.0);
    for (int32_t k = g_ptr[row] + tid; k < g_ptr[row + 1];
         k += blockDim.x) {
        local += g_val[k] * z[g_idx[k]];
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        c_float slack = H[row] - sh[0];
        /* Mirror the host classifier in portfolio/methods/row_selection.py
           exactly: active means |slack| <= tol, near_active is the weakly
           satisfied superset (slack <= tol), inactive is slack > tol.  The
           three buckets violated / active / inactive partition the rows, so
           their sum must stay equal to the emitted row count. */
        if (slack < -active_tol) {
            flags[row] = 1;
            atomicAdd(&counts[0], 1u);
        }
        if (fabs_local(slack) <= active_tol) {
            atomicAdd(&counts[1], 1u);
        } else if (slack > active_tol) {
            atomicAdd(&counts[3], 1u);
        }
        if (slack <= active_tol) {
            atomicAdd(&counts[2], 1u);
        }
    }
}

__global__ void project_box_kernel(c_float* x, c_float* p,
                                   const c_float* lower,
                                   const c_float* upper,
                                   c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    c_float y = x[i] + p[i];
    c_float xn = fmin_local(fmax_local(y, lower[i]), upper[i]);
    p[i] = y - xn;
    x[i] = xn;
}

__global__ void project_nonneg_kernel(c_float* x, c_float* p,
                                      c_int nonneg_start,
                                      c_int nonneg_count,
                                      c_int n) {
    c_int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i >= nonneg_start && i < nonneg_start + nonneg_count) {
        c_float y = x[i] + p[i];
        c_float xn = fmax_local(y, c_float(0.0));
        p[i] = y - xn;
        x[i] = xn;
    } else {
        p[i] = 0.0f;
    }
}

/* Enforce the exact nonnegative decompositions after coupled halfspace
 * projections.  A tight global budget can move w after the equality step;
 * restoring s/q here prevents Dykstra from stalling with zero slacks and a
 * persistent equality residual. */
__global__ void sync_decomposition_kernel(c_float* x,
                                          c_float* p_eq,
                                          const c_float* v,
                                          const c_int* pair_i,
                                          const c_int* pair_j,
                                          c_int n_assets,
                                          c_int n_periods,
                                          c_int n_pairs,
                                          c_int off_w,
                                          c_int off_sp,
                                          c_int off_sm,
                                          c_int off_qp,
                                          c_int off_qm) {
    c_int idx = blockIdx.x * blockDim.x + threadIdx.x;
    c_int total_s = n_assets * n_periods;
    if (idx < total_s) {
        c_int m = idx / n_assets;
        c_int i = idx - m * n_assets;
        c_int isp = off_sp + idx;
        c_int ism = off_sm + idx;
        c_float d = x[off_w + idx] - v[i];
        c_float ysp = x[isp] + p_eq[isp];
        c_float ysm = x[ism] + p_eq[ism];
        c_float xsp = fmax_local(d, c_float(0.0));
        c_float xsm = fmax_local(-d, c_float(0.0));
        p_eq[isp] = ysp - xsp;
        p_eq[ism] = ysm - xsm;
        x[isp] = xsp;
        x[ism] = xsm;
    }

    c_int total_q = n_pairs * n_periods;
    if (idx < total_q) {
        c_int m = idx / n_pairs;
        c_int k = idx - m * n_pairs;
        c_int i = pair_i[k];
        c_int j = pair_j[k];
        c_int iqp = off_qp + idx;
        c_int iqm = off_qm + idx;
        c_float d = x[off_w + m * n_assets + i] -
                    x[off_w + m * n_assets + j];
        c_float yqp = x[iqp] + p_eq[iqp];
        c_float yqm = x[iqm] + p_eq[iqm];
        c_float xqp = fmax_local(d, c_float(0.0));
        c_float xqm = fmax_local(-d, c_float(0.0));
        p_eq[iqp] = yqp - xqp;
        p_eq[iqm] = yqm - xqm;
        x[iqp] = xqp;
        x[iqm] = xqm;
    }
}

/* Maximum violation of the current z against the exported projection sets. */
__global__ void projection_violation_kernel(const c_float* z,
                                            const int32_t* G_ptr,
                                            const int32_t* G_idx,
                                            const c_float* G_val,
                                            const c_float* H,
                                            const c_int* EQ,
                                            const c_float* box_lower,
                                            const c_float* box_upper,
                                            c_int nonneg_start,
                                            c_int nonneg_count,
                                            c_int n,
                                            c_int nh,
                                            c_float* out) {
    __shared__ c_float sh[THREADS_PER_BLOCK];
    __shared__ c_float max_viol;
    c_int tid = threadIdx.x;
    if (tid == 0) max_viol = c_float(0.0);
    __syncthreads();

    for (c_int j = 0; j < nh; ++j) {
        c_float local = c_float(0.0);
        int32_t start = G_ptr[j];
        int32_t end = G_ptr[j + 1];
        for (int32_t k = start + tid; k < end; k += blockDim.x) {
            local += G_val[k] * z[(c_int)G_idx[k]];
        }
        sh[tid] = local;
        __syncthreads();
        for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
            if (tid < stride) sh[tid] += sh[tid + stride];
            __syncthreads();
        }
        if (tid == 0) {
            c_float gx = sh[0];
            c_float row_viol = EQ[j]
                ? fabs_local(gx - H[j])
                : fmax_local(gx - H[j], c_float(0.0));
            max_viol = fmax_nan(max_viol, row_viol);
        }
        __syncthreads();
    }

    c_float local = c_float(0.0);
    for (c_int i = tid; i < n; i += blockDim.x) {
        c_float bound_viol = fmax_nan(
            box_lower[i] - z[i],
            z[i] - box_upper[i]
        );
        local = fmax_nan(local, bound_viol);
        local = fmax_nan(local, c_float(0.0));
        if (i >= nonneg_start && i < nonneg_start + nonneg_count) {
            local = fmax_nan(local, fmax_local(-z[i], c_float(0.0)));
        }
    }
    sh[tid] = local;
    __syncthreads();
    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] = fmax_nan(sh[tid], sh[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = fmax_nan(max_viol, sh[0]);
    }
}

static void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

/* Optional timing instrumentation, enabled with FULL5_PROFILE=1.
 *
 * Eight boundaries per Dykstra sweep give the stream elapsed time of each
 * projection group.  Events are recorded and reused in chunks of
 * inner_check_interval sweeps: the existing synchronous feasibility copy at
 * the end of a chunk guarantees the events are complete before they are read,
 * so profiling adds no extra device synchronization. */
struct Full5Profile {
    static const int kStride = 8;
    bool enabled = false;
    int slots = 0;
    std::vector<cudaEvent_t> events;
    double equality_ms = 0.0;
    double box_ms = 0.0;
    double path_l1_ms = 0.0;
    double pair_l1_ms = 0.0;
    double downside_ms = 0.0;
    double persistent_ms = 0.0;
    double nonneg_ms = 0.0;
    double check_ms = 0.0;
    double sweep_ms = 0.0;
    double outer_wall_ms = 0.0;
    long long sweeps = 0;
    long long graph_replays = 0;
    int graph_chunk = 0;
    bool persistent_halfspaces = false;

    ~Full5Profile() {
        for (cudaEvent_t event : events) {
            cudaEventDestroy(event);
        }
    }

    void init(int inner_check_interval) {
        if (inner_check_interval <= 0 || inner_check_interval > 256) {
            std::fprintf(
                stderr,
                "[profile] disabled: inner_check_interval=%d\n",
                inner_check_interval);
            return;
        }
        events.resize(static_cast<size_t>(kStride) * inner_check_interval);
        for (size_t i = 0; i < events.size(); ++i) {
            if (cudaEventCreate(&events[i]) != cudaSuccess) {
                std::fprintf(
                    stderr,
                    "[profile] disabled: cudaEventCreate failed at %zu\n",
                    i);
                return;
            }
        }
        enabled = true;
    }

    void record(int boundary) {
        if (!enabled) return;
        cudaEventRecord(events[static_cast<size_t>(slots) * kStride + boundary]);
    }

    static void add_elapsed(cudaEvent_t a, cudaEvent_t b, double& acc) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, a, b) == cudaSuccess) {
            acc += ms;
        }
    }

    void finish_sweep(bool flush_now) {
        if (!enabled) return;
        ++slots;
        if (!flush_now) return;
        for (int s = 0; s < slots; ++s) {
            cudaEvent_t* e =
                &events[static_cast<size_t>(s) * kStride];
            add_elapsed(e[0], e[1], equality_ms);
            add_elapsed(e[1], e[2], box_ms);
            if (persistent_halfspaces) {
                add_elapsed(e[3], e[4], persistent_ms);
            } else {
                add_elapsed(e[2], e[3], path_l1_ms);
                add_elapsed(e[3], e[4], pair_l1_ms);
                add_elapsed(e[4], e[5], downside_ms);
            }
            add_elapsed(e[5], e[6], nonneg_ms);
            add_elapsed(e[6], e[7], check_ms);
            add_elapsed(e[0], e[7], sweep_ms);
        }
        sweeps += slots;
        slots = 0;
    }

    void report(int nh, int n_assets, int n_periods,
                const std::vector<int32_t>& g_ptr,
                const std::vector<int32_t>& row_groups) const {
        if (graph_replays > 0) {
            std::printf(
                "[profile] graph_replays=%lld graph_chunk_sweeps=%d "
                "solver_wall=%.3fs\n",
                graph_replays, graph_chunk, outer_wall_ms / 1000.0);
        }
        if (!enabled || sweeps == 0) return;
        const double total = sweep_ms > 0.0 ? sweep_ms : 1.0;
        auto pct = [&](double value) { return 100.0 * value / total; };
        std::printf(
            "[profile] sweeps=%lld sweep_stream=%.3fs solver_wall=%.3fs "
            "n=%d N=%d\n",
            sweeps, sweep_ms / 1000.0, outer_wall_ms / 1000.0,
            n_assets, n_periods);
        std::printf("  equality   %9.3fs %6.1f%%\n",
                    equality_ms / 1000.0, pct(equality_ms));
        std::printf("  box        %9.3fs %6.1f%%\n",
                    box_ms / 1000.0, pct(box_ms));
        std::printf("  path-L1    %9.3fs %6.1f%%\n",
                    path_l1_ms / 1000.0, pct(path_l1_ms));
        std::printf("  pair-L1    %9.3fs %6.1f%%\n",
                    pair_l1_ms / 1000.0, pct(pair_l1_ms));
        std::printf("  tail-HS    %9.3fs %6.1f%%\n",
                    downside_ms / 1000.0, pct(downside_ms));
        std::printf("  persistent %9.3fs %6.1f%%\n",
                    persistent_ms / 1000.0, pct(persistent_ms));
        std::printf("  nonneg     %9.3fs %6.1f%%\n",
                    nonneg_ms / 1000.0, pct(nonneg_ms));
        std::printf("  check      %9.3fs %6.1f%%\n",
                    check_ms / 1000.0, pct(check_ms));
        std::printf(
            "  halfspace_kernel_launches=%lld\n",
            persistent_halfspaces
                ? sweeps
                : sweeps * static_cast<long long>(nh));
        if (nh >= 1) {
            const int32_t g0 = row_groups.empty() ? -1 : row_groups[0];
            std::printf(
                "  row0_group=%s row0_nnz=%d\n",
                row_group_name(g0), g_ptr[1] - g_ptr[0]);
        }
        if (nh >= 2) {
            const int32_t g1 = row_groups.empty() ? -1 : row_groups[1];
            std::printf(
                "  row1_group=%s row1_nnz=%d\n",
                row_group_name(g1), g_ptr[2] - g_ptr[1]);
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr,
                     "Usage: full5_gpu_solver <problem.bin> <solution.bin> "
                     "[row_plan.rpbin]\n");
        return 1;
    }

    RowPlanInfo row_plan;
    bool has_row_plan = false;
    if (argc == 4) {
        if (!read_row_plan(argv[3], row_plan)) {
            std::fprintf(stderr, "bad row-plan file: %s\n", argv[3]);
            return 1;
        }
        has_row_plan = true;
        std::printf(
            "row_plan: row_count=%lld segments=%d max_rows_per_batch=%lld\n",
            static_cast<long long>(row_plan.row_count),
            static_cast<int>(row_plan.segments.size()),
            static_cast<long long>(row_plan.max_rows_per_batch));
    }

    std::ifstream f(argv[1], std::ios::binary);
    if (!f.good()) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }

    int32_t magic = 0, nv = 0, nh = 0, nnz = 0, g_nnz = 0;
    int32_t max_outer = 0, dykstra_iter = 0;
    int32_t nonneg_start = 0, nonneg_count = 0;
    int32_t n_assets = 0, n_periods = 0;
    float tau = 0.0f, eps_abs = 0.0f, eps_rel = 0.0f, feas_tol = 0.0f;
    int32_t min_outer = 0, check_interval = 1, inner_check_interval = 1;
    if (!read_bytes(f, &magic, sizeof(magic)) ||
        !read_bytes(f, &nv, sizeof(nv)) ||
        !read_bytes(f, &nh, sizeof(nh)) ||
        !read_bytes(f, &nnz, sizeof(nnz)) ||
        !read_bytes(f, &g_nnz, sizeof(g_nnz)) ||
        !read_bytes(f, &max_outer, sizeof(max_outer)) ||
        !read_bytes(f, &dykstra_iter, sizeof(dykstra_iter)) ||
        !read_bytes(f, &nonneg_start, sizeof(nonneg_start)) ||
        !read_bytes(f, &nonneg_count, sizeof(nonneg_count)) ||
        !read_bytes(f, &n_assets, sizeof(n_assets)) ||
        !read_bytes(f, &n_periods, sizeof(n_periods)) ||
        !read_bytes(f, &tau, sizeof(tau)) ||
        !read_bytes(f, &eps_abs, sizeof(eps_abs)) ||
        !read_bytes(f, &eps_rel, sizeof(eps_rel)) ||
        !read_bytes(f, &feas_tol, sizeof(feas_tol)) ||
        !read_bytes(f, &min_outer, sizeof(min_outer)) ||
        !read_bytes(f, &check_interval, sizeof(check_interval)) ||
        !read_bytes(f, &inner_check_interval, sizeof(inner_check_interval))) {
        std::fprintf(stderr, "bad problem header\n");
        return 1;
    }
    if (magic != FULL5_MAGIC) {  /* "FUL7" */
        std::fprintf(stderr, "bad magic: 0x%x\n", magic);
        return 1;
    }
    if (nv <= 0 || nh < 0 || nnz < 0 || g_nnz < 0 || max_outer <= 0 ||
        dykstra_iter <= 0 || nonneg_start < 0 || nonneg_count < 0 ||
        nonneg_start + nonneg_count > nv || n_assets < 2 ||
        n_periods < 1) {
        std::fprintf(stderr, "invalid problem dimensions\n");
        return 1;
    }
    if (!(tau > 0.0f) || !(eps_abs >= 0.0f) || !(eps_rel >= 0.0f) ||
        !(feas_tol >= 0.0f)) {
        std::fprintf(stderr, "invalid convergence tolerances\n");
        return 1;
    }
    if (min_outer < 0) min_outer = 0;
    if (min_outer > max_outer) min_outer = max_outer;
    if (check_interval <= 0) check_interval = 1;
    if (inner_check_interval <= 0) inner_check_interval = 1;

    std::vector<int32_t> p_i32(nv + 1);
    std::vector<int32_t> p_idx_i32(nnz);
    std::vector<c_float> p_val(nnz);
    std::vector<c_float> q(nv);
    std::vector<c_float> x0(nv);
    std::vector<c_float> v(n_assets);
    std::vector<int32_t> G_ptr(nh + 1);
    std::vector<int32_t> G_idx(g_nnz);
    std::vector<c_float> G_val(g_nnz);
    std::vector<c_float> H(nh);
    std::vector<c_float> GN(nh);
    std::vector<int32_t> EQ(nh);
    std::vector<c_float> box_lower(nv);
    std::vector<c_float> box_upper(nv);

    if (!read_vec(f, p_i32) || !read_vec(f, p_idx_i32) ||
        !read_vec(f, p_val) ||
        !read_vec(f, q) || !read_vec(f, x0) || !read_vec(f, v) ||
        !read_vec(f, G_ptr) || !read_vec(f, G_idx) || !read_vec(f, G_val) ||
        !read_vec(f, H) || !read_vec(f, GN) || !read_vec(f, EQ) ||
        !read_vec(f, box_lower) || !read_vec(f, box_upper)) {
        std::fprintf(stderr, "truncated problem file\n");
        return 1;
    }

    const int32_t nh_total = nh;
    if (has_row_plan && row_plan.row_count != nh_total) {
        std::fprintf(
            stderr,
            "row-plan count mismatch: plan=%lld exported=%d\n",
            static_cast<long long>(row_plan.row_count),
            (int)nh_total);
        return 1;
    }
    std::vector<int32_t> row_group_by_exported(nh, -1);
    if (has_row_plan) {
        for (const RowPlanSegmentInfo& segment : row_plan.segments) {
            for (size_t i = 0; i < segment.original.size(); ++i) {
                const int32_t exported = segment.exported[i];
                if (exported >= 0 && exported < nh) {
                    row_group_by_exported[exported] = segment.group;
                }
            }
        }
    }
    const bool skip_downside =
        std::getenv("FULL5_SKIP_DOWNSIDE") != nullptr &&
        n_periods == 1 && nh == n_assets + 2;
    if (skip_downside) {
        nh = 2;
    }

    int box_bound_count = 0;
    for (int i = 0; i < nv; ++i) {
        if (box_lower[i] > c_float(-1.0e9) ||
            box_upper[i] < c_float(1.0e9)) {
            ++box_bound_count;
        }
    }
    std::printf(
        "full5_gpu_solver: nv=%d nh_used=%d nh_total=%d skip_downside=%d "
        "box_bounds=%d nnz=%d g_nnz=%d "
        "outer=%d dykstra=%d "
        "tau=%.6g eps_abs=%.3e eps_rel=%.3e feas_tol=%.3e\n",
        (int)nv, (int)nh, (int)nh_total, skip_downside ? 1 : 0,
        box_bound_count, (int)nnz, (int)g_nnz,
        (int)max_outer, (int)dykstra_iter,
        (double)tau, (double)eps_abs, (double)eps_rel, (double)feas_tol);
    if (!g_cuda_ctx.cublas || !g_cuda_ctx.cusparse) {
        cuda_context_create(&g_cuda_ctx);
    }

    std::vector<c_int> p(p_i32.begin(), p_i32.end());
    std::vector<c_int> p_idx(p_idx_i32.begin(), p_idx_i32.end());
    csr* P = csr_from_csc(nv, nv, p.data(), p_idx.data(), p_val.data(), nnz);
    if (!P) {
        std::fprintf(stderr, "failed to create P CSR\n");
        return 1;
    }
    c_int* d_P_diag = csr_get_diag_indices_device(P);
    if (!d_P_diag) {
        std::fprintf(stderr, "failed to get P diagonal indices\n");
        return 1;
    }

    const int n_w = n_assets * n_periods;
    const int n_pairs = n_assets * (n_assets - 1) / 2;
    const int off_w = 0;
    const int off_sp = nonneg_start;
    const int off_sm = off_sp + n_w;
    const int off_qp = off_sm + n_w;
    const int off_qm = off_qp + n_pairs * n_periods;
    if (off_qm + n_pairs * n_periods != nv) {
        std::fprintf(stderr, "layout mismatch: nv=%d expected=%d\n",
                     (int)nv, (int)(off_qm + n_pairs * n_periods));
        return 1;
    }

    std::vector<c_int> pair_i(n_pairs), pair_j(n_pairs);
    int pair_count = 0;
    for (int i = 0; i < n_assets; ++i) {
        for (int j = i + 1; j < n_assets; ++j) {
            pair_i[pair_count] = i;
            pair_j[pair_count] = j;
            pair_count++;
        }
    }

    PcgSolver pcg;
    if (pcg_solver_create(&pcg, nv, 0, P, nullptr, nullptr, d_P_diag,
                          0.0f, 0.0f, nullptr, nullptr) != 0) {
        std::fprintf(stderr, "failed to create PCG solver\n");
        return 1;
    }
    /* The structured x-update needs a tighter PCG solve than the default. */
    pcg.max_iter = 200;

    c_float* d_x = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_z = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_z_prev = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_u = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_rhs = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_q = (c_float*)gpu_alloc(nv * sizeof(c_float));
    int32_t* d_G_ptr = (int32_t*)gpu_alloc(
        (nh + 1) * sizeof(int32_t));
    int32_t* d_G_idx = g_nnz > 0
        ? (int32_t*)gpu_alloc((size_t)g_nnz * sizeof(int32_t)) : nullptr;
    c_float* d_G_val = g_nnz > 0
        ? (c_float*)gpu_alloc((size_t)g_nnz * sizeof(c_float)) : nullptr;
    c_float* d_H = (c_float*)gpu_alloc(nh * sizeof(c_float));
    c_float* d_GN = (c_float*)gpu_alloc(nh * sizeof(c_float));
    c_int* d_EQ = (c_int*)gpu_alloc(nh * sizeof(c_int));
    c_float* d_box_lower = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_box_upper = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_v = (c_float*)gpu_alloc(n_assets * sizeof(c_float));
    c_float* d_eq_rhs = (c_float*)gpu_alloc(n_w * sizeof(c_float));
    c_float* d_corr_eq = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_int* d_pair_i = (c_int*)gpu_alloc(n_pairs * sizeof(c_int));
    c_int* d_pair_j = (c_int*)gpu_alloc(n_pairs * sizeof(c_int));
    c_float* d_corr = g_nnz > 0
        ? (c_float*)gpu_alloc((size_t)g_nnz * sizeof(c_float)) : nullptr;
    c_float* d_corr_nn = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_corr_box = (c_float*)gpu_alloc(nv * sizeof(c_float));
    c_float* d_stats = (c_float*)gpu_alloc(5 * sizeof(c_float));
    c_float* d_feas = (c_float*)gpu_alloc(sizeof(c_float));
    if (!d_x || !d_z || !d_z_prev || !d_u || !d_rhs || !d_q || !d_G_ptr ||
        !d_H || !d_GN || !d_EQ || !d_corr_nn || !d_stats ||
        !d_box_lower || !d_box_upper || !d_corr_box ||
        !d_feas || !d_v || !d_eq_rhs || !d_corr_eq || !d_pair_i ||
        !d_pair_j || (g_nnz > 0 && (!d_G_idx || !d_G_val || !d_corr))) {
        std::fprintf(stderr, "GPU allocation failed\n");
        return 1;
    }

    cuda_check(cudaMemcpy(d_x, x0.data(), nv * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy x0");
    cuda_check(cudaMemcpy(d_z, x0.data(), nv * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy z0");
    cuda_check(cudaMemcpy(d_z_prev, x0.data(), nv * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy z_prev0");
    cuda_check(cudaMemset(d_u, 0, nv * sizeof(c_float)), "clear u");
    cuda_check(cudaMemcpy(d_q, q.data(), nv * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy q");
    cuda_check(cudaMemcpy(d_v, v.data(), n_assets * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy v");
    cuda_check(cudaMemcpy(d_pair_i, pair_i.data(),
                          n_pairs * sizeof(c_int),
                          cudaMemcpyHostToDevice), "copy pair_i");
    cuda_check(cudaMemcpy(d_pair_j, pair_j.data(),
                          n_pairs * sizeof(c_int),
                          cudaMemcpyHostToDevice), "copy pair_j");
    cuda_check(cudaMemcpy(d_G_ptr, G_ptr.data(),
                          (size_t)(nh + 1) * sizeof(int32_t),
                          cudaMemcpyHostToDevice), "copy G_ptr");
    if (g_nnz > 0) {
        cuda_check(cudaMemcpy(d_G_idx, G_idx.data(),
                              (size_t)g_nnz * sizeof(int32_t),
                              cudaMemcpyHostToDevice), "copy G_idx");
        cuda_check(cudaMemcpy(d_G_val, G_val.data(),
                              (size_t)g_nnz * sizeof(c_float),
                              cudaMemcpyHostToDevice), "copy G_val");
    }
    cuda_check(cudaMemcpy(d_H, H.data(), nh * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy H");
    cuda_check(cudaMemcpy(d_GN, GN.data(), nh * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy GN");
    cuda_check(cudaMemcpy(d_EQ, EQ.data(), nh * sizeof(c_int),
                          cudaMemcpyHostToDevice), "copy EQ");
    cuda_check(cudaMemcpy(d_box_lower, box_lower.data(),
                          nv * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy box lower");
    cuda_check(cudaMemcpy(d_box_upper, box_upper.data(),
                          nv * sizeof(c_float),
                          cudaMemcpyHostToDevice), "copy box upper");
    const int block = THREADS_PER_BLOCK;
    const int grid = (nv + block - 1) / block;
    const int grid_nw = (n_w + block - 1) / block;
    const int grid_q = (n_pairs * n_periods + block - 1) / block;
    const bool verbose = std::getenv("FULL5_VERBOSE") != nullptr;
    const bool trace_projection =
        std::getenv("FULL5_TRACE_PROJECTION") != nullptr;
    const bool use_graph =
        std::getenv("FULL5_GRAPH") != nullptr &&
        dykstra_iter > 0 && inner_check_interval > 0 &&
        inner_check_interval <= 256 && nh > 0;
    const bool use_persistent =
        std::getenv("FULL5_PERSISTENT") != nullptr && nh > 0;
    Full5Profile profile;
    profile.persistent_halfspaces = use_persistent;
    if (std::getenv("FULL5_PROFILE") != nullptr) {
        profile.init(inner_check_interval);
    }
    int completed_outer = 0;
    int pcg_failed = 0;
    bool converged = false;
    c_float primal_res = c_float(0.0);
    c_float dual_res = c_float(0.0);
    c_float max_feas_viol = c_float(0.0);
    c_float stats[5] = {
        c_float(0.0), c_float(0.0), c_float(0.0),
        c_float(0.0), c_float(0.0)
    };
    int dykstra_iters = 0;
    auto launch_sweep = [&](cudaStream_t stream, bool do_profile) {
        if (do_profile) profile.record(0);
        /* Project exactly onto all decomposition equalities. */
        init_eq_rhs_kernel<<<grid_nw, block, 0, stream>>>(
            d_z, d_corr_eq, d_v, d_eq_rhs, n_assets, n_periods,
            off_w, off_sp, off_sm);
        accumulate_pair_rhs_kernel<<<grid_q, block, 0, stream>>>(
            d_z, d_corr_eq, d_eq_rhs, d_pair_i, d_pair_j,
            n_assets, n_periods,
            n_pairs, off_w, off_qp, off_qm);
        cuda_check(cudaGetLastError(), "equality rhs kernels");
        solve_eq_direct_kernel<<<n_periods, block, 0, stream>>>(
            d_eq_rhs, d_eq_rhs, n_assets, n_periods);
        cuda_check(cudaGetLastError(), "equality projection kernel");
        finish_eq_w_kernel<<<grid_nw, block, 0, stream>>>(
            d_z, d_corr_eq, d_eq_rhs, d_z, d_corr_eq, n_w, off_w);
        finish_eq_s_kernel<<<grid_nw, block, 0, stream>>>(
            d_z, d_corr_eq, d_eq_rhs, d_v, d_z, d_corr_eq,
            n_assets, n_periods, off_sp, off_sm);
        finish_eq_q_kernel<<<grid_q, block, 0, stream>>>(
            d_z, d_corr_eq, d_eq_rhs, d_pair_i, d_pair_j,
            d_z, d_corr_eq,
            n_assets, n_periods, n_pairs, off_qp, off_qm);
        if (do_profile) profile.record(1);

        project_box_kernel<<<grid, block, 0, stream>>>(
            d_z, d_corr_box, d_box_lower, d_box_upper, nv);
        if (do_profile) profile.record(2);

        if (use_persistent) {
            if (do_profile) profile.record(3);
            project_halfspaces_sequential_kernel<<<
                1, HALFSPACE_MAX_THREADS, 0, stream>>>(
                d_G_ptr, d_G_idx, d_G_val, d_H, d_GN, d_EQ,
                nh, d_z, d_corr, nv);
            if (do_profile) {
                profile.record(4);
                profile.record(5);
            }
        } else {
            for (int j = 0; j < nh; ++j) {
                int hs_threads = 128;
                const int row_nnz = G_ptr[j + 1] - G_ptr[j];
                while (hs_threads < row_nnz &&
                       hs_threads < THREADS_PER_BLOCK) {
                    hs_threads <<= 1;
                }
                if (row_nnz > 65536) {
                    hs_threads = HALFSPACE_MAX_THREADS;
                } else if (row_nnz > 8192) {
                    hs_threads = 512;
                }
                project_halfspace_kernel<<<1, hs_threads, 0, stream>>>(
                    d_G_ptr, d_G_idx, d_G_val, d_H, d_GN, d_EQ,
                    j, d_z, d_corr, nv);
                /* These positional profile buckets are only the legacy
                 * default-order labels.  Active-row filtering changes row
                 * membership, so the Python runner remaps them using the
                 * binary row plan metadata. */
                if (do_profile && n_periods == 1) {
                    if (j == 0) profile.record(3);
                    if (j == 1) profile.record(4);
                }
            }
            if (do_profile) {
                if (n_periods != 1) {
                    profile.record(3);
                    profile.record(4);
                } else {
                    if (nh <= 0) profile.record(3);
                    if (nh <= 1) profile.record(4);
                }
            }
            if (do_profile) profile.record(5);
        }

        project_nonneg_kernel<<<grid, block, 0, stream>>>(
            d_z, d_corr_nn, nonneg_start, nonneg_count, nv);
        if (do_profile) profile.record(6);
        c_int sync_blocks = std::max(
            (nv - nonneg_start + block - 1) / block,
            1
        );
        sync_decomposition_kernel<<<sync_blocks, block, 0, stream>>>(
            d_z, d_corr_eq, d_v, d_pair_i, d_pair_j,
            n_assets, n_periods, n_pairs,
            off_w, off_sp, off_sm, off_qp, off_qm);
    };

    cudaStream_t graph_stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    cudaEvent_t graph_ready = nullptr;
    cudaEvent_t graph_done = nullptr;
    int graph_chunk = 0;
    if (use_graph) {
        graph_chunk = std::min(inner_check_interval, dykstra_iter);
        cuda_check(
            cudaStreamCreateWithFlags(&graph_stream, cudaStreamNonBlocking),
            "create graph stream");
        cuda_check(
            cudaEventCreateWithFlags(&graph_ready, cudaEventDisableTiming),
            "create graph ready event");
        cuda_check(
            cudaEventCreateWithFlags(&graph_done, cudaEventDisableTiming),
            "create graph done event");
        cuda_check(
            cudaStreamBeginCapture(
                graph_stream, cudaStreamCaptureModeThreadLocal),
            "begin graph capture");
        for (int s = 0; s < graph_chunk; ++s) {
            launch_sweep(graph_stream, false);
        }
        cuda_check(cudaStreamEndCapture(graph_stream, &graph),
                   "end graph capture");
        cuda_check(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0),
                   "instantiate graph");
        profile.graph_chunk = graph_chunk;
        std::printf(
            "[graph] captured_sweeps=%d estimated_nodes=%lld\n",
            graph_chunk,
            static_cast<long long>(graph_chunk) * (nh + 10));
    }
    const auto solver_start = std::chrono::steady_clock::now();

    for (int outer = 0; outer < max_outer; ++outer) {
        cuda_check(cudaMemcpy(d_z_prev, d_z, nv * sizeof(c_float),
                              cudaMemcpyDeviceToDevice), "save z_prev");

        /* rhs = z - u - tau q */
        axpy3_kernel<<<grid, block>>>(d_rhs, d_z, d_u, d_q,
                                      1.0f, -1.0f, -1.0f, nv);
        cuda_check(cudaGetLastError(), "rhs kernel");

        /* d_x = (I + tau P)^-1 rhs */
        cuda_check(cudaMemcpy(d_x, d_rhs, nv * sizeof(c_float),
                              cudaMemcpyDeviceToDevice), "copy rhs to PCG RHS");
        pcg_solve(&pcg, d_x, outer + 1);
        if (!pcg.converged) {
            std::fprintf(
                stderr,
                "PCG failed at outer=%d: iterations=%d max_iter=%d\n",
                outer + 1, (int)pcg.iterations, (int)pcg.max_iter);
            pcg_failed = 1;
            break;
        }

        /* z = x + u */
        axpy3_kernel<<<grid, block>>>(d_z, d_x, d_u, d_x,
                                      1.0f, 1.0f, 0.0f, nv);
        cuda_check(cudaGetLastError(), "z initial kernel");

        /* z = Dykstra_projection(z): corrections restart from zero for
         * every fresh prox evaluation. */
        cuda_check(cudaMemset(d_corr_eq, 0, nv * sizeof(c_float)),
                   "clear equality corr");
        if (g_nnz > 0) {
            cuda_check(cudaMemset(d_corr, 0,
                                  (size_t)g_nnz * sizeof(c_float)),
                       "clear corr");
        }
        cuda_check(cudaMemset(d_corr_nn, 0, nv * sizeof(c_float)),
                   "clear corr_nn");
        cuda_check(cudaMemset(d_corr_box, 0, nv * sizeof(c_float)),
                   "clear corr_box");
        dykstra_iters = 0;
        int it = 0;
        while (it < dykstra_iter) {
            bool did_graph_chunk = false;
            if (use_graph && it + graph_chunk <= dykstra_iter) {
                cuda_check(cudaEventRecord(graph_ready, 0),
                           "record graph ready");
                cuda_check(cudaStreamWaitEvent(graph_stream, graph_ready, 0),
                           "graph wait ready");
                cuda_check(cudaGraphLaunch(graph_exec, graph_stream),
                           "graph launch");
                cuda_check(cudaEventRecord(graph_done, graph_stream),
                           "record graph done");
                cuda_check(cudaStreamWaitEvent(0, graph_done, 0),
                           "default wait graph");
                it += graph_chunk;
                did_graph_chunk = true;
                profile.graph_replays += 1;
                profile.sweeps += graph_chunk;
            } else {
                launch_sweep(0, profile.enabled);
                it += 1;
            }
            dykstra_iters = it;
            const bool do_inner_check = (
                did_graph_chunk ||
                dykstra_iters % inner_check_interval == 0 ||
                dykstra_iters == dykstra_iter);
            if (do_inner_check) {
                c_float eq_viol = c_float(0.0);
                projection_violation_kernel<<<1, block>>>(
                    d_z, d_G_ptr, d_G_idx, d_G_val, d_H, d_EQ,
                    d_box_lower, d_box_upper,
                    nonneg_start, nonneg_count,
                    nv, nh, d_feas);
                cuda_check(cudaMemcpy(&max_feas_viol, d_feas,
                                      sizeof(c_float),
                                      cudaMemcpyDeviceToHost),
                           "copy inner feasibility");
                equality_violation_kernel<<<1, block>>>(
                    d_z, d_v, d_pair_i, d_pair_j, n_assets, n_periods,
                    n_pairs, off_w, off_sp, off_sm, off_qp, off_qm,
                    d_feas);
                cuda_check(cudaMemcpy(&eq_viol, d_feas,
                                      sizeof(c_float),
                                      cudaMemcpyDeviceToHost),
                           "copy equality feasibility");
                max_feas_viol = fmax_nan(max_feas_viol, eq_viol);
                if (
                    trace_projection &&
                    (dykstra_iters % 100 == 0 ||
                     dykstra_iters == dykstra_iter)
                ) {
                    std::printf(
                        "  projection it=%d feas=%.6e eq=%.6e\n",
                        dykstra_iters, (double)max_feas_viol,
                        (double)eq_viol);
                    std::fflush(stdout);
                }
            }
            if (!did_graph_chunk) {
                profile.record(7);
                profile.finish_sweep(do_inner_check);
            }
            if (do_inner_check && max_feas_viol <= feas_tol) {
                break;
            }
        }
        if (pcg_failed) break;
        cuda_check(cudaGetLastError(), "projection kernels");

        /* u = u + x - z */
        axpy3_kernel<<<grid, block>>>(d_u, d_u, d_x, d_z,
                                      1.0f, 1.0f, -1.0f, nv);
        cuda_check(cudaGetLastError(), "dual kernel");

        completed_outer = outer + 1;
        if (completed_outer % check_interval == 0 ||
            completed_outer == max_outer) {
            residual_stats_kernel<<<1, block>>>(
                d_x, d_z, d_z_prev, d_u, tau, d_stats, nv);
            cuda_check(cudaGetLastError(), "residual stats kernel");
            cuda_check(cudaMemcpy(stats, d_stats, 5 * sizeof(c_float),
                                  cudaMemcpyDeviceToHost), "copy stats");
            primal_res = stats[0];
            dual_res = stats[1];
            const c_float primal_tol =
                c_float(eps_abs) + c_float(eps_rel) *
                fmax_local(stats[2], stats[3]);
            const c_float dual_tol =
                c_float(eps_abs) + c_float(eps_rel) * stats[4];
            if (verbose || completed_outer == max_outer) {
                std::printf(
                    "  outer=%d primal=%.3e dual=%.3e "
                    "tol=(%.3e, %.3e) feas=%.3e dykstra=%d pcg=%d\n",
                    completed_outer, (double)primal_res, (double)dual_res,
                    (double)primal_tol, (double)dual_tol,
                    (double)max_feas_viol, dykstra_iters,
                    (int)pcg.iterations);
            }
            if (completed_outer >= min_outer &&
                primal_res <= primal_tol && dual_res <= dual_tol &&
                max_feas_viol <= feas_tol) {
                converged = true;
                break;
            }
        }
    }
    cuda_check(cudaDeviceSynchronize(), "final synchronize");
    if (std::getenv("FULL5_SCREEN") != nullptr && nh > 0) {
        int32_t* d_screen_flags = (int32_t*)gpu_alloc(
            (size_t)nh * sizeof(int32_t));
        unsigned int* d_screen_counts = (unsigned int*)gpu_alloc(
            4 * sizeof(unsigned int));
        if (!d_screen_flags || !d_screen_counts) {
            std::fprintf(stderr, "screen allocation failed\n");
            return 1;
        }
        cuda_check(cudaMemset(
            d_screen_flags, 0, (size_t)nh * sizeof(int32_t)),
            "clear screen flags");
        cuda_check(cudaMemset(
            d_screen_counts, 0, 4 * sizeof(unsigned int)),
            "clear screen counts");
        const char* tol_text = std::getenv("FULL5_SCREEN_TOL");
        c_float screen_tol = tol_text
            ? c_float(std::strtof(tol_text, nullptr))
            : c_float(1e-5);
        screen_halfspaces_kernel<<<nh, HALFSPACE_MAX_THREADS>>>(
            d_z, d_G_ptr, d_G_idx, d_G_val, d_H, d_EQ, nh,
            screen_tol, d_screen_flags, d_screen_counts);
        cuda_check(cudaDeviceSynchronize(), "screen synchronize");
        unsigned int screen_counts[4] = {0u, 0u, 0u, 0u};
        cuda_check(cudaMemcpy(
            screen_counts, d_screen_counts,
            4 * sizeof(unsigned int), cudaMemcpyDeviceToHost),
            "copy screen counts");
        std::printf(
            "[screen] rows=%d violated=%u active=%u near_active=%u "
            "inactive=%u tol=%.3e stop_reason=%s\n",
            (int)nh, screen_counts[0], screen_counts[1],
            screen_counts[2], screen_counts[3], (double)screen_tol,
            screen_counts[0] == 0u ? "converged" : "violated");
        gpu_free(d_screen_flags);
        gpu_free(d_screen_counts);
    }
    const auto solver_end = std::chrono::steady_clock::now();
    profile.outer_wall_ms = std::chrono::duration<double, std::milli>(
        solver_end - solver_start).count();
    profile.report(
        nh, n_assets, n_periods, G_ptr, row_group_by_exported);
    if (pcg_failed) {
        return 2;
    }
    std::printf(
        "status=%s outer=%d primal=%.3e dual=%.3e feas=%.3e dykstra=%d\n",
        converged ? "converged" : "max_outer",
        completed_outer, (double)primal_res, (double)dual_res,
        (double)max_feas_viol, dykstra_iters);

    std::vector<c_float> z_host(nv);
    cuda_check(cudaMemcpy(z_host.data(), d_z, nv * sizeof(c_float),
                          cudaMemcpyDeviceToHost), "copy z");

    if (std::getenv("FULL5_ACTIVE_DIAG") != nullptr) {
        if (n_periods != 1) {
            std::printf("[active] skipped: N=%d\n", n_periods);
        } else {
            int path_active = 0;
            int pair_active = 0;
            int downside_rows = 0;
            int down_1e5 = 0;
            int down_1e4 = 0;
            int down_1e3 = 0;
            int down_violated_1e5 = 0;
            int down_violated_0 = 0;
            int global_active = 0;
            int other_active = 0;
            c_float min_slack = c_float(1e30);
            const int downside_end = 2 + n_assets;
            for (int j = 0; j < nh_total; ++j) {
                c_float gx = c_float(0.0);
                for (int32_t k = G_ptr[j]; k < G_ptr[j + 1]; ++k) {
                    gx += G_val[k] * z_host[G_idx[k]];
                }
                const c_float slack = H[j] - gx;
                int32_t group = -1;
                if (j < static_cast<int>(row_group_by_exported.size())) {
                    group = row_group_by_exported[j];
                }
                if (group < 0) {
                    if (!has_row_plan) {
                        group = (j == 0) ? 2 : (j == 1) ? 3
                            : (j < downside_end) ? 4 : 5;
                    } else {
                        group = 6;
                    }
                }
                if (group == 2) {
                    path_active = slack <= c_float(1e-5) ? 1 : 0;
                } else if (group == 3) {
                    pair_active = slack <= c_float(1e-5) ? 1 : 0;
                } else if (group == 4) {
                    ++downside_rows;
                    if (slack < min_slack) min_slack = slack;
                    if (slack <= c_float(1e-5)) ++down_1e5;
                    if (slack <= c_float(1e-4)) ++down_1e4;
                    if (slack <= c_float(1e-3)) ++down_1e3;
                    if (slack < -c_float(1e-5)) ++down_violated_1e5;
                    if (slack < c_float(0.0)) ++down_violated_0;
                } else {
                    if (group == 5 && slack <= c_float(1e-5)) {
                        ++global_active;
                    } else if (group != 5 &&
                               slack <= c_float(1e-5)) {
                        ++other_active;
                    }
                }
            }
            std::printf(
                "[active] nh_used=%d nh_total=%d skip_downside=%d "
                "row_plan_groups=%d "
                "path_active=%d pair_active=%d "
                "downside_rows=%d active_1e-5=%d active_1e-4=%d "
                "active_1e-3=%d violated_1e-5=%d violated_0=%d "
                "global_active=%d other_active=%d min_slack=%.6e\n",
                (int)nh, (int)nh_total, skip_downside ? 1 : 0,
                has_row_plan ? 1 : 0,
                path_active, pair_active, downside_rows,
                down_1e5, down_1e4, down_1e3,
                down_violated_1e5, down_violated_0, global_active,
                other_active,
                (double)min_slack);
        }
    }

    /* Surface numerical failures explicitly instead of writing a NaN
     * solution file that downstream Python reports as nonfinite_solution. */
    for (int i = 0; i < nv; ++i) {
        c_float zi = z_host[i];
        if (zi != zi || zi > 1e30f || zi < -1e30f) {
            std::fprintf(stderr,
                         "nonfinite solution component z[%d]=%.6g "
                         "(status=%s outer=%d)\n",
                         i, (double)zi,
                         converged ? "converged" : "max_outer",
                         completed_outer);
            return 3;
        }
    }

    if (!write_bytes(argv[2], z_host.data(), nv * sizeof(c_float))) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }

    gpu_free(d_x);
    gpu_free(d_z);
    gpu_free(d_z_prev);
    gpu_free(d_u);
    gpu_free(d_rhs);
    gpu_free(d_q);
    gpu_free(d_G_ptr);
    gpu_free(d_G_idx);
    gpu_free(d_G_val);
    gpu_free(d_H);
    gpu_free(d_GN);
    gpu_free(d_EQ);
    gpu_free(d_box_lower);
    gpu_free(d_box_upper);
    gpu_free(d_v);
    gpu_free(d_eq_rhs);
    gpu_free(d_corr_eq);
    gpu_free(d_pair_i);
    gpu_free(d_pair_j);
    gpu_free(d_corr);
    gpu_free(d_corr_nn);
    gpu_free(d_corr_box);
    gpu_free(d_stats);
    gpu_free(d_feas);
    gpu_free(d_P_diag);
    if (graph_exec != nullptr) {
        cudaGraphExecDestroy(graph_exec);
    }
    if (graph != nullptr) {
        cudaGraphDestroy(graph);
    }
    if (graph_ready != nullptr) {
        cudaEventDestroy(graph_ready);
    }
    if (graph_done != nullptr) {
        cudaEventDestroy(graph_done);
    }
    if (graph_stream != nullptr) {
        cudaStreamDestroy(graph_stream);
    }
    pcg_solver_destroy(&pcg);
    csr_free(P);

    std::printf("saved %s\n", argv[2]);
    return 0;
}
