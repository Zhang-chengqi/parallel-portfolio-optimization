/**
 * cuosqp Benchmark Program
 *
 * Compiled into multiple executables via preprocessor macros:
 *   bench_gpu          : GPU (CUDA PCG), normal scale (7 problems x 4 sizes)
 *   bench_gpu_large    : GPU (CUDA PCG), large scale (Control only, 2e7/3e7)
 *   bench_cpu          : CPU (QDLDL), normal scale (7 problems x 4 sizes)
 *
 * For UM (Unified Memory) builds, compile with -DUNIFIED_MEMORY.
 *
 * VRAM info: In GPU non-UM mode, prints total VRAM occupancy after
 *             osqp_setup (shared GPUs include other users' allocations).
 */
#include "osqp.h"
#include "problems.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <errno.h>
#include <string.h>
#include <sys/stat.h>

#if defined(_WIN32)
#include <windows.h>
#endif

#ifndef USE_GPU
#define USE_GPU 1
#endif

#if USE_GPU
#include <cuda_runtime.h>
#endif

static double now_ms(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq;
    LARGE_INTEGER count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
#endif
}

static int ensure_directory(const char* path) {
    if (!path || !path[0]) {
        return -1;
    }
#if defined(_WIN32)
    int rc = _mkdir(path);
#else
    int rc = mkdir(path, 0777);
#endif
    return (rc == 0 || errno == EEXIST) ? 0 : -1;
}

static int parse_sizes(const char* text, c_int* values, int max_values) {
    if (!text || !text[0]) {
        return 0;
    }
    size_t len = strlen(text);
    char* copy = (char*)malloc(len + 1);
    if (!copy) {
        return 0;
    }
    memcpy(copy, text, len + 1);
    int count = 0;
    char* token = strtok(copy, ",");
    while (token && count < max_values) {
        char* end = NULL;
        long value = strtol(token, &end, 10);
        if (end != token && *end == '\0' && value > 0) {
            values[count++] = (c_int)value;
        }
        token = strtok(NULL, ",");
    }
    free(copy);
    return count;
}

static const char* problem_names[] = {
    "Control", "Equality", "Huber", "Lasso",
    "Portfolio", "Random", "SVM"
};

int main(void) {
#ifdef LARGE_SCALE
    /* Large-scale UM vs GPU comparison.
     * 4 sizes × 7 problems. GPU non-UM uses pre-estimate to skip OOM sizes
     * (recorded as estimated_oom), UM uses 10-min timeout per size. */
    c_int test_sizes[] = {20000000, 30000000, 40000000};
    int num_sizes = 3;
    int num_problems = 7;
#else
    c_int test_sizes[] = {10000, 100000, 1000000, 10000000};
    int num_sizes = 4;
    int num_problems = 7;
#endif

#ifdef LARGE_SCALE
    const char* sizes_override = getenv("CUOSQP_BENCH_LARGE_SIZES");
#else
    const char* sizes_override = getenv("CUOSQP_BENCH_SIZES");
#endif
    if (sizes_override && sizes_override[0]) {
        int parsed = parse_sizes(
            sizes_override, test_sizes,
            (int)(sizeof(test_sizes) / sizeof(test_sizes[0]))
        );
        if (parsed > 0) {
            num_sizes = parsed;
        }
    }

    const char* only_problem = getenv("CUOSQP_BENCH_PROBLEM");
    int benchmark_runs = 10;
    const char* runs_override = getenv("CUOSQP_BENCH_RUNS");
    if (runs_override && runs_override[0]) {
        int value = atoi(runs_override);
        if (value > 0 && value <= 100) {
            benchmark_runs = value;
        }
    }

#if USE_GPU
    #ifdef UNIFIED_MEMORY
        #ifdef LARGE_SCALE
            const char* mode_name = "GPU (UM PCG, Large)";
            const char* result_file = "results/um_large_result.csv";
        #else
            const char* mode_name = "GPU (UM PCG)";
            const char* result_file = "results/um_normal_result.csv";
        #endif
    #else
        #ifdef LARGE_SCALE
            const char* mode_name = "GPU (CUDA PCG, Large)";
            const char* result_file = "results/gpu_large_result.csv";
        #else
            const char* mode_name = "GPU (CUDA PCG)";
            const char* result_file = "results/gpu_result.csv";
        #endif
    #endif
#else
    const char* mode_name = "CPU (QDLDL)";
    const char* result_file = "results/cpu_result.csv";
#endif

    const char* result_dir = getenv("CUOSQP_RESULTS_DIR");
    if (!result_dir || !result_dir[0]) {
        result_dir = "results";
    }
    if (ensure_directory(result_dir) != 0) {
        fprintf(stderr, "Cannot create results directory %s: %s\n",
                result_dir, strerror(errno));
        return 1;
    }

    const char* result_name = strrchr(result_file, '/');
    result_name = result_name ? result_name + 1 : result_file;
    char result_path[4096];
    snprintf(result_path, sizeof(result_path), "%s/%s", result_dir, result_name);
    result_file = result_path;

    printf("=== cuosqp Benchmark: %s ===\n", mode_name);
    fflush(stdout);

    FILE* fp = fopen(result_file, "w");
    if (!fp) { fprintf(stderr, "Cannot create %s\n", result_file); return 1; }
    fprintf(fp, "problem,n,m,nnz_P,nnz_A,status,iter,time_ms,time_std_ms,"
                "setup_ms,setup_std_ms,solve_ms,solve_std_ms\n");
    fclose(fp);

    for (int p = 0; p < num_problems; p++) {
        if (only_problem && only_problem[0] &&
                strcmp(problem_names[p], only_problem) != 0) {
            continue;
        }
        printf("\n--- Problem %d/%d: %s ---\n", p + 1, num_problems, problem_names[p]);
        fflush(stdout);

        for (int t = 0; t < num_sizes; t++) {
            c_int n = test_sizes[t];
            c_int m = n;

            printf("  n=%lld... ", (long long)n);
            fflush(stdout);

            csc *P = NULL, *A = NULL;
            c_float *q = NULL, *l = NULL, *u = NULL;

            switch (p) {
            case 0: gen_control(&P, &A, &q, &l, &u, n, m); break;
            case 1: gen_equality(&P, &A, &q, &l, &u, n, m); break;
            case 2: gen_huber(&P, &A, &q, &l, &u, n, m); break;
            case 3: gen_lasso(&P, &A, &q, &l, &u, n, m); break;
            case 4:
                /* Budget row + one non-negativity row per asset. */
                m = n + 1;
                gen_portfolio(&P, &A, &q, &l, &u, n, m);
                break;
            case 5: gen_random(&P, &A, &q, &l, &u, n, m); break;
            case 6: gen_svm(&P, &A, &q, &l, &u, n, m); break;
            }

            if (!P || !A || !q || !l || !u) {
                printf("Host malloc failed\n");
                goto next;
            }

            OSQPSettings *settings = (OSQPSettings*)malloc(sizeof(OSQPSettings));
            if (!settings) goto next;
            osqp_set_default_settings(settings);
            settings->verbose = 0;
            settings->max_iter = 4000;
            settings->check_termination = 5;
            const char* max_iter_override = getenv("CUOSQP_MAX_ITER");
            if (max_iter_override && max_iter_override[0]) {
                int value = atoi(max_iter_override);
                if (value > 0) {
                    settings->max_iter = value;
                }
            }

#if USE_GPU
            settings->linsys_solver = CUDA_PCG_SOLVER;
            settings->algebra_device = 0;
#else
            settings->linsys_solver = QDLDL_SOLVER;
            settings->algebra_device = -1;
#endif

            /* Pre-estimate VRAM usage for large-scale GPU non-UM mode.
             * Skip size if estimate > 90% of total VRAM, to avoid OOM crash.
             * UM mode doesn't need this — it can spill to system RAM. */
#if USE_GPU && !defined(UNIFIED_MEMORY) && defined(LARGE_SCALE)
            {
                size_t free_vram, total_vram;
                cudaMemGetInfo(&free_vram, &total_vram);
                /* Estimate: P (full symmetric) ~84n bytes,
                 *          A + At ~88n bytes, vectors ~120n bytes,
                 *          total ~290n (banded) to ~440n (random 10 nnz/col). Use 500n for safety. */
                size_t est_bytes = (size_t)500 * (size_t)n;
                if (est_bytes > total_vram * 90 / 100) {
                    printf("  n=%lld... *** ESTIMATED OOM (%zu MB > 90%% VRAM %zu MB), skipping ***\n",
                           (long long)n, est_bytes / 1048576, total_vram / 1048576);
                    fflush(stdout);
                    fp = fopen(result_file, "a");
                    fprintf(fp, "%s,%lld,%lld,%lld,%lld,estimated_oom,0,0,0,0,0,0\n",
                            problem_names[p], (long long)n, (long long)m,
                            (long long)P->nz, (long long)A->nz);
                    fflush(fp); fclose(fp);
                    free(settings);
                    goto next;
                }
            }
#endif

#ifndef LARGE_SCALE
            /* 10-run average for normal-scale benchmarks */
            {
                double times[100];
                double setup_times[100];
                double solve_times[100];
                int iters[100];
                const char* last_status = "unknown";
                char last_status_buf[64] = {0};
                int valid = 0;

                for (int run = 0; run < benchmark_runs; run++) {
                    OSQPSolver *solver = NULL;
                    double t0 = now_ms();
                    c_int exitflag = osqp_setup(&solver, P, q, A, l, u, m, n, settings);
                    double t_setup = now_ms();

                    if (exitflag != 0) {
                        printf("Setup failed: %d\n", (int)exitflag);
                        fp = fopen(result_file, "a");
                        fprintf(fp, "%s,%lld,%lld,%lld,%lld,setup_failed_%d,"
                                    "0,0,0,0,0,0,0\n",
                                problem_names[p], (long long)n, (long long)m,
                                (long long)P->nz, (long long)A->nz, (int)exitflag);
                        fflush(fp); fclose(fp);
                        free(settings);
                        goto next;
                    }

#if USE_GPU && !defined(UNIFIED_MEMORY)
                    if (run == 0) {
                        size_t free_vram, total_vram;
                        cudaMemGetInfo(&free_vram, &total_vram);
                        size_t used_vram = total_vram - free_vram;
                        int pct = (int)(used_vram * 100 / total_vram);
                        printf("(VRAM %d%%) ", pct);
                        fflush(stdout);
                    }
#endif

                    osqp_solve(solver);
#if USE_GPU
                    cudaDeviceSynchronize();
#endif
                    double t_solve = now_ms();
                    setup_times[valid] = t_setup - t0;
                    solve_times[valid] = t_solve - t_setup;
                    times[valid] = t_solve - t0;
                    iters[valid] = (int)solver->info->iter;
                    snprintf(last_status_buf, sizeof(last_status_buf),
                             "%s", solver->info->status);
                    last_status = last_status_buf;

                    printf("  run %d/%d: %s, iter=%d, time=%.1f ms\n",
                           run + 1, benchmark_runs, last_status,
                           iters[valid], times[valid]);
                    fflush(stdout);

                    osqp_cleanup(solver);
                    valid++;
                }

                double mean_t = 0.0, mean_iter = 0.0;
                double mean_setup = 0.0, mean_solve = 0.0;
                for (int i = 0; i < valid; i++) {
                    mean_t += times[i];
                    mean_setup += setup_times[i];
                    mean_solve += solve_times[i];
                    mean_iter += (double)iters[i];
                }
                mean_t /= valid;
                mean_setup /= valid;
                mean_solve /= valid;
                mean_iter /= valid;
                double std_t = 0.0, std_setup = 0.0, std_solve = 0.0;
                for (int i = 0; i < valid; i++) {
                    std_t += (times[i] - mean_t) * (times[i] - mean_t);
                    std_setup += (setup_times[i] - mean_setup) *
                                 (setup_times[i] - mean_setup);
                    std_solve += (solve_times[i] - mean_solve) *
                                 (solve_times[i] - mean_solve);
                }
                std_t = sqrt(std_t / valid);
                std_setup = sqrt(std_setup / valid);
                std_solve = sqrt(std_solve / valid);

                printf("  n=%lld AVG: %s, iter=%.1f, total=%.1f+-%.1f ms, "
                       "setup=%.1f ms, solve=%.1f ms\n",
                       (long long)n, last_status, mean_iter, mean_t, std_t,
                       mean_setup, mean_solve);
                fflush(stdout);

                fp = fopen(result_file, "a");
                fprintf(fp, "%s,%lld,%lld,%lld,%lld,%s,%.1f,%.1f,%.1f,"
                            "%.1f,%.1f,%.1f,%.1f\n",
                        problem_names[p], (long long)n, (long long)m,
                        (long long)P->nz, (long long)A->nz,
                        last_status, mean_iter, mean_t, std_t,
                        mean_setup, std_setup, mean_solve, std_solve);
                fflush(fp); fclose(fp);
            }
#else
            /* Large scale: single run */
            {
                OSQPSolver *solver = NULL;
                double t0 = now_ms();
                c_int exitflag = osqp_setup(&solver, P, q, A, l, u, m, n, settings);
                double t_setup = now_ms();
                double setup_ms = t_setup - t0;

                if (exitflag != 0) {
                    printf("Setup failed: %d\n", (int)exitflag);
                    fp = fopen(result_file, "a");
                    fprintf(fp, "%s,%lld,%lld,%lld,%lld,setup_failed_%d,"
                                "0,0,0,0,0,0,0\n",
                            problem_names[p], (long long)n, (long long)m,
                            (long long)P->nz, (long long)A->nz, (int)exitflag);
                    fflush(fp); fclose(fp);
                    free(settings);
                    goto next;
                }

#if USE_GPU && !defined(UNIFIED_MEMORY)
                {
                    size_t free_vram, total_vram;
                    cudaMemGetInfo(&free_vram, &total_vram);
                    size_t used_vram = total_vram - free_vram;
                    int pct = (int)(used_vram * 100 / total_vram);
                    printf("(VRAM %d%%) ", pct);
                    fflush(stdout);
                }
#endif

#if USE_GPU && defined(UNIFIED_MEMORY) && defined(LARGE_SCALE)
                if (settings->max_iter > 300) {
                    settings->max_iter = 300;
                }
#endif

                osqp_solve(solver);
#if USE_GPU
                cudaDeviceSynchronize();
#endif
                double t_solve = now_ms();
                double solve_ms = t_solve - t_setup;
                c_float time_ms = (c_float)(t_solve - t0);

#if USE_GPU && defined(UNIFIED_MEMORY) && defined(LARGE_SCALE)
                if (time_ms > 600000.0) {
                    printf("  n=%lld... *** UM TIMEOUT (%.0f ms > 10 min) ***\n",
                           (long long)n, time_ms);
                    fflush(stdout);
                    fp = fopen(result_file, "a");
                    fprintf(fp, "%s,%lld,%lld,%lld,%lld,timeout,0,%.1f,0,"
                                "%.1f,0,%.1f,0\n",
                            problem_names[p], (long long)n, (long long)m,
                            (long long)P->nz, (long long)A->nz, time_ms,
                            setup_ms, solve_ms);
                    fflush(fp); fclose(fp);
                    osqp_cleanup(solver);
                    free(settings);
                    goto next;
                }
#endif

                printf("  n=%lld... %s, iter=%d, time=%.1f ms\n",
                       (long long)n, solver->info->status, (int)solver->info->iter, time_ms);
                fflush(stdout);

                fp = fopen(result_file, "a");
                fprintf(fp, "%s,%lld,%lld,%lld,%lld,%s,%d,%.1f,0,"
                            "%.1f,0,%.1f,0\n",
                        problem_names[p], (long long)n, (long long)m,
                        (long long)P->nz, (long long)A->nz,
                        solver->info->status, (int)solver->info->iter, time_ms,
                        setup_ms, solve_ms);
                fflush(fp); fclose(fp);

                osqp_cleanup(solver);
            }
#endif
            free(settings);

        next:
            if (P) { free(P->x); free(P->i); free(P->p); free(P); }
            if (A) { free(A->x); free(A->i); free(A->p); free(A); }
            free(q); free(l); free(u);
        }
    }

    printf("\nDone! Results saved to %s\n", result_file);
    return 0;
}
