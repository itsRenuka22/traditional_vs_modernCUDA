/*
 * benchmark.cu
 * ============
 * Benchmarks two cuBLAS GEMM paths back-to-back for a sweep of matrix sizes:
 *
 *  Mode 1 — CUDA Core baseline
 *      cublasSgemm: pure FP32 (32-bit) multiply-accumulate on CUDA cores.
 *
 *  Mode 2 — Tensor Core (TF32 fast math)
 *      cublasGemmEx with CUBLAS_COMPUTE_32F_FAST_TF32:
 *      Inputs and outputs remain FP32 but the inner multiply-accumulate
 *      inside the Tensor Core rounds mantissas to 10 bits (TF32) to exploit
 *      hardware fused-multiply-add units that are ~8× wider than CUDA cores.
 *
 * Memory layout note
 * ------------------
 * cuBLAS is column-major.  Our host matrices are row-major.
 * The standard trick: to compute row-major C = A*B (M×K × K×N → M×N),
 * call cuBLAS as if computing column-major C^T = B^T * A^T,
 * i.e. sgemm(N, N, N, M, K, B_ptr, N, A_ptr, K, C_ptr, N).
 *
 * Build
 * -----
 *   nvcc -O3 -arch=sm_80 benchmark.cu -lcublas -o benchmark_cublas
 *   (sm_80 = Ampere; use sm_86 for RTX 3090, sm_89 for Ada Lovelace)
 *
 * Output
 * ------
 *   Prints a table to stdout AND writes ../results/cublas_results.csv
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cassert>
#include <vector>
#include <string>

#include <cuda_runtime.h>
#include <cublas_v2.h>

// ─────────────────────────────────────────────────────────────────────────────
// Error-checking macros
// ─────────────────────────────────────────────────────────────────────────────

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        cudaError_t _e = (expr);                                             \
        if (_e != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                     \
                    cudaGetErrorString(_e), __FILE__, __LINE__);             \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

#define CUBLAS_CHECK(expr)                                                   \
    do {                                                                     \
        cublasStatus_t _s = (expr);                                          \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                   \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n",                   \
                    (int)_s, __FILE__, __LINE__);                            \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

// ─────────────────────────────────────────────────────────────────────────────
// Tiny random initializer (host-side)
// ─────────────────────────────────────────────────────────────────────────────

static void fill_random(float* ptr, size_t n) {
    for (size_t i = 0; i < n; ++i)
        ptr[i] = (float)rand() / (float)RAND_MAX - 0.5f;
}

// ─────────────────────────────────────────────────────────────────────────────
// Throughput helper
// GEMM(M,N,K) does 2*M*N*K floating-point ops (mul + add for each K step)
// ─────────────────────────────────────────────────────────────────────────────

static double tflops(int M, int K, int N, double latency_ms) {
    double flops = 2.0 * (double)M * (double)K * (double)N;
    return flops / (latency_ms * 1e-3) / 1e12;
}

// ─────────────────────────────────────────────────────────────────────────────
// Benchmark result struct
// ─────────────────────────────────────────────────────────────────────────────

struct BenchResult {
    std::string mode;         // "CUDACore" or "TensorCore"
    bool use_tensor_cores;
    int M, K, N;
    double avg_latency_ms;
    double throughput_tflops;
};

// ─────────────────────────────────────────────────────────────────────────────
// Core benchmark function
// ─────────────────────────────────────────────────────────────────────────────

BenchResult run_gemm(
    cublasHandle_t handle,
    int M, int K, int N,
    bool use_tensor_cores,
    int warmup_iters = 50,
    int bench_iters  = 200
) {
    // ── allocate device memory ──────────────────────────────────────────────
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, (size_t)M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)K * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, (size_t)M * N * sizeof(float)));

    // ── initialize with random values (host → device) ──────────────────────
    std::vector<float> h_A(M * K), h_B(K * N);
    fill_random(h_A.data(), h_A.size());
    fill_random(h_B.data(), h_B.size());
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, (size_t)M * N * sizeof(float)));

    const float alpha = 1.0f, beta = 0.0f;

    // ── select cuBLAS math mode ─────────────────────────────────────────────
    if (use_tensor_cores) {
        // Allow Tensor Core with TF32 — cuBLAS will choose the best algorithm
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    } else {
        // Pedantic mode = no Tensor Cores, no TF32, pure FP32
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    }

    // ── lambda: one GEMM call ───────────────────────────────────────────────
    // cuBLAS is column-major.  Row-major trick (see file header):
    //   Compute C = A*B (M×K × K×N) by calling cuBLAS as:
    //   cuBLAS_C = cuBLAS_B * cuBLAS_A  with dimensions (N, M, K)
    //   This is equivalent to: C^T = B^T * A^T in column-major.
    //
    // For cublasGemmEx we additionally specify:
    //   CUBLAS_COMPUTE_32F_FAST_TF32 — compute in TF32 (Tensor Core)
    //   CUDA_R_32F                   — input/output type stays FP32

    auto do_gemm = [&]() {
        if (!use_tensor_cores) {
            // ── Mode 1: cublasSgemm (CUDA Core FP32) ──────────────────────
            CUBLAS_CHECK(cublasSgemm(
                handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,        // (rows of op(B), cols of op(A), inner dim)
                &alpha,
                d_B, N,         // leading dim of B in col-major = N
                d_A, K,         // leading dim of A in col-major = K
                &beta,
                d_C, N          // leading dim of C in col-major = N
            ));
        } else {
            // ── Mode 2: cublasGemmEx (Tensor Core TF32) ───────────────────
            // Same dimension trick as above.
            // CUBLAS_COMPUTE_32F_FAST_TF32 → Tensor Core fast path.
            // CUBLAS_GEMM_DEFAULT_TENSOR_OP → let cuBLAS pick best algorithm.
            CUBLAS_CHECK(cublasGemmEx(
                handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                d_B, CUDA_R_32F, N,
                d_A, CUDA_R_32F, K,
                &beta,
                d_C, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ));
        }
    };

    // ── warm-up ─────────────────────────────────────────────────────────────
    // Warm-up flushes driver overheads, warms L2 cache, and ensures
    // cuBLAS has selected (and possibly JIT-compiled) its best kernel.
    for (int i = 0; i < warmup_iters; ++i) do_gemm();
    CUDA_CHECK(cudaDeviceSynchronize());

    // ── timed benchmark with CUDA Events ────────────────────────────────────
    // cudaEvent_t is the most accurate GPU timer — it runs fully on-device.
    cudaEvent_t t_start, t_end;
    CUDA_CHECK(cudaEventCreate(&t_start));
    CUDA_CHECK(cudaEventCreate(&t_end));

    CUDA_CHECK(cudaEventRecord(t_start));
    for (int i = 0; i < bench_iters; ++i) do_gemm();
    CUDA_CHECK(cudaEventRecord(t_end));
    CUDA_CHECK(cudaEventSynchronize(t_end));   // block CPU until GPU finishes

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, t_start, t_end));
    double avg_ms = (double)total_ms / bench_iters;

    // ── clean up ─────────────────────────────────────────────────────────────
    CUDA_CHECK(cudaEventDestroy(t_start));
    CUDA_CHECK(cudaEventDestroy(t_end));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    BenchResult r;
    r.mode              = use_tensor_cores ? "TensorCore" : "CUDACore";
    r.use_tensor_cores  = use_tensor_cores;
    r.M = M; r.K = K; r.N = N;
    r.avg_latency_ms    = avg_ms;
    r.throughput_tflops = tflops(M, K, N, avg_ms);
    return r;
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    srand(42);

    // ── print GPU info ────────────────────────────────────────────────────
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("\n");
    printf("============================================================\n");
    printf("  cuBLAS GEMM Benchmark — CUDA Core vs Tensor Core\n");
    printf("  GPU    : %s\n", prop.name);
    printf("  SM count: %d  |  SM version: %d.%d\n",
           prop.multiProcessorCount, prop.major, prop.minor);
    printf("  Tensor Core support: %s\n",
           (prop.major >= 7) ? "YES (Volta+)" : "NO — TF32 needs Ampere (sm_80+)");
    printf("============================================================\n\n");

    if (prop.major < 8) {
        printf("[WARNING] TF32 Tensor Cores require Ampere (sm_80) or newer.\n");
        printf("          You have sm_%d%d — TF32 path will fall back to FP32.\n\n",
               prop.major, prop.minor);
    }

    // ── create cuBLAS handle ────────────────────────────────────────────────
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    // ── size sweep ──────────────────────────────────────────────────────────
    // Each row: {M, K, N}  (square matrices for fair comparison)
    // Tensor Cores work best when M, N, K are multiples of 16.
    struct Size { int M, K, N; };
    std::vector<Size> sizes = {
        { 128,  128,  128 },
        { 256,  256,  256 },
        { 512,  512,  512 },
        {1024, 1024, 1024 },
        {2048, 2048, 2048 },
        {4096, 4096, 4096 },
    };

    const int WARMUP = 50;
    const int BENCH  = 200;

    // ── run and collect results ─────────────────────────────────────────────
    std::vector<BenchResult> results;
    printf("%-15s  %5s %5s %5s  %14s  %16s\n",
           "Mode", "M", "K", "N", "Avg Lat (ms)", "Throughput (TFLOPS)");
    printf("%-15s  %5s %5s %5s  %14s  %16s\n",
           "---------------","-----","-----","-----","--------------","----------------");

    for (const auto& sz : sizes) {
        for (int use_tc : {0, 1}) {
            BenchResult r = run_gemm(handle, sz.M, sz.K, sz.N,
                                     (bool)use_tc, WARMUP, BENCH);
            results.push_back(r);
            printf("%-15s  %5d %5d %5d  %14.4f  %16.3f\n",
                   r.mode.c_str(), r.M, r.K, r.N,
                   r.avg_latency_ms, r.throughput_tflops);
            fflush(stdout);
        }
        printf("\n");
    }

    // ── write CSV ────────────────────────────────────────────────────────────
    const char* csv_path = "../results/cublas_results.csv";
    FILE* f = fopen(csv_path, "w");
    if (f) {
        fprintf(f, "mode,use_tensor_cores,M,K,N,avg_latency_ms,throughput_tflops\n");
        for (const auto& r : results) {
            fprintf(f, "%s,%s,%d,%d,%d,%.6f,%.6f\n",
                    r.mode.c_str(),
                    r.use_tensor_cores ? "True" : "False",
                    r.M, r.K, r.N,
                    r.avg_latency_ms,
                    r.throughput_tflops);
        }
        fclose(f);
        printf("Results written to %s\n", csv_path);
    } else {
        printf("[WARNING] Could not open %s for writing.\n", csv_path);
    }

    CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
