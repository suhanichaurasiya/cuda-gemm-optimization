// Benchmark harness: runs each SGEMM kernel, checks it against cuBLAS, and
// reports time, GFLOPS, and % of cuBLAS throughput.
//   ./gemm_bench [sizes...]      default sizes: 1024 2048 4096
// Writes results.csv for scripts/plot.py.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "kernels.cuh"

#define CUDA_CHECK(x)                                                                    \
  do {                                                                                   \
    cudaError_t err = (x);                                                               \
    if (err != cudaSuccess) {                                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), __FILE__, \
                   __LINE__);                                                            \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

#define CUBLAS_CHECK(x)                                                \
  do {                                                                 \
    if ((x) != CUBLAS_STATUS_SUCCESS) {                                \
      std::fprintf(stderr, "cuBLAS error at %s:%d\n", __FILE__, __LINE__); \
      std::exit(1);                                                    \
    }                                                                  \
  } while (0)

static cublasHandle_t g_handle;

// Row-major C = A*B via column-major cuBLAS: compute C^T = B^T * A^T.
void run_cublas(int M, int N, int K, const float* A, const float* B, float* C) {
  const float alpha = 1.0f, beta = 0.0f;
  CUBLAS_CHECK(cublasSgemm(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K,
                           &beta, C, N));
}

void run_kernel(int id, int M, int N, int K, const float* A, const float* B, float* C) {
  switch (id) {
    case 0:
      run_cublas(M, N, K, A, B, C);
      break;
    case 1:
      sgemm_naive<<<dim3(CEIL_DIV(M, 32), CEIL_DIV(N, 32)), dim3(32, 32)>>>(M, N, K, A, B, C);
      break;
    case 2:
      sgemm_coalesced<<<dim3(CEIL_DIV(N, 32), CEIL_DIV(M, 32)), dim3(32, 32)>>>(M, N, K, A, B, C);
      break;
    case 3:
      sgemm_smem<32><<<dim3(N / 32, M / 32), dim3(32, 32)>>>(M, N, K, A, B, C);
      break;
    case 4:
      sgemm_1d_blocktile<64, 64, 8, 8><<<dim3(N / 64, M / 64), 512>>>(M, N, K, A, B, C);
      break;
    case 5:
      sgemm_2d_blocktile<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), 256>>>(M, N, K, A, B, C);
      break;
    case 6:
      sgemm_vectorized<128, 128, 8, 8, 8><<<dim3(N / 128, M / 128), 256>>>(M, N, K, A, B, C);
      break;
  }
  CUDA_CHECK(cudaGetLastError());
}

static const char* kNames[] = {"cuBLAS",         "1_naive",        "2_coalesced", "3_shared_mem",
                               "4_1d_blocktile", "5_2d_blocktile", "6_vectorized"};
constexpr int kNumKernels = 7;

int main(int argc, char** argv) {
  std::vector<int> sizes;
  for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
  if (sizes.empty()) sizes = {1024, 2048, 4096};
  for (int s : sizes)
    if (s % 128 != 0) {
      std::fprintf(stderr, "size %d must be a multiple of 128\n", s);
      return 1;
    }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount);
  CUBLAS_CHECK(cublasCreate(&g_handle));

  FILE* csv = std::fopen("results.csv", "w");
  std::fprintf(csv, "size,kernel,ms,gflops,pct_cublas,max_abs_err\n");
  bool all_correct = true;

  for (int n : sizes) {
    const int M = n, N = n, K = n;
    const size_t bytes = sizeof(float) * n * n;
    std::vector<float> hA(n * n), hB(n * n), hRef(n * n), hC(n * n);
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (auto& x : hA) x = dist(rng);
    for (auto& x : hB) x = dist(rng);

    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMalloc(&dRef, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    run_cublas(M, N, K, dA, dB, dRef);
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, bytes, cudaMemcpyDeviceToHost));

    std::printf("N=%d\n%-16s %10s %10s %10s %10s\n", n, "kernel", "ms", "GFLOPS", "%cuBLAS",
                "max_err");
    double cublas_gflops = 0;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int id = 0; id < kNumKernels; ++id) {
      // Correctness check against cuBLAS
      CUDA_CHECK(cudaMemset(dC, 0, bytes));
      run_kernel(id, M, N, K, dA, dB, dC);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
      // NaN-aware: std::fmax silently drops NaN, so check it explicitly
      double max_err = 0;
      for (int i = 0; i < n * n; ++i) {
        const double diff = std::fabs((double)hC[i] - (double)hRef[i]);
        if (std::isnan(diff) || std::isnan(hRef[i])) { max_err = INFINITY; break; }
        if (diff > max_err) max_err = diff;
      }
      const bool ok = max_err < 1e-2;  // FP32 accumulation order differs from cuBLAS
      all_correct &= ok;

      // Timing: warmup, then average over repeats
      const int reps = (id == 1 && n >= 4096) ? 3 : 10;
      run_kernel(id, M, N, K, dA, dB, dC);
      CUDA_CHECK(cudaEventRecord(start));
      for (int r = 0; r < reps; ++r) run_kernel(id, M, N, K, dA, dB, dC);
      CUDA_CHECK(cudaEventRecord(stop));
      CUDA_CHECK(cudaEventSynchronize(stop));
      float ms_total = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
      const double ms = ms_total / reps;
      const double gflops = 2.0 * M * N * K / (ms * 1e6);
      if (id == 0) cublas_gflops = gflops;
      const double pct = 100.0 * gflops / cublas_gflops;

      std::printf("%-16s %10.3f %10.1f %9.1f%% %10.1e %s\n", kNames[id], ms, gflops, pct, max_err,
                  ok ? "" : "  <-- WRONG");
      std::fprintf(csv, "%d,%s,%.4f,%.2f,%.2f,%.3e\n", n, kNames[id], ms, gflops, pct, max_err);
    }
    std::printf("\n");
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    CUDA_CHECK(cudaFree(dRef));
  }

  std::fclose(csv);
  cublasDestroy(g_handle);
  std::printf(all_correct ? "All kernels match cuBLAS.\n" : "SOME KERNELS ARE WRONG.\n");
  return all_correct ? 0 : 1;
}
