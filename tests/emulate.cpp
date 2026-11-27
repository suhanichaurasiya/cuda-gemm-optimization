// CPU emulator for the CUDA kernels: runs each block with real std::threads and a
// std::barrier for __syncthreads(), then checks results against a CPU reference.
// Lets the kernel logic be tested in CI on machines without a GPU.
//   g++ -std=c++20 -O2 -pthread tests/emulate.cpp -o emulate && ./emulate
#include <barrier>
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

struct dim3 { unsigned x = 1, y = 1, z = 1; };
struct alignas(16) float4 { float x, y, z, w; };
thread_local dim3 threadIdx, blockIdx;
dim3 blockDim, gridDim;
std::barrier<>* g_barrier = nullptr;

#define __global__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __syncthreads() g_barrier->arrive_and_wait()

#include "../src/kernels.cuh"

template <typename F>
void launch(F kernel, dim3 grid, dim3 block) {
  gridDim = grid;
  blockDim = block;
  const unsigned nthreads = block.x * block.y;
  for (unsigned by = 0; by < grid.y; ++by)
    for (unsigned bx = 0; bx < grid.x; ++bx) {
      std::barrier<> bar(nthreads);
      g_barrier = &bar;
      std::vector<std::thread> threads;
      threads.reserve(nthreads);
      for (unsigned ty = 0; ty < block.y; ++ty)
        for (unsigned tx = 0; tx < block.x; ++tx)
          threads.emplace_back([=] {
            threadIdx = {tx, ty, 0};
            blockIdx = {bx, by, 0};
            kernel();
          });
      for (auto& t : threads) t.join();
    }
}

int check(const char* name, int M, int N, const std::vector<float>& got, const std::vector<float>& ref) {
  double max_err = 0;
  for (int i = 0; i < M * N; ++i) max_err = std::fmax(max_err, std::fabs(got[i] - ref[i]));
  const bool ok = max_err < 1e-3;
  std::printf("  %-18s max_abs_err=%.2e  %s\n", name, max_err, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int run_case(int M, int N, int K) {
  std::printf("M=%d N=%d K=%d\n", M, N, K);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> d(-1.f, 1.f);
  std::vector<float> A(M * K), B(K * N), ref(M * N, 0.f), C(M * N);
  for (auto& x : A) x = d(rng);
  for (auto& x : B) x = d(rng);
  for (int i = 0; i < M; ++i)
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < N; ++j) ref[i * N + j] += A[i * K + k] * B[k * N + j];

  const float *a = A.data(), *b = B.data();
  float* c = C.data();
  int fails = 0;
  auto reset = [&] { std::fill(C.begin(), C.end(), 0.f); };

  reset();
  launch([=] { sgemm_naive(M, N, K, a, b, c); }, {(unsigned)CEIL_DIV(M, 32), (unsigned)CEIL_DIV(N, 32)}, {32, 32});
  fails += check("1_naive", M, N, C, ref);

  reset();
  launch([=] { sgemm_coalesced(M, N, K, a, b, c); }, {(unsigned)CEIL_DIV(N, 32), (unsigned)CEIL_DIV(M, 32)}, {32, 32});
  fails += check("2_coalesced", M, N, C, ref);

  reset();
  launch([=] { sgemm_smem<32>(M, N, K, a, b, c); }, {(unsigned)(N / 32), (unsigned)(M / 32)}, {32, 32});
  fails += check("3_shared_mem", M, N, C, ref);

  reset();
  launch([=] { sgemm_1d_blocktile<64, 64, 8, 8>(M, N, K, a, b, c); }, {(unsigned)(N / 64), (unsigned)(M / 64)}, {512, 1});
  fails += check("4_1d_blocktile", M, N, C, ref);

  reset();
  launch([=] { sgemm_2d_blocktile<128, 128, 8, 8, 8>(M, N, K, a, b, c); }, {(unsigned)(N / 128), (unsigned)(M / 128)}, {256, 1});
  fails += check("5_2d_blocktile", M, N, C, ref);

  reset();
  launch([=] { sgemm_vectorized<128, 128, 8, 8, 8>(M, N, K, a, b, c); }, {(unsigned)(N / 128), (unsigned)(M / 128)}, {256, 1});
  fails += check("6_vectorized", M, N, C, ref);
  return fails;
}

int main() {
  int fails = run_case(128, 128, 128);
  fails += run_case(128, 256, 384);  // non-square: catches swapped row/col indexing
  fails += run_case(256, 128, 256);
  std::printf(fails ? "FAILED (%d)\n" : "ALL KERNELS PASS\n", fails);
  return fails ? 1 : 0;
}
