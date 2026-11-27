# CUDA SGEMM Optimization

Step-by-step optimization of single-precision matrix multiplication (SGEMM, `C = A × B`) in CUDA C++,
benchmarked against NVIDIA cuBLAS. Matrix multiply is the core operation in LLM training and inference
(every attention and MLP layer is a GEMM), so this project works through the main GPU performance ideas:
memory coalescing, shared-memory tiling, register blocking, and vectorized memory access.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhanichaurasiya/cuda-gemm-optimization/blob/main/run_on_colab.ipynb)

## Results

Measured on an **NVIDIA Tesla T4** (Google Colab), FP32, square matrices.

| Kernel (N=2048) | ms | GFLOPS | % of cuBLAS | Speedup vs naive |
|---|---|---|---|---|
| cuBLAS | 2.595 | 6,622 | 100.0% | 107x |
| 1_naive | 277.880 | 62 | 0.9% | 1.0x |
| 2_coalesced | 29.486 | 583 | 8.8% | 9.4x |
| 3_shared_mem | 19.220 | 894 | 13.5% | 14.5x |
| 4_1d_blocktile | 9.022 | 1,904 | 28.8% | 30.8x |
| 5_2d_blocktile | 4.655 | 3,691 | 55.7% | 59.7x |
| 6_vectorized | 4.402 | 3,903 | **58.9%** | **63.2x** |

All kernels matched cuBLAS output (max abs error 1.6e-4 at N=2048).

**Notes on reading the numbers**
- **Biggest single jump: coalescing (9.4x).** Same math, only the thread-to-data mapping changed, so the naive kernel is memory-bound by uncoalesced loads.
- **Register blocking (kernels 4-5) doubles throughput twice** by doing more FMAs per shared-memory load.
- **At N=1024** the vectorized kernel timed at ~101% of cuBLAS; at that size runs are short and cuBLAS may pick a different algorithm, so treat it as noise rather than a win.
- **At N=4096** cuBLAS itself fell to ~4.1 TFLOPS (from 6.6 at N=2048), consistent with T4 power/thermal throttling during the long run, so N=2048 is used as the headline. The error check was also made NaN-aware after the first run.

## Optimization steps

| # | Kernel | Idea | Why it is faster |
|---|---|---|---|
| 1 | `sgemm_naive` | One thread per output element | Baseline. Neighboring threads access memory K floats apart, so loads are **uncoalesced** |
| 2 | `sgemm_coalesced` | Remap `threadIdx.x` to columns | A warp's 32 threads read 32 consecutive floats in one memory transaction |
| 3 | `sgemm_smem` | 32×32 tiles in shared memory | Each global load is reused 32× from fast on-chip memory |
| 4 | `sgemm_1d_blocktile` | Each thread computes 8 outputs | Values of B held in a register are reused 8×, so fewer shared-memory reads per FLOP |
| 5 | `sgemm_2d_blocktile` | Each thread computes an 8×8 tile | Outer product of register slices: 64 FMAs per 16 shared-memory loads |
| 6 | `sgemm_vectorized` | `float4` loads/stores + transposed A tile | 128-bit memory instructions, contiguous shared-memory reads in the inner loop |

**Resource use (sm_75, from `ptxas -v`):** no register spills in any kernel; the register-blocked kernels
trade higher register use per thread for far fewer memory operations.

## How correctness is checked

- **On GPU:** every kernel's output is compared element-wise with cuBLAS (`max_abs_err` column).
- **Without a GPU:** `tests/emulate.cpp` runs the same kernel source on the CPU, using one `std::thread`
  per CUDA thread and `std::barrier` for `__syncthreads()`, and checks square and non-square shapes
  against a reference. This runs in GitHub Actions CI on every push.

## Run it

**Google Colab (free T4 GPU):** open `run_on_colab.ipynb` with the badge above, then Runtime → Run all.

**Any machine with the CUDA toolkit:**
```bash
make ARCH=sm_75          # sm_80 A100, sm_89 L4/RTX 40xx, sm_90 H100
./gemm_bench 1024 2048 4096
python3 scripts/plot.py  # gflops.png + markdown table
make test                # CPU emulator correctness check (no GPU needed)
make profile             # optional: Nsight Compute report
```

## Layout
```
src/kernels.cuh       six SGEMM kernels, naive -> vectorized
src/main.cu           benchmark harness: cuBLAS reference, timing with CUDA events, GFLOPS, CSV
tests/emulate.cpp     CPU emulator test for the kernels
scripts/plot.py       chart + README table from results.csv
run_on_colab.ipynb    one-click run on a free Colab GPU
```

## Next steps
- Double buffering (prefetch the next tile during compute) and warp tiling
- Tensor Core version with WMMA / FP16
- Autotune tile sizes per GPU architecture
