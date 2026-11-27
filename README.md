# CUDA SGEMM Optimization

Step-by-step optimization of single-precision matrix multiplication (SGEMM, `C = A × B`) in CUDA C++,
benchmarked against NVIDIA cuBLAS. Matrix multiply is the core operation in LLM training and inference
(every attention and MLP layer is a GEMM), so this project works through the main GPU performance ideas:
memory coalescing, shared-memory tiling, register blocking, and vectorized memory access.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suhanichaurasiya/cuda-gemm-optimization/blob/main/run_on_colab.ipynb)

## Results

<!-- RESULTS: replace with the table printed by `python3 scripts/plot.py` after running on a GPU -->
_Benchmarks pending: run `run_on_colab.ipynb` on a T4 GPU to reproduce._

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
