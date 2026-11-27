# ARCH: sm_75 = Tesla T4 (Google Colab free tier). Use sm_80 for A100, sm_89 for L4, sm_90 for H100.
ARCH ?= sm_75
NVCC ?= nvcc
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH) -lineinfo

gemm_bench: src/main.cu src/kernels.cuh
	$(NVCC) $(NVCCFLAGS) src/main.cu -o gemm_bench -lcublas

bench: gemm_bench
	./gemm_bench 1024 2048 4096

plot: results.csv
	python3 scripts/plot.py

# Validates kernel logic on CPU (no GPU needed)
test:
	g++ -std=c++20 -O2 -pthread tests/emulate.cpp -o emulate && ./emulate

# Optional: per-kernel hardware counters with Nsight Compute
profile: gemm_bench
	ncu --set full -o profile ./gemm_bench 2048

clean:
	rm -f gemm_bench emulate results.csv gflops.png *.ncu-rep
.PHONY: bench plot test profile clean
