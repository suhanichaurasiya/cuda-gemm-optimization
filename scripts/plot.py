#!/usr/bin/env python3
"""Plot GFLOPS per kernel from results.csv (written by gemm_bench) to gflops.png
and print a markdown table for the README."""
import csv
from collections import defaultdict

import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results.csv")))
by_size = defaultdict(dict)
for r in rows:
    by_size[int(r["size"])][r["kernel"]] = r
sizes = sorted(by_size)
kernels = list(by_size[sizes[0]].keys())

fig, ax = plt.subplots(figsize=(9, 4.5))
width = 0.8 / len(sizes)
for i, n in enumerate(sizes):
    xs = [k + i * width for k in range(len(kernels))]
    ax.bar(xs, [float(by_size[n][k]["gflops"]) for k in kernels], width, label=f"N={n}")
ax.set_xticks([k + width * (len(sizes) - 1) / 2 for k in range(len(kernels))])
ax.set_xticklabels(kernels, rotation=20, ha="right")
ax.set_ylabel("GFLOPS")
ax.set_title("SGEMM throughput by optimization step")
ax.legend()
fig.tight_layout()
fig.savefig("gflops.png", dpi=150)
print("wrote gflops.png\n")

n = sizes[-1]
naive = float(by_size[n]["1_naive"]["gflops"])
print(f"| Kernel (N={n}) | GFLOPS | % of cuBLAS | Speedup vs naive |")
print("|---|---|---|---|")
for k in kernels:
    g = float(by_size[n][k]["gflops"])
    print(f"| {k} | {g:,.0f} | {float(by_size[n][k]['pct_cublas']):.1f}% | {g / naive:.1f}x |")
