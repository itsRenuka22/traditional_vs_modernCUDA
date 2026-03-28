"""
plot_results.py
===============
Reads CSVs produced by the PyTorch and/or cuBLAS benchmarks and creates
publication-quality comparison plots.

Plots generated
---------------
1. Latency comparison   (ms)       — lower is better
2. Throughput comparison (TFLOPS)  — higher is better
3. Speedup ratio         (×)       — Tensor Core time / CUDA Core time
"""

import os
import sys
import csv
import math
from pathlib import Path

# ── graceful import of matplotlib ─────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")          # headless / no display required
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARNING] matplotlib not found — install it with:  pip install matplotlib")


# ── color palette ─────────────────────────────────────────────────────────────
COLOR_CUDA   = "#E07B39"   # warm orange  — CUDA Core baseline
COLOR_TENSOR = "#3A7EBF"   # cool blue    — Tensor Core path
ALPHA        = 0.85


# ── CSV loading ───────────────────────────────────────────────────────────────

def load_csv(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def split_modes(rows: list[dict]) -> tuple[list, list]:
    """Split rows into (cuda_core_rows, tensor_core_rows)."""
    cuda   = [r for r in rows if r["use_tensor_cores"].lower() in ("false", "0")]
    tensor = [r for r in rows if r["use_tensor_cores"].lower() in ("true",  "1")]
    return cuda, tensor


def size_label(row: dict) -> str:
    """Return a short label like '1024³' for square matrices or 'M×K×N'."""
    M, K, N = int(row["M"]), int(row["K"]), int(row["N"])
    if M == K == N:
        return f"{M}³"
    return f"{M}×{K}×{N}"


# ── plotting helpers ──────────────────────────────────────────────────────────

def bar_chart(
    labels        : list[str],
    cuda_vals     : list[float],
    tensor_vals   : list[float],
    ylabel        : str,
    title         : str,
    subtitle      : str,
    filename      : str,
    lower_is_better: bool = True,
    out_dir       : str   = "../results",
):
    """Generic grouped bar chart for two modes."""
    x      = list(range(len(labels)))
    width  = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))

    bars_c = ax.bar([i - width/2 for i in x], cuda_vals,   width, label="CUDA Core (FP32)",       color=COLOR_CUDA,   alpha=ALPHA, edgecolor="white", linewidth=0.5)
    bars_t = ax.bar([i + width/2 for i in x], tensor_vals, width, label="Tensor Core (TF32 fast)", color=COLOR_TENSOR, alpha=ALPHA, edgecolor="white", linewidth=0.5)

    # value labels on top of each bar
    def _label_bars(bars, vals):
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=7.5, color="#333333",
            )
    _label_bars(bars_c, cuda_vals)
    _label_bars(bars_t, tensor_vals)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=10)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    note = "↓ lower is better" if lower_is_better else "↑ higher is better"
    ax.annotate(note, xy=(0.98, 0.97), xycoords="axes fraction",
                ha="right", va="top", fontsize=8, color="#666666")

    plt.tight_layout()
    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Saved: {path}")


def speedup_chart(
    labels      : list[str],
    speedups    : list[float],
    title       : str,
    subtitle    : str,
    filename    : str,
    out_dir     : str = "../results",
):
    """Bar chart of Tensor Core speedup over CUDA Core (ratio > 1 = faster)."""
    x     = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(10, 4))

    colors = [COLOR_TENSOR if s >= 1.0 else COLOR_CUDA for s in speedups]
    bars = ax.bar(x, speedups, color=colors, alpha=ALPHA, edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, speedups):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.2f}×",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.axhline(1.0, color="#999", linestyle="--", linewidth=1, label="No speedup (1×)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Speedup (CUDA Core time / Tensor Core time)", fontsize=10)
    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold", pad=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.annotate("↑ higher means Tensor Core is faster",
                xy=(0.98, 0.97), xycoords="axes fraction",
                ha="right", va="top", fontsize=8, color="#666666")
    plt.tight_layout()
    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  ✓ Saved: {path}")


# ── main ──────────────────────────────────────────────────────────────────────

def plot_from_csv(csv_path: str, out_dir: str = "../results", prefix: str = "pytorch"):
    if not HAS_MPL:
        print("Cannot plot — matplotlib missing.")
        return

    rows = load_csv(csv_path)
    cuda_rows, tensor_rows = split_modes(rows)

    if not cuda_rows or not tensor_rows:
        print(f"[ERROR] Could not find both modes in {csv_path}")
        return

    labels  = [size_label(r) for r in cuda_rows]
    lat_c   = [float(r["avg_latency_ms"])    for r in cuda_rows]
    lat_t   = [float(r["avg_latency_ms"])    for r in tensor_rows]
    tflop_c = [float(r["throughput_tflops"]) for r in cuda_rows]
    tflop_t = [float(r["throughput_tflops"]) for r in tensor_rows]

    # speedup = how many times faster is the Tensor Core path?
    speedups = [c / t for c, t in zip(lat_c, lat_t)]

    subtitle = f"({prefix.upper()} benchmark)"

    print(f"\nGenerating plots for {prefix} …")
    os.makedirs(out_dir, exist_ok=True)

    bar_chart(labels, lat_c, lat_t,
              ylabel="Average Latency (ms)",
              title="GEMM Latency: CUDA Core vs Tensor Core",
              subtitle=subtitle,
              filename=f"{prefix}_latency.png",
              lower_is_better=True,
              out_dir=out_dir)

    bar_chart(labels, tflop_c, tflop_t,
              ylabel="Throughput (TFLOPS)",
              title="GEMM Throughput: CUDA Core vs Tensor Core",
              subtitle=subtitle,
              filename=f"{prefix}_throughput.png",
              lower_is_better=False,
              out_dir=out_dir)

    speedup_chart(labels, speedups,
                  title="Tensor Core Speedup over CUDA Core",
                  subtitle=subtitle,
                  filename=f"{prefix}_speedup.png",
                  out_dir=out_dir)

    # ── combined 2-panel figure ────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    x     = list(range(len(labels)))
    width = 0.35

    # panel 1 — latency
    ax1.bar([i - width/2 for i in x], lat_c,   width, label="CUDA Core",   color=COLOR_CUDA,   alpha=ALPHA)
    ax1.bar([i + width/2 for i in x], lat_t,   width, label="Tensor Core", color=COLOR_TENSOR, alpha=ALPHA)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Avg Latency (ms)"); ax1.set_title("Latency (↓ lower is better)")
    ax1.legend(fontsize=8); ax1.grid(axis="y", alpha=0.35); ax1.set_axisbelow(True)

    # panel 2 — throughput
    ax2.bar([i - width/2 for i in x], tflop_c, width, label="CUDA Core",   color=COLOR_CUDA,   alpha=ALPHA)
    ax2.bar([i + width/2 for i in x], tflop_t, width, label="Tensor Core", color=COLOR_TENSOR, alpha=ALPHA)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Throughput (TFLOPS)"); ax2.set_title("Throughput (↑ higher is better)")
    ax2.legend(fontsize=8); ax2.grid(axis="y", alpha=0.35); ax2.set_axisbelow(True)

    fig.suptitle(f"CUDA Core vs Tensor Core GEMM Benchmark\n{subtitle}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    combined_path = os.path.join(out_dir, f"{prefix}_combined.png")
    plt.savefig(combined_path, dpi=150)
    plt.close()
    print(f"  ✓ Saved: {combined_path}")


if __name__ == "__main__":
    results_dir = "../results"
    os.makedirs(results_dir, exist_ok=True)

    pytorch_csv = os.path.join(results_dir, "pytorch_results.csv")
    cublas_csv  = os.path.join(results_dir, "cublas_results.csv")

    if os.path.exists(pytorch_csv):
        plot_from_csv(pytorch_csv, out_dir=results_dir, prefix="pytorch")
    else:
        print(f"[SKIP] {pytorch_csv} not found — run benchmark.py first")

    if os.path.exists(cublas_csv):
        plot_from_csv(cublas_csv, out_dir=results_dir, prefix="cublas")
    else:
        print(f"[SKIP] {cublas_csv} not found — run the cuBLAS benchmark first")
