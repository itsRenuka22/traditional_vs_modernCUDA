"""
benchmark.py
============
Compares CUDA Core (TF32 disabled) vs Tensor Core (TF32 enabled) GEMM
through a simple single-layer fully-connected (linear) model.

Key idea
--------
A fully connected layer is just a matrix multiplication:
    output = input @ weight.T   =>   (M x N) = (M x K) @ (K x N)

On Ampere+ GPUs (A100, RTX 3090, etc.) PyTorch can route this through
Tensor Cores by enabling TF32 (TensorFloat-32).

TF32 keeps FP32 range but rounds the mantissa to 10 bits before the
multiply-accumulate inside the Tensor Core.  The accumulation is still
done in FP32, so outputs look almost identical to pure FP32 but run
much faster.

Controls
--------
  torch.backends.cuda.matmul.allow_tf32 = False  -> CUDA Core path (baseline)
  torch.backends.cuda.matmul.allow_tf32 = True   -> Tensor Core path
"""

import csv
import os
import time

import torch
import torch.nn as nn

# ── helpers ──────────────────────────────────────────────────────────────────

def set_mode(use_tensor_cores: bool):
    """Toggle TF32 on or off globally."""
    torch.backends.cuda.matmul.allow_tf32 = use_tensor_cores
    torch.backends.cudnn.allow_tf32        = use_tensor_cores


def tflops_for_gemm(M: int, K: int, N: int, latency_ms: float) -> float:
    """
    A matrix multiply C = A @ B where A is (M x K) and B is (K x N)
    performs  2 * M * K * N  floating-point operations
    (one multiply + one add per element of K, for every (M, N) output cell).

    Throughput in TFLOPS = total_ops / (time_in_seconds * 1e12)
    """
    flops = 2.0 * M * K * N
    return flops / (latency_ms * 1e-3) / 1e12


def gpu_available() -> bool:
    return torch.cuda.is_available()


# ── benchmark core ────────────────────────────────────────────────────────────

def benchmark_fc(
    batch_size: int,
    in_features: int,
    out_features: int,
    use_tensor_cores: bool,
    warmup_iters: int = 50,
    bench_iters: int  = 200,
    device: str       = "cuda",
) -> dict:
    """
    Run a single-layer FC forward pass and return timing statistics.

    Parameters
    ----------
    batch_size    : M   – number of samples in one batch
    in_features   : K   – input width  (weight matrix columns)
    out_features  : N   – output width (weight matrix rows)
    use_tensor_cores : enable TF32 Tensor Core path when True
    warmup_iters  : GPU warm-up passes (not timed)
    bench_iters   : timed passes

    Returns
    -------
    dict with keys: mode, M, K, N, avg_latency_ms, throughput_tflops
    """

    set_mode(use_tensor_cores)
    mode_label = "TensorCore (TF32)" if use_tensor_cores else "CUDACore  (FP32)"

    # Build a simple linear layer (no bias to keep it a pure GEMM)
    layer = nn.Linear(in_features, out_features, bias=False, dtype=torch.float32)
    layer = layer.to(device)
    layer.eval()

    # Random FP32 input
    x = torch.randn(batch_size, in_features, dtype=torch.float32, device=device)

    # ── warm-up (very important!) ────────────────────────────────────────────
    # Without warm-up the first few calls are slower due to driver / CUDA
    # context initialization, JIT compilation, and cache effects.
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = layer(x)
    torch.cuda.synchronize()   # wait for all warm-up work to finish

    # ── timed benchmark ──────────────────────────────────────────────────────
    # torch.cuda.Event gives sub-microsecond GPU-side timing.
    # Never use Python time.time() for GPU kernels — it measures host time
    # and is inaccurate because GPU ops are asynchronous.
    start_event = torch.cuda.Event(enable_timing=True)
    end_event   = torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        start_event.record()
        for _ in range(bench_iters):
            out = layer(x)
        end_event.record()

    # synchronize = block the CPU until the GPU finishes ALL recorded work
    torch.cuda.synchronize()

    total_ms    = start_event.elapsed_time(end_event)   # in milliseconds
    avg_ms      = total_ms / bench_iters
    throughput  = tflops_for_gemm(batch_size, in_features, out_features, avg_ms)

    print(
        f"  [{mode_label}] "
        f"M={batch_size:5d} K={in_features:5d} N={out_features:5d} | "
        f"avg latency = {avg_ms:.4f} ms | "
        f"throughput  = {throughput:.3f} TFLOPS"
    )

    return {
        "mode"               : mode_label,
        "use_tensor_cores"   : use_tensor_cores,
        "M"                  : batch_size,
        "K"                  : in_features,
        "N"                  : out_features,
        "avg_latency_ms"     : avg_ms,
        "throughput_tflops"  : throughput,
    }


# ── sweep ─────────────────────────────────────────────────────────────────────

def run_sweep(
    sizes        : list[tuple[int, int, int]],
    warmup_iters : int = 50,
    bench_iters  : int = 200,
    output_csv   : str = "../results/pytorch_results.csv",
):
    """
    Sweep over (batch_size, in_features, out_features) tuples,
    run both modes, and save results to CSV.
    """
    if not gpu_available():
        raise RuntimeError("No CUDA GPU detected. This benchmark requires a GPU.")

    device_name = torch.cuda.get_device_name(0)
    print(f"\n{'='*70}")
    print(f"  PyTorch GEMM Benchmark — CUDA Core vs Tensor Core")
    print(f"  Device : {device_name}")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA   : {torch.version.cuda}")
    print(f"{'='*70}\n")

    all_results = []

    for (M, K, N) in sizes:
        print(f"\n── Size (M={M}, K={K}, N={N}) ──")
        for use_tc in [False, True]:
            result = benchmark_fc(
                batch_size       = M,
                in_features      = K,
                out_features     = N,
                use_tensor_cores = use_tc,
                warmup_iters     = warmup_iters,
                bench_iters      = bench_iters,
            )
            all_results.append(result)

    # Save CSV
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    fieldnames = list(all_results[0].keys())
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\n✓ Results saved to: {output_csv}")
    return all_results


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── size sweep ─────────────────────────────────────────────────────────
    # Each tuple is (batch_size M, in_features K, out_features N).
    # We use square-ish matrices to stress both CUDA and Tensor Cores evenly.
    # Tensor Cores work best when M, N, K are multiples of 8 (ideally 16/32).
    # Small sizes (128) may show less speedup because the kernel launch
    # overhead and memory-bandwidth dominate over arithmetic.
    SIZES = [
        # (  M,    K,    N  )
        (  128,  128,  128 ),
        (  256,  256,  256 ),
        (  512,  512,  512 ),
        ( 1024, 1024, 1024 ),
        ( 2048, 2048, 2048 ),
        ( 4096, 4096, 4096 ),
    ]

    results = run_sweep(
        sizes        = SIZES,
        warmup_iters = 50,
        bench_iters  = 200,
        output_csv   = "../results/pytorch_results.csv",
    )
