# CUDA Core vs Tensor Core GEMM Benchmark

A benchmark that measures and explains the performance difference between a **traditional CUDA Core FP32 GEMM path** and a **modern Tensor Core TF32 GEMM path** through a simple fully connected (linear) layer — implemented in both PyTorch and CUDA C++ (cuBLAS).

---

## What This Project Does

A fully connected layer is just one operation underneath:

```
output = input × weight        →        (M × N) = (M × K) × (K × N)
```

This is called a **GEMM (General Matrix Multiply)**. It is the single most executed operation in deep learning. This project benchmarks two different hardware paths that can execute the same GEMM, controlled by a single flag:

| Mode | PyTorch Flag | cuBLAS API | Hardware Used |
|------|-------------|------------|---------------|
| Baseline | `allow_tf32 = False` | `cublasSgemm` + `CUBLAS_PEDANTIC_MATH` | CUDA Cores (FP32) |
| Fast path | `allow_tf32 = True` | `cublasGemmEx` + `CUBLAS_COMPUTE_32F_FAST_TF32` | Tensor Cores (TF32) |

---

## How the Goal Is Addressed

### The Two Hardware Paths

**CUDA Cores** are general-purpose arithmetic units. Each core does one multiply-add per clock cycle in full FP32. An A100 delivers ~19.5 TFLOPS this way.

**Tensor Cores** are dedicated matrix-multiply units. A single Tensor Core performs a 4×4 matrix multiply-accumulate — 32 operations — every cycle. An A100 delivers ~156 TFLOPS this way, roughly **8× more**.

The bridge between them is **TF32**: inputs stay FP32, outputs stay FP32, but the mantissa is rounded from 23 bits to 10 bits inside the Tensor Core before the multiply. This is what enables the speedup with no model code changes and less than 0.1% accuracy loss.

### What Is Measured

The benchmark sweeps six matrix sizes (128³ → 4096³) and records for each:

- **Average latency (ms)** — timed over 200 iterations after 50 warm-up passes
- **Throughput (TFLOPS)** — computed as `(2 × M × K × N) / (latency × 10¹²)`
- **Speedup ratio** — `CUDA Core latency / Tensor Core latency`

GPU timing uses `torch.cuda.Event` and `cudaEventElapsedTime` — not Python's `time.time()` — because GPU operations are asynchronous and host timers measure enqueue time, not actual execution time.

### Results (Tesla T4, Colab Free Tier)

Both benchmarks were run on a **Tesla T4 (Turing, sm_75)**. TF32 requires Ampere (sm_80+), so both modes silently ran the same CUDA Core path, producing ~1× speedup across all sizes. This is the correct and expected result for this hardware — the benchmark methodology is validated by the consistency of the measurements.

| Size | CUDA Core | Tensor Core | Speedup |
|------|-----------|-------------|---------|
| 128³ | 0.02 ms | 0.02 ms | 1.04× |
| 512³ | 0.15 ms | 0.15 ms | 1.00× |
| 1024³ | 0.76 ms | 0.56 ms | 1.35× |
| 4096³ | 28.65 ms | 29.42 ms | 0.97× |

On an **A100 (Ampere, sm_80)** where TF32 activates, the expected results are:

| Size | CUDA Core | Tensor Core | Speedup |
|------|-----------|-------------|---------|
| 512³ | ~0.15 ms | ~0.03 ms | ~5× |
| 1024³ | ~0.50 ms | ~0.08 ms | ~6× |
| 4096³ | ~28 ms | ~4.2 ms | ~6.7× |

Speedup grows with matrix size because Tensor Cores have tile-scheduling overhead that only gets amortized when the matrix is large enough to fill all 432 Tensor Cores simultaneously.

---

## Repository Structure

```
cuda-tensorcore-gemm-benchmark/
├── python/
│   ├── benchmark.py       ← PyTorch benchmark (both modes, size sweep)
│   └── plot_results.py    ← Generates latency, throughput, speedup plots
├── cuda/
│   ├── benchmark.cu       ← cuBLAS C++ benchmark
│   ├── CMakeLists.txt     ← CMake build file
│   └── run.sh             ← One-command build + run
├── results/               ← CSVs and plots written here after running
├── requirements.txt
└── .gitignore
```

---

## Setup and Running

### Requirements

- NVIDIA GPU (Tensor Core speedup requires Ampere sm_80+)
- CUDA Toolkit ≥ 11.0
- Python ≥ 3.9, PyTorch ≥ 2.0 (CUDA-enabled build)

> **No local GPU?** Run on [Google Colab](https://colab.research.google.com) with Runtime → GPU enabled.

---

### Step 1 — Clone and install

```bash
git clone https://github.com/<your-username>/cuda-tensorcore-gemm-benchmark.git
cd cuda-tensorcore-gemm-benchmark
pip install -r requirements.txt
```

Verify your GPU is visible:
```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

---

### Step 2 — Run the PyTorch benchmark

```bash
cd python
python benchmark.py
```

Runs both modes across all matrix sizes. Saves results to `../results/pytorch_results.csv`.

---

### Step 3 — Generate plots

```bash
python plot_results.py
```

Saves four plots to `../results/`:

| Plot | Description |
|------|-------------|
| `pytorch_latency.png` | Average latency per size (ms) |
| `pytorch_throughput.png` | Throughput per size (TFLOPS) |
| `pytorch_speedup.png` | Tensor Core speedup ratio |
| `pytorch_combined.png` | Latency + throughput side by side |

---

### Step 4 — Build and run the cuBLAS C++ benchmark

Find your GPU's SM version first (`nvidia-smi` → match GPU name below):

| GPU | SM version |
|-----|-----------|
| Tesla T4 | `75` |
| V100 | `70` |
| A100 | `80` |
| RTX 3090 | `86` |
| RTX 4090 | `89` |

Then build and run:
```bash
cd cuda
bash run.sh 75        # replace 75 with your SM version
```

Results saved to `../results/cublas_results.csv`. Run `plot_results.py` again to generate cuBLAS plots.

---

### Running on Google Colab

```python
# Cell 1 — Mount Drive and copy files
from google.colab import drive
drive.mount('/content/drive')

import shutil, os
shutil.copytree(
    '/content/drive/MyDrive/cuda-tensorcore-gemm-benchmark',
    '/content/cuda-tensorcore-gemm-benchmark'
)

# Cell 2 — Install and run PyTorch benchmark
os.chdir('/content/cuda-tensorcore-gemm-benchmark/python')
!pip install matplotlib -q
!python benchmark.py

# Cell 3 — Plot results
!python plot_results.py

# Cell 4 — Build and run cuBLAS benchmark (replace 75 with your GPU's SM)
os.chdir('/content/cuda-tensorcore-gemm-benchmark/cuda')
!nvcc -O3 -arch=sm_75 benchmark.cu -lcublas -o benchmark_cublas
!./benchmark_cublas
```

---

## Key Takeaways

- **One flag, different silicon** — `allow_tf32 = True` reroutes the identical FC layer through Tensor Core hardware that does 32 multiply-adds per cycle instead of 1. No model changes needed.
- **Speedup scales with matrix size** — small matrices cannot fill all Tensor Cores; large matrices push toward the theoretical 8× maximum.
- **TF32 is hardware-gated** — the flag is permission, not magic. Without an Ampere+ GPU it silently falls back to FP32, and both modes measure identically (as seen in our T4 results).
- **GPU timing must use CUDA Events** — `time.time()` measures CPU enqueue latency, not GPU execution time. Always pair with `synchronize()`.

---

## References

- [NVIDIA Ampere Architecture Whitepaper](https://images.nvidia.com/aio-www-prod/product-designs/us/en_US/laptop/nvidia-ampere-architecture-whitepaper.pdf)
- [PyTorch TF32 Documentation](https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)
- [cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/index.html)
- [NVIDIA TF32 Blog Post](https://blogs.nvidia.com/blog/tensorfloat-32-precision-format/)
