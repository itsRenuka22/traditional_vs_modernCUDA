#!/usr/bin/env bash
# run.sh — build and run the cuBLAS benchmark
# Usage:  bash run.sh [sm_arch]
#   sm_arch defaults to 80 (Ampere).  Pass 86, 89, 90 etc. for other GPUs.

set -euo pipefail

ARCH=${1:-80}
BUILD_DIR="build"
RESULTS_DIR="../results"

echo "============================================================"
echo "  Building cuBLAS benchmark for sm_${ARCH}"
echo "============================================================"

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="${ARCH}"

cmake --build . --parallel "$(nproc)"

echo ""
echo "============================================================"
echo "  Running benchmark …"
echo "============================================================"
mkdir -p "../../results"

./benchmark_cublas

echo ""
echo "Done!  CSV → ${RESULTS_DIR}/cublas_results.csv"
echo "Run  python3 ../../python/plot_results.py  to generate plots."
