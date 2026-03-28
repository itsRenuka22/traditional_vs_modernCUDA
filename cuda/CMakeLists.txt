cmake_minimum_required(VERSION 3.20)
project(TensorCoreBenchmark LANGUAGES CXX CUDA)

# ── CUDA settings ─────────────────────────────────────────────────────────────
# Set the GPU architecture.  Common values:
#   sm_70  — Volta  (V100)
#   sm_75  — Turing (T4, RTX 2080)
#   sm_80  — Ampere (A100, RTX 3090)   ← TF32 Tensor Cores start here
#   sm_86  — Ampere (RTX 3080, 3090)
#   sm_89  — Ada Lovelace (RTX 4090)
#   sm_90  — Hopper (H100)
#
# You can also pass -DCMAKE_CUDA_ARCHITECTURES=80 on the cmake command line.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)   # default: Ampere
endif()

set(CMAKE_CXX_STANDARD  17)
set(CMAKE_CUDA_STANDARD 17)

# ── find cuBLAS (bundled with the CUDA toolkit) ───────────────────────────────
find_package(CUDAToolkit REQUIRED)

# ── build executable ──────────────────────────────────────────────────────────
add_executable(benchmark_cublas benchmark.cu)

target_compile_options(benchmark_cublas PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -O3
        --use_fast_math
        -Xcompiler -O3
    >
)

target_link_libraries(benchmark_cublas PRIVATE
    CUDA::cublas
    CUDA::cudart
)

# ── install target (optional) ─────────────────────────────────────────────────
install(TARGETS benchmark_cublas DESTINATION bin)
