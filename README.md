# MiniTensor

[![C++ CI Build and Test](https://github.com/AlexBrakas/MiniTensor/actions/workflows/build-and-test.yml/badge.svg)](https://github.com/AlexBrakas/MiniTensor/actions/workflows/build-and-test.yml)

A dependency-free C++20 tensor library built from scratch, focused on how tensor operations map onto real hardware: memory layout, cache behaviour and SIMD. The long-term goal is a small neural-network library; the current work is the high-performance foundation underneath it.

## Status

**Implemented:** an N-dimensional `Tensor` core and a tiled, OpenMP-parallel AVX-512 FP32 matrix multiply with a register-blocked 4×32 micro-kernel, verified against a baseline implementation with unit tests and CI.

**Results** (AMD Ryzen 9 9900X, Zen 5, FP32, median of 7 runs): 1.31 TFLOPS on 12 cores, 160 GFLOPS on one core.

**Next:** packed panels to fix slowdowns at power-of-two sizes, then fused kernels and a graph IR.

Design research and paper notes are kept in the [Research Log](./docs/learning_process.md).

## Benchmark results

AMD Ryzen 9 9900X (Zen 5), FP32, square matrices, median GFLOPS.
12-core runs use 24 threads (SMT on), unpinned.

| Size  | 1 core | 12 cores |
|------:|-------:|---------:|
| 1000  | 139    | 494      |
| 1024  | 87     | 435      |
| 2000  | 132    | 795      |
| 2048  | 88     | 809      |
| 3000  | 144    | 1,251    |
| 4000  | 145    | 1,045    |
| 4096  | 90     | 827      |
| 5000  | 158    | 1,227    |
| 6000  | 139    | 1,277    |
| 8000  | 144    | 1,294    |
| 10000 | 137    | 1,262    |

Measured FMA ceiling: 358 GFLOPS on one core, about 4,000 on all 12.
Medians of 7 runs (3 for single-core runs at 8000 and above).
Power-of-two sizes run about a third slower on one core at large sizes.
Raw data: `bench/bench_sweep.csv`.

## Approach

Each component goes through four stages:

1. **Baseline:** implement the straightforward version in plain C++ and test it.
2. **Research:** identify the bottleneck and study established optimizations (tiling, packing, SIMD), drawing on work such as GotoBLAS, BLIS and TVM.
3. **Implementation:** rewrite the hot kernels with cache-aware layouts and intrinsics (AVX-512).
4. **Benchmarking:** measure each step against the baseline and record what changed and why.

## Features

* **N-dimensional tensor:** templated `Tensor` class.
    * Construct from a shape or from nested `std::vector` data.
    * `tensor(i, j, k)` element access for any number of dimensions.
    * Element-wise operators (`+`, `-`, `*`, `/`) for tensor–tensor and tensor–scalar operations.
* **Matrix multiply:** tiled AVX-512 GEMM with masked edge handling and OpenMP threading, plus a scalar fallback; verified against a naive baseline.
* **Build:** CMake with presets.
* **Tests:** unit tests for the tensor module, run with CTest.
* **CI:** build and test on every push with GitHub Actions.

## Roadmap

* **Optimized GEMM:** cache tiling, operand packing, AVX-512 FMA micro-kernels, zero padding for power-of-two shapes, and multi-threading.
* **Benchmarks:** GFLOP/s and percentage of theoretical peak for each kernel version.
* **Neural-network layers:** layers, loss functions and optimizers built on the optimized tensor core.
* **RISC-V Vector (exploratory):** following the schedule/compute separation from TVM (Chen et al., 2018), a vector-length-agnostic RVV back-end for the core kernels.

## Getting Started

### Prerequisites

* A C++20 compiler (GCC, Clang or MSVC)
* [CMake](https://cmake.org/download/) (see `CMakeLists.txt` for the minimum version)

### Build and test

```bash
# 1. Clone the repository
git clone https://github.com/AlexBrakas/MiniTensor.git
cd MiniTensor

# 2. Configure
cmake -S . -B build

# 3. Build
cmake --build build

# 4. Run the tests
ctest --test-dir build
```

## License

MIT
