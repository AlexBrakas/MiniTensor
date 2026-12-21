// bench_matmul.cpp : measures matmul throughput (GFLOP/s) for the baseline and optimized kernels.

#include "Tensor.h"
#include "TensorBaseline.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include <omp.h>

// Shared input generator so both kernels multiply identical data.
/**
 * @brief Fills a 2D tensor with deterministic, varied values.
 * @param rows Number of rows.
 * @param cols Number of columns.
 * @param seed Offset that makes different matrices differ.
 * @return A rows x cols tensor of type T (Tensor or baseline::Tensor).
 */
template <typename T>
T make_matrix(int rows, int cols, int seed) {
    T t({ rows, cols });
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            t(i, j) = static_cast<float>(((i * 31 + j * 17 + seed * 7) % 23) - 11) * 0.25f;
    return t;
}

// Timing harness: warm up once, then keep the fastest of several runs.
/**
 * @brief Times a callable and returns the fastest run in seconds.
 * @param fn The work to time.
 * @param repeats Number of timed runs after one untimed warm-up.
 * @return Fastest observed run time in seconds.
 */
template <typename Fn>
double best_time_seconds(Fn fn, int repeats) {
    fn(); // warm-up: caches, page faults and thread pool start-up
    double best = 1e30;
    for (int r = 0; r < repeats; ++r) {
        const auto start = std::chrono::steady_clock::now();
        fn();
        const auto stop = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double>(stop - start).count());
    }
    return best;
}

// Converts a run time into throughput for an N x N x N multiply.
/**
 * @brief Computes GFLOP/s for a square matrix multiply.
 * @param n Matrix dimension.
 * @param seconds Run time in seconds.
 * @return Billions of floating-point operations per second (2 * n^3 operations).
 */
double gflops(int n, double seconds) {
    const double ops = 2.0 * static_cast<double>(n) * n * n; // one multiply + one add per inner step
    return ops / seconds / 1e9;
}

// Sanity check so a fast but wrong kernel is never reported.
/**
 * @brief Checks that two result buffers agree within a relative tolerance.
 * @return True if every element matches.
 */
bool results_match(const std::vector<float>& expected, const std::vector<float>& actual) {
    if (expected.size() != actual.size()) return false;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const float e = expected[i];
        if (std::fabs(e - actual[i]) > 1e-3f * std::max(1.0f, std::fabs(e))) return false;
    }
    return true;
}

int main() {
#if defined(MINITENSOR_AVX512_BUILD)
    const char* build = "tiled + AVX-512";
#else
    const char* build = "tiled scalar";
#endif
    std::printf("Optimized kernel build: %s, OpenMP threads: %d\n\n", build, omp_get_max_threads());
    std::printf("%6s  %-10s  %12s  %10s  %8s\n", "N", "kernel", "best (ms)", "GFLOP/s", "speedup");

    const int sizes[] = { 256, 512, 1024 };
    for (int n : sizes) {
        const Tensor a = make_matrix<Tensor>(n, n, 1);
        const Tensor b = make_matrix<Tensor>(n, n, 2);
        const baseline::Tensor ba = make_matrix<baseline::Tensor>(n, n, 1);
        const baseline::Tensor bb = make_matrix<baseline::Tensor>(n, n, 2);

        const int base_repeats = (n >= 1024) ? 2 : 5; // naive kernel is slow at large N

        if (!results_match(baseline::Tensor::matmul(ba, bb).getData(), Tensor::matmul(a, b).getData())) {
            std::printf("%6d  result mismatch, skipping\n", n);
            continue;
        }

        const double t_base = best_time_seconds([&] { baseline::Tensor::matmul(ba, bb); }, base_repeats);
        const double t_opt = best_time_seconds([&] { Tensor::matmul(a, b); }, 10);

        std::printf("%6d  %-10s  %12.2f  %10.2f  %8s\n", n, "baseline", t_base * 1e3, gflops(n, t_base), "1.00x");
        std::printf("%6d  %-10s  %12.2f  %10.2f  %7.2fx\n", n, "optimized", t_opt * 1e3, gflops(n, t_opt), t_base / t_opt);
    }
    return 0;
}