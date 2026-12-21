// bench_sweep.cpp : sweeps matmul sizes and thread counts, writes GFLOP/s to CSV for plotting.
//
// Answers "how does the optimized kernel scale with size and core count?":
//   - square sizes from tiny to ~10000, including awkward (non power of 2) sizes
//   - optional non-square shapes written as MxKxN (A is MxK, B is KxN)
//   - each size is run at every requested thread count (e.g. 1, 6, 12)
//   - the naive O(N^3) baseline only runs up to --naive-max; above that,
//     correctness is checked by recomputing a random sample of C elements in double precision
//
// Usage examples (run from the build folder):
//   BenchSweep                                   default sweep, threads = 1 and all
//   BenchSweep --threads 1,6,12 --pin            1 core, one CCD, both CCDs (pinned)
//   BenchSweep --sizes 1024,1023,1025 --reps 9   just a few sizes
//   BenchSweep --max-size 4000 --csv quick.csv   skip the slow 6000+ sizes
//   BenchSweep --quick                           tiny sweep, for checking the build
//   BenchSweep --fma-only --threads 1,6,12,24    just the FMA peak measurement
//
// Before the sweep, an FMA microbenchmark measures the real FP32 peak at every thread count
// (rows with kernel = fma_peak). If built with MINITENSOR_BENCH_OPENBLAS, OpenBLAS sgemm is
// timed at every size and thread count as a reference (kernel = openblas).

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS // plain fopen is fine here; silences MSVC warning C4996
#endif

#include "Tensor.h"
#include "TensorBaseline.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <vector>
#include <omp.h>
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(MINITENSOR_HAVE_OPENBLAS)
#include <cblas.h> // OpenBLAS's cblas.h also declares openblas_set_num_threads / openblas_get_config
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#if defined(_MSC_VER)
#pragma comment(lib, "pdh.lib") // MSVC links the Performance Data Helper library automatically
#endif
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

// One problem shape: C (m x n) = A (m x k) * B (k x n).
struct Shape {
    int m, k, n;
};

// Settings parsed from the command line.
struct Options {
    std::vector<Shape> shapes;
    std::vector<int> threads;
    int naive_max = 1024;   // largest size (max of m, k, n) the naive kernel runs at
    int max_size = 1 << 30; // drop shapes bigger than this
    int reps = 7;           // timed runs per point (fewer at large sizes, see min_seconds)
    int warmup = 1;         // untimed runs before timing
    double max_seconds = 20.0; // per point time budget: stop adding reps once this is used up (min 3 reps)
    int samples = 256;      // elements recomputed for the spot check
    bool pin = false;       // pin OpenMP thread t to one physical core
    bool fma_peak = true;   // measure the FMA peak first
    bool fma_only = false;  // ... and stop after it
    bool openblas = true;   // time OpenBLAS too (when built with it)
    int cpu_stride = 0;     // logical CPU step between pinned threads (0 = OS default)
    std::string csv = "bench_sweep.csv";
};

// Default sweep: powers of 2 next to their awkward neighbours, plus round numbers and large sizes.
std::vector<Shape> default_shapes() {
    const int sizes[] = {
        64, 127, 128, 129, 255, 256, 257, 500, 511, 512, 513, 768, 1000, 1023, 1024, 1025,
        1500, 2000, 2047, 2048, 2049, 3000, 4000, 4096, 5000, 6000, 8000, 8192, 10000,
    };
    std::vector<Shape> out;
    for (int s : sizes) out.push_back({ s, s, s });
    return out;
}

// Splits "a,b,c" into tokens.
std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= s.size()) {
        const std::size_t end = s.find(sep, start);
        const std::string tok = s.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!tok.empty()) out.push_back(tok);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return out;
}

// Parses "1024" (square) or "1024x512x2048" (m x k x n).
Shape parse_shape(const std::string& tok) {
    const std::vector<std::string> parts = split(tok, 'x');
    if (parts.size() == 1) {
        const int s = std::atoi(parts[0].c_str());
        return { s, s, s };
    }
    if (parts.size() == 3) return { std::atoi(parts[0].c_str()), std::atoi(parts[1].c_str()), std::atoi(parts[2].c_str()) };
    std::fprintf(stderr, "bad size '%s' (use N or MxKxN)\n", tok.c_str());
    std::exit(1);
}

void print_usage() {
    std::printf(
        "Options:\n"
        "  --sizes LIST      comma list of N or MxKxN (default: built-in sweep up to 10000)\n"
        "  --threads LIST    comma list of thread counts, 'max' = all (default: 1,max)\n"
        "  --max-size N      skip shapes with any dimension above N\n"
        "  --naive-max N     run the naive baseline only up to N (default 1024)\n"
        "  --reps N          timed runs per point (default 7)\n"
        "  --warmup N        untimed runs per point (default 1)\n"
        "  --max-seconds S   time budget per point; reps stop early once used (min 3 reps, default 20)\n"
        "  --samples N       elements checked at sizes without the naive kernel (default 256)\n"
        "  --pin             pin OpenMP thread t to one physical core (cores 0-5 = first CCD on a 9900X)\n"
        "  --cpu-stride N    logical CPU step between pinned threads (default 2 on Windows, 1 on Linux)\n"
        "  --csv FILE        output file (default bench_sweep.csv)\n"
        "  --quick           small sweep for checking the build\n"
        "  --no-fma-peak     skip the FMA peak measurement\n"
        "  --fma-only        only measure the FMA peak\n"
        "  --no-openblas     skip OpenBLAS even if built with it\n");
}

Options parse_args(int argc, char** argv) {
    Options o;
    std::string threads_arg = "1,max";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(1); }
            return argv[++i];
            };
        if (a == "--sizes") { for (const auto& t : split(next(), ',')) o.shapes.push_back(parse_shape(t)); }
        else if (a == "--threads") threads_arg = next();
        else if (a == "--max-size") o.max_size = std::atoi(next().c_str());
        else if (a == "--naive-max") o.naive_max = std::atoi(next().c_str());
        else if (a == "--reps") o.reps = std::max(1, std::atoi(next().c_str()));
        else if (a == "--warmup") o.warmup = std::max(0, std::atoi(next().c_str()));
        else if (a == "--max-seconds") o.max_seconds = std::atof(next().c_str());
        else if (a == "--samples") o.samples = std::max(1, std::atoi(next().c_str()));
        else if (a == "--pin") o.pin = true;
        else if (a == "--cpu-stride") o.cpu_stride = std::atoi(next().c_str());
        else if (a == "--csv") o.csv = next();
        else if (a == "--quick") { for (int s : { 64, 127, 256, 257, 500, 1000 }) o.shapes.push_back({ s, s, s }); o.reps = 3; }
        else if (a == "--no-fma-peak") o.fma_peak = false;
        else if (a == "--fma-only") o.fma_only = true;
        else if (a == "--no-openblas") o.openblas = false;
        else if (a == "--help" || a == "-h") { print_usage(); std::exit(0); }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); print_usage(); std::exit(1); }
    }
    if (o.shapes.empty()) o.shapes = default_shapes();
    const int max_threads = omp_get_max_threads();
    for (const auto& t : split(threads_arg, ',')) o.threads.push_back(t == "max" ? max_threads : std::max(1, std::atoi(t.c_str())));
    if (o.cpu_stride <= 0) {
#if defined(_WIN32)
        o.cpu_stride = 2; // Windows numbers SMT siblings next to each other: 0,1 = core 0
#else
        o.cpu_stride = 1; // Linux numbers SMT siblings N apart: 0..11 are 12 distinct cores on a 9900X
#endif
    }
    return o;
}

// Pins the calling thread to one logical CPU. Returns false if unsupported or refused.
bool pin_this_thread(int cpu) {
#if defined(_WIN32)
    return SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << cpu) != 0;
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
#else
    (void)cpu;
    return false;
#endif
}

// Pins each thread of the OpenMP team to its own core. The runtime reuses the same
// worker threads for the next parallel region of the same size, so the pinning carries
// into Tensor::matmul. Called before every run so it survives team changes.
// Once every physical core is used, wraps onto the SMT siblings (e.g. 24 threads on a 9900X).
bool pin_team(int threads, int stride) {
    // Read once: omp_get_num_procs() can shrink to 1 after the main thread itself is pinned.
    static const int ncpu = omp_get_num_procs();
    int ok = 1;
#pragma omp parallel num_threads(threads) reduction(&& : ok)
    {
        const int slot = omp_get_thread_num() * stride;
        const int cpu = (slot % ncpu + slot / ncpu) % ncpu;
        ok = pin_this_thread(cpu) ? 1 : 0;
    }
    return ok != 0;
}

// Effective core clock while the timed runs execute.
// Windows: the "% Processor Performance" x "Processor Frequency" performance counters, the same
// source Task Manager's "Speed" uses. They come from the CPU's actual/reference cycle counters
// (APERF/MPERF), averaged between start() and stop(), so they show the real clock under the
// AVX-512 load, not the 4.4 GHz "base speed" label. Each logical processor is read separately and
// the `threads` busiest ones are reported (so idle cores don't drag down a 1-thread run).
// Linux: scaling_cur_freq of each CPU, read once at stop() (a snapshot, less exact).
// Returns ghz_avg = ghz_min = 0 when not available (very short runs, counters disabled).
struct ClockReading {
    double ghz_avg = 0, ghz_min = 0;
};

class ClockMonitor {
public:
#if defined(_WIN32)
    ClockMonitor() {
        if (PdhOpenQueryW(nullptr, 0, &query_) != ERROR_SUCCESS) { query_ = nullptr; return; }
        if (PdhAddEnglishCounterW(query_, L"\\Processor Information(*)\\% Processor Performance", 0, &perf_) != ERROR_SUCCESS ||
            PdhAddEnglishCounterW(query_, L"\\Processor Information(*)\\Processor Frequency", 0, &freq_) != ERROR_SUCCESS) {
            PdhCloseQuery(query_);
            query_ = nullptr;
        }
    }
    ~ClockMonitor() { if (query_) PdhCloseQuery(query_); }
    void start() {
        if (query_) PdhCollectQueryData(query_);
        start_ = std::chrono::steady_clock::now();
    }
    ClockReading stop(int threads) {
        ClockReading r;
        // Counters refresh at a coarse rate; intervals under ~100 ms give noise, so skip them
        if (!query_ || seconds_since_start() < 0.1 || PdhCollectQueryData(query_) != ERROR_SUCCESS) return r;
        const std::vector<std::pair<std::wstring, double>> perf = read(perf_), freq = read(freq_);
        std::vector<double> ghz;
        for (const auto& [name, pct] : perf) {
            if (name.find(L"_Total") != std::wstring::npos) continue;
            for (const auto& [fname, mhz] : freq)
                if (fname == name) { ghz.push_back(mhz * pct / 100.0 / 1000.0); break; }
        }
        return busiest(ghz, threads);
    }

private:
    double seconds_since_start() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
    }
    static std::vector<std::pair<std::wstring, double>> read(PDH_HCOUNTER counter) {
        std::vector<std::pair<std::wstring, double>> out;
        DWORD bytes = 0, count = 0;
        if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &bytes, &count, nullptr) != PDH_MORE_DATA)
            return out;
        std::vector<unsigned char> buf(bytes);
        auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buf.data());
        if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &bytes, &count, items) != ERROR_SUCCESS)
            return out;
        for (DWORD i = 0; i < count; ++i)
            if (items[i].FmtValue.CStatus == PDH_CSTATUS_VALID_DATA || items[i].FmtValue.CStatus == PDH_CSTATUS_NEW_DATA)
                out.push_back({ items[i].szName, items[i].FmtValue.doubleValue });
        return out;
    }
    PDH_HQUERY query_ = nullptr;
    PDH_HCOUNTER perf_ = nullptr, freq_ = nullptr;
    std::chrono::steady_clock::time_point start_;
#else
    void start() {}
    ClockReading stop(int threads) {
        std::vector<double> ghz;
        for (int cpu = 0; cpu < 1024; ++cpu) {
            const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpufreq/scaling_cur_freq";
            std::FILE* f = std::fopen(path.c_str(), "r");
            if (!f) break;
            long khz = 0;
            if (std::fscanf(f, "%ld", &khz) == 1 && khz > 0) ghz.push_back(khz / 1e6);
            std::fclose(f);
        }
        return busiest(ghz, threads);
    }
#endif
    // Mean and minimum over the `threads` highest per-CPU clocks.
    static ClockReading busiest(std::vector<double> ghz, int threads) {
        ClockReading r;
        if (ghz.empty()) return r;
        std::sort(ghz.rbegin(), ghz.rend());
        const std::size_t k = std::min<std::size_t>(ghz.size(), static_cast<std::size_t>(std::max(1, threads)));
        double sum = 0;
        for (std::size_t i = 0; i < k; ++i) sum += ghz[i];
        r.ghz_avg = sum / k;
        r.ghz_min = ghz[k - 1];
        return r;
    }
};

// Seeded random inputs, uniform in [-1, 1). The same seed gives the same matrix on every run and
// every compiler: std::mt19937 is fully specified by the standard, and the float conversion is done
// by hand because std::uniform_real_distribution may differ between MSVC and GCC.
// Elements are generated in row-major order, so Tensor, baseline::Tensor and the OpenBLAS input
// (which reads the Tensor's data) all see identical values. A uses seed 1, B seed 2.
template <typename T>
T make_matrix(int rows, int cols, int seed) {
    T t({ rows, cols });
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            t(i, j) = static_cast<float>(rng() >> 8) * (2.0f / 16777216.0f) - 1.0f; // 24 random bits -> [-1, 1)
    return t;
}

// Local wall-clock time, written per CSV row so results can be lined up with a HWiNFO / sensor log.
std::string now_hms() {
    const std::time_t now = std::time(nullptr);
    char buf[16];
    std::strftime(buf, sizeof(buf), "%H:%M:%S", std::localtime(&now));
    return buf;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Result of timing one (shape, kernel, threads) point.
struct Timing {
    int reps = 0;
    double median_s = 0, min_s = 0, max_s = 0;
    ClockReading clock;
};

// Warm up, then time up to `reps` runs (at least 3, or all if reps < 3) within the time budget.
// `setup` runs before every run, outside the timer (used for thread pinning).
template <typename Fn, typename Setup>
Timing time_runs(Fn fn, const Options& o, int warmup, Setup setup, ClockMonitor* clock = nullptr, int threads = 1) {
    for (int w = 0; w < warmup; ++w) { setup(); fn(); }
    if (clock) clock->start();
    std::vector<double> t;
    const auto budget_start = std::chrono::steady_clock::now();
    const int min_reps = std::min(3, o.reps);
    for (int r = 0; r < o.reps; ++r) {
        if (r >= min_reps && seconds_since(budget_start) > o.max_seconds) break;
        setup();
        const auto start = std::chrono::steady_clock::now();
        fn();
        t.push_back(seconds_since(start));
    }
    Timing out;
    if (clock) out.clock = clock->stop(threads);
    std::sort(t.begin(), t.end());
    out.reps = static_cast<int>(t.size());
    out.min_s = t.front();
    out.max_s = t.back();
    out.median_s = (t.size() % 2) ? t[t.size() / 2] : 0.5 * (t[t.size() / 2 - 1] + t[t.size() / 2]);
    return out;
}

double gflops(const Shape& s, double seconds) {
    return 2.0 * s.m * static_cast<double>(s.k) * s.n / seconds / 1e9; // one multiply + one add per inner step
}

// Full comparison against the naive result.
bool full_match(const std::vector<float>& expected, const std::vector<float>& actual, double& worst_rel) {
    worst_rel = 0;
    if (expected.size() != actual.size()) return false;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double e = expected[i];
        worst_rel = std::max(worst_rel, std::fabs(e - actual[i]) / std::max(1.0, std::fabs(e)));
    }
    return worst_rel <= 1e-3;
}

// Recomputes `samples` random elements of C in double precision and compares.
// Always includes the four corners, where tile-edge bugs usually show up first.
bool spot_check(const Tensor& a, const Tensor& b, const std::vector<float>& C, const Shape& s, int samples, double& worst_rel) {
    const std::vector<float>& A = a.getData();
    const std::vector<float>& B = b.getData();
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> ri(0, s.m - 1), rj(0, s.n - 1);
    std::vector<std::pair<int, int>> points = { { 0, 0 }, { 0, s.n - 1 }, { s.m - 1, 0 }, { s.m - 1, s.n - 1 } };
    while (static_cast<int>(points.size()) < samples) points.push_back({ ri(rng), rj(rng) });

    worst_rel = 0;
    for (const auto& [i, j] : points) {
        double ref = 0;
        for (int k = 0; k < s.k; ++k)
            ref += static_cast<double>(A[static_cast<std::size_t>(i) * s.k + k]) * B[static_cast<std::size_t>(k) * s.n + j];
        const double got = C[static_cast<std::size_t>(i) * s.n + j];
        worst_rel = std::max(worst_rel, std::fabs(ref - got) / std::max(1.0, std::fabs(ref)));
    }
    return worst_rel <= 1e-3;
}

// ---------------------------------------------------------------------------------------------
// FMA peak microbenchmark
// Each thread runs CHAINS independent 512-bit FMA chains (acc = acc * m + c) with no loads or
// stores, so the only limit is how many FMAs the core can issue. Zen 5: 2 FMA pipes x 4-cycle
// latency = 8 FMAs in flight needed; 16 chains leaves margin and fits in the 32 zmm registers.
// FLOP per FMA instruction = 16 lanes x 2 (multiply + add).
// ---------------------------------------------------------------------------------------------
constexpr int FMA_CHAINS = 16;

bool cpu_has_avx512f() {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, 7, 0);
    if (!(r[1] & (1 << 16))) return false;          // CPUID.7.0:EBX[16] = AVX512F
    return (_xgetbv(0) & 0xE6) == 0xE6;             // OS saves zmm / opmask state
#elif defined(__GNUC__)
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}

#if defined(__GNUC__) && !defined(__AVX512F__)
__attribute__((target("avx512f")))
#endif
float fma_chains(long long iters, float seed) {
    const __m512 m = _mm512_set1_ps(0.999999f), c = _mm512_set1_ps(1e-6f);
    __m512 a0 = _mm512_set1_ps(seed), a1 = _mm512_set1_ps(seed + 1), a2 = _mm512_set1_ps(seed + 2), a3 = _mm512_set1_ps(seed + 3);
    __m512 a4 = _mm512_set1_ps(seed + 4), a5 = _mm512_set1_ps(seed + 5), a6 = _mm512_set1_ps(seed + 6), a7 = _mm512_set1_ps(seed + 7);
    __m512 a8 = _mm512_set1_ps(seed + 8), a9 = _mm512_set1_ps(seed + 9), a10 = _mm512_set1_ps(seed + 10), a11 = _mm512_set1_ps(seed + 11);
    __m512 a12 = _mm512_set1_ps(seed + 12), a13 = _mm512_set1_ps(seed + 13), a14 = _mm512_set1_ps(seed + 14), a15 = _mm512_set1_ps(seed + 15);
    for (long long i = 0; i < iters; ++i) {
        a0 = _mm512_fmadd_ps(a0, m, c); a1 = _mm512_fmadd_ps(a1, m, c); a2 = _mm512_fmadd_ps(a2, m, c); a3 = _mm512_fmadd_ps(a3, m, c);
        a4 = _mm512_fmadd_ps(a4, m, c); a5 = _mm512_fmadd_ps(a5, m, c); a6 = _mm512_fmadd_ps(a6, m, c); a7 = _mm512_fmadd_ps(a7, m, c);
        a8 = _mm512_fmadd_ps(a8, m, c); a9 = _mm512_fmadd_ps(a9, m, c); a10 = _mm512_fmadd_ps(a10, m, c); a11 = _mm512_fmadd_ps(a11, m, c);
        a12 = _mm512_fmadd_ps(a12, m, c); a13 = _mm512_fmadd_ps(a13, m, c); a14 = _mm512_fmadd_ps(a14, m, c); a15 = _mm512_fmadd_ps(a15, m, c);
    }
    // Sum everything so the compiler cannot drop any chain
    __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)), _mm512_add_ps(_mm512_add_ps(a4, a5), _mm512_add_ps(a6, a7)));
    s = _mm512_add_ps(s, _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(a8, a9), _mm512_add_ps(a10, a11)), _mm512_add_ps(_mm512_add_ps(a12, a13), _mm512_add_ps(a14, a15))));
    return _mm512_reduce_add_ps(s);
}

volatile float g_sink; // keeps results alive

// Runs the FMA chains on `threads` threads for about `seconds` each time; returns best and median.
Timing fma_peak(int threads, const Options& o, ClockMonitor& clock, double& gflops_best, double& gflops_median) {
    omp_set_num_threads(threads);
    // Calibrate iterations to ~0.5 s per run on one thread
    long long iters = 1 << 20;
    for (;;) {
        const auto t0 = std::chrono::steady_clock::now();
        g_sink = fma_chains(iters, 1.0f);
        if (seconds_since(t0) > 0.05) break;
        iters *= 2;
    }
    iters *= 10; // ~0.5 s
    const double flops_per_thread = static_cast<double>(iters) * FMA_CHAINS * 16 * 2;
    auto run = [&] {
#pragma omp parallel // team size set by omp_set_num_threads above (MSVC cannot use a captured var in num_threads)
        { g_sink = fma_chains(iters, 1.0f + omp_get_thread_num()); }
        };
    Options fo = o;
    fo.reps = 5;
    fo.max_seconds = 30;
    const Timing t = time_runs(run, fo, 1, [&] { if (o.pin) pin_team(threads, o.cpu_stride); }, &clock, threads);
    gflops_best = threads * flops_per_thread / t.min_s / 1e9;
    gflops_median = threads * flops_per_thread / t.median_s / 1e9;
    return t;
}

// ---------------------------------------------------------------------------------------------
// OpenBLAS reference: C = A * B, row-major, same data as Tensor::matmul.
// ---------------------------------------------------------------------------------------------
#if defined(MINITENSOR_HAVE_OPENBLAS)
void openblas_sgemm(const Tensor& a, const Tensor& b, std::vector<float>& c, const Shape& s) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, s.m, s.n, s.k, 1.0f,
        a.getData().data(), s.k, b.getData().data(), s.n, 0.0f, c.data(), s.n);
}
#endif

// One CSV + console row for a timed point.
void write_row(std::FILE* csv, const Shape& s, const char* label, const char* kernel, int threads, bool pinned,
    const Timing& t, double gf_median, double gf_best, const std::string& check, double err) {
    char ghz[32];
    if (t.clock.ghz_avg > 0) std::snprintf(ghz, sizeof(ghz), "%.3f,%.3f", t.clock.ghz_avg, t.clock.ghz_min);
    else std::snprintf(ghz, sizeof(ghz), ",");
    std::printf("%-17s %-9s %7d %4d %11.2f %11.2f %10.2f %9s", label, kernel, threads, t.reps,
        t.median_s * 1e3, gf_median, gf_best, check.c_str());
    if (t.clock.ghz_avg > 0) std::printf("  %.2f GHz (min %.2f)", t.clock.ghz_avg, t.clock.ghz_min);
    std::printf("\n");
    std::fprintf(csv, "%d,%d,%d,%s,%d,%d,%d,%.4f,%.4f,%.4f,%.3f,%.3f,%s,%.3e,%s,%s\n", s.m, s.k, s.n, kernel,
        threads, pinned ? 1 : 0, t.reps, t.median_s * 1e3, t.min_s * 1e3, t.max_s * 1e3,
        gf_median, gf_best, check.c_str(), err, now_hms().c_str(), ghz);
    std::fflush(csv); // keep partial results if a long sweep is interrupted
}

int main(int argc, char** argv) {
    const Options o = parse_args(argc, argv);

#if defined(MINITENSOR_AVX512_BUILD)
    const char* build = "tiled + AVX-512";
#else
    const char* build = "tiled scalar";
#endif
    std::printf("Optimized kernel build: %s, OpenMP max threads: %d, pinning: %s\n",
        build, omp_get_max_threads(), o.pin ? "on" : "off");
    std::printf("Naive baseline up to %d, spot check (%d samples) above. Writing %s\n\n", o.naive_max, o.samples, o.csv.c_str());

    std::FILE* csv = std::fopen(o.csv.c_str(), "w");
    if (!csv) { std::fprintf(stderr, "cannot open %s\n", o.csv.c_str()); return 1; }
    std::fprintf(csv, "m,k,n,kernel,threads,pinned,reps,median_ms,min_ms,max_ms,gflops_median,gflops_best,check,max_rel_err,finished_at,eff_ghz_avg,eff_ghz_min\n");

    std::printf("%-17s %-9s %7s %4s %11s %11s %10s %9s  %s\n", "shape (MxKxN)", "kernel", "threads", "reps", "median ms", "GFLOP/s", "best GF/s", "check", "clock (busiest cores)");
    ClockMonitor clock; // effective GHz during each optimized point's timed runs

#if defined(MINITENSOR_HAVE_OPENBLAS)
    const bool use_openblas = o.openblas;
    if (use_openblas) std::printf("OpenBLAS: %s (core: %s)\n", openblas_get_config(), openblas_get_corename());
#else
    const bool use_openblas = false;
    if (o.openblas) std::printf("OpenBLAS: not built in (configure with -DMINITENSOR_BENCH_OPENBLAS=ON)\n");
#endif

    if (o.fma_peak || o.fma_only) {
        if (!cpu_has_avx512f()) {
            std::printf("FMA peak: skipped, this CPU has no AVX-512\n");
        }
        else {
            std::printf("\nFMA peak (%d independent 512-bit FMA chains per thread, no memory traffic):\n", FMA_CHAINS);
            const Shape none{ 0, 0, 0 };
            for (int threads : o.threads) {
                double best = 0, median = 0;
                const Timing t = fma_peak(threads, o, clock, best, median);
                write_row(csv, none, "fma_peak", "fma_peak", threads, o.pin, t, median, best, "n/a", 0);
                if (t.clock.ghz_avg > 0)
                    std::printf("%-17s -> %.1f FP32 FLOP/cycle per thread at the measured clock\n", "",
                        best / threads / t.clock.ghz_avg);
            }
            std::printf("\n");
        }
    }
    if (o.fma_only) { std::fclose(csv); return 0; }

    for (const Shape& s : o.shapes) {
        if (s.m <= 0 || s.k <= 0 || s.n <= 0) continue;
        const int biggest = std::max({ s.m, s.k, s.n });
        if (biggest > o.max_size) continue;
        char label[48];
        std::snprintf(label, sizeof(label), "%dx%dx%d", s.m, s.k, s.n);

        const Tensor a = make_matrix<Tensor>(s.m, s.k, 1);
        const Tensor b = make_matrix<Tensor>(s.k, s.n, 2);

        // Correctness first, using the default thread count. Naive kernel at small sizes, sampling above.
        std::vector<float> naive_result;
        const bool run_naive = biggest <= o.naive_max;
        std::string check;
        double err = 0;
        {
            omp_set_num_threads(o.threads.back());
            const Tensor c = Tensor::matmul(a, b);
            if (run_naive) {
                const baseline::Tensor ba = make_matrix<baseline::Tensor>(s.m, s.k, 1);
                const baseline::Tensor bb = make_matrix<baseline::Tensor>(s.k, s.n, 2);
                naive_result = baseline::Tensor::matmul(ba, bb).getData();
                check = full_match(naive_result, c.getData(), err) ? "full_pass" : "FULL_FAIL";

                // Time the naive kernel (single-threaded by design)
                const Timing t = time_runs([&] { baseline::Tensor::matmul(ba, bb); }, o, 0, [] {});
                std::printf("%-17s %-9s %7d %4d %11.2f %11.2f %10.2f %9s\n", label, "naive", 1, t.reps,
                    t.median_s * 1e3, gflops(s, t.median_s), gflops(s, t.min_s), "-");
                std::fprintf(csv, "%d,%d,%d,naive,1,0,%d,%.4f,%.4f,%.4f,%.3f,%.3f,reference,0,%s,,\n", s.m, s.k, s.n,
                    t.reps, t.median_s * 1e3, t.min_s * 1e3, t.max_s * 1e3, gflops(s, t.median_s), gflops(s, t.min_s),
                    now_hms().c_str());
            }
            else {
                check = spot_check(a, b, c.getData(), s, o.samples, err) ? "spot_pass" : "SPOT_FAIL";
            }
        }
        if (check.find("FAIL") != std::string::npos)
            std::printf("%-17s WARNING: optimized result wrong (max rel err %.2e), timings still recorded\n", label, err);

        for (int threads : o.threads) {
            omp_set_num_threads(threads);
            bool pinned = false;
            auto setup = [&] { if (o.pin) pinned = pin_team(threads, o.cpu_stride); };
            const Timing t = time_runs([&] { Tensor::matmul(a, b); }, o, o.warmup, setup, &clock, threads);
            write_row(csv, s, label, "optimized", threads, pinned, t, gflops(s, t.median_s), gflops(s, t.min_s), check, err);
        }
#if defined(MINITENSOR_HAVE_OPENBLAS)
        if (use_openblas) {
            std::vector<float> c(static_cast<std::size_t>(s.m) * s.n);
            for (int threads : o.threads) {
                openblas_set_num_threads(threads); // OpenBLAS uses its own thread pool, not OpenMP's
                openblas_sgemm(a, b, c, s);
                double berr = 0;
                const bool ok = run_naive ? full_match(naive_result, c, berr) : spot_check(a, b, c, s, o.samples, berr);
                const std::string bcheck = run_naive ? (ok ? "full_pass" : "FULL_FAIL") : (ok ? "spot_pass" : "SPOT_FAIL");
                const Timing t = time_runs([&] { openblas_sgemm(a, b, c, s); }, o, o.warmup, [] {}, &clock, threads);
                write_row(csv, s, label, "openblas", threads, false, t, gflops(s, t.median_s), gflops(s, t.min_s), bcheck, berr);
            }
        }
#endif
        std::printf("\n");
    }
    std::fclose(csv);
    std::printf("Done. Plot with: python plot_sweep.py %s\n", o.csv.c_str());
    return 0;
}
