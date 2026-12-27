// U20. One BF16 reference traversal per layer. No OpenMP state or persistent team.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <pthread.h>
#include <sched.h>

namespace {
using BF16 = std::uint16_t;
constexpr int Width = 1280;
constexpr int MaxThreads = 8;
constexpr float Eps = 1.e-8f;
constexpr float NegInf = -std::numeric_limits<float>::infinity();

inline __m256 expand(const BF16* p) {
    const __m128i words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
}

inline float reduce(__m256 v) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, _MM_SHUFFLE(1,1,1,1))));
}

inline bool prepare(const BF16* src, float* dst) {
    __m256 squares = _mm256_setzero_ps();
    for (int j = 0; j < Width; j += 8) {
        const __m256 x = expand(src + j);
        _mm256_store_ps(dst + j, x);
        squares = _mm256_fmadd_ps(x, x, squares);
    }
    const float sq = reduce(squares);
    if (!std::isfinite(sq)) return false;
    const __m256 norm = _mm256_set1_ps(std::max(std::sqrt(sq), Eps));
    for (int j = 0; j < Width; j += 8)
        _mm256_store_ps(dst + j, _mm256_div_ps(_mm256_load_ps(dst + j), norm));
    return true;
}

// Two queries can process two reference rows concurrently in AVX2 registers.
// Eight queries share a single reference vector across all eight dot products.
template<int Q, int Rows>
inline bool block(const float* queries, const BF16* raw, float* best) {
    __m256 squares[Rows] = {};
    __m256 dot[Q][Rows] = {};
    for (int j = 0; j < Width; j += 8) {
        __m256 x[Rows];
        #pragma GCC unroll 2
        for (int r = 0; r < Rows; ++r) {
            x[r] = expand(raw + r * Width + j);
            squares[r] = _mm256_fmadd_ps(x[r], x[r], squares[r]);
        }
        #pragma GCC unroll 8
        for (int q = 0; q < Q; ++q) {
            const __m256 u = _mm256_load_ps(queries + q * Width + j);
            #pragma GCC unroll 2
            for (int r = 0; r < Rows; ++r)
                dot[q][r] = _mm256_fmadd_ps(u, x[r], dot[q][r]);
        }
    }
    for (int r = 0; r < Rows; ++r) {
        const float sq = reduce(squares[r]);
        if (!std::isfinite(sq)) return false;
        const float norm = std::max(std::sqrt(sq), Eps);
        #pragma GCC unroll 8
        for (int q = 0; q < Q; ++q) {
            const float similarity = reduce(dot[q][r]) / norm;
            best[q] = std::max(best[q], similarity);
        }
    }
    return true;
}

struct alignas(64) Job {
    const float* queries;
    const BF16* raw;
    std::size_t rows;
    float best[8];
    bool ok;
};

template<int Q>
void* scan(void* arg) {
    Job& job = *static_cast<Job*>(arg);
    std::fill_n(job.best, Q, NegInf);
    std::size_t i = 0;
    if constexpr (Q == 2) {
        for (; i + 1 < job.rows; i += 2)
            if (!block<Q, 2>(job.queries, job.raw + i * Width, job.best)) return nullptr;
    }
    for (; i < job.rows; ++i)
        if (!block<Q, 1>(job.queries, job.raw + i * Width, job.best)) return nullptr;
    job.ok = true;
    return nullptr;
}

int threads() {
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) != 0) return 0;
    return std::min(MaxThreads, CPU_COUNT(&affinity));
}

template<int Q>
int search(const BF16* query, const BF16* raw, std::size_t n, float* out) {
    alignas(64) float normalized[Q * Width];
    for (int i = 0; i < Q; ++i)
        if (!prepare(query + i * Width, normalized + i * Width)) return -2;

    const int count = threads();
    if (count < 1) return -3;
    Job jobs[MaxThreads] = {};
    pthread_t workers[MaxThreads - 1];
    int launched = 0;
    for (int t = 0; t < count; ++t) {
        const std::size_t lo = n * t / count;
        const std::size_t hi = n * (t + 1) / count;
        jobs[t].queries = normalized;
        jobs[t].raw = raw + lo * Width;
        jobs[t].rows = hi - lo;
        if (t > 0) {
            if (pthread_create(&workers[launched], nullptr, scan<Q>, &jobs[t]) != 0) break;
            ++launched;
        }
    }
    if (launched == count - 1) scan<Q>(&jobs[0]);
    for (int t = 0; t < launched; ++t) pthread_join(workers[t], nullptr);
    if (launched != count - 1) return -3;
    std::fill_n(out, Q, NegInf);
    for (int t = 0; t < count; ++t) {
        if (!jobs[t].ok) return -2;
        for (int q = 0; q < Q; ++q)
            out[q] = std::max(out[q], jobs[t].best[q]);
    }
    return 0;
}
}  // namespace

extern "C" int two_cell_threads() noexcept { return threads(); }

extern "C" int two_cell_maxima(int q, std::size_t n, const BF16* query,
                               const BF16* raw, float* out) noexcept {
    if ((q != 2 && q != 8) || !n || !query || !raw || !out ||
        n > std::numeric_limits<std::size_t>::max() / (Width * sizeof(BF16))) return -1;
    return q == 2 ? search<2>(query, raw, n, out) : search<8>(query, raw, n, out);
}
