#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {

static_assert(sizeof(double) == sizeof(std::uint64_t));
static_assert(std::numeric_limits<double>::is_iec559);

// For finite binary64 values this is ascending real order, including subnormals.
// Both signed zeros map to the same key.
std::uint64_t score_key(const double &score) {
    constexpr std::uint64_t sign = std::uint64_t{1} << 63;
    std::uint64_t bits;
    std::memcpy(&bits, &score, sizeof(bits));
    if ((bits & ~sign) == 0) bits = 0;
    return bits & sign ? ~bits : bits ^ sign;
}

struct Endpoint {
    std::uint64_t key;
    std::size_t slot;
};

std::size_t encode(std::size_t n, std::size_t a, std::size_t column, const double *low,
                   const double *highs, std::vector<Endpoint> &sorted,
                   std::vector<std::uint32_t> &ranks) {
    for (std::size_t i = 0; i < n; ++i) {
        sorted[2 * i] = {score_key(low[i]), 2 * i};
        sorted[2 * i + 1] = {score_key(highs[i * a + column]), 2 * i + 1};
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const Endpoint &left, const Endpoint &right) { return left.key > right.key; });
    std::uint32_t rank = 0;
    ranks[sorted.front().slot] = rank;
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        rank += sorted[i].key != sorted[i - 1].key;
        ranks[sorted[i].slot] = rank;
    }
    return rank + 1;
}

constexpr int count_bits = 16;
constexpr std::uint32_t total_mask = (std::uint32_t{1} << count_bits) - 1;

void evaluate_row(std::size_t n, const std::uint8_t *mask, const std::uint32_t *ranks,
                  const std::uint32_t *increments, std::uint32_t *histogram, std::size_t groups,
                  std::size_t positive, double auc_denominator, double *out) {
    std::fill_n(histogram, groups, 0);
    for (std::size_t i = 0; i < n; ++i) {
        histogram[ranks[2 * i + (mask[i] != 0)]] += increments[i];
    }

    std::uint32_t seen_total = 0;
    std::uint32_t seen_positive = 0;
    std::uint64_t twice_wins = 0;
    double ap_sum = 0.0;
    for (std::size_t group = 0; group < groups; ++group) {
        const std::uint32_t total = histogram[group] & total_mask;
        const std::uint32_t positives = histogram[group] >> count_bits;
        const std::uint32_t negatives = total - positives;
        twice_wins += std::uint64_t{negatives} * (2 * seen_positive + positives);
        seen_total += total;
        seen_positive += positives;
        if (positives != 0) {
            ap_sum += double(positives) * (double(seen_positive) / double(seen_total));
        }
    }
    out[0] = ap_sum / double(positive);
    out[1] = double(twice_wins) / auc_denominator;
}

}  // namespace

extern "C" int e006_fast_pairs(std::size_t n, std::size_t a, std::size_t b,
                              const std::uint8_t *y, const double *low, const double *highs,
                              const std::uint8_t *masks, double *out) noexcept {
    if (n == 0 || n > total_mask) return 1;
    if (a == 0 || b == 0) return 0;
    try {
        std::vector<std::uint32_t> increments(n);
        std::size_t positive = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const bool is_positive = y[i] != 0;
            positive += is_positive;
            // Low half counts every selected sample, high half counts positives.
            increments[i] = 1u + (std::uint32_t{is_positive} << count_bits);
        }
        if (positive == 0 || positive == n) {
            for (std::size_t cell = 0; cell < a * b; ++cell) {
                out[2 * cell] = double(positive != 0);
                out[2 * cell + 1] = std::numeric_limits<double>::quiet_NaN();
            }
            return 0;
        }

        const double auc_denominator = double(2 * std::uint64_t{positive} * (n - positive));
        std::vector<Endpoint> sorted(2 * n);
        std::vector<std::uint32_t> ranks(2 * n);
        std::vector<std::uint32_t> histogram(2 * n);
        for (std::size_t column = 0; column < a; ++column) {
            const std::size_t groups = encode(n, a, column, low, highs, sorted, ranks);
            for (std::size_t row = 0; row < b; ++row) {
                evaluate_row(n, masks + row * n, ranks.data(), increments.data(), histogram.data(),
                             groups, positive, auc_denominator, out + 2 * (row * a + column));
            }
        }
        return 0;
    } catch (const std::bad_alloc &) {
        return 2;
    }
}
