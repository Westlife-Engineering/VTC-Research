// E003 R33. The caller validates finite FP32 inputs and supplies aligned buffers.
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
constexpr int Limit = 576;
enum Mode { Minus, Plus, Diverse, FrozenMinus, FrozenPlus, Least };
using Values = std::array<float, Limit>;

float distance(float gram) {
    return 1.0f - std::clamp(gram, -1.0f, 1.0f);
}

float score(int mode, float d, float a) {
    if (mode == Minus || mode == FrozenMinus) return d - a;
    if (mode == Plus || mode == FrozenPlus) return d + a;
    return mode == Least ? a : d;
}

// d[i] == -1 marks an excluded row. It is never used as a score sentinel:
// legitimate minus scores can be lower than -1.
void update(Values& d, int center, int n, const float* gram) {
    const float* row = gram + center * n;
    d[center] = -1.0f;
    for (int i = 0; i < n; ++i)
        d[i] = std::min(d[i], distance(row[i]));
}

struct Stats {
    std::int32_t negative = 0, d_lt_a = 0, d_le_a = 0, first_d_le_a = 0;
    std::int32_t remaining_d_gt_a = 0, score_d_le_a = 0;
    float last_score = 0;

    void record(int step, int mode, float a, float actual, float used) {
        last_score = score(mode, used, a);
        negative += last_score < 0;
        d_lt_a += actual < a;
        if (actual <= a) {
            ++d_le_a;
            if (!first_d_le_a) first_d_le_a = step;
        }
        if (mode != Least) score_d_le_a += used <= a;
    }
};
}  // namespace

extern "C" int surplus_select(int n, int k, int mode, const float* a, const float* gram,
                              std::int64_t* order, Stats* stats) noexcept {
    if (n < 1 || n > Limit || k < 1 || k > n || mode < Minus || mode > Least ||
        !a || !gram || !order) return -1;
    if (stats) *stats = Stats{};
    const int first = static_cast<int>(std::max_element(a, a + n) - a);
    order[0] = first;
    const bool dynamic = mode <= Diverse;
    if (!dynamic && k > 1) {
        // Produce the complete static order before any diagnostic replay.
        Values fixed{};
        std::array<int, Limit> ids{};
        int count = 0;
        for (int i = 0; i < n; ++i) {
            if (i == first) continue;
            const float used = mode == Least ? 0.0f : distance(gram[first * n + i]);
            fixed[i] = score(mode, used, a[i]);
            ids[count++] = i;
        }
        auto before = [&](int i, int j) {
            if (fixed[i] == fixed[j]) return i < j;
            return mode == Least ? fixed[i] < fixed[j] : fixed[i] > fixed[j];
        };
        std::partial_sort(ids.begin(), ids.begin() + (k - 1), ids.begin() + count, before);
        for (int t = 1; t < k; ++t) order[t] = ids[t - 1];
    }
    if (!stats && (!dynamic || k == 1)) return 0;

    Values d;
    d.fill(2.0f);
    for (int t = 1; t < k; ++t) {
        update(d, static_cast<int>(order[t - 1]), n, gram);
        if (dynamic) {
            int winner = -1;
            float best = 0;
            for (int i = 0; i < n; ++i) {
                if (d[i] < 0) continue;
                const float value = score(mode, d[i], a[i]);
                if (winner < 0 || value > best) {
                    best = value;
                    winner = i;
                }
            }
            if (winner < 0) return -2;
            order[t] = winner;
        }
        if (stats) {
            const int i = static_cast<int>(order[t]);
            if (mode == Minus && stats->first_d_le_a && d[i] > a[i]) return -3;
            const float used = dynamic ? d[i] : (mode == Least ? 0.0f : distance(gram[first * n + i]));
            stats->record(t + 1, mode, a[i], d[i], used);
        }
    }
    if (stats) {
        update(d, static_cast<int>(order[k - 1]), n, gram);
        for (int i = 0; i < n; ++i) stats->remaining_d_gt_a += d[i] > a[i];
        if (mode == Minus && stats->first_d_le_a && stats->remaining_d_gt_a) return -4;
    }
    return 0;
}
