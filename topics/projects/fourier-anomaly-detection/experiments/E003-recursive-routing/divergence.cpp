// R83. Include the unmodified E001 Track and E006 ScaleMap in a hidden translation unit.
#include "trajectory.cpp"
#include <array>

namespace {
constexpr int cells = 576;
constexpr int budget = 192;

const float* mapped(Track& t) {
    const float* d = t.diversity_scale.assign(t.active, t.base, t.adjusted);
    return d ? d : t.base.data();
}

float priority(const Track& t, const float* d, int i) {
    return d[i] + t.lambda * std::max(0.f, t.anomaly[i] - t.schedule[t.step] * t.cover[i]);
}

// Match Track::advance's erase, commit and update sequence with a prescribed choice.
bool commit(Track& t, int p) {
    auto it = std::find(t.active.begin(), t.active.end(), p);
    if (it == t.active.end()) return false;
    t.active.erase(it);
    t.order[t.step++] = p;
    if (t.step < budget) t.update(p);
    return true;
}

int intervene(const float* distance, const float* gram, const float* a, const float* residual,
              const int64_t* expected, const int64_t* other, int prefix, int64_t* result,
              int32_t& rank, double& gap) {
    std::array<float, budget> beta;
    beta.fill(0.1f);
    std::array<int64_t, budget> natural;
    Track parent(distance, gram, a, residual, nullptr, beta.data(), natural.data(), 2.f, 24, 24, budget);
    if (prefix && parent.advance(prefix) != prefix) return -2;
    if (prefix == budget) {
        if (!std::equal(natural.begin(), natural.end(), expected)) return -3;
        std::copy(natural.begin(), natural.end(), result);
        rank = 0;
        gap = 0.;
        return 0;
    }

    // Split BEFORE the contested decision. Track vectors and ScaleMap scratch are value-owned.
    Track changed(parent);
    changed.order = result;
    std::copy_n(natural.begin(), prefix, result);
    if (parent.advance(budget) != budget) return -2;
    if (!std::equal(natural.begin(), natural.end(), expected)) return -3;

    const int winner = static_cast<int>(natural[prefix]);
    if (other[prefix] < 0 || other[prefix] >= cells) return -4;
    const int replacement = static_cast<int>(other[prefix]);
    if (replacement == winner) return -4;
    const float* d = mapped(changed);
    const float top = priority(changed, d, winner), forced = priority(changed, d, replacement);
    rank = 1;
    for (int i : changed.active) {
        const float value = priority(changed, d, i);
        if (!std::isfinite(value) || value > top || (value == top && i < winner)) return -5;
        rank += value > forced || (value == forced && i < replacement);
    }
    if (rank < 2) return -5;
    gap = double(top) - double(forced);

    if (!commit(changed, replacement)) return -4;
    if (changed.step < budget && changed.advance(budget) != budget) return -2;
    return 0;
}

int probe(const float* distance, const float* gram, const float* a, const float* own,
          const float* alternate, const int64_t* expected, int64_t* proposed) {
    std::array<float, budget> beta;
    beta.fill(0.1f);
    std::array<int64_t, budget> natural, fixed;
    Track parent(distance, gram, a, own, nullptr, beta.data(), natural.data(), 2.f, 24, 24, budget);
    if (parent.advance(budget) != budget) return -2;
    if (!std::equal(natural.begin(), natural.end(), expected)) return -3;
    Track other(distance, gram, a, alternate, nullptr, beta.data(), fixed.data(), 2.f, 24, 24, budget);
    for (int t = 0; t < budget; ++t) {
        const float* d = mapped(other);
        float best = -std::numeric_limits<float>::infinity();
        int winner = -1;
        for (int i : other.active) {
            const float value = priority(other, d, i);
            if (!std::isfinite(value)) return -5;
            if (value > best) {
                best = value;
                winner = i;
            }
        }
        proposed[t] = winner;
        // Ignore the proposal. Even when it differs, the original winner enters the next prefix.
        if (!commit(other, static_cast<int>(natural[t]))) return -4;
    }
    return 0;
}
}  // namespace

extern "C" __attribute__((visibility("default")))
int divergence_compare(const float* distance, const float* gram, const float* a,
                       const float* full_distance, const float* alt_distance,
                       const int64_t* order0, const int64_t* order1, int64_t* alt_once,
                       int64_t* full_once, int32_t* steps, double* gaps) noexcept {
    if (!distance || !gram || !a || !full_distance || !alt_distance || !order0 ||
        !order1 || !alt_once || !full_once || !steps || !gaps) return -1;
    try {
        int prefix = 0;
        while (prefix < budget && order0[prefix] == order1[prefix]) ++prefix;
        steps[0] = prefix == budget ? 0 : prefix+1;
        int rc = intervene(distance, gram, a, full_distance, order0, order1, prefix,
                           alt_once, steps[1], gaps[0]);
        if (rc) return rc;
        return intervene(distance, gram, a, alt_distance, order1, order0, prefix,
                         full_once, steps[2], gaps[1]);
    } catch (...) {
        return -6;
    }
}

extern "C" __attribute__((visibility("default")))
int divergence_cross(const float* distance, const float* gram, const float* a,
                     const float* full_distance, const float* alt_distance,
                     const int64_t* order0, const int64_t* order1,
                     int64_t* proposed0, int64_t* proposed1) noexcept {
    if (!distance || !gram || !a || !full_distance || !alt_distance ||
        !order0 || !order1 || !proposed0 || !proposed1) return -1;
    try {
        int rc = probe(distance, gram, a, full_distance, alt_distance, order0, proposed0);
        if (rc) return rc;
        return probe(distance, gram, a, alt_distance, full_distance, order1, proposed1);
    } catch (...) {
        return -6;
    }
}
