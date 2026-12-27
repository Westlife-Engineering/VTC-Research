// R93. Keep the original directed initialization, update and ScaleMap.
// Compile with -ffp-contract=off and -fvisibility=hidden.
#include "trajectory.cpp"

extern "C" __attribute__((visibility("default")))
int survivor_select(int k, float scale, const float* distance, const float* gram,
                    const float* anomaly, const float* residual_distance,
                    int64_t* out) noexcept {
    if (k < 1 || k > 576 || !(0.f < scale && scale <= 2.f) ||
        !distance || !gram || !anomaly || !residual_distance || !out) return -1;
    try {
        Track t(distance, gram, anomaly, residual_distance, nullptr, nullptr,
                out, 2.f, 24, 24, k);
        while (t.step < k) {
            const float* mapped = t.diversity_scale.assign(t.active, t.base, t.adjusted);
            if (!mapped) mapped = t.base.data();
            float best = -std::numeric_limits<float>::infinity();
            auto winner = t.active.begin();
            for (auto pos = t.active.begin(); pos != t.active.end(); ++pos) {
                const int i = *pos;
                // Distances are multiplied only after the rank remapping.
                const float diversity = scale * mapped[i];
                const float score = diversity + t.lambda * anomaly[i];
                if (score > best) {
                    best = score;
                    winner = pos;
                }
            }
            if (!std::isfinite(best)) return -2;
            const int chosen = *winner;
            t.active.erase(winner);
            out[t.step++] = chosen;
            if (t.step < k) t.update(chosen);
        }
        return 0;
    } catch (...) {
        return -3;
    }
}
