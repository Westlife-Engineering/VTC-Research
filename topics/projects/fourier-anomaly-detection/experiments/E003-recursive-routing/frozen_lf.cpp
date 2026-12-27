// E003 R57. The historical Track and ScaleMap live in this translation unit.
// Build with -fvisibility=hidden to keep the two upstream C APIs private.
#include "trajectory.cpp"

extern "C" __attribute__((visibility("default")))
int frozen_lf_select(int k, int freeze_base, int freeze_rank, int cover,
                     const float* distance, const float* gram, const float* anomaly,
                     const float* residual_distance, int64_t* order) noexcept {
    if (k < 1 || k > 576 || !distance || !gram || !anomaly || !residual_distance || !order ||
        (freeze_base != 0 && freeze_base != 1) || (freeze_rank != 0 && freeze_rank != 1) ||
        (cover != 0 && cover != 1)) return -1;
    try {
        const std::vector<float> beta(cover ? k : 0, 0.1f);
        Track t(distance, gram, anomaly, residual_distance, nullptr,
                cover ? beta.data() : nullptr, order, 2.f, 24, 24, k);
        if (t.advance(1) != 1) return -2;
        if (k == 1) return 0;

        // advance(1) already incorporated the winner into both distance fields.
        // Save the fields BEFORE mapping. The active set keeps shrinking.
        const auto base = t.base;
        const auto adjusted = t.adjusted;
        for (int stop = 2; stop <= k; ++stop) {
            if (freeze_base) t.base = base;
            if (freeze_rank) t.adjusted = adjusted;
            // Never restore active, step, or coverage. Redundant updates are intentional.
            if (t.advance(stop) != stop) return -2;
        }
        return 0;
    } catch (...) {
        return -3;
    }
}
