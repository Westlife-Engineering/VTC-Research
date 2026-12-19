// E007 greedy cell selection on an H x W grid.
// Port of E006 cross_routes.cpp (e006_cross_trajectory) and the no-suppression path of
// routes.cpp (e006_trajectory). Same FP32 operation order; only the neighbourhood uses H and W.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {

std::vector<float> first_diversity(int n, const float* distance) {
    std::vector<float> result(n, std::numeric_limits<float>::infinity());
    for (int j = 0; j < n; ++j) {
        const float* row = distance + j * n;
        for (int i = 0; i < n; ++i) {
            if (i != j) {
                result[i] = std::min(result[i], row[i]);
            }
        }
    }
    return result;
}

class ScaleMap {
public:
    explicit ScaleMap(int n) : mapped_(n) {
        old_order_.reserve(n);
        new_order_.reserve(n);
    }

    const float* assign(const std::vector<int>& active, const std::vector<float>& original,
                        const std::vector<float>& prototype) {
        if (active.empty()) {
            return nullptr;
        }
        const float first = prototype[active.front()];
        if (std::all_of(active.begin(), active.end(), [&](int i) { return prototype[i] == first; })) {
            return nullptr;
        }
        old_order_ = active;
        new_order_ = active;
        sort(old_order_, original);
        sort(new_order_, prototype);
        std::fill(mapped_.begin(), mapped_.end(), 0.0f);
        for (std::size_t i = 0; i < active.size(); ++i) {
            mapped_[new_order_[i]] = original[old_order_[i]];
        }
        return mapped_.data();
    }

private:
    static void sort(std::vector<int>& indices, const std::vector<float>& scores) {
        std::sort(indices.begin(), indices.end(), [&](int i, int j) {
            return scores[i] < scores[j] || (scores[i] == scores[j] && i < j);
        });
    }

    std::vector<int> old_order_, new_order_;
    std::vector<float> mapped_;
};

}  // namespace

// coverage_mode: 0 original coverage, 2 residual rank coverage (1 is not used by E007).
// beta == nullptr switches suppression off; coverage is then irrelevant.
extern "C" void e007_trajectory(
    int height, int width, int steps, const float* distance, const float* similarity,
    const float* original_anomaly, const float* anomaly, float lambda, const float* beta,
    int coverage_mode, const float* residual_distance, const float* residual_similarity,
    int64_t* order, double* stats
) {
    const int n = height * width;
    const bool use_residual_diversity = residual_distance != nullptr;
    const bool map_diversity = use_residual_diversity;
    const bool use_residual_coverage = coverage_mode != 0;
    const bool map_coverage = coverage_mode == 2;
    std::vector<int> active(n), positive;
    std::iota(active.begin(), active.end(), 0);
    positive.reserve(n);
    std::vector<float> base_distance = first_diversity(n, distance);
    std::vector<float> adjusted_distance(n), base_cover(n), raw_cover(n);
    if (use_residual_diversity) {
        adjusted_distance = first_diversity(n, residual_distance);
    }
    ScaleMap diversity_scale(n), cover_scale(n);

    for (int t = 0; t < steps; ++t) {
        const float* diversity = base_distance.data();
        if (map_diversity) {
            const float* mapped = diversity_scale.assign(active, base_distance, adjusted_distance);
            if (mapped != nullptr) {
                diversity = mapped;
            } else {
                stats[0] += 1;
            }
        }
        const float* cover = use_residual_coverage ? raw_cover.data() : base_cover.data();
        if (map_coverage) {
            positive.clear();
            for (int i : active) {
                if (base_cover[i] > 0.0f) {
                    positive.push_back(i);
                }
            }
            cover = cover_scale.assign(positive, base_cover, raw_cover);
            if (cover == nullptr) {
                cover = base_cover.data();
                stats[1] += 1;
            }
        }

        const float coefficient = beta != nullptr ? beta[t] : 0.0f;
        float best = -std::numeric_limits<float>::infinity();
        auto winner = active.begin();
        double step_cover = 0.0, step_base_cover = 0.0;
        for (auto cursor = active.begin(); cursor != active.end(); ++cursor) {
            const int i = *cursor;
            const float priority = diversity[i] + lambda * std::max(0.0f, anomaly[i] - coefficient * cover[i]);
            if (priority > best) {
                best = priority;
                winner = cursor;
            }
            step_cover += cover[i];
            step_base_cover += base_cover[i];
        }
        const int chosen = *winner;
        order[t] = chosen;
        stats[2] += std::min(anomaly[chosen], coefficient * cover[chosen]);
        stats[3] += cover[chosen];
        stats[4] += base_cover[chosen];
        stats[5] += step_cover;
        stats[6] += step_base_cover;
        stats[7] = std::max(stats[7], std::abs(step_cover - step_base_cover));
        active.erase(winner);
        if (t + 1 == steps) {
            break;
        }

        const float* row = distance + chosen * n;
        for (int i : active) {
            base_distance[i] = t == 0 ? row[i] : std::min(base_distance[i], row[i]);
        }
        if (use_residual_diversity) {
            const float* residual_row = residual_distance + chosen * n;
            for (int i : active) {
                adjusted_distance[i] = t == 0 ? residual_row[i] : std::min(adjusted_distance[i], residual_row[i]);
            }
        }
        const int y = chosen / width;
        const int x = chosen % width;
        const float* sim_row = similarity + chosen * n;
        const float* residual_row = use_residual_coverage ? residual_similarity + chosen * n : nullptr;
        for (int ny = std::max(0, y - 1); ny <= std::min(height - 1, y + 1); ++ny) {
            for (int nx = std::max(0, x - 1); nx <= std::min(width - 1, x + 1); ++nx) {
                const int neighbor = ny * width + nx;
                if (neighbor != chosen) {
                    const float contribution = std::max(0.0f, sim_row[neighbor]) * original_anomaly[chosen];
                    base_cover[neighbor] = std::max(base_cover[neighbor], contribution);
                    if (use_residual_coverage) {
                        const float raw = contribution * std::max(0.0f, residual_row[neighbor]);
                        raw_cover[neighbor] = std::max(raw_cover[neighbor], raw);
                    }
                }
            }
        }
    }
}
