#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

// The candidates retain raster order, which is the argmax tie break in E005.
std::vector<float> initial_diversity(
    int n, const float* distance, const std::vector<int>& candidates
) {
    std::vector<float> diversity(n, std::numeric_limits<float>::infinity());
    for (const int j : candidates) {
        const float* row = distance + j * n;
        for (const int i : candidates) {
            if (i != j) {
                diversity[i] = std::min(diversity[i], row[i]);
            }
        }
    }
    return diversity;
}

void order_by_score(std::vector<int>& ids, const float* score) {
    std::sort(ids.begin(), ids.end(), [score](int i, int j) {
        return score[i] < score[j] || (score[i] == score[j] && i < j);
    });
}

bool assign_original_scale(
    const std::vector<int>& candidates,
    const std::vector<float>& original,
    const std::vector<float>& proposed,
    std::vector<int>& by_original,
    std::vector<int>& by_proposed,
    std::vector<float>& mapped
) {
    const float first = proposed[candidates.front()];
    const bool constant = std::all_of(candidates.begin(), candidates.end(), [&](int i) {
        return proposed[i] == first;
    });
    if (constant) {
        return false;
    }
    by_original.assign(candidates.begin(), candidates.end());
    by_proposed.assign(candidates.begin(), candidates.end());
    order_by_score(by_original, original.data());
    order_by_score(by_proposed, proposed.data());
    for (std::size_t j = 0; j < by_original.size(); ++j) {
        mapped[by_proposed[j]] = original[by_original[j]];
    }
    return true;
}

int region(int side, int i) {
    const int y = i / side;
    const int x = i % side;
    const int boundaries = (y == 0 || y == side - 1) + (x == 0 || x == side - 1);
    return 2 - boundaries;
}

// Counts are integral. Float64 accumulates sums of the FP32 deduction values.
constexpr int stat_width = 5;

void record_penalty(float anomaly, float beta, float removed, double* stats) {
    const float deduction = std::min(anomaly, removed);
    stats[0] += 1;
    stats[1] += deduction;
    stats[2] += deduction > 0.0f;
    stats[3] += beta == 1.0f;
    stats[4] += anomaly > 0.0f && removed >= anomaly;
}

}  // namespace

extern "C" int e006_trajectory(
    int side, int steps, const float* distance, const float* sim, const float* anomaly,
    float lam, const int64_t* ids, int count, const float* residual_distance,
    const float* diversity_weight, const float* beta_schedule, const uint8_t* high,
    int local_count, int forced_first, int64_t* order, float* pivots, double* penalty_stats
) {
    const int n = side * side;
    const bool reweight = diversity_weight != nullptr;
    const bool residual = residual_distance != nullptr;
    const bool score_map = reweight || residual;
    const bool dynamic = beta_schedule != nullptr || local_count > 0;
    const bool report_penalty = penalty_stats != nullptr;
    std::vector<int> active(ids, ids + count);
    std::vector<float> base = initial_diversity(n, distance, active);
    std::vector<float> proposed(n);
    if (residual) {
        proposed = initial_diversity(n, residual_distance, active);
    }
    std::vector<float> mapped(n), covered(n);
    std::vector<int> by_base, by_proposed;
    std::vector<int> high_neighbors(n);
    std::vector<int> regions;
    if (report_penalty) {
        regions.reserve(n);
        for (int i = 0; i < n; ++i) {
            regions.push_back(region(side, i));
        }
    }
    int fallbacks = 0;
    for (int t = 0; t < steps; ++t) {
        const float* diversity = base.data();
        if (score_map) {
            if (reweight) {
                for (const int i : active) {
                    proposed[i] = base[i] * diversity_weight[i];
                }
            }
            if (assign_original_scale(active, base, proposed, by_base, by_proposed, mapped)) {
                diversity = mapped.data();
            } else {
                ++fallbacks;
            }
        }
        const float scheduled = beta_schedule ? beta_schedule[t] : 0.0f;
        float best = -std::numeric_limits<float>::infinity();
        float winning_beta = 0.0f, winning_removed = 0.0f;
        auto winner = active.begin();
        for (auto it = active.begin(); it != active.end(); ++it) {
            const int i = *it;
            const float beta = local_count > 0
                ? std::min(1.0f, static_cast<float>(high_neighbors[i]) / local_count)
                : scheduled;
            const float removed = beta * covered[i];
            const float priority = diversity[i] + lam * std::max(0.0f, anomaly[i] - removed);
            if (report_penalty) {
                record_penalty(anomaly[i], beta, removed, penalty_stats + stat_width * regions[i]);
            }
            if (t == 0 && forced_first >= 0 && i != forced_first) {
                continue;
            }
            if (priority > best || (t == 0 && forced_first == i)) {
                winner = it;
                best = priority;
                winning_beta = beta;
                winning_removed = removed;
            }
        }
        const int chosen = *winner;
        order[t] = chosen;
        pivots[t] = best;
        if (report_penalty) {
            record_penalty(
                anomaly[chosen], winning_beta, winning_removed,
                penalty_stats + stat_width * (3 + regions[chosen])
            );
        }
        active.erase(winner);
        if (t + 1 == steps) {
            break;
        }
        const float* row = distance + chosen * n;
        for (const int i : active) {
            base[i] = t == 0 ? row[i] : std::min(base[i], row[i]);
        }
        if (residual) {
            const float* residual_row = residual_distance + chosen * n;
            for (const int i : active) {
                proposed[i] = t == 0 ? residual_row[i] : std::min(proposed[i], residual_row[i]);
            }
        }
        if (dynamic) {
            const int y = chosen / side;
            const int x = chosen % side;
            const float* similarities = sim + chosen * n;
            for (int ny = std::max(0, y - 1); ny <= std::min(side - 1, y + 1); ++ny) {
                for (int nx = std::max(0, x - 1); nx <= std::min(side - 1, x + 1); ++nx) {
                    const int neighbor = ny * side + nx;
                    if (neighbor != chosen) {
                        const float contribution = std::max(0.0f, similarities[neighbor])
                            * anomaly[chosen];
                        covered[neighbor] = std::max(covered[neighbor], contribution);
                        if (local_count > 0) {
                            high_neighbors[neighbor] += high[chosen];
                        }
                    }
                }
            }
        }
    }
    return fallbacks;
}
