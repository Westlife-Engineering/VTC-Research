#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__SSE2__)
#include <xmmintrin.h>
#endif

namespace {

static_assert(std::numeric_limits<double>::is_iec559, "IEEE-754 double is required");

enum Status { ok, broken_bound, overflow, wrong_rounding, invalid };

bool standard_fp_environment() {
    if (std::fegetround() != FE_TONEAREST) return false;
#if defined(__SSE2__)
    // Treat denormal operands and results according to IEEE-754.
    constexpr unsigned denormals_are_zero = 1u << 6;
    constexpr unsigned flush_to_zero = 1u << 15;
    constexpr unsigned rounding_control = 3u << 13;
    if (_mm_getcsr() & (denormals_are_zero | flush_to_zero | rounding_control)) return false;
#endif
    return true;
}

struct Candidate {
    double score;
    int row;

    bool operator<(const Candidate &other) const {
        if (score != other.score) return score < other.score;
        return row > other.row;
    }
};

double marginal(int n, const double *row, const double *coverage, const double *weights) {
    double gain = 0.0;
    for (int i = 0; i < n; ++i) {
        gain += weights[i] * std::max(0.0, row[i] - coverage[i]);
    }
    return gain;
}

double remaining_anomaly(double anomaly, double suppression, double beta) {
    // Also avoids 0 * infinity for the unsuppressed schedule.
    if (beta == 0.0) return anomaly;
    return std::max(0.0, anomaly - beta * suppression);
}

double score(double gain, double adjusted_anomaly, double lambda) {
    if (lambda == 0.0) return gain;
    return gain + lambda * adjusted_anomaly;
}

void update_suppression(int side, int row, const double *similarities, double anomaly,
                        bool local, double *suppression) {
    if (anomaly == 0.0) return;
    if (!local) {
        for (int i = 0; i < side * side; ++i) {
            suppression[i] = std::max(suppression[i], similarities[i] * anomaly);
        }
        return;
    }
    const int y = row / side;
    const int x = row % side;
    const int last_y = std::min(y + 1, side - 1);
    const int last_x = std::min(x + 1, side - 1);
    for (int py = std::max(0, y - 1); py <= last_y; ++py) {
        for (int px = std::max(0, x - 1); px <= last_x; ++px) {
            const int i = py * side + px;
            suppression[i] = std::max(suppression[i], similarities[i] * anomaly);
        }
    }
}

struct Problem {
    int side;
    int budget;
    bool local;
    const double *kernel;
    const double *weights;
    const double *anomaly;
    const double *lambda;
    const double *beta;
};

struct Output {
    std::int64_t *order;
    double *trace;
    double *coverage;
    std::int64_t *evaluations;
};

Status greedy(const Problem &p, const Output &out, bool dense) {
    const int n = p.side * p.side;
    std::fill_n(out.coverage, n, 0.0);
    *out.evaluations = 0;
    std::vector<double> suppression(n, 0.0);
    std::vector<double> gains(n);
    // A stamp of -1 means selected, otherwise it is the step of the cached gain.
    std::vector<int> stamp(n);
    std::vector<Candidate> heap;
    heap.reserve(n);

    for (int step = 0; step < p.budget; ++step) {
        const double lambda = p.lambda[step];
        const double beta = p.beta[step];
        const auto candidate = [&](int j) {
            return Candidate{score(gains[j], remaining_anomaly(p.anomaly[j], suppression[j], beta),
                                   lambda), j};
        };
        const auto evaluate = [&](int j) {
            ++*out.evaluations;
            return marginal(n, p.kernel + j * n, out.coverage, p.weights);
        };

        Candidate winner{-1.0, -1};
        if (dense) {
            for (int j = 0; j < n; ++j) {
                if (stamp[j] == -1) continue;
                gains[j] = evaluate(j);
                const Candidate current = candidate(j);
                if (winner < current) winner = current;
            }
        } else {
            // With constant lambda and beta, both gain and anomaly bonus can only fall.
            // Otherwise rebuild priorities using the current bonus and the cached gains.
            if (step == 0 || p.lambda[step - 1] != lambda || p.beta[step - 1] != beta) {
                heap.clear();
                for (int j = 0; j < n; ++j) {
                    if (stamp[j] == -1) continue;
                    if (step == 0) gains[j] = evaluate(j);
                    heap.push_back(candidate(j));
                }
                std::make_heap(heap.begin(), heap.end());
            }
            for (;;) {
                std::pop_heap(heap.begin(), heap.end());
                const Candidate upper = heap.back();
                const int j = upper.row;
                heap.pop_back();
                if (stamp[j] == step) {
                    winner = upper;
                    break;
                }
                const double gain = evaluate(j);
                if (gain > gains[j]) return broken_bound;
                gains[j] = gain;
                stamp[j] = step;
                const Candidate current = candidate(j);
                if (upper < current) return broken_bound;
                if (heap.empty() || !(current < heap.front())) {
                    winner = current;
                    break;
                }
                heap.push_back(current);
                std::push_heap(heap.begin(), heap.end());
            }
        }

        const int j = winner.row;
        if (!std::isfinite(winner.score) || !std::isfinite(suppression[j])) return overflow;
        const double *row = p.kernel + j * n;
        double objective = 0.0;
        for (int i = 0; i < n; ++i) {
            out.coverage[i] = std::max(out.coverage[i], row[i]);
            objective += p.weights[i] * out.coverage[i];
        }
        if (!std::isfinite(objective)) return overflow;
        out.order[step] = j;
        double *trace = out.trace + 5 * step;
        trace[0] = gains[j];
        trace[1] = suppression[j];
        trace[2] = remaining_anomaly(p.anomaly[j], suppression[j], beta);
        trace[3] = winner.score;
        trace[4] = objective;
        stamp[j] = -1;
        if (step + 1 < p.budget) {
            update_suppression(p.side, j, row, p.anomaly[j], p.local, suppression.data());
            // P5 cosine can round slightly above one. Refuse an unrepresentable C
            // before it can suppress a candidate during a later decision.
            if (p.anomaly[j] > std::numeric_limits<double>::max() / 2.0) {
                for (int i = 0; i < n; ++i) {
                    if (stamp[i] != -1 && !std::isfinite(suppression[i])) return overflow;
                }
            }
        }
    }
    return ok;
}

}  // namespace

extern "C" int e006_spatial_cover(int side, int budget, int local, int dense, const double *kernel,
                                  const double *weights, const double *anomaly, const double *lambda,
                                  const double *beta, std::int64_t *order, double *trace,
                                  double *coverage, std::int64_t *counters) {
    if (side < 1 || side > 24 || budget < 1 || budget > side * side) return invalid;
    if (!standard_fp_environment()) return wrong_rounding;
    const Problem problem{side, budget, local != 0, kernel, weights, anomaly, lambda, beta};
    const Output output{order, trace, coverage, counters};
    counters[1] = 0;
    Status result = greedy(problem, output, dense != 0);
    if (result == broken_bound) {
        counters[1] = 1;
        result = greedy(problem, output, true);
    }
    return result;
}
