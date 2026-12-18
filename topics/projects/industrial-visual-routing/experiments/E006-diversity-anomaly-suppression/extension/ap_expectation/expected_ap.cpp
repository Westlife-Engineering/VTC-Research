#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

struct Legendre {
    long double value;
    long double derivative;
};

Legendre legendre(int degree, long double x) {
    long double previous = 1.0L;
    long double value = x;
    for (int j = 2; j <= degree; ++j) {
        const long double next = ((2 * j - 1) * x * value - (j - 1) * previous) / j;
        previous = value;
        value = next;
    }
    const long double derivative = degree * (previous - x * value)
                                 / ((1.0L - x) * (1.0L + x));
    return {value, derivative};
}

struct CompensatedSum {
    double value = 0.0;
    double residual = 0.0;

    void add(double term) {
        const double corrected = term - residual;
        const double next = value + corrected;
        residual = (next - value) - corrected;
        value = next;
    }
};

struct Row {
    long double total = 0.0L;
    long double above = 0.0L;
    int remaining = 0;
    double q = 0.0;
};

struct Condition {
    int slot;
    double q;
    double mass;
};

double factor(double x, double one_minus_x, double complement) {
    return x + one_minus_x * complement;
}

}  // namespace

extern "C" void ap_gauss_legendre(int points, double* nodes, double* weights) {
    const long double pi = std::acos(-1.0L);
    const long double tolerance = 2.0L * std::numeric_limits<long double>::epsilon();
    for (int i = 0; i < (points + 1) / 2; ++i) {
        const int mirror = points - 1 - i;
        long double root = 0.0L;
        if (i != mirror) {
            root = std::cos(pi * (i + 0.75L) / (points + 0.5L));
            for (int iteration = 0; iteration < 12; ++iteration) {
                const auto p = legendre(points, root);
                const long double step = p.value / p.derivative;
                root -= step;
                if (std::abs(step) <= tolerance) {
                    break;
                }
            }
        }
        const long double derivative = legendre(points, root).derivative;
        const long double weight = 1.0L / ((1.0L - root) * (1.0L + root)
                                          * derivative * derivative);
        nodes[i] = static_cast<double>((1.0L - root) / 2.0L);
        nodes[mirror] = static_cast<double>((1.0L + root) / 2.0L);
        weights[i] = static_cast<double>(weight);
        weights[mirror] = static_cast<double>(weight);
    }
}

extern "C" void ap_expectation(
    int n, int k, int groups, int points,
    const int* order, const int* boundaries, const int* positive_slot,
    const double* probabilities, const double* nodes, const double* weights,
    double* output
) {
    std::vector<Row> rows(n);
    int n_positive = 0;
    for (int i = 0; i < n; ++i) {
        Row& row = rows[i];
        for (int j = 0; j < k; ++j) {
            const double mass = probabilities[i * k + j];
            row.total += mass;
            row.remaining += mass > 0.0;
        }
        n_positive += positive_slot[i] >= 0;
    }

    std::vector<double> product(points, 1.0);
    std::vector<double> one_minus_x(points);
    for (int p = 0; p < points; ++p) {
        one_minus_x[p] = 1.0 - nodes[p];
    }
    std::vector<CompensatedSum> tilted_total(points);
    std::vector<CompensatedSum> precision(n_positive);
    std::vector<Condition> conditions;
    conditions.reserve(n_positive);

    // A discarded node contributes at most cutoff * n / min(nodes) to a
    // conditional expectation even after its own factor is divided out.
    constexpr double cutoff = 0x1p-100;
    int first_active = 0;

    for (int group = 0; group < groups; ++group) {
        conditions.clear();
        const int end = boundaries[group + 1];
        int at = boundaries[group];
        while (at < end) {
            const int i = order[at] / k;
            Row& row = rows[i];
            long double mass = 0.0L;
            do {
                const double term = probabilities[order[at]];
                mass += term;
                row.remaining -= term > 0.0;
                ++at;
            } while (at < end && order[at] / k == i);
            if (mass == 0.0L) {
                continue;
            }

            const double old_q = row.q;
            row.above += mass;
            row.q = row.remaining == 0 ? 1.0 : static_cast<double>(row.above / row.total);
            const int slot = positive_slot[i];
            if (slot >= 0) {
                conditions.push_back({slot, row.q, static_cast<double>(mass / row.total)});
            }
            const double delta = row.q - old_q;
            if (delta == 0.0) {
                continue;
            }

            const double old_complement = 1.0 - old_q;
            const double complement = 1.0 - row.q;
            for (int p = first_active; p < points; ++p) {
                const double x = nodes[p];
                const double old_factor = factor(x, one_minus_x[p], old_complement);
                const double new_factor = factor(x, one_minus_x[p], complement);
                product[p] *= new_factor / old_factor;
                if (slot >= 0) {
                    tilted_total[p].add(x * delta / (old_factor * new_factor));
                }
            }
            while (first_active < points && product[first_active] < cutoff) {
                ++first_active;
            }
        }

        // All tied images count at the threshold before any condition is evaluated.
        for (const Condition& condition : conditions) {
            CompensatedSum integral;
            const double complement = 1.0 - condition.q;
            for (int p = first_active; p < points; ++p) {
                const double x = nodes[p];
                const double self_factor = factor(x, one_minus_x[p], complement);
                const double self_tilt = condition.q * x / self_factor;
                const double other_tilt = std::max(0.0, tilted_total[p].value - self_tilt);
                integral.add(weights[p] * (product[p] / self_factor) * (1.0 + other_tilt));
            }
            precision[condition.slot].add(condition.mass * integral.value);
        }
    }

    for (int i = 0; i < n_positive; ++i) {
        output[i] = precision[i].value;
    }
}
