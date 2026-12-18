#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace {

enum Metric {
    Cutoff, MicroTP, FP, TP, AUROC, AP, MicroTPAt05,
    MicroLower, FPLower, MicroUpper, FPUpper, MetricCount
};

struct Counts {
    int micro = 0;
    int neg = 0;
    int pos = 0;

    Counts& operator+=(const Counts& rhs) {
        micro += rhs.micro;
        neg += rhs.neg;
        pos += rhs.pos;
        return *this;
    }
    Counts operator-() const { return {-micro, -neg, -pos}; }
};

template <class T>
class Fenwick {
public:
    void reset(std::size_t size) {
        tree_.assign(size + 1, T{});
    }

    void add(std::size_t index, T delta) {
        for (std::size_t i = index + 1; i < tree_.size(); i += i & -i) {
            tree_[i] += delta;
        }
    }

    T prefix(std::size_t end) const {
        T result{};
        for (std::size_t i = end; i > 0; i -= i & -i) {
            result += tree_[i];
        }
        return result;
    }

    // Zero-based index of the bin containing the one-based order statistic.
    std::size_t select(int order) const {
        const auto size = tree_.size() - 1;
        std::size_t step = 1;
        while (step <= size / 2) {
            step *= 2;
        }
        std::size_t index = 0;
        for (; step > 0; step /= 2) {
            const auto next = index + step;
            if (next <= size && tree_[next] < order) {
                index = next;
                order -= tree_[next];
            }
        }
        return index;
    }

private:
    std::vector<T> tree_;
};

struct ScoreRow {
    double value;
    int row;
};

class OrderedColumns {
public:
    OrderedColumns(const double* matrix, int rows, int arms, const std::vector<bool>& used)
        : rows_(rows), entries_(static_cast<std::size_t>(rows) * arms) {
        for (int arm = 0; arm < arms; ++arm) {
            if (!used[arm]) {
                continue;
            }
            auto* start = entries_.data() + static_cast<std::size_t>(arm) * rows;
            for (int row = 0; row < rows; ++row) {
                start[row] = {matrix[static_cast<std::size_t>(row) * arms + arm], row};
            }
            std::sort(start, start + rows, [](const ScoreRow& a, const ScoreRow& b) {
                return a.value < b.value;
            });
        }
    }

    const ScoreRow* column(int arm) const {
        return entries_.data() + static_cast<std::size_t>(arm) * rows_;
    }
    int rows() const { return rows_; }

private:
    int rows_;
    std::vector<ScoreRow> entries_;
};

class PairScores {
public:
    explicit PairScores(int rows) : low(rows), high(rows) {
        bins.reserve(2 * static_cast<std::size_t>(rows));
    }

    void prepare(const OrderedColumns& columns, int lo, int hi) {
        bins.clear();
        const auto* l = columns.column(lo);
        const auto* h = columns.column(hi);
        const auto* l_end = l + columns.rows();
        const auto* h_end = h + columns.rows();
        while (l != l_end || h != h_end) {
            if (h == h_end || (l != l_end && l->value <= h->value)) {
                low[l->row] = rank(l->value);
                ++l;
            } else {
                high[h->row] = rank(h->value);
                ++h;
            }
        }
    }

    std::size_t upper_bound(double value) const {
        return std::upper_bound(bins.begin(), bins.end(), value) - bins.begin();
    }

    std::vector<double> bins;
    std::vector<int> low;
    std::vector<int> high;

private:
    int rank(double value) {
        if (bins.empty() || value != bins.back()) {
            bins.push_back(value);
        }
        return static_cast<int>(bins.size() - 1);
    }
};

class PairSweep {
public:
    PairSweep(const OrderedColumns& cal_columns, const OrderedColumns& test_columns,
              const std::int8_t* labels)
        : cal_columns_(cal_columns), test_columns_(test_columns),
          cal_(cal_columns.rows()), test_(test_columns.rows()),
          label_counts_(test_columns.rows()),
          cutoff_order_((95LL * cal_columns.rows() + 99) / 100) {
        for (int row = 0; row < test_columns_.rows(); ++row) {
            const int label = labels[row];
            label_counts_[row] = {label == 1, label == 0, label > 0};
            total_ += label_counts_[row];
        }
    }

    void run(int lo, int hi, int states, const std::int32_t* events,
             const std::int32_t* ends, double* out) {
        cal_.prepare(cal_columns_, lo, hi);
        test_.prepare(test_columns_, lo, hi);
        cal_tree_.reset(cal_.bins.size());
        test_tree_.reset(test_.bins.size());
        histogram_.assign(test_.bins.size(), Counts{});
        for (int rank : cal_.high) {
            cal_tree_.add(rank, 1);
        }
        for (int row = 0; row < test_columns_.rows(); ++row) {
            change_test(test_.high[row], label_counts_[row]);
        }

        std::array<double, MetricCount> metrics{};
        score_ranking(metrics);
        auto cutoff_rank = cal_tree_.select(cutoff_order_);
        auto alarm_ends = alarm_boundaries(cal_.bins[cutoff_rank]);
        metrics[Cutoff] = cal_.bins[cutoff_rank];
        score_alarms(alarm_ends, metrics);
        std::copy(metrics.begin(), metrics.end(), out);

        const int n_cal = cal_columns_.rows();
        int event = 0;
        for (int state = 1; state < states; ++state) {
            bool cal_changed = false;
            bool test_changed = false;
            // The previous right boundary was still high. Switch its whole risk block now.
            while (lo != hi && event < ends[state - 1]) {
                const int row = events[event++];
                if (row < n_cal) {
                    const int from = cal_.high[row], to = cal_.low[row];
                    if (from != to) {
                        cal_tree_.add(from, -1);
                        cal_tree_.add(to, 1);
                        cal_changed = true;
                    }
                } else {
                    const int index = row - n_cal;
                    const int from = test_.high[index], to = test_.low[index];
                    if (from != to) {
                        change_test(from, -label_counts_[index]);
                        change_test(to, label_counts_[index]);
                        test_changed = true;
                    }
                }
            }

            if (test_changed) {
                score_ranking(metrics);
            }
            bool cutoff_changed = false;
            if (cal_changed) {
                const auto next = cal_tree_.select(cutoff_order_);
                cutoff_changed = next != cutoff_rank;
                if (cutoff_changed) {
                    cutoff_rank = next;
                    metrics[Cutoff] = cal_.bins[cutoff_rank];
                    alarm_ends = alarm_boundaries(metrics[Cutoff]);
                }
            }
            if (test_changed || cutoff_changed) {
                score_alarms(alarm_ends, metrics);
            }
            out += MetricCount;
            std::copy(metrics.begin(), metrics.end(), out);
        }
    }

private:
    using AlarmEnds = std::array<std::size_t, 3>;
    using Metrics = std::array<double, MetricCount>;

    void change_test(int rank, Counts delta) {
        test_tree_.add(rank, delta);
        histogram_[rank] += delta;
    }

    AlarmEnds alarm_boundaries(double cutoff) const {
        return {test_.upper_bound(cutoff), test_.upper_bound(cutoff - 1.e-6),
                test_.upper_bound(cutoff + 1.e-6)};
    }

    void score_alarms(const AlarmEnds& ends, Metrics& out) const {
        const auto central = test_tree_.prefix(ends[0]);
        const auto lower = ends[1] == ends[0] ? central : test_tree_.prefix(ends[1]);
        const auto upper = ends[2] == ends[0] ? central : test_tree_.prefix(ends[2]);
        out[MicroTP] = total_.micro - central.micro;
        out[FP] = total_.neg - central.neg;
        out[TP] = total_.pos - central.pos;
        out[MicroLower] = total_.micro - lower.micro;
        out[FPLower] = total_.neg - lower.neg;
        out[MicroUpper] = total_.micro - upper.micro;
        out[FPUpper] = total_.neg - upper.neg;
    }

    void score_ranking(Metrics& out) const {
        Counts seen;
        std::int64_t auc_twice = 0;
        double ap = 0.;
        bool crossed = false;
        for (auto it = histogram_.rbegin(); it != histogram_.rend(); ++it) {
            const Counts block = *it;
            seen += block;
            if (block.pos > 0) {
                auc_twice += static_cast<std::int64_t>(block.pos)
                    * (2LL * (total_.neg - seen.neg) + block.neg);
                ap += block.pos * (static_cast<double>(seen.pos) / (seen.pos + seen.neg));
            }
            if (!crossed && seen.neg > total_.neg / 20) {
                const double fraction = (.05 * total_.neg - (seen.neg - block.neg)) / block.neg;
                out[MicroTPAt05] = seen.micro - block.micro + fraction * block.micro;
                crossed = true;
            }
        }
        out[AUROC] = static_cast<double>(auc_twice) / (2. * total_.pos * total_.neg);
        out[AP] = ap / total_.pos;
    }

    const OrderedColumns& cal_columns_;
    const OrderedColumns& test_columns_;
    PairScores cal_;
    PairScores test_;
    std::vector<Counts> label_counts_;
    int cutoff_order_;
    Counts total_;
    Fenwick<int> cal_tree_;
    Fenwick<Counts> test_tree_;
    std::vector<Counts> histogram_;
};

}  // namespace

extern "C" int sweep_pairs(const double* cal, const double* test,
                           const std::int8_t* labels, int n_cal, int n_test, int arms,
                           const std::int32_t* lo, const std::int32_t* hi, std::size_t pairs,
                           const std::int32_t* events, const std::int32_t* ends,
                           int states, double* out) noexcept {
    try {
        std::vector<bool> used(arms, false);
        for (std::size_t pair = 0; pair < pairs; ++pair) {
            used[lo[pair]] = true;
            used[hi[pair]] = true;
        }
        const OrderedColumns cal_columns(cal, n_cal, arms, used);
        const OrderedColumns test_columns(test, n_test, arms, used);
        PairSweep sweep(cal_columns, test_columns, labels);
        const auto stride = static_cast<std::size_t>(states) * MetricCount;
        for (std::size_t pair = 0; pair < pairs; ++pair) {
            sweep.run(lo[pair], hi[pair], states, events, ends, out + pair * stride);
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return 1;
    } catch (...) {
        return 2;
    }
}
