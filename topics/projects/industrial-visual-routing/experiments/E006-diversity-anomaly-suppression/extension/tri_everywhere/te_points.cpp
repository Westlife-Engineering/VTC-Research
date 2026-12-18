#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <vector>

namespace {

struct Count {
    std::uint32_t normal = 0;
    std::uint32_t positive = 0;
    std::uint32_t micro = 0;

    Count& operator+=(const Count& other) {
        normal += other.normal;
        positive += other.positive;
        micro += other.micro;
        return *this;
    }
};

struct Summary {
    Summary(Count total_, std::uint32_t cutoff_) : total(total_), cutoff(cutoff_) {}

    void add(std::uint32_t score, Count tied) {
        if (score > cutoff) {
            strict += tied;
        } else if (score == cutoff) {
            at_cut = tied;
        }
        const Count before = cumulative;
        cumulative += tied;

        // When the 5% target is integral, the next block gets zero fractional credit.
        if (!found_boundary && cumulative.normal > total.normal / 20) {
            const double share = (0.05 * total.normal - before.normal) / tied.normal;
            micro_five = before.micro + share * tied.micro;
            found_boundary = true;
        }
        if (tied.positive != 0) {
            twice_roc += static_cast<std::uint64_t>(tied.positive) *
                         (2ULL * (total.normal - cumulative.normal) + tied.normal);
            const double precision = static_cast<double>(cumulative.positive) /
                                     (cumulative.positive + cumulative.normal);
            // A compensated sum keeps the AP comparison insensitive to sum grouping.
            const double term = tied.positive * precision - ap_error;
            const double next = ap_sum + term;
            ap_error = (next - ap_sum) - term;
            ap_sum = next;
        }
    }

    double auc() const {
        return static_cast<double>(twice_roc) / (2ULL * total.normal * total.positive);
    }
    double ap() const { return ap_sum / total.positive; }

    Count total;
    std::uint32_t cutoff;
    Count cumulative;
    Count strict;
    Count at_cut;
    std::uint64_t twice_roc = 0;
    double ap_sum = 0.0;
    double ap_error = 0.0;
    double micro_five = 0.0;
    bool found_boundary = false;
};

// Scores are exact, ascending FP64 equivalence classes prepared once for a product.
// Each occupied raw score bin contributes to precisely one rounded tie block.
class Bins {
public:
    explicit Bins(std::size_t size) : counts_(size), occupied_((size + 63) / 64) {}

    void add(std::uint32_t score, const Count& label) {
        counts_[score] += label;
        occupied_[score / 64] |= 1ULL << (score % 64);
    }

    void summarize(const std::uint32_t* rounding, Summary& raw, Summary& merged) {
        std::uint32_t merged_score = 0;
        Count merged_count;
        bool seen = false;
        for (std::size_t word = occupied_.size(); word-- > 0;) {
            std::uint64_t bits = occupied_[word];
            occupied_[word] = 0;
            while (bits != 0) {
                const unsigned bit = 63U - __builtin_clzll(bits);
                bits ^= 1ULL << bit;
                const auto score = static_cast<std::uint32_t>(64 * word + bit);
                const Count count = counts_[score];
                counts_[score] = {};
                raw.add(score, count);

                const std::uint32_t next = rounding[score];
                if (seen && next != merged_score) {
                    merged.add(merged_score, merged_count);
                    merged_count = {};
                }
                merged_score = next;
                merged_count += count;
                seen = true;
            }
        }
        if (seen) {
            merged.add(merged_score, merged_count);
        }
    }

private:
    std::vector<Count> counts_;
    std::vector<std::uint64_t> occupied_;
};

}  // namespace

extern "C" int e006_te_points(
    std::size_t arms, std::size_t n_cal, std::size_t n_test, std::size_t endpoints,
    std::size_t bins, const std::uint8_t* codes, const std::uint32_t* ranks,
    const double* values, const std::uint32_t* rounding, const std::int8_t* labels,
    double* output) {
    try {
        const std::size_t width = n_cal + n_test;
        const std::size_t cutoff = (95 * n_cal + 99) / 100 - 1;
        std::vector<std::uint32_t> calibration(n_cal);
        std::vector<Count> test_labels;
        test_labels.reserve(n_test);
        Count total;
        for (std::size_t row = 0; row < n_test; ++row) {
            const std::int8_t label = labels[row];
            const Count count{label == 0, label > 0, label == 1};
            test_labels.push_back(count);
            total += count;
        }

        Bins test(bins);
        for (std::size_t arm = 0; arm < arms; ++arm, codes += width, output += 14) {
            const std::uint32_t* ranks_row = ranks;
            for (std::size_t row = 0; row < n_cal; ++row, ranks_row += endpoints) {
                if (codes[row] >= endpoints) {
                    return 1;
                }
                calibration[row] = ranks_row[codes[row]];
            }
            std::nth_element(calibration.begin(), calibration.begin() + cutoff, calibration.end());
            const std::uint32_t score = calibration[cutoff];
            for (std::size_t row = 0; row < n_test; ++row, ranks_row += endpoints) {
                if (codes[n_cal + row] >= endpoints) {
                    return 1;
                }
                test.add(ranks_row[codes[n_cal + row]], test_labels[row]);
            }
            Summary raw(total, score);
            Summary merged(total, rounding[score]);
            test.summarize(rounding, raw, merged);

            output[0] = raw.strict.micro;
            output[1] = raw.strict.normal;
            output[2] = raw.strict.positive;
            output[3] = merged.strict.micro + merged.at_cut.micro;
            output[4] = merged.strict.normal + merged.at_cut.normal;
            output[5] = merged.strict.micro;
            output[6] = merged.strict.normal;
            output[7] = raw.auc();
            output[8] = raw.ap();
            output[9] = raw.micro_five;
            output[10] = merged.auc();
            output[11] = merged.ap();
            output[12] = merged.micro_five;
            output[13] = values[score];
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return 2;
    }
}
