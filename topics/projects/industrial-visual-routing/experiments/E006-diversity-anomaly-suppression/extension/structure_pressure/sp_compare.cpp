#include <cstddef>
#include <cstdint>

namespace {

constexpr int Samples = 2001;
constexpr int Resamples = Samples - 1;
constexpr int Bytes = Resamples / 8;
constexpr int Reference = 24 * Samples;
constexpr double RankTolerance = -1.e-14;
static_assert(Resamples % 8 == 0);

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using Address = std::uintptr_t;

struct Pooled {
    // Each count sums at most 15 packed uint8 values.
    alignas(64) u16 micro[Samples];
    alignas(64) u16 fp[Samples];
    alignas(64) double rank[Samples];
};

struct Outcomes {
    double* observ;
    u8* vs24;
    u8* over;
    u8* under;
    i16* facets;
    double* average;

    void advance() {
        observ += 3;
        vs24 += Bytes;
        over += Bytes;
        under += Bytes;
        facets += 4;
        average += 3;
    }
};

template<class Value>
const Value* draw_row(Address table, u32 id) {
    return reinterpret_cast<const Value*>(reinterpret_cast<const Address*>(table)[id]);
}

bool pool(int products, const u32* ids, const Address* tables, const Address* sizes,
          const i32* den, Pooled& values) {
    for (int p = 0; p < products; ++p) {
        if (ids[p] >= sizes[p]) return false;
    }
    values = {};
    for (int p = 0; p < products; ++p) {
        const auto* entries = draw_row<u32>(tables[p], ids[p]);
        const i32* divisor = den + p * Samples;
        for (int j = 0; j < Samples; ++j) {
            const u32 entry = entries[j];
            values.micro[j] = static_cast<u16>(values.micro[j] + (entry & 255u));
            values.fp[j] = static_cast<u16>(values.fp[j] + ((entry >> 8) & 255u));
            values.rank[j] += static_cast<double>(entry >> 16) / divisor[j];
        }
    }
    for (double& value : values.rank) value /= products;
    return true;
}

void assess_roc(const Pooled& values, const Pooled& w, const u16* ref_micro,
                const u16* ref_fp, const double* ref_rank, const Outcomes& out) {
    out.observ[0] = values.micro[0];
    out.observ[1] = values.fp[0];
    out.observ[2] = values.rank[0];

    int micro_total = 0, fp_total = 0;
    double rank_total = 0.;
    int pass_micro = 0, pass_fp = 0, pass_auc = 0, only_fp = 0;
    for (int b = 0; b < Bytes; ++b) {
        unsigned vs24 = 0, over = 0, under = 0;
        for (int k = 0; k < 8; ++k) {
            const int j = 1 + 8 * b + k;
            const auto micro = values.micro[j];
            const auto fp = values.fp[j];
            const double rank = values.rank[j];
            const bool enough_micro = micro > ref_micro[j];
            const bool enough_fp = fp <= ref_fp[j];
            const bool enough_auc = rank - ref_rank[j] >= RankTolerance;
            vs24 = (vs24 << 1) | (enough_micro & enough_fp & enough_auc);
            over = (over << 1) | ((w.micro[j] > micro) & (w.fp[j] <= fp)
                                  & (w.rank[j] - rank >= RankTolerance));
            under = (under << 1) | ((micro > w.micro[j]) & (fp <= w.fp[j])
                                    & (rank - w.rank[j] >= RankTolerance));

            pass_micro += enough_micro;
            pass_fp += enough_fp;
            pass_auc += enough_auc;
            only_fp += enough_micro & !enough_fp & enough_auc;
            micro_total += micro;
            fp_total += fp;
            rank_total += rank;
        }
        out.vs24[b] = static_cast<u8>(vs24);
        out.over[b] = static_cast<u8>(over);
        out.under[b] = static_cast<u8>(under);
    }
    out.facets[0] = static_cast<i16>(pass_micro);
    out.facets[1] = static_cast<i16>(pass_fp);
    out.facets[2] = static_cast<i16>(pass_auc);
    out.facets[3] = static_cast<i16>(only_fp);
    out.average[0] = static_cast<double>(micro_total) / Resamples;
    out.average[1] = static_cast<double>(fp_total) / Resamples;
    out.average[2] = rank_total / Resamples;
}

void assess_ap(const double* values, const double* w, const double* ref, const Outcomes& out) {
    out.observ[0] = out.observ[1] = -1.;
    out.observ[2] = values[0];

    double total = 0.;
    for (int b = 0; b < Bytes; ++b) {
        unsigned vs24 = 0, over = 0, under = 0;
        for (int k = 0; k < 8; ++k) {
            const int j = 1 + 8 * b + k;
            const double ap = values[j];
            vs24 = (vs24 << 1) | (ap > ref[j]);
            over = (over << 1) | (w[j] > ap);
            under = (under << 1) | (ap > w[j]);
            total += ap;
        }
        out.vs24[b] = static_cast<u8>(vs24);
        out.over[b] = static_cast<u8>(over);
        out.under[b] = static_cast<u8>(under);
    }
    for (int i = 0; i < 4; ++i) out.facets[i] = -1;
    out.average[0] = out.average[1] = -1.;
    out.average[2] = total / Resamples;
}

}

extern "C" int structure_compare(std::size_t n, std::size_t roles, int products,
                                 const u32* ids, const Address* tables, const Address* sizes,
                                 const i32* den, const u16* ref_micro, const u16* ref_fp,
                                 const double* ref_rank, double* observ, u8* vs24, u8* over,
                                 u8* under, i16* facets, double* average) {
    if (roles < 5 || (products != 1 && products != 12 && products != 15)) return 1;
    Outcomes out{observ, vs24, over, under, facets, average};
    ref_micro += Reference;
    ref_fp += Reference;
    ref_rank += Reference;
    if (products == 1) {
        for (std::size_t row = 0; row < n; ++row) {
            if (ids[0] >= sizes[0]) return 2;
            const auto* w = draw_row<double>(tables[0], ids[0]);
            for (std::size_t role = 0; role < roles; ++role) {
                if (*ids >= sizes[0]) return 2;
                assess_ap(draw_row<double>(tables[0], *ids), w, ref_rank, out);
                ++ids;
                out.advance();
            }
        }
        return 0;
    }

    Pooled w, values;
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t role = 0; role < roles; ++role) {
            Pooled& current = role == 0 ? w : values;
            if (!pool(products, ids, tables, sizes, den, current)) return 2;
            assess_roc(current, w, ref_micro, ref_fp, ref_rank, out);
            ids += products;
            out.advance();
        }
    }
    return 0;
}
