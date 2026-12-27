// E003 R25. Validated contiguous FP32 inputs from mass.py.
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
constexpr int Limit = 576;
enum Mode { Mass = 0, Max = 1, Count = 2, Frozen = 3 };

struct Group {
    double mass = 0;
    float far = -1;
    int id = -1;
    int size = 0;

    double score(int mode) const {
        if (mode == Count) return size;
        if (mode == Max) return far;
        return mass;
    }
};

struct Stats {
    double last_score = 0, last_mass = 0;
    float last_distance = 0;
    std::int32_t last_owner = -1, last_size = 0;
    std::int32_t reassignments = 0, split_steps = 0, nonmax_steps = 0;
};

bool better(const Group& a, const Group& b, int mode) {
    if (a.score(mode) != b.score(mode)) return a.score(mode) > b.score(mode);
    if (a.far != b.far) return a.far > b.far;
    return a.id < b.id;
}
}  // namespace

extern "C" int mass_select(int n, int k, int mode, const float* a, const float* gram,
                           std::int64_t* order, Stats* stats) noexcept {
    if (n < 1 || n > Limit || k < 1 || k > n || mode < Mass || mode > Frozen ||
        !a || !gram || !order) return -1;
    if (stats) *stats = Stats{};
    int last = static_cast<int>(std::max_element(a, a + n) - a);
    order[0] = last;
    if (k == 1) return 0;

    std::array<float, Limit> d;
    std::array<int, Limit> owner{};
    std::array<Group, Limit> groups;
    std::fill_n(d.begin(), n, 3.0f);  // First assignment even when distance is 2.
    for (int step = 1; step < k; ++step) {
        const int ng = mode == Frozen ? std::min(step, 2) : step;
        std::fill_n(groups.begin(), ng, Group{});
        d[last] = -1;
        const float* row = gram + n * last;
        int global = -1;
        for (int i = 0; i < n; ++i) {
            if (d[i] < 0) continue;
            const float x = 1.0f - std::clamp(row[i], -1.0f, 1.0f);
            if (x < d[i]) {  // Equal distances keep the earliest selected center.
                d[i] = x;
                if (step <= ng) {
                    owner[i] = step - 1;
                    if (stats && step > 1) ++stats->reassignments;
                }
            }
            Group& g = groups[owner[i]];
            ++g.size;
            g.mass += static_cast<double>(d[i]);
            if (d[i] > g.far) {  // Row-major scan breaks ties by smallest id.
                g.far = d[i];
                g.id = i;
            }
            if (stats && (global < 0 || d[i] > d[global])) global = i;
        }
        int win = -1, active = 0;
        for (int j = 0; j < ng; ++j) {
            if (groups[j].size == 0) continue;
            ++active;
            if (win < 0 || better(groups[j], groups[win], mode)) win = j;
        }
        if (win < 0) return -2;
        const Group& g = groups[win];
        last = g.id;
        order[step] = last;
        if (stats) {
            stats->last_score = g.score(mode);
            stats->last_mass = g.mass;
            stats->last_distance = g.far;
            stats->last_owner = static_cast<std::int32_t>(order[win]);
            stats->last_size = g.size;
            stats->split_steps += active > 1;
            stats->nonmax_steps += global != last;
        }
    }
    return 0;
}
