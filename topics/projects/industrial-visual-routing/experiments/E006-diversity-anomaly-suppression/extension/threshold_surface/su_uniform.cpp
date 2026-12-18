// Largest contiguous rectangles whose common successful draws clear every library's floor.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
constexpr int libraries = 3;
constexpr int bytes_per_library = 250;
constexpr int words_per_library = (bytes_per_library + 7) / 8;
constexpr int bytes_per_point = libraries * bytes_per_library;

struct Bits {
    std::array<std::array<uint64_t, words_per_library>, libraries> words;

    explicit Bits(const uint8_t* source) {
        for (int lib = 0; lib < libraries; ++lib) {
            words[lib].back() = 0;
            std::memcpy(words[lib].data(), source + lib * bytes_per_library, bytes_per_library);
        }
    }

    void intersect(const Bits& other) {
        for (int lib = 0; lib < libraries; ++lib) {
            for (int word = 0; word < words_per_library; ++word) {
                words[lib][word] &= other.words[lib][word];
            }
        }
    }
};

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target_clones("default", "popcnt")))
#endif
bool passes(const Bits& bits, int floor) {
    for (const auto& library : bits.words) {
        int count = 0;
        for (uint64_t word : library) count += __builtin_popcountll(word);
        if (count <= floor) return false;
    }
    return true;
}

struct Horizontal {
    int point;
    Bits common;
};

// Intersections have no inverse. Each stack's top caches its full intersection,
// so dropping the oldest row only requires a transfer when the front stack is empty.
class RowWindow {
public:
    explicit RowWindow(const std::vector<Horizontal>& rows) : rows(rows) {}

    void clear() {
        front.clear();
        back.clear();
    }

    void push(int row) { push(back, row); }

    void pop() {
        if (front.empty()) {
            while (!back.empty()) {
                push(front, back.back().row);
                back.pop_back();
            }
        }
        front.pop_back();
    }

    int first() const { return front.empty() ? back.front().row : front.back().row; }

    bool valid(int floor) const {
        if (front.empty()) return passes(back.back().common, floor);
        if (back.empty()) return passes(front.back().common, floor);
        Bits common = front.back().common;
        common.intersect(back.back().common);
        return passes(common, floor);
    }

private:
    struct Entry { int row; Bits common; };
    const std::vector<Horizontal>& rows;
    std::vector<Entry> front;
    std::vector<Entry> back;

    void push(std::vector<Entry>& stack, int row) {
        Entry entry{row, rows[row].common};
        if (!stack.empty()) entry.common.intersect(stack.back().common);
        stack.push_back(entry);
    }
};

struct Window {
    int top;
    int bottom;
    bool extends_left;
};

bool axis_valid(int size, const double* cuts) {
    if (size <= 0 || std::isnan(cuts[0]) || cuts[0] == -INFINITY) return false;
    for (int k = 1; k < size; ++k) {
        if (!(cuts[k] > cuts[k - 1])) return false;
    }
    return true;
}
}  // namespace

extern "C" int uniform_rectangles(int nu, int nt, const double* us, const double* ts,
                                 int n, const int32_t* rows, const int32_t* cols,
                                 const uint8_t* masks, int floor, int32_t* output,
                                 double* metrics) {
    if (!axis_valid(nu, us) || !axis_valid(nt, ts) || n < 0 || n > int64_t(nu)*nt) return 1;
    std::vector<int> offsets(std::size_t(nt) + 1, 0);
    std::vector<int> run_end(n);
    for (int at = 0, start = 0; at < n; ++at) {
        const int y = rows[at], x = cols[at];
        if (y < 0 || y >= nu || x < 0 || x >= nt ||
            (at && (y < rows[at - 1] || (y == rows[at - 1] && x <= cols[at - 1])))) return 2;
        ++offsets[x + 1];
        if (at + 1 == n || rows[at + 1] != y || cols[at + 1] != x + 1) {
            std::fill(run_end.begin() + start, run_end.begin() + at + 1, at + 1);
            start = at + 1;
        }
    }
    std::fill(output, output + 12, -1);
    std::fill(metrics, metrics + 3, -1.);
    if (n == 0 || floor >= 8 * bytes_per_library) return 0;

    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto next = offsets;
    std::vector<int> by_left(n);
    for (int at = 0; at < n; ++at) by_left[next[cols[at]]++] = at;

    std::array<std::array<int, 3>, 3> order{};
    auto record = [&](const Window& window, int left, int right) {
        const int top = window.top, bottom = window.bottom;
        const int a = std::max(1, top), b = bottom - int(!std::isfinite(us[bottom]));
        const int c = std::max(1, left), d = right - int(!std::isfinite(ts[right]));
        const bool finite = a <= b && c <= d;
        const double du = finite ? us[b] - us[a - 1] : 0.;
        const double dt = finite ? ts[d] - ts[c - 1] : 0.;
        const double scores[] = {
            double(bottom - top + 1) * (right - left + 1),
            finite ? du * dt : -1.,
            finite ? std::min(du * 1000., dt * 100.) : -1.,
        };
        // The binary histogram visits bottom and right in ascending order and
        // emits taller rectangles first at each bottom-right corner.
        const std::array<int, 3> rank{bottom, right, top};
        for (int k = 0; k < 3; ++k) {
            if (scores[k] > metrics[k] || (scores[k] >= 0. && scores[k] == metrics[k] && rank < order[k])) {
                metrics[k] = scores[k];
                order[k] = rank;
                int32_t* v = output + 4 * k;
                v[0] = k ? a : top;
                v[1] = k ? b : bottom;
                v[2] = k ? c : left;
                v[3] = k ? d : right;
            }
        }
    };

    auto record_ended = [&](const std::vector<Window>& before, const std::vector<Window>& after,
                            int left, int right) {
        auto next_row = after.begin();
        for (const auto& window : before) {
            if (window.extends_left) continue;
            while (next_row != after.end() && next_row->bottom < window.bottom) ++next_row;
            if (next_row == after.end() || next_row->bottom != window.bottom || next_row->top != window.top) {
                record(window, left, right);
            }
        }
    };

    // Only the spans for the current and previous left endpoints are retained.
    // At a fixed left endpoint, each stored window ends at a distinct occupied cell.
    std::vector<std::vector<Window>> prev_spans, spans;
    const std::vector<Window> empty;
    std::vector<Horizontal> horizontal;
    RowWindow vertical(horizontal);
    std::vector<int> live;
    for (int left = 0; left < nt; ++left) {
        if (offsets[left] == offsets[left + 1]) {
            for (auto& span : prev_spans) span.clear();
            continue;
        }
        for (auto& span : spans) span.clear();
        horizontal.clear();
        for (int at = offsets[left]; at < offsets[left + 1]; ++at) {
            const int point = by_left[at];
            horizontal.push_back({point, Bits(masks + std::size_t(point) * bytes_per_point)});
        }
        live.resize(horizontal.size());
        std::iota(live.begin(), live.end(), 0);

        int width = 0;
        for (; width < nt - left && !live.empty(); ++width) {
            if (std::size_t(width) == spans.size()) spans.emplace_back();
            auto& current = spans[width];
            const auto& previous_left = std::size_t(width) + 1 < prev_spans.size()
                ? prev_spans[width + 1] : empty;
            auto neighbor = previous_left.begin();
            int kept = 0, bottom = -2;
            vertical.clear();
            for (int row : live) {
                auto& entry = horizontal[row];
                if (width >= run_end[entry.point] - entry.point) continue;
                if (width) {
                    const std::size_t point = entry.point + width;
                    entry.common.intersect(Bits(masks + point * bytes_per_point));
                }
                if (!passes(entry.common, floor)) continue;
                live[kept++] = row;

                const int y = rows[entry.point];
                if (y != bottom + 1) vertical.clear();
                bottom = y;
                vertical.push(row);
                while (!vertical.valid(floor)) vertical.pop();
                const int top = rows[horizontal[vertical.first()].point];
                while (neighbor != previous_left.end() && neighbor->bottom < bottom) ++neighbor;
                const bool extends_left = neighbor != previous_left.end() &&
                    neighbor->bottom == bottom && neighbor->top == top;
                current.push_back({top, bottom, extends_left});
            }
            live.resize(kept);
            if (width) record_ended(spans[width - 1], current, left, left + width - 1);
        }
        record_ended(spans[width - 1], empty, left, left + width - 1);
        prev_spans.swap(spans);
    }
    return 0;
}
