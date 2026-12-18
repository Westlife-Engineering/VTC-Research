#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {

constexpr std::size_t draw_count = 2001;
constexpr std::size_t tile_size = 32;
constexpr std::size_t tile_count = (draw_count + tile_size - 1) / tile_size;
constexpr std::size_t numpy_block_size = 128;

template <class T>
struct alignas(32) DrawTile {
    T weights[tile_size]{};

    T& operator[](std::size_t i) { return weights[i]; }
    T operator[](std::size_t i) const { return weights[i]; }
};

struct Group {
    std::size_t rank;
    std::size_t normals_end;
    std::size_t positives_end;
};

struct OrderedGroups {
    std::vector<std::size_t> rows;
    std::vector<Group> positives;
    std::size_t group_count;

    void build(const std::vector<double>& scores, std::vector<std::size_t>& order,
               const std::uint8_t* labels) {
        std::sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
            return scores[left] > scores[right];
        });
        rows.clear();
        positives.clear();
        group_count = 0;
        std::size_t begin = 0;
        while (begin < order.size()) {
            std::size_t end = begin + 1;
            while (end < order.size() && scores[order[begin]] == scores[order[end]]) {
                ++end;
            }
            for (std::size_t i = begin; i < end; ++i) {
                if (!labels[order[i]]) {
                    rows.push_back(order[i]);
                }
            }
            const auto normals_end = rows.size();
            for (std::size_t i = begin; i < end; ++i) {
                if (labels[order[i]]) {
                    rows.push_back(order[i]);
                }
            }
            if (rows.size() > normals_end) {
                positives.push_back({group_count, normals_end, rows.size()});
            }
            ++group_count;
            begin = end;
        }
    }
};

struct Prefix {
    const OrderedGroups& ordered;
    const DrawTile<std::uint8_t>* weights;
    std::size_t row = 0;
    std::size_t next_positive = 0;
    DrawTile<int> total;
    DrawTile<int> positive;

    template <class T>
    void update_precision(const DrawTile<T>& current, DrawTile<double>& sum) {
        for (std::size_t i = 0; i < tile_size; ++i) {
            positive[i] += current[i];
            total[i] += current[i];
            // NumPy's nansum replaces the undefined precision at zero total with zero.
            const double precision = static_cast<double>(positive[i]) / std::max(1, total[i]);
            sum[i] += static_cast<double>(current[i]) * precision;
        }
    }

    void append(DrawTile<double>& sum) {
        const auto group = ordered.positives[next_positive++];
        for (; row < group.normals_end; ++row) {
            const auto& current = weights[ordered.rows[row]];
            for (std::size_t i = 0; i < tile_size; ++i) {
                total[i] += current[i];
            }
        }
        if (group.positives_end == group.normals_end + 1) {
            update_precision(weights[ordered.rows[row++]], sum);
        } else {
            DrawTile<int> current;
            for (; row < group.positives_end; ++row) {
                const auto& w = weights[ordered.rows[row]];
                for (std::size_t i = 0; i < tile_size; ++i) {
                    current[i] += w[i];
                }
            }
            update_precision(current, sum);
        }
    }

    bool before(std::size_t end) const {
        return next_positive < ordered.positives.size()
            && ordered.positives[next_positive].rank < end;
    }

    void sum(std::size_t begin, std::size_t end, DrawTile<double>& result) {
        if (!before(end)) {
            return;
        }
        const auto length = end - begin;
        if (length > numpy_block_size) {
            // NumPy splits long contiguous sums on an eight-element boundary.
            const auto mid = begin + (length / 2) / 8 * 8;
            sum(begin, mid, result);
            DrawTile<double> right;
            sum(mid, end, right);
            for (std::size_t i = 0; i < tile_size; ++i) {
                result[i] += right[i];
            }
            return;
        }
        if (length >= 8) {
            // Each score group keeps its original lane, even when its AP term is zero.
            std::array<DrawTile<double>, 8> lanes;
            const auto full = end - length % 8;
            while (before(full)) {
                append(lanes[(ordered.positives[next_positive].rank - begin) % 8]);
            }
            for (std::size_t i = 0; i < tile_size; ++i) {
                result[i] = ((lanes[0][i] + lanes[1][i]) + (lanes[2][i] + lanes[3][i]))
                          + ((lanes[4][i] + lanes[5][i]) + (lanes[6][i] + lanes[7][i]));
            }
        }
        while (before(end)) {
            append(result);
        }
    }
};

template <class Code>
int compute(const Code* codes, std::size_t code_count, std::size_t width,
            const double* scores, std::size_t choices, const std::uint8_t* labels,
            std::size_t image_count, const std::uint8_t* weights, double* output) {
    std::vector<DrawTile<std::uint8_t>> tiled(tile_count * image_count);
    for (std::size_t tile = 0; tile < tile_count; ++tile) {
        const auto count = std::min(tile_size, draw_count - tile * tile_size);
        for (std::size_t image = 0; image < image_count; ++image) {
            std::memcpy(tiled[tile * image_count + image].weights,
                        weights + image * draw_count + tile * tile_size, count);
        }
    }
    OrderedGroups groups;
    groups.rows.reserve(image_count);
    groups.positives.reserve(image_count);
    std::vector<double> recovered(image_count);
    std::vector<std::size_t> order(image_count);
    for (std::size_t c = 0; c < code_count; ++c) {
        const auto* code = codes + c * width + (width - image_count);
        for (std::size_t image = 0; image < image_count; ++image) {
            if (code[image] >= choices) {
                return 1;
            }
            recovered[image] = scores[image * choices + code[image]];
            if (!std::isfinite(recovered[image])) {
                return 2;
            }
            order[image] = image;
        }
        groups.build(recovered, order, labels);
        for (std::size_t tile = 0; tile < tile_count; ++tile) {
            Prefix prefix{groups, tiled.data() + tile * image_count};
            DrawTile<double> numerator;
            prefix.sum(0, groups.group_count, numerator);
            const auto count = std::min(tile_size, draw_count - tile * tile_size);
            double* row = output + c * draw_count + tile * tile_size;
            for (std::size_t i = 0; i < count; ++i) {
                const int denominator = prefix.positive[i];
                row[i] = denominator > 0
                    ? numerator[i] / denominator : std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    return 0;
}

}  // namespace

extern "C" int te_ap(const void* codes, std::size_t code_count, std::size_t width,
                     std::size_t code_bytes, const double* scores, std::size_t choices,
                     const std::uint8_t* labels, std::size_t image_count,
                     const std::uint8_t* weights, double* output) {
    try {
        if (code_bytes == 1) {
            return compute(static_cast<const std::uint8_t*>(codes), code_count, width,
                           scores, choices, labels, image_count, weights, output);
        }
        return compute(static_cast<const std::uint16_t*>(codes), code_count, width,
                       scores, choices, labels, image_count, weights, output);
    } catch (const std::bad_alloc&) {
        return 3;
    }
}
