// Consecutive additions along stable row order. Only columns are independent.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" int e006_prefix_means(
    int queries, int width, int dim, int levels, const float* bank,
    const std::int64_t* order, const std::int64_t* counts, float* output
) {
    if (queries <= 0 || width <= 0 || dim <= 0 || levels <= 0) {
        return 1;
    }
    for (int level = 0; level < levels; ++level) {
        if (counts[level] <= (level ? counts[level-1] : 0) || counts[level] > width) {
            return 2;
        }
    }
    std::vector<float> total(dim);
    for (int row = 0; row < queries; ++row) {
        std::fill(total.begin(), total.end(), 0.0f);
        std::int64_t start = 0;
        for (int level = 0; level < levels; ++level) {
            const auto end = counts[level];
            for (auto j = start; j < end; ++j) {
                const auto source = order[row * static_cast<std::int64_t>(width) + j];
                if (source < 0 || source >= width) {
                    return 3;
                }
                const auto* input = bank + source * dim;
                for (int i = 0; i < dim; ++i) {
                    total[i] += input[i];
                }
            }
            float* destination = output + (level * static_cast<std::int64_t>(queries) + row) * dim;
            for (int i = 0; i < dim; ++i) {
                destination[i] = total[i] / static_cast<float>(end);
            }
            start = end;
        }
    }
    return 0;
}
