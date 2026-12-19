// E006 efficiency/advance.cpp with a runtime grid and budget. Use the shared
// E006 helpers for initial directed distances and both scale-preserving maps.
#include "cross_routes.cpp"

namespace {
struct Track {
    const float *dist, *gram, *anomaly, *res_dist, *res_sim, *schedule;
    int64_t *order;
    const int height, width, n, k;
    const float lambda;
    int step = 0;
    std::vector<int> active, positive;
    std::vector<float> base, adjusted, cover, raw;
    ScaleMap diversity_scale{n}, cover_scale{n};

    Track(const float *d, const float *g, const float *a, const float *rd, const float *rs,
          const float *beta, int64_t *out, float lam, int h, int w, int budget)
        : dist(d), gram(g), anomaly(a), res_dist(rd), res_sim(rs), schedule(beta),
          order(out), height(h), width(w), n(h * w), k(budget), lambda(lam), active(n), base(first_diversity(n, d)),
          adjusted(rd ? first_diversity(n, rd) : std::vector<float>()), cover(n), raw(n) {
        std::iota(active.begin(), active.end(), 0);
        positive.reserve(n);
    }

    void update(int chosen) {
        for (int i : active) {
            float d = dist[n * chosen + i];
            base[i] = step == 1 ? d : std::min(base[i], d);
            if (res_dist) {
                d = res_dist[n * chosen + i];
                adjusted[i] = step == 1 ? d : std::min(adjusted[i], d);
            }
        }
        if (!schedule) return;
        const int y = chosen / width, x = chosen % width;
        for (int j = std::max(0, y-1); j <= std::min(height-1, y+1); ++j) {
            for (int l = std::max(0, x-1); l <= std::min(width-1, x+1); ++l) {
                const int i = j * width + l;
                if (i == chosen) continue;
                const float gain = std::max(0.f, gram[n * chosen + i]) * anomaly[chosen];
                cover[i] = std::max(cover[i], gain);
                if (res_sim) {
                    const float next = gain * std::max(0.f, res_sim[n * chosen + i]);
                    raw[i] = std::max(raw[i], next);
                }
            }
        }
    }

    int advance(int stop) {
        if (stop <= step || stop > k) return -1;
        while (step < stop) {
            const float *d = res_dist ? diversity_scale.assign(active, base, adjusted) : nullptr;
            if (!d) d = base.data();
            const float *c = nullptr;
            if (res_sim) {
                positive.clear();
                for (int i : active) if (cover[i] > 0.f) positive.push_back(i);
                c = cover_scale.assign(positive, cover, raw);
            }
            if (!c) c = cover.data();
            const float beta = schedule ? schedule[step] : 0.f;
            float best = -std::numeric_limits<float>::infinity();
            auto winner = active.begin();
            for (auto it = active.begin(); it != active.end(); ++it) {
                const int i = *it;
                const float score = d[i] + lambda * std::max(0.f, anomaly[i] - beta * c[i]);
                if (score > best) {
                    best = score;
                    winner = it;
                }
            }
            int chosen = *winner;
            active.erase(winner);
            order[step++] = chosen;
            // State includes the last step of a paused prefix, even if discarded.
            if (step < k) update(chosen);
        }
        return step;
    }
};
}

extern "C" Track *new_track(const float *d, const float *g, const float *a,
                            const float *rd, const float *rs, const float *beta,
                            int64_t *order, float lam, int height, int width, int budget) {
    return new Track(d, g, a, rd, rs, beta, order, lam, height, width, budget);
}
extern "C" int advance(Track *track, int stop) { return track->advance(stop); }
extern "C" void release_track(Track *track) { delete track; }
