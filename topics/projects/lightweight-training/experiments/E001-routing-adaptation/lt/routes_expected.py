"""B6. Predict a missing part from the relative positions of normal landmarks."""
from functools import lru_cache

import torch
from torch.nn import functional as F


# Prefer no motion if the alignment is ambiguous. Remaining ties use raster order.
SHIFTS = [(0, 0)] + [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


@lru_cache(maxsize=16)
def _neighbors(hw):
    h, w = hw
    return [[(y + dy)*w + x + dx if 0 <= y + dy < h and 0 <= x + dx < w else -1
             for dy, dx in SHIFTS] for y in range(h) for x in range(w)]


def _candidates(grid, w, contrast, match, shuffle):
    # Eight-neighbor maxima, strict on the earlier side of a tie.
    peaks = [i for i, s in enumerate(contrast) if s > 0 and
             all(j < 0 or (s, -i) > (contrast[j], -j) for j in grid[i][1:])]
    if len(peaks) < 3:
        return
    for i in peaks:
        y, x = divmod(i, w)
        others = sorted((j for j in peaks if i != j),
                        key=lambda j: ((j//w-y)**2 + (j%w-x)**2, j))
        if shuffle:
            shift = len(others) // 2
            others = others[shift:] + others[:shift]
        a, b = others[:2]
        # Estimate a common translation using only the two neighboring landmarks.
        valid = [t for t in range(len(SHIFTS)) if min(grid[p][t] for p in (i, a, b)) >= 0]
        t = max(valid, key=lambda u: match[a][u] + match[b][u])
        reliability = max(0., (match[a][t] + match[b][t]) / 2)
        deficit = max(0., 1 - max(match[i]))
        score = contrast[i] * deficit * reliability
        if score > 0:
            yield score, i, [grid[p][t] for p in (i, a, b)]


def expected(name, hw, refs, similarity, fallback, k):
    grid = _neighbors(hw)
    device = similarity.device
    shifts = torch.tensor(grid, device=device)
    # [reference location, candidate displacement] for each normal support.
    ids = torch.arange(len(grid), device=device)[:, None]
    cross = [j for j, (dy, dx) in enumerate(SHIFTS) if abs(dy) + abs(dx) == 1]
    adjacent = shifts[:, cross]
    candidates = []
    for support, ref in enumerate(refs):
        z = F.normalize(ref["z"].float(), dim=-1)
        edge = 1 - (z @ z.T)[ids, adjacent]
        contrast = edge.masked_fill(adjacent < 0, 0).sum(-1) / (adjacent >= 0).sum(-1).clamp_min(1)
        match = similarity[shifts, support, ids].masked_fill(shifts < 0, -torch.inf)
        for score, peak, loc in _candidates(grid, hw[1], contrast.tolist(), match.tolist(),
                                            name == "expected_shuffle"):
            candidates.append((-score, loc[0], support, peak, loc[1:]))
    # Strongest support wins a collision. Preserve identical centers in the ablation.
    chosen = {}
    for neg, center, support, peak, neighbors in sorted(candidates):
        if center not in chosen:
            chosen[center] = dict(center=center, support=support, peak=peak,
                                  neighbors=neighbors, score=-neg)
        if len(chosen) >= max(1, k//6):
            break
    order = list(chosen)
    if name != "expected_center":
        order.extend(j for item in chosen.values() for j in item["neighbors"])
    selected = list(dict.fromkeys(order + fallback))[:k]
    return selected, list(chosen.values())
