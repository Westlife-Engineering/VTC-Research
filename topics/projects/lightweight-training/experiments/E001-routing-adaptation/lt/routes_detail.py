"""Generalize NH02 Detail. Choose four paired reallocations when feasible."""
from __future__ import annotations



def _solve(peaks, rows, cols, expand, merge):
    """Exact DP at fixed counts. Ties follow NH01 phase then coarse indices."""
    best = None
    for phase in range(4):
        blocks = [(i, i + 1, i + cols, i + cols + 1)
                  for y in range(phase // 2, rows - 1, 2)
                  for x in range(phase % 2, cols - 1, 2)
                  for i in [y * cols + x]]
        if len(blocks) < merge:
            continue
        covered = {i for block in blocks for i in block}
        fringe = tuple(i for i in range(rows*cols) if i not in covered)
        # state -> (net value, coarse groups, sorted expanded tile ids)
        states = {(0, 0): (0., (), ())}
        for index, block in enumerate([*blocks, fringe]):
            ranked = sorted(block, key=peaks.__getitem__, reverse=True)
            options = [(0, n, sum(peaks[i] for i in ranked[:n]), (), tuple(ranked[:n]))
                       for n in range(min(len(block), expand) + 1)]
            if index < len(blocks):
                options.append((1, 0, -sum(peaks[i] for i in block), (block,), ()))
            updated = {}
            for (m, e), (value, coarse, hot) in states.items():
                for dm, de, gain, group, fine in options:
                    key = (m + dm, e + de)
                    if key[0] > merge or key[1] > expand:
                        continue
                    if key[0] + max(0, len(blocks) - index - 1) < merge:
                        continue
                    v = value + gain
                    old = updated.get(key)
                    if old is None or v >= old[0]:
                        candidate = (v, coarse + group, tuple(sorted(hot + fine)))
                        if old is None or v > old[0] or candidate[1:] < old[1:]:
                            updated[key] = candidate
            states = updated
        choice = states.get((merge, expand))
        if choice and (best is None or choice[0] > best[0]):
            best = choice
    if best is None:
        raise ValueError("no feasible Detail phase")
    return best


def detail_layout(scores, hw, k):
    """Return groups, same-anchor repeat sources and decision audit fields."""
    h, w = hw
    rows, cols = h // 2, w // 2
    tiles = [[i, i+1, i+w, i+w+1] for y in range(rows) for x in range(cols)
             for i in [2*y*w + 2*x]]
    border = [[i] for i in range(h*w) if i // w >= 2*rows or i % w >= 2*cols]
    delta, remainder = divmod(k - len(tiles) - len(border), 3)
    # Each additional matched pair uses five base tiles.
    expand, merge = max(0, delta), max(0, -delta)
    pairs = min(4, (rows//2)*(cols//2) - merge, (len(tiles) - expand - 4*merge)//5)
    if remainder or pairs < 0:
        raise ValueError(f"Detail cannot realize k={k} on {hw}")
    peaks = [max(scores[i] for i in tile) for tile in tiles]
    gain, coarse, hot = _solve(peaks, rows, cols, expand + pairs, merge + pairs)
    consumed = {j for g in coarse for j in g}
    spans = [(group, group) for group in border]
    for g in coarse:
        group = sorted(i for j in g for i in tiles[j])
        spans.append((group, group))
    for j, tile in enumerate(tiles):
        if j in hot:
            spans.extend(([i], tile) for i in tile)
        elif j not in consumed:
            spans.append((tile, tile))
    spans.sort(key=lambda s: s[0][0])
    if len(spans) != k:
        raise RuntimeError("Detail budget mismatch")
    return ([a for a, _ in spans], [b for _, b in spans],
            {"hot": list(hot), "coarse": [list(g) for g in coarse], "gain": gain})
