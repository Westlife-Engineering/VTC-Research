"""Append same-image component/background diagnostics after the original AP scorer.

Only this module's pixel service installs the wrapper. Nothing here is imported by
the RGB worker. See PIXEL.md for the denominators and exact fractional cutoff.
"""
from __future__ import annotations

from functools import lru_cache, partial
import hashlib
import math
import sys

import numpy as np
import torch

from signalops import pixels, worker
from signalops.provenance import ROOT, digest, elapsed, read, sha, t0, write
from signalops.score import components
from signalops.windows import sort_u32


VERSION = 'component_bg_v1'


@lru_cache(maxsize=1)
def _development():
    """Only the preverified P2b query lists can reach the AP scorer in this service."""
    pool = read(ROOT / 'meta/pool.json')
    if digest(pool) != read(ROOT / 'meta/prepared.json')['scope']:
        raise ValueError('development roster fingerprint changed')
    source = pixels.source()
    seen = set()
    tiny = 0
    for category, spec in pool.items():
        for uid in spec['queries']:
            row = source[uid]
            if uid in seen or row['role'] != 'dev' or row['category'] != category:
                raise ValueError('invalid development roster')
            seen.add(uid)
            tiny += int(row['tiny'])
    if len(seen) != 926 or tiny != 388:
        raise ValueError('incomplete P2b development roster')
    return pool


def _check_request(req):
    pool = _development()
    uids = [q['uid'] for q in req['queries']]
    if not uids or not req['methods'] or len(set(req['methods'])) != len(req['methods']):
        raise ValueError('empty or repeated request')
    category = pixels.source()[uids[0]]['category']
    spec = pool[category]
    if (uids != spec['queries'] or req['native'] != [spec['width'], spec['height']]
            or [r['uid'] for r in req['support']] != spec['cal']):
        raise ValueError('wrong development queries, calibration or geometry')
    return tuple(uids)


def _components(mask):
    """Flat foreground positions, contiguous by E002 component, in canonical ID order."""
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.any() or mask.all():
        raise ValueError('expected a nonempty native defect mask with background')
    width = mask.shape[1]
    indices, sizes = [], []
    for i, (info, integral) in enumerate(components(mask), 1):
        # Restrict each bounding box to this component. Other defects can share its box.
        region = np.diff(np.diff(integral, axis=0), axis=1)
        y, x = np.nonzero(region)
        if info['component'] != i or len(y) != info['pixels'] or not len(y):
            raise ValueError('inconsistent E002 component')
        indices.append((y + info['top']) * width + x + info['left'])
        sizes.append(len(y))
    return np.concatenate(indices).astype(np.int64, copy=False), tuple(sizes)


@lru_cache(maxsize=388)
def _layout(uids, i):
    """Reuse the AP scorer's exact native GT join. Cache sparse CPU coordinates only."""
    row = pixels.source()[uids[i]]
    if row['role'] != 'dev' or not row['tiny'] or not row['label']:
        raise ValueError('expected a tiny development query')
    h, w = row['height'], row['width']
    pos, total, _ = pixels.positives(uids)
    start = i*h*w
    a, b = np.searchsorted(pos, [start, start+h*w])
    if total != len(uids)*h*w or b-a != row['mask_pixels']:
        raise ValueError('native AP foreground count mismatch')
    selected = pos[a:b].astype(np.int64) - start
    mask = np.zeros((h, w), dtype=bool)
    mask.reshape(-1)[selected] = True
    indices, sizes = _components(mask)
    if not np.array_equal(np.sort(indices), selected):
        raise ValueError('component union differs from AP foreground')
    return indices, sizes


def _component_rates(pixels_in_region, background, threshold, bg_above, bg_equal, counts):
    wins, ties, above, equal = map(int, counts)
    area = int(pixels_in_region)
    total = area * background
    quota = background - 100 * bg_above
    if not (0 < quota <= 100 * bg_equal and 0 <= wins <= wins+ties <= total
            and 0 <= above <= above+equal <= area):
        raise ValueError('inconsistent background rank counts')
    # Integer pair counts and a rational threshold split. Round only at the final division.
    return dict(pixels=area, background=background, wins=wins, ties=ties,
                win=wins/total, tie=ties/total, auc=(2*wins+ties)/(2*total),
                bg_threshold=threshold, bg_above=bg_above, bg_equal=bg_equal,
                above=above, equal=equal,
                top01=(above*100*bg_equal + equal*quota)/(area*100*bg_equal))


@torch.no_grad()
def _rank(native, indices, sizes):
    """Evaluate every component against the same background, one FP32 map at a time."""
    n = indices.numel()
    background = native.numel() - n
    if (native.ndim != 2 or native.dtype != torch.float32 or native.numel() >= 2**31
            or indices.ndim != 1 or indices.dtype != torch.long or indices.device != native.device
            or not sizes or min(sizes) <= 0 or sum(sizes) != n or background < 1):
        raise ValueError('invalid native response or foreground geometry')
    # Never mutate the input. Canonical +0 makes descending unsigned FP32 bit order
    # identical to descending real order for all validated native scores.
    flat = native.reshape(-1) + 0.0
    minimum, maximum = torch.aminmax(flat)
    positive = flat.index_select(0, indices)
    flat.index_fill_(0, indices, float('inf'))
    # All masked positions sort first. The remaining entries are exclusively background.
    ordered = sort_u32(flat) if flat.is_cuda else torch.sort(flat, descending=True).values
    bg = ordered[n:]
    cutoff = bg[(background-1)//100]
    # Negating descending scores permits ordinary ascending lower/upper bounds.
    lookup = torch.cat((positive, cutoff.reshape(1)))
    lower, probes = -bg, -lookup
    greater = torch.searchsorted(lower, probes, right=False)
    at_least = torch.searchsorted(lower, probes, right=True)
    table = torch.stack((background-at_least, at_least-greater,
                         lookup > cutoff, lookup == cutoff), dim=1)
    # One host transfer. All per-pixel counts fit int32 and are exactly representable
    # by float64. Reduce by the original component boundaries with integer arithmetic.
    head = torch.stack((minimum, maximum, cutoff)).double()
    packed = torch.cat((head, table.flatten().double())).cpu().numpy()
    low, high, threshold = map(float, packed[:3])
    if not (0 <= low <= threshold <= high and math.isfinite(high)):
        raise ValueError('nonfinite or negative native response')
    counts = packed[3:].astype(np.int64).reshape(n+1, 4)
    bg_less, bg_equal = map(int, counts[-1, :2])
    bg_above = background - bg_less - bg_equal
    starts = np.cumsum((0, *sizes[:-1]), dtype=np.int64)
    totals = np.add.reduceat(counts[:-1], starts, axis=0, dtype=np.int64)
    return [_component_rates(area, background, threshold, bg_above, bg_equal, values)
            for area, values in zip(sizes, totals, strict=True)]


def _maps(path, shape):
    if path.stat().st_size != 4 * math.prod(shape):
        raise ValueError(f'incomplete scratch response {path.name}')
    return np.memmap(path, mode='c', dtype=np.float32, shape=shape)


@torch.no_grad()
def _ranking(req, queries, scratch, uids, device):
    w, h = req['native']
    ew, eh = req['size']
    maps = {m: _maps(scratch / (m+'.f32'), (len(uids), eh, ew)) for m in req['methods']}
    methods = {m: [] for m in maps}
    images = regions = 0
    for i, (uid, pred) in enumerate(zip(uids, queries, strict=True)):
        if pred['uid'] != uid or pred['methods'].keys() != maps.keys():
            raise ValueError('prediction order or methods changed')
        if not pixels.source()[uid]['tiny']:
            continue
        coords, sizes = _layout(uids, i)
        indices = torch.from_numpy(coords).to(device=device)
        images += 1
        regions += len(sizes)
        for method, values in maps.items():
            raw = values[i]
            if hashlib.sha256(memoryview(raw)).hexdigest() != pred['methods'][method]['map_sha256']:
                raise ValueError(f'response bytes differ from seal: {uid}/{method}')
            native = pixels.to_native(torch.from_numpy(raw).to(device=device), h, w)
            rows = _rank(native, indices, sizes)
            methods[method].extend(dict(uid=uid, component=j, **r) for j, r in enumerate(rows, 1))
            del native
    if any(len(rows) != regions for rows in methods.values()):
        raise ValueError('incomplete component ranking')
    return dict(version=VERSION, images=images, regions=regions, methods=methods)


def score(directory, scratch, *, original, device='cuda'):
    """The dispatcher hashes the final pixel.json only after this function returns."""
    target = directory / 'pixel.json'
    if target.exists() or (directory / 'done.json').exists():
        raise ValueError('refusing to replace an existing pixel receipt')
    req = read(directory / 'request.json')
    uids = _check_request(req)
    original_result = original(directory, scratch)
    start = t0()
    result = read(target)
    current, preds = pixels.sealed_predictions(directory)
    pos, total, gt = pixels.positives(uids)
    if (req != current or original_result != result or 'ranking' in result
            or result['seal'] != sha(directory / 'seal.json') or set(result['ap']) != set(req['methods'])
            or (result['n'], result['positive'], result['pixels'], result['gt']) != (len(uids), len(pos), total, gt)):
        raise ValueError('original AP receipt or seal mismatch')
    ranking = _ranking(req, preds[len(req['support']):], scratch, uids, device)
    result['ranking'] = dict(**ranking, time=elapsed(start))
    write(target, result)
    return result


def main():
    if sys.argv[1:] != ['pixel']:
        raise SystemExit('usage: python -m redistribution.pixel pixel')
    original = pixels.score
    try:
        pixels.score = partial(score, original=original)
        return worker.main()
    finally:
        pixels.score = original


if __name__ == '__main__':
    sys.exit(main())
