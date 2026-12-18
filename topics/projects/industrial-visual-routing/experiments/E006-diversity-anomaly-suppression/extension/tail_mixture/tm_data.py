"""P39 product-local weighted tails and the shared P34/P37 CPU scan."""
from itertools import product
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'signal_range'))
import sr_data as sr
import sr_run as prior_scan
from sr_data import (AUTH, REF, DS, V, M, K, R, SPLITS, CP, ENDPOINTS, TRIPLES, LINES, FIELDS,
                     g, p, s, hf, rd, require, install, digest, hashfile, run_dir, load,
                     checked_csv, csv_rows, allocate, keyset, sha, h, parent, study, m, END)

TAG = 'weighted-tail'
ROOT = R / 'extension/tail_mixture'
OUT = HERE / 'results'
LOCK = ROOT / 'protocol.json'
DENOMINATOR = 20
WEIGHTS = tuple((i, j) for i in range(DENOMINATOR + 1) for j in range(DENOMINATOR + 1 - i))
GAIN = (-4., -2., -1.5, -1., -.75, -.5, -.375, -.25, -.1875, -.125, -.0625, 0., .125, .25, 1.)
SETTINGS = tuple((i, j, gain) for (i, j), gain in product(WEIGHTS, GAIN))
RISK = NAMES = tuple(f'TM{i:04d}' for i in range(1, len(SETTINGS) + 1))
DESIGN = dict(zip(RISK, SETTINGS, strict=True))
LEVELS = (0., .35, .4, .42, .425, .43, .435, .435696935861624, .44, .445, .45, .46, .475, .5, 1.)
WIDTH = len(LEVELS)
VERTEX_K = {(DENOMINATOR, 0): 1, (0, 0): 2, (0, DENOMINATOR): 3}
_P37_EXTRA = dict(zip(sr.NEW, sr.NAMES, strict=True))
VERTICES = {
    key: (m.INDEX['tail', 'four', VERTEX_K[i, j], gain] if gain in m.GAIN
          else _P37_EXTRA['four', VERTEX_K[i, j], gain])
    for key, (i, j, gain) in DESIGN.items() if (i, j) in VERTEX_K
}
SMOKE_SETTINGS = ((0, 0, -.5), (0, 20, -.25), (20, 0, 0.), (5, 5, -.5))
SMOKE_INDICES = tuple(SETTINGS.index(item) for item in SMOKE_SETTINGS)
require(len(WEIGHTS) == 231 and len(DESIGN) == len(set(SETTINGS)) == 3465
        and len(set(VERTICES.values())) == 45 and set(VERTICES.values()) <= set(sr.RISK)
        and WIDTH == 15 and tuple(sorted(set(LEVELS))) == LEVELS and set(LEVELS) <= set(sr.LEVELS),
        'P39 scientific crossing')


def labels():
    return [dict(arm=key, family='weighted-tail', field='four', i=i, j=j, g=gain,
                 p37=VERTICES.get(key, '')) for key, (i, j, gain) in DESIGN.items()]


def mix(peaks, i, j):
    """Calculate the registered FP64 mixture, using the original tails at vertices."""
    vertex = VERTEX_K.get((i, j))
    if vertex is not None:
        return peaks[vertex - 1]
    first, second, third = peaks
    return (i * first + (DENOMINATOR - i - j) * second + j * third) / DENOMINATOR


def extend(query, normal, indices=range(len(RISK))):
    n = len(normal)
    require(query.shape[1:] == normal.shape[1:] == (4, 576) and n >= 12, 'tail features')
    x = m.risk.normalized(np.concatenate((normal, query)).astype(np.float64), n, (0, 2))
    feature = x[:, m.LAYERS['four']].mean(1)
    background = feature.mean(1)
    ordered = np.sort(feature, axis=1)
    peaks = tuple(ordered[:, -k:].mean(1) for k in range(1, 4))
    result = np.empty((len(indices), len(query)), np.float64)
    last = None
    for pos, idx in enumerate(indices):
        i, j, gain = SETTINGS[idx]
        if last != (i, j):
            tail = mix(peaks, i, j)
            last = i, j
        result[pos] = m.robust(tail - gain * background, n)[n:]
    require(np.isfinite(result).all(), 'finite P39 risk')
    return result


def same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(
        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))


def fields(ph, d, axes, meta, indices=range(len(RISK))):
    refs, query = study.cohort(d, ph)
    require(meta[d][ph] == keyset(query), 'P39 upstream join')
    features = study.open_column(d, ph, 'input')
    scores = np.empty((len(indices), len(query)), np.float64)
    covered = np.zeros(len(query), bool)
    for cat in sorted(refs):
        ids = [j for j, row in enumerate(query) if row['category'] == cat]
        normal = study.reference(d, cat)
        require(len(normal) == len(refs[cat]) and not covered[ids].any()
                and not {query[j]['group_id'] for j in ids} & {row['group_id'] for row in refs[cat]},
                'independent support')
        scores[:, ids] = extend(features[ids, :4], normal, indices)
        covered[ids] = True
    require(covered.all() and np.isfinite(scores).all(), 'complete P39 risk')
    for pos, idx in enumerate(indices):
        source = VERTICES.get(RISK[idx])
        if source is not None:
            require(same_bits(scores[pos], axes[f'{source}-{ph}-{d}']),
                    f'P37 vertex risk {RISK[idx]} {source} {ph} {d}')
    return scores


def prepare(original, verbose=True, *, prior=None, indices=range(len(RISK))):
    prior = prior_scan.open_grid() if prior is None else prior
    meta = load(original[0] / 'inputs.json')['datasets']
    require(meta == load(prior[0] / 'inputs.json')['datasets'], 'P37 cohort alignment')
    stamp = study.check()
    blocks = {}
    for ph, d in SPLITS:
        cp = f'{CP}-{ph}-{d}'
        require(same_bits(original[2][cp], prior[2][cp]), f'P37 CP31 {ph} {d}')
        blocks[ph, d] = fields(ph, d, prior[2], meta, indices)
        if verbose:
            print('P39 features', ph, d, blocks[ph, d].shape, flush=True)
    require(stamp == study.check(), 'risk source changed')
    return blocks


def profile(blocks):
    rows, seen = [], {}
    for j, info in enumerate(labels()):
        shared, native, _ = rd.grid(blocks, j)
        fp = digest([sha(blocks[k][j].tobytes()) for k in SPLITS])
        first = seen.setdefault(fp, j)
        require(all(same_bits(blocks[k][first], blocks[k][j]) for k in SPLITS), 'duplicate signal')
        rows.append(dict(index=j, **info, first=RISK[first], sha=fp, shared=len(shared),
                         **{d:len(native[d]) for d in DS}))
    return rows


def inputs(blocks):
    source, _, _, refs, exact = h.inputs()
    return source, blocks, refs, exact


# Reuse the scanner with an isolated set of risk labels and CP coordinates.
_scan = dict(vars(sr), RISK=RISK, LEVELS=LEVELS, __name__=__name__)
arrays = FunctionType(sr.arrays.__code__, _scan, 'arrays')
_scan['arrays'] = arrays
tile = FunctionType(sr.tile.__code__, _scan, 'tile', sr.tile.__defaults__)
