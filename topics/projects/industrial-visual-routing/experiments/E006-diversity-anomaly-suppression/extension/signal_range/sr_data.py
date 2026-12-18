"""P37. All P9 routing inputs plus a signed tail/background range extension."""
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'threshold_surface'))
import su_grid as h
import su_run as parent
from su_grid import (AUTH, REF, DS, V, M, K, R, SPLITS, CP, ENDPOINTS, TRIPLES, LINES, FIELDS,
                     g, p, s, hf, rd, require, install, digest, hashfile, run_dir, load,
                     checked_csv, csv_rows, allocate)
from common6 import keyset, sha
from authority import END

TAG = 'range-of-risk'
ROOT = R / 'extension/signal_range'
OUT = HERE / 'results'
LOCK = ROOT / 'protocol.json'
study, m = rd.study, rd.m
KSET = m.TOP[:-1]
EXTRA = (-1.5, -.75, -.375, -.1875, -.09375, .375, .625, .875)
POWER = (-10, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 10)
GAIN = tuple(sorted(set(m.GAIN + EXTRA + tuple(v * 2.**e for e in POWER for v in (1, -1)))))
NEW = tuple(product(m.LAYERS, KSET, (g for g in GAIN if g not in m.GAIN)))
NAMES = tuple('TG%04d' % (i+1) for i in range(len(NEW)))
RISK = rd.RISKS + NAMES
LEVELS = tuple(sorted({*(j/10 for j in range(11)), .25, .325, .35, .375, .41, .42, .425, .43,
                       .435, .435696935861624, .44, .445, .45, .46, .475, .55, .65, .75}))
WIDTH = len(LEVELS)
require(len(set(RISK)) == len(RISK) and set(NAMES).isdisjoint(rd.RISKS) and len(KSET) == 13
        and WIDTH == 29 and len(NEW) == len(set(NEW)), 'full crossing')


def labels():
    rows = list(m.DESIGN.values())
    rows.append(dict(arm='mean4', family='mean4', field='four', level='', value='', threshold=''))
    for name, (label, k, knob) in zip(NAMES, NEW, strict=True):
        rows.append(dict(arm=name, family='tail', field=label, level=k, value=knob, threshold=''))
    require(tuple(v['arm'] for v in rows) == RISK, 'risk labels')
    return rows


def extend(query, normal, witness):
    """The same FP64 product-local operations as P9. Check all old cross-product entries."""
    n = len(normal)
    require(query.shape[1:] == normal.shape[1:] == (4, 576) and n >= 12, 'tail features')
    x = m.risk.normalized(np.concatenate((normal, query)).astype(np.float64), n, (0, 2))
    ans = np.empty((len(NEW), len(query)), np.float64)
    filled = 0
    for label, layers in m.LAYERS.items():
        feature = x[:, layers].mean(1)
        mu = feature.mean(1)
        ordered = np.sort(feature, axis=1)
        for k in KSET:
            peak = ordered[:, -k:].mean(1)
            for knob in GAIN:
                value = m.robust(peak-knob*mu, n)[n:]
                if knob in m.GAIN:
                    j = RISK.index(m.INDEX['tail', label, k, knob])
                    require(np.array_equal(witness[j], value), f'P9 equality {label} {k} {knob}')
                else:
                    require(NEW[filled] == (label, k, knob), 'extension order')
                    ans[filled] = value
                    filled += 1
    require(filled == len(NEW) and np.isfinite(ans).all(), 'complete finite gains')
    return ans


def fields(ph, d, stamp, axes, meta):
    previous = rd.fields(ph, d, stamp)
    refs, q = study.cohort(d, ph)
    require(meta[d][ph] == keyset(q) and previous.shape == (len(rd.RISKS), len(q)), 'upstream join')
    out = np.empty((len(RISK), len(q)), np.float64)
    out[:len(previous)] = previous
    x = study.open_column(d, ph, 'input')
    covered = np.zeros(len(q), bool)
    for cat in sorted(refs):
        ids = [i for i, v in enumerate(q) if v['category'] == cat]
        normal = study.reference(d, cat)
        require(len(normal) == len(refs[cat]) and not covered[ids].any() and
                not {q[i]['group_id'] for i in ids} & {v['group_id'] for v in refs[cat]}, 'independent support')
        out[len(previous):, ids] = extend(x[ids, :4], normal, previous[:, ids])
        covered[ids] = True
    require(covered.all() and np.isfinite(out).all() and
            all(np.array_equal(out[RISK.index(k)], axes[f'{k}-{ph}-{d}']) for k in h.RISK), 'P34 signals')
    return out


def prepare(original, verbose=True):
    base, _, axes = original
    meta = load(base / 'inputs.json')['datasets']
    stamp = study.check()
    blocks = {}
    for ph, d in SPLITS:
        blocks[ph, d] = fields(ph, d, stamp, axes, meta)
        if verbose:
            print('P37 features', ph, d, blocks[ph,d].shape, flush=True)
    require(stamp == study.check(), 'risk source changed')
    return blocks


def profile(blocks):
    series = labels()
    rows, seen = [], {}
    for j, info in enumerate(series):
        shared, native, _ = rd.grid(blocks, j)
        fp = digest([sha(blocks[k][j].tobytes()) for k in SPLITS])
        first = seen.setdefault(fp, j)
        require(all(np.array_equal(blocks[k][first], blocks[k][j]) for k in SPLITS), 'duplicate signal')
        rows.append(dict(index=j, **info, first=RISK[first], sha=fp, shared=len(shared),
                         **{d:len(native[d]) for d in DS}))
    require(sum(v['shared'] for v in rows[:len(rd.RISKS)]) == 20102875, 'P27 joint width')
    return rows


def inputs(blocks):
    source, signals, _, refs, exact = h.inputs()
    for ph, d in SPLITS:
        require(all(np.array_equal(blocks[ph, d][RISK.index(tag)], signals[tag][ph, d])
                    for tag in h.RISK), 'P34 reference join')
    return source, blocks, refs, exact


def arrays(data, j):
    source, blocks, refs, exact = data
    tag = RISK[j]
    grid = rd.grid(blocks, j)
    axis = {k: x[j] for k, x in blocks.items()}
    return (source, {tag:axis}, {tag:grid}, refs, exact), grid[0]


def tile(data, j, validate=None):
    tag = RISK[j]
    view, shared = arrays(data, j)
    books = {d:h.Library(view, tag, d) for d in DS}
    seq = []
    for i, u in enumerate(LEVELS):
        for comp in books.values():
            comp.update(u)
        row = h.reduce_state(books, shared, i)
        if validate is not None:
            validate(tag, i, u, shared, row)
        row['change'] += i * len(shared) * len(LINES)
        seq.append(row)
    out = {k:np.concatenate([r[k] for r in seq]) for k in seq[0]}
    return out, shared, {d:x.calls for d,x in books.items()}
