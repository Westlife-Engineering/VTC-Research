"""P38/P41 replay using the native P34 threshold sweep and intervention predicates."""

from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
import os
from pathlib import Path
import sys
from types import FunctionType

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'threshold_surface'))
import su_grid as native
import su_run

from common6 import cohort, hashfile, keyset, load, require, run_dir


RISKS = native.RISK
FIELDS = native.FIELDS
OLD = ('A5_side_3', 'A5_side_5')
PHASES = ('cal', 'test')
RISK_MIN = {'P38': 1., 'P41': 1.15}
CP_MAX = {'P38': {'CP31': .45}, 'P41': {'CP31': .44, 'CP30': .36}}
BRANCHES = {
    'P38': (OLD[0], *(f'DS{i:03d}' for i in range(1, 75))),
    'P41': (*OLD, *(f'WM{i:03d}' for i in range(1, 10))),
}
EXPECTED = {
    'P38': (558, 379, 211, 431, 560, 153),
    'P41': (368, 310, 167, 309, 485, 122),
}
ACCEPT = {
    'P38': 'extension.diffuse_scale.ds_accept',
    'P41': 'extension.window_mixture.wm_accept',
}


@dataclass(frozen=True)
class Inputs:
    stage: str
    pilot: bool
    signals: dict
    grids: dict
    source: dict
    endpoints: tuple
    lines: tuple
    refs: dict
    exact: tuple
    evidence: dict
    _observed: dict


@lru_cache(maxsize=1)
def _verify_archive():
    return native.install()


def _supported(stage, signals, split):
    risk = np.maximum.reduce([signals[z][split] for z in RISKS])
    concentration = np.logical_or.reduce(
        [signals[cp][split] < top for cp, top in CP_MAX[stage].items()])
    return (risk >= RISK_MIN[stage]) & concentration


def _signed_scores(stage, rows, observed, endpoints, evidence):
    accept = import_module(ACCEPT[stage])
    plan = accept.plan
    stamp = plan.check()
    protocol_hash = hashfile(plan.LOCK)
    evidence[str(plan.LOCK)] = protocol_hash
    fresh = tuple(x for x in BRANCHES[stage] if x not in OLD)
    result = {}
    for ph, d in native.SPLITS:
        split = ph, d
        columns = tuple(plan.columns(ph))
        require(len(columns) == len(set(columns)) and columns[-len(fresh):] == fresh
                and set(endpoints) <= set(columns), f'{stage} score columns {split}')
        folder = run_dir(plan.tag(ph, d))
        mark, path = folder / 'accepted.json', folder / 'scores.npy'
        signed_hash = hashfile(mark)
        receipt = load(mark)
        query, scores = accept.load_scores(ph, d, stamp)
        keep = observed[split]
        selected = [x for x, yes in zip(rows[split], keep, strict=True) if yes]
        require(list(query) == rows[split] and scores.dtype == np.float64
                and scores.shape == (len(query), len(columns)) and np.isfinite(scores).all()
                and receipt['order'] == keyset(query) and tuple(receipt['arms']) == columns,
                f'{stage} score and source order {split}')
        require(receipt['observed'] == int(keep.sum()) and receipt['observed_order'] == keyset(selected)
                and receipt['fallback_images'] == len(query) - len(selected)
                and receipt['fallback_arm'] == OLD[0],
                f'{stage} score receipt support {split}')
        require(np.all(scores[~keep, -len(fresh):] == scores[~keep, columns.index(OLD[0])][:, None]),
                f'{stage} fallback contents {split}')
        require(hashfile(mark) == signed_hash and hashfile(path) == receipt['scores_sha256'],
                f'{stage} score receipt changed {split}')
        evidence[str(mark)] = signed_hash
        evidence[str(path)] = receipt['scores_sha256']
        result[split] = scores[:, [columns.index(x) for x in endpoints]]
    require(hashfile(plan.LOCK) == protocol_hash, f'{stage} protocol changed')
    return result


def inputs(stage, pilot=False):
    """Load original ordered E006 inputs and, outside pilots, signed stage scores."""
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'branch grid requires CPU-only visibility')
    require(stage in BRANCHES and type(pilot) is bool, 'invalid branch stage or pilot')
    _verify_archive()
    base, receipt, axes = su_run.open_grid()
    (cache, raw, meta, _, refs, exact), _ = native.g.support()
    concentration = native.g.cd
    cp_run = run_dir(concentration.TAG)
    kernel_source = native.sk.SOURCE
    kernel_binary = native.sk._library_path(hashfile(kernel_source))
    parents = [native.LOCK, base / 'config.json', base / 'accepted.json', base / 'inputs.json',
               base / 'axes.npz', run_dir(native.g.TAG) / 'accepted.json',
               native.pre.DEST / 'accepted.json', cp_run / 'accepted.json',
               cp_run / 'inputs.json', cp_run / 'inputs.npz', kernel_source, kernel_binary]
    evidence = {str(path): hashfile(path) for path in parents}
    require(evidence[str(base / 'inputs.json')] == receipt['inputs']
            and evidence[str(base / 'axes.npz')] == load(base / 'inputs.json')['axes'],
            'P34 axes or input receipt changed')
    signals, grids = {}, {}
    for tag in (*RISKS, *CP_MAX[stage]):
        if tag in RISKS:
            signals[tag] = {k: x[0][native.g.RISK.index(tag)] for k, x in cache.items()}
        else:
            signals[tag] = {k: x[1][native.g.CODES.index(tag)] for k, x in cache.items()}
        grids[tag] = native.rd.grid({k: x[None] for k, x in signals[tag].items()}, 0)
        shared = grids[tag][0]
        require(np.isposinf(shared[-1]) and np.isfinite(shared[:-1]).all()
                and (np.diff(shared) > 0).all()
                and (tag not in RISKS or len(shared) == 16400),
                f'{tag} full native axis')
        if tag != 'CP30':
            require(np.array_equal(shared, axes[tag])
                    and all(np.array_equal(x, axes[f'{tag}-{ph}-{d}'])
                            for (ph, d), x in signals[tag].items()), f'{tag} P34 axis alignment')

    branches = OLD if pilot else BRANCHES[stage]
    lines = tuple((lo, up, b) for lo, up in native.BACKGROUNDS for b in branches)
    endpoints = tuple(dict.fromkeys(x for line in lines for x in line))
    rows, observed = {}, {}
    for split, expected in zip(native.SPLITS, EXPECTED[stage], strict=True):
        ph, d = split
        rows[split] = list(cohort(d, ph)[1])
        require(meta[d][ph] == keyset(rows[split])
                and len({x['id'] for x in rows[split]}) == len(rows[split])
                and all(x[split].shape == (len(rows[split]),) for x in signals.values()),
                f'E006 query order and signal alignment {split}')
        observed[split] = _supported(stage, signals, split)
        require(observed[split].sum() == expected, f'{stage} visual support count {split}')
    matrices = None if pilot else _signed_scores(stage, rows, observed, endpoints, evidence)

    source = {}
    for d in native.DS:
        source[d] = {}
        old = tuple(x for x in endpoints if x in meta[d]['columns'])
        require(old == tuple(x for x in endpoints if x not in BRANCHES[stage] or x in OLD),
                f'{stage} original score inventory {d}')
        old_cols = [meta[d]['columns'].index(x) for x in old]
        new_cols = [endpoints.index(x) for x in old]
        for category, (_, _, y, cal, test, _, j, k) in raw[d].items():
            scores = []
            for ph, idx, prev in zip(PHASES, (j, k), (cal, test), strict=True):
                query = rows[ph, d]
                require(np.array_equal(idx, np.flatnonzero([row['category'] == category for row in query]))
                        and len(idx) == len(prev), f'E006 product order {ph} {d} {category}')
                original = prev[:, old_cols]
                used = original if pilot else matrices[ph, d][idx]
                require(np.array_equal(used[:, new_cols], original),
                        f'{stage} original endpoints changed {ph} {d} {category}')
                scores.append(used)
            labels = np.asarray([0 if not rows['test', d][i]['gold'] else
                                 1 if rows['test', d][i].get('micro', False) else 2 for i in k],
                                dtype=np.int8)
            require(np.array_equal(y, labels), f'E006 test labels {d} {category}')
            source[d][category] = dict(indices=(j, k), y=y, scores=tuple(scores))
    return Inputs(stage, pilot, signals, grids, source, endpoints, lines, refs, exact, evidence, observed)


def _kernel(lines, endpoints):
    """Bind P34's line-dependent functions in a private namespace for this scan."""
    low = np.arange(len(lines), dtype=np.int32)
    ids = np.asarray([[endpoints.index(x) for x in row] for row in lines], dtype=np.int32)
    ns = dict(vars(native), LINES=lines, LOW=low, HIGH=len(lines) + low, EIDS=ids)

    def bind(fn):
        return FunctionType(fn.__code__, ns, fn.__name__, fn.__defaults__, fn.__closure__)

    for fn in (native.combinations, native.table, native.triggers, native.reduce_state):
        ns[fn.__name__] = bind(fn)

    class Product(native.Product):
        update = bind(native.Product.update)

    ns['Product'] = Product

    class Library(native.Library):
        __init__ = bind(native.Library.__init__)
        update = bind(native.Library.update)

    return Library, ns['reduce_state']


def _safe_concentration(c, z, observed, first, largest):
    missing = ~observed
    require(not np.any(missing & (z >= first) & (c < largest)),
            'retained branch policy would use a fallback score')
    # During the internal sweep, mask unavailable B strictly before retained positions too.
    return np.where(missing & (c < largest), np.inf, c)


def scan(data, z, cp, levels):
    """Yield one native P34 row per u, counting only the allowed risk suffix."""
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'branch grid requires CPU-only visibility')
    require(z in RISKS and cp in CP_MAX[data.stage], 'invalid branch grid axes')
    values = np.asarray(levels, dtype=np.float64)
    require(values.ndim == 1 and len(values) and len(values) <= np.iinfo(np.uint16).max + 1
            and np.isfinite(values).all() and (np.diff(values) > 0).all()
            and values[-1] <= CP_MAX[data.stage][cp], 'invalid concentration thresholds')
    full, grids, indexes = data.grids[z]
    start = int(np.searchsorted(full, RISK_MIN[data.stage]))
    risk = full[start:]
    signal = data.signals[z]
    c = data.signals[cp]
    if not data.pilot:
        c = {split: _safe_concentration(x, signal[split], data._observed[split], risk[0], values[-1])
             for split, x in c.items()}
    items = {d: {cat: dict(part, c=tuple(c[ph, d][i]
                                        for ph, i in zip(PHASES, part['indices'], strict=True)))
                 for cat, part in data.source[d].items()} for d in native.DS}
    grid = risk, grids, {d: indexes[d][start:] for d in native.DS}
    projected = items, data.signals, {z: grid}, data.refs, data.exact
    Library, reduce = _kernel(data.lines, data.endpoints)
    products = {d: Library(projected, z, d) for d in native.DS}
    for u, threshold in enumerate(values):
        for lib in products.values():
            lib.update(threshold)
        cell = reduce(products, risk, u)
        cell['state'] += start
        yield cell
