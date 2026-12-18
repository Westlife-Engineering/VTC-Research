"""Recalibrate a bounded set of P25 switch representatives on the signed E006 splits."""

import argparse
import csv
from dataclasses import asdict, dataclass
import fcntl
from functools import lru_cache
from hashlib import sha256
import io
from itertools import product
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from analysis6 import tabulate
from common6 import DS, R, csv_rows, digest, hashfile, keyset, require, run_dir
from extension.residual_scale import rs_assess as assess
from extension.residual_scale.rs_effects import (
    AP, AUC_TOLERANCE, CONTROLS, CONTROL_GROUPS, CONTROL_METRICS, ENDPOINTS, exact_ap,
)
from statistics6 import _prepare, calibrate
from stats_bootstrap6 import ArmOrder, BATCH, groups_for, intervals, row_weights

stats = assess.stats
HERE = Path(__file__).resolve().parent
INPUT = HERE / 'results/switch/representatives.csv'
OUT = HERE / 'results/witness'
ROOT = R / 'extension/residual_scale/switch-witness'
SIGNALS = ('P4', 'MS0740', 'MS0165', 'MS0924', 'mean4')
FIELDS = ('code', 'signal', 'low', 'high', 't')
PHASES = ('cal', 'test')
METRICS = stats.METRICS
PRIMARY = {'VisA': ('micro_tp', 'fp', 'auroc'), 'MVTec': ('micro_tp', 'fp', 'auroc'), 'KSDD2': ('ap',)}
ENVELOPE = 'best24'
AP_RECHECK = 1.e-12


@dataclass(frozen=True)
class Witness:
    code: str
    signal: str
    low: str
    high: str
    t: float


def parse(raw):
    table = csv.DictReader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
    header = table.fieldnames or []
    require(len(set(header)) == len(header) and set(FIELDS) <= set(header), 'representative CSV columns')
    cases = []
    seen = set(CONTROLS) | {ENVELOPE}
    for row in table:
        require(len(cases) < 36 and None not in row and all(row[k] is not None for k in FIELDS),
                'representative CSV must contain at most 36 complete rows')
        code, signal, low, high, threshold = (row[k].strip() for k in FIELDS)
        t = float(threshold)
        require(code and code not in seen and signal in SIGNALS and low in ENDPOINTS
                and high in ENDPOINTS and math.isfinite(t), f'invalid representative at line {table.line_num}')
        seen.add(code)
        cases.append(Witness(code, signal, low, high, t))
    require(cases, 'representative CSV must contain at least one row')
    return tuple(cases)


def switched(base, risks, cases):
    samples, scores = base
    signal_samples, axes, old = risks
    require(samples == signal_samples, 'P25 scores and P23 signals are not in identical sample order')
    require(scores.shape == (len(samples), len(assess.ARMS)) and scores.dtype == np.float64,
            'signed P25 score shape or dtype')
    require(set(SIGNALS) <= axes.keys() and all(x.dtype == np.float64 and x.shape == (len(samples),)
            and np.isfinite(x).all() for x in (axes[k] for k in SIGNALS)), 'signed P23 risk axes')
    cols = {arm: i for i, arm in enumerate(assess.ARMS)}
    baseline = [scores[:, cols[a]] for a in CONTROLS]
    require(all(np.array_equal(x, old[a]) for a, x in zip(CONTROLS, baseline, strict=True)),
            'P25 and P23 control score mismatch')
    candidates = [np.where(axes[c.signal] >= c.t, scores[:, cols[c.high]], scores[:, cols[c.low]]) for c in cases]
    return samples, np.column_stack((*baseline, *candidates))


def ap_wins(test, ap):
    """Resolve close strict AP comparisons with exact weighted score-tie counts."""
    require(len(test.products) == 1, 'KSDD2 weighted AP requires a single product')
    n = len(CONTROLS)
    differences = ap[:, n:, None] - ap[:, None, :n]
    result = differences > 0
    observed = [exact_ap(x, test.labels > 0) for x in test.scores.T]
    require(np.max(np.abs(np.asarray(list(map(float, observed))) - ap[0])) < AP_RECHECK,
            'KSDD2 observed exact AP mismatch')
    result[0] = [[left > right for right in observed[:n]] for left in observed[n:]]
    close = np.abs(differences[1:]) <= AP_RECHECK
    if not close.any():
        return result
    order = [ArmOrder.from_scores(x, x, test.labels) for x in test.scores.T]
    # Positive and normal counts at a tied rank are shared by all arms with this order.
    layout = groups_for([r['group_id'] for r in test.samples], test.labels)
    rng = np.random.default_rng(np.random.SeedSequence(stats.SEED).spawn(2)[1])
    for a in range(0, len(ap), BATCH):
        b = min(a + BATCH, len(ap))
        weights = row_weights(layout, rng, a, b)
        for draw in range(max(a, 1), b):
            pairs = np.argwhere(close[draw - 1])
            if not len(pairs):
                continue
            w = weights[draw - a]
            size = int(w.sum())
            scale = ap_scale(size)
            numerators = {}
            for col in set(pairs[:, 0] + n) | set(pairs[:, 1]):
                arm = order[col]
                ordered = w[arm.test_order]
                pos = np.add.reduceat(ordered * arm.positives, arm.starts, dtype=np.int32)
                total = np.add.reduceat(ordered, arm.starts, dtype=np.int32)
                used = pos > 0
                p = pos.cumsum(dtype=np.int32)[used]
                d = total.cumsum(dtype=np.int32)[used]
                numerators[col] = sum(int(hits) * int(seen) * scale[rank]
                                     for hits, seen, rank in zip(pos[used], p, d, strict=True))
            for left, right in pairs:
                result[draw, left, right] = numerators[left + n] > numerators[right]
    return result


@lru_cache(maxsize=64)
def ap_scale(size):
    # Reused by draws with the same total multiplicity.
    divisor = math.lcm(*range(1, size + 1))
    return (0, *(divisor // i for i in range(1, size + 1)))


def draw_passes(ds, values, test):
    n = len(CONTROLS)
    if ds == 'KSDD2':
        return ap_wins(test, values['ap'])

    def pair(metric):
        x = values[metric]
        return x[:, n:, None], x[:, None, :n]

    m, m_ref = pair('micro_tp')
    f, f_ref = pair('fp')
    a, a_ref = pair('auroc')
    return (m > m_ref) & (f <= f_ref) & (a >= a_ref - AUC_TOLERANCE)


def best_intervals(ds, cases, values):
    n = len(CONTROLS)
    for metric, x in values.items():
        controls = x[:, :n]
        best = controls.min(1) if metric == 'fp' else controls.max(1)
        reference_arms = '|'.join(a for a, v in zip(CONTROLS, controls[0], strict=True) if v == best[0])
        delta = x[:, n:] - best[:, None]
        point = delta[0]
        lo, hi, valid = intervals(delta)
        radius = float(np.quantile(np.abs(delta[1:] - point).max(1), .95, method='linear'))
        for i, witness in enumerate(cases):
            yield dict(dataset=ds, group=ENVELOPE, arm=witness.code, reference=ENVELOPE, metric=metric,
                       delta=point[i], low=lo[i], high=hi[i], valid=int(valid[i]), radius=radius,
                       joint_low=point[i]-radius, joint_high=point[i]+radius, family=len(cases),
                       joint_valid=len(delta)-1, reference_point=best[0], reference_arms=reference_arms,
                       primary=int(metric in PRIMARY[ds]))


def pass_tables(cases, masks):
    controls, groups = [], []
    for ds in DS:
        wins = masks[ds]
        for i, case in enumerate(cases):
            by_control = wins[:, i]
            for j, reference in enumerate(CONTROLS):
                point = by_control[0, j]
                count = int(by_control[1:, j].sum())
                controls.append(dict(dataset=ds, code=case.code, reference=reference, passes=int(point),
                                     passing_draws=count, draws=len(by_control)-1))
            for group, refs in CONTROL_GROUPS.items():
                passes = by_control[:, [CONTROLS.index(a) for a in refs]].all(1)
                count = int(passes[1:].sum())
                groups.append(dict(dataset=ds, code=case.code, group=group, controls=len(refs),
                                   passes=int(passes[0]), passing_draws=count, draws=len(passes)-1,
                                   fraction=count/(len(passes)-1)))
    by_group = {(r['dataset'], r['code'], r['group']): r for r in groups}
    minimum = []
    for case in cases:
        for group, refs in CONTROL_GROUPS.items():
            scores = [by_group[ds, case.code, group] for ds in DS]
            low = min(r['passing_draws'] for r in scores)
            minimum.append(dict(code=case.code, group=group, controls=len(refs),
                                observed_all_datasets=int(all(r['passes'] for r in scores)),
                                **{r['dataset'] + '_passing_draws': r['passing_draws'] for r in scores},
                                min_passing_draws=low, draws=scores[0]['draws'],
                                lowest_datasets='|'.join(r['dataset'] for r in scores if r['passing_draws'] == low)))
    return controls, groups, minimum


def source_files(hf):
    p23 = hf.w
    paths = [assess.plan.LOCK, assess.LOCK, assess.prior.LOCK, assess.CONTROL_CSV,
             p23.p4.LOCK, p23.scan.LOCK]
    for ds in DS:
        tags = set(assess.parents(ds)) | set(p23.inputs(ds))
        paths.extend(run_dir(tag) / 'accepted.json' for tag in sorted(tags))
    return {str(p): hashfile(p) for p in dict.fromkeys(paths)}


def source_spec(hf, raw, cases, stamp, protocol):
    files = [HERE / n for n in ('rs_witness.py', 'test_rs_witness.py', 'WITNESS.md', 'PLAN.md')]
    files.extend(Path(module.__file__) for module in (assess, stats, hf, hf.w))
    files.extend(Path(module.__code__.co_filename) for module in
                 (hf.w.read, stats.evaluate, stats.stable_array, stats.fixed, calibrate, exact_ap, row_weights))
    return dict(receipts=source_files(hf), sources={str(p): hashfile(p) for p in dict.fromkeys(files)},
                representative_sha256=sha256(raw).hexdigest(), cases=[asdict(c) for c in cases],
                static=stamp, protocol=protocol, seed=stats.SEED, draws=stats.REPS, numpy=np.__version__,
                arms=[*CONTROLS, *(c.code for c in cases)], signal_order=list(SIGNALS),
                metrics=list(METRICS), product_metrics=list(stats.RAW),
                controls={k: list(v) for k, v in CONTROL_GROUPS.items()})


def written(path, data, verify):
    signature = sha256(data).hexdigest()
    if not path.exists() and not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Stage on the destination filesystem so publication uses a single no-overwrite link.
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name + '.', delete=False) as stream:
            partial = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                partial.chmod(0o400)
                os.link(partial, path)
            finally:
                partial.unlink(missing_ok=True)
    require(not path.stat().st_mode & 0o222 and hashfile(path) == signature, f'witness file changed: {path}')
    return dict(sha256=signature, bytes=len(data))


def check_control_points(ds, quality):
    previous = [r for r in csv_rows(assess.CONTROL_CSV) if r['dataset'] == ds]
    require(tuple(r['arm'] for r in previous) == CONTROLS, 'P22 control order')
    for old, new in zip(previous, quality[:len(CONTROLS)], strict=True):
        require(old['arm'] == new['arm'] and all(abs(float(old[k]) - new[k]) < 1.e-12
                for k in CONTROL_METRICS),
                'P25 witness control point drift: ' + old['arm'])


def dataset(ds, cases, names, hf, protocol, stamp, verify):
    imported, risk_hashes, full = {}, {}, {}
    for phase in PHASES:
        full[phase] = assess.matrices(phase, ds, protocol)
        risk = hf.w.read(ds, phase)
        imported[phase] = switched(full[phase], risk, cases)
        risk_hashes[phase] = dict(order=keyset(risk[0]), axes={
            name: sha256(risk[1][name].astype('<f8', copy=False).tobytes()).hexdigest() for name in SIGNALS})
    cal, test = (_prepare(ds, phase, *imported[phase], names, None) for phase in PHASES)
    cuts = calibrate(ds, *imported['cal'], arm_ids=names)
    original = assess.thresholds(ds, full['cal'], protocol)
    require(all(cuts.cuts[cat][arm] == original.cuts[cat][arm] for cat in cuts.cuts for arm in CONTROLS),
            'P25 witness control calibration drift')
    draws, products = stats.evaluate(cal, test, cuts.cuts, 0, len(names))
    values = dict(zip(METRICS, draws, strict=True))
    product_values = dict(zip(stats.RAW, products.swapaxes(0, 1), strict=True))
    q, scores = imported['test']
    tables = stats.tables(ds, names, q, scores, cuts, values, product_values, list(test.products), targets=())
    check_control_points(ds, tables['quality'])
    families = {'AP192': tuple((c.code, AP) for c in cases),
                'all24': tuple(product((c.code for c in cases), CONTROLS))}
    tables['paired'] = [dict(row, primary=int(row['metric'] in PRIMARY[ds]))
                        for row in stats.comparisons(ds, names, values, families)]
    tables['paired'].extend(best_intervals(ds, cases, values))
    masks = draw_passes(ds, values, test)
    where = ROOT / ds
    data = {'draws': draws, 'products': products, 'passes': masks,
            'cutoffs': np.asarray([[cuts.cuts[cat][arm] for arm in names] for cat in test.products])}
    files = {k: stats.stable_array(where / (k + '.npy'), v, verify) for k, v in data.items()}
    receipt = where / 'accepted.json'
    stats.fixed(receipt, dict(stamp=stamp, axes=risk_hashes, cal=cal.sha256, test=test.sha256,
                             products=list(test.products), calibration=cuts.digest, files=files), verify)
    require(not receipt.stat().st_mode & 0o222, f'{ds} witness receipt is writable')
    print('P25 witness', ds, 'arms', len(names), 'draws', stats.REPS, hashfile(receipt), flush=True)
    return tables, masks, hashfile(receipt)


def run(input_path, verify):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P25 witness CPU runtime')
    raw = input_path.read_bytes()
    cases = parse(raw)
    from extension.host_frontier import hf_inputs as hf

    require(tuple(hf.SIGNALS) == SIGNALS and tuple(hf.REF) == CONTROLS, 'P23 signal/control inventory')
    static = assess.check()
    protocol = assess.plan.read(assess.LOCK)['definition']['protocol']
    if not verify:
        ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'witness.lock').open('r' if verify else 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = source_spec(hf, raw, cases, static, protocol)
        stamp = digest(spec)
        sources = ROOT / 'sources.json'
        stats.fixed(sources, dict(stamp=stamp, spec=spec), verify)
        require(not sources.stat().st_mode & 0o222, 'witness source receipt is writable')
        written(ROOT / 'representatives.csv', raw, verify)
        names = tuple(spec['arms'])
        combined, masks, receipts = {}, {}, {}
        for ds in DS:
            tables, masks[ds], receipts[ds] = dataset(ds, cases, names, hf, protocol, stamp, verify)
            for name, rows in tables.items():
                combined.setdefault(name, []).extend(rows)
        combined['control_passes'], combined['group_passes'], combined['minimum_passes'] = pass_tables(cases, masks)
        combined['representatives'] = [dict(**asdict(c), static=int(c.low == c.high)) for c in cases]
        require(input_path.read_bytes() == raw and source_spec(hf, raw, cases, assess.check(), protocol) == spec,
                'witness source changed during calculation')
        signatures = {name + '.csv': dict(rows=len(rows), **written(OUT / (name + '.csv'), tabulate(rows), verify))
                      for name, rows in combined.items()}
        receipt = ROOT / 'accepted.json'
        stats.fixed(receipt, dict(stamp=stamp, sources=hashfile(sources), datasets=receipts, tables=signatures), verify)
        require(not receipt.stat().st_mode & 0o222, 'witness receipt is writable')
        shared = OUT / 'accepted.json'
        written(shared, receipt.read_bytes(), verify)
        print('P25 witness', len(cases), 'representatives', 'receipt', hashfile(shared), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--representatives', type=Path, default=INPUT)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.representatives, args.verify)


if __name__ == '__main__':
    main()
