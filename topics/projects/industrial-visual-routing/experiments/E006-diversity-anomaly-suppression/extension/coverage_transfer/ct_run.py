"""P51 signed coverage intervention, using pre-existing CPU evidence only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

EXT = str(Path(__file__).resolve().parents[1])
if EXT not in sys.path:
    sys.path.insert(0, EXT)

from analysis6 import tabulate
from authority import AUTH, END, GUARD, allocate
from common6 import DS, R, digest, hashfile, load, put, run_dir
from ct_metrics import (AP_MODES, ARMS, COHORTS, EVENTS, FREQ, INTERVENTIONS, JOINT, PRECISIONS,
                        TOL, GroupFrequency, alarm_events, ap_exchange, batches, bottleneck,
                        distinct, joint_partition, require, tie_rank)
from ct_report import historical_check, publish_reports
from ct_sources import Archive, CONFIG, GROUPS, HERE, METRICS, SUMMARY_GROUPS, archive_paths
from verification import archived


FILES = ('PLAN.md', 'API.md', 'ct_run.py', 'ct_sources.py', 'ct_metrics.py', 'ct_report.py', 'test_ct.py',
         '../authority.py', '../operations/control.py', '../../runtime.sh')
SCHEMA = dict(arms=ARMS, datasets=DS, metrics=METRICS, interventions=INTERVENTIONS, cohorts=COHORTS,
              events=EVENTS, ap_modes=AP_MODES, precisions=PRECISIONS, joint=JOINT,
              frequency_events=FREQ, frequency_denominators=('positions', 'product_score_pairs'),
              coordinate_columns=('group', 'P42_gate_or_P47_risk', 'mask', 'risk_state'),
              cuts=('FR', 'FO'), bootstrap_sum_counts=('micro', 'fp'))
SCHEMA = json.loads(json.dumps(SCHEMA))


def tag(stage):
    return 'coverage-transfer-' + stage.lower()


def manifest(stage):
    paths, parents = archive_paths(stage)
    sources = {name: dict(path=path.relative_to(R).as_posix(), sha256=hashfile(path))
               for name, path in paths.items()}
    spec = dict(stage=stage, authorization=AUTH, implementation={k: hashfile(HERE / k) for k in FILES},
                sources=sources, numpy=np.__version__, position_groups=list(GROUPS[stage]),
                summary_groups=list(SUMMARY_GROUPS[stage]),
                repetitions=2000, tolerance=TOL, schema=SCHEMA)
    return spec, [run_dir(parent).name for parent in parents]


class Evidence:
    """Hash deterministic NPY and CSV bytes, then atomically install them from task scratch."""

    def __init__(self, folder, scratch, verify=False):
        self.folder = folder
        self.scratch = scratch
        self.verify = verify
        self.files = {}

    def save(self, name, write, **geometry):
        path = self.folder / name
        require(not path.is_absolute() or self.folder in path.parents, 'evidence path')
        require(name not in self.files, 'duplicate evidence')
        with TemporaryDirectory(prefix='artifact-', dir=self.scratch) as work:
            probe = Path(work) / path.name
            with probe.open('xb') as stream:
                write(stream)
                stream.flush()
                os.fsync(stream.fileno())
            proof = dict(sha256=hashfile(probe), bytes=probe.stat().st_size, **geometry)
            if not self.verify and not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                probe.chmod(0o400)
                os.link(probe, path)
            require(path.stat().st_size == proof['bytes'] and hashfile(path) == proof['sha256'],
                    f'write or verification mismatch {path}')
        self.files[name] = proof

    def array(self, key, value):
        self.save(key + '.npy', lambda stream: np.save(stream, value, allow_pickle=False),
                  shape=list(value.shape), dtype=value.dtype.str)

    def table(self, key, rows, *, public=True):
        content = tabulate(rows)
        name = ('public/' if public else '') + key + '.csv'
        self.save(name, lambda stream: stream.write(content), rows=len(rows))


def product_result(product, codes, observed, input_ids, group_masks, ds, ordinal, out, boot=None):
    """Calculate each distinct product pair once, then expand counts by gate multiplicity."""
    pairs = distinct(input_ids)
    group_weights = [np.bincount(pairs.inverse[q], minlength=len(pairs.unique)).astype(np.int64)
                     for q in group_masks]
    key = f'{ds}/product-{ordinal:02d}'
    m = len(pairs.unique)
    shape = (m, len(INTERVENTIONS), len(COHORTS), len(EVENTS))
    movements = np.empty(shape, dtype=np.int32) if boot is not None else None
    shifts = np.empty((m, 2), np.float64) if boot is not None else None
    scores_summary = np.empty((m, 2, 3), np.int32) if boot is not None else None
    rank_details = np.empty((m, 2, 2), np.float64) if boot is not None else None
    ap = np.empty((m, 2, len(AP_MODES)), np.float64) if boot is None else None
    phase_support = np.empty((m, 2), np.int32)
    if boot is not None:
        masks = (product.y == 1, product.y == 0, product.y > 0)
        cal_freq = [GroupFrequency(product.calgroups) for _ in group_weights]
        test_freq = [[GroupFrequency(product.testgroups, m) for m in masks] for _ in group_weights]
    for q in batches(m):
        use = pairs.unique[q]
        recovered = product.recover(codes[use.ravel()]).T
        x = recovered.reshape(len(use), 2, len(product.seq))
        expected = observed[use]
        if boot is None:
            require(np.isfinite(x).all(), 'KSDD2 finite admitted FP64 scores')
            ap[q] = ap_exchange(x[..., product.n:], product.y)
            require(np.allclose(ap[q, 0][:, [0, 3]], expected[..., 8], atol=TOL, rtol=0) and
                    np.allclose(ap[q, 1][:, [0, 3]], expected[..., 11], atol=TOL, rtol=0),
                    f'{ds} raw and one-eighth AP replay')
            changed = x[:, 0].view(np.uint64) != x[:, 1].view(np.uint64)
            phase_support[q] = np.column_stack((changed[:, :product.n].sum(1), changed[:, product.n:].sum(1)))
            continue
        cuts, values, moves, changed_cal, test_events = alarm_events(x, product.n, product.y)
        test = x[..., product.n:]
        moves_rank = tie_rank(test.reshape(-1, len(product.y)), product.y, ap=False).reshape(-1, 2)
        rounded = np.rint(8 * test) / 8
        rounded_rank = tie_rank(rounded.reshape(-1, len(product.y)), product.y, ap=False).reshape(-1, 2)
        require(np.array_equal(values, expected[..., :3]) and np.array_equal(cuts, expected[..., 13]) and
                np.allclose(moves_rank, expected[..., 7], atol=TOL, rtol=0) and
                np.allclose(rounded_rank, expected[..., 10], atol=TOL, rtol=0),
                f'{ds} {product.category} signed counts, cut and AUROC')
        shifts[q], scores_summary[q], movements[q] = cuts, values, moves
        rank_details[q] = np.stack((moves_rank, rounded_rank), axis=-1)
        phase_support[q] = np.column_stack((changed_cal.sum(1), test_events[0].sum(1)))
        for group, multiplicity in enumerate(group_weights):
            weight = multiplicity[q]
            present = weight > 0
            if not present.any():
                continue
            effective = weight[present]
            cal_freq[group].add(0, changed_cal[present], effective)
            for k, e in enumerate(test_events):
                local = e[present]
                for j, mask in enumerate(masks):
                    test_freq[group][j].add(k, local & mask, effective)
    out.array(key + '/code_ids', pairs.unique)
    out.array(key + '/position_to_pair', pairs.inverse.astype(np.uint32))
    out.array(key + '/changed_score_rows', phase_support)
    if boot is None:
        out.array(key + '/ap', ap)
        return dict(category=product.category, pairs=pairs, support=phase_support, ap=ap, n_cal=product.n)
    totals = boot[pairs.unique]
    require(np.all(totals >= 0), 'original bootstrap draw sums')
    group_rows = []
    for c, names in enumerate((cal_freq[0].names, test_freq[0][0].names)):
        phase = ('cal', 'test')[c]
        original = product.calgroups if c == 0 else product.testgroups
        for i, name in enumerate(names):
            locations = np.flatnonzero(np.asarray(original) == name)
            labels = '' if c == 0 else ','.join(map(str, np.unique(product.y[locations])))
            group_rows.append(dict(phase=phase, column=i, group_id=name, rows=len(locations), labels=labels))
    out.table(key + '/group_ids', group_rows, public=False)
    out.array(key + '/cal_group_frequency', np.stack([g.values[:, 0] for g in cal_freq]))
    out.array(key + '/test_group_frequency', np.stack([[g.values for g in x] for x in test_freq]))
    out.array(key + '/events', movements)
    out.array(key + '/observed_alarms', scores_summary)
    out.array(key + '/ranks', rank_details)
    out.array(key + '/cuts', shifts)
    out.array(key + '/bootstrap_sums', totals)
    return dict(category=product.category, pairs=pairs, support=phase_support, cuts=shifts,
                events=movements, observed=scores_summary, ranks=rank_details, boot=totals,
                cal_freq=cal_freq, test_freq=test_freq, n_cal=product.n)


def dataset_result(archive, received, dataset, group_masks, out, workers):
    book = archive.codebook(dataset, received)
    slots = book.arrays['slots'][received.positions]
    dataset_pairs = distinct(slots)
    counts, masks = archive.joint(dataset, dataset_pairs.unique)
    joint = joint_partition(masks, counts)
    out.array(dataset + '/joint_pair_masks', masks)
    out.array(dataset + '/joint_pair_wins', counts)
    out.array(dataset + '/joint_pair_outcomes', joint)
    out.array(dataset + '/joint_pair_slots', dataset_pairs.unique)
    out.array(dataset + '/position_to_joint_pair', dataset_pairs.inverse.astype(np.uint32))
    boot = archive.draw_totals(dataset, book) if dataset != 'KSDD2' else [None]
    def evaluate(i):
        product = book.parts[i]
        print('read product', archive.stage, dataset, product.category, i + 1, len(book.parts), flush=True)
        return product_result(product, book.arrays[f'code{i:02d}'], book.observed[i],
                              book.code_observed[i], group_masks, dataset, i, out, boot[i])

    if workers == 1 or len(book.parts) == 1:
        products = [evaluate(i) for i in range(len(book.parts))]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            products = list(pool.map(evaluate, range(len(book.parts))))
    observed = received.observed[dataset]
    out.array(dataset + '/observed', observed)
    if dataset == 'KSDD2':
        product, = products
        ap = product['ap'][product['pairs'].inverse]
        require(np.allclose(ap[:, 0][:, [0, 3]], observed[..., 8], atol=TOL, rtol=0) and
                np.allclose(ap[:, 1][:, [0, 3]], observed[..., 11], atol=TOL, rtol=0),
                'KSDD2 original scan AP and one-eighth AP')
        pooled = dict(ap=ap)
    else:
        expanded = lambda product, name: product[name][product['pairs'].inverse]
        pooled = {name: sum(expanded(p, name) for p in products) for name in ('events', 'observed', 'ranks', 'boot')}
        pooled['ranks'] /= len(products)
        require(np.array_equal(pooled['observed'], observed[..., :3]) and
                np.allclose(pooled['ranks'][..., 0], observed[..., 7], atol=TOL, rtol=0) and
                np.allclose(pooled['ranks'][..., 1], observed[..., 10], atol=TOL, rtol=0),
                f'{dataset} original-scan strict alarms and macro rank')
        out.array(dataset + '/pooled_events', pooled['events'])
        out.array(dataset + '/pooled_bootstrap_sums', pooled['boot'])
    return dict(slots=slots, wins=counts[dataset_pairs.inverse], paired=joint[dataset_pairs.inverse],
                products=products, observed=observed, **{k: v for k, v in pooled.items() if k != 'observed'})


def produce(stage, out, *, smoke=False, workers=1):
    archive = Archive(stage, smoke=smoke)
    selected = archive.select()
    groups = [np.flatnonzero(selected.coordinates[:, 0] == g) for g in range(len(GROUPS[stage]))]
    if stage == 'P47':
        groups.append(np.arange(len(selected.positions)))
    out.array('coordinates', selected.coordinates)
    out.array('source_positions', selected.positions)
    out.array('risk_thresholds', selected.thresholds)
    outputs = {d: dataset_result(archive, selected, d, groups, out, workers) for d in DS}
    wins = np.stack([outputs[d]['wins'] for d in DS], axis=2)
    slots = np.stack([outputs[d]['slots'] for d in DS], axis=2)
    out.array('joint_wins', wins)
    out.array('least_library', bottleneck(wins))
    out.array('position_score_slots', slots)
    all_pairs = distinct(slots.reshape(len(slots), -1))
    out.array('score_pair_slots', all_pairs.unique.reshape(-1, len(ARMS), len(DS)))
    out.array('position_to_score_pair', all_pairs.inverse.astype(np.uint32))
    historical_check(selected, outputs, wins)
    publish_reports(out, selected, outputs, wins, slots, groups)
    archive.unchanged()
    return dict(positions=len(selected.positions), distinct_three_library_pairs=len(all_pairs.unique),
                groups=dict(zip(SUMMARY_GROUPS[stage], map(len, groups), strict=True)),
                products={d: [p['category'] for p in outputs[d]['products']] for d in DS})


def read(stage, keys=()):
    """Return the accepted receipt and the requested read-only NPY arrays."""
    folder = run_dir(tag(stage))
    receipt = load(folder / 'accepted.json')
    record = {k: v for k, v in receipt.items() if k not in ('sealed', 'stamp')}
    require(receipt['stamp'] == digest(record) and receipt['run'] == folder.name and
            receipt['spec']['stage'] == stage and receipt['config'] == hashfile(folder / 'config.json'),
            'P51 accepted receipt')
    selection = receipt['files'] if keys is None else (k + '.npy' for k in keys)
    found = {}
    for name in selection:
        proof = receipt['files'][name]
        path = folder / name
        require(path.stat().st_size == proof['bytes'] and hashfile(path) == proof['sha256'],
                f'P51 signed file {name}')
        if name.endswith('.npy'):
            value = np.load(path, mmap_mode='r', allow_pickle=False)
            require(list(value.shape) == proof['shape'] and value.dtype.str == proof['dtype'],
                    'P51 readback NPY geometry')
            found[name[:-4]] = value
    return receipt, found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=CONFIG)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--readback', action='store_true')
    parser.add_argument('--workers', default=1, type=int)
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and
            sum((args.smoke, args.verify, args.readback)) <= 1 and 1 <= args.workers <= 8, 'CPU-only and one mode')
    if args.readback:
        receipt, _ = read(args.stage, None)
        print('accepted P51 readback', args.stage, receipt['stamp'], receipt['summary'], flush=True)
        return
    require(socket.gethostname().split('.')[0] == GUARD['host'], 'P51 signed CPU host')
    archived.install()
    start = time.time()
    with TemporaryDirectory(prefix='p51-coverage-transfer-', dir=R / 'tmp') as work:
        scratch = Path(work)
        if args.smoke:
            out = Evidence(scratch / 'output', scratch)
            summary = produce(args.stage, out, smoke=True, workers=args.workers)
            out_verify = Evidence(out.folder, scratch, verify=True)
            require(produce(args.stage, out_verify, smoke=True, workers=args.workers) == summary and out_verify.files == out.files,
                    'P51 smoke deterministic readback')
            print('P51 bounded smoke', args.stage, summary, flush=True)
            return
        spec, parents = manifest(args.stage)
        scope = digest(spec)
        run_tag = tag(args.stage)
        named = (R / 'control' / (run_tag + '-id')).exists()
        require(args.verify or named or start < END, 'P51 new registration after cutoff')
        folder = run_dir(run_tag) if args.verify else allocate(run_tag, parents, stamp=scope)
        with (folder / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            config = load(folder / 'config.json')
            require(config['scope'] == {'stamp': scope} and config['parents'] == parents and
                    config['authorization'] == AUTH, 'P51 registered source')
            if not args.verify and (folder / 'accepted.json').exists():
                rec, _ = read(args.stage, None)
                print('already accepted P51', args.stage, rec['stamp'], flush=True)
                return
            started = folder / 'started.json'
            if not started.exists():
                require(not args.verify and time.time() < END, 'P51 new execution after cutoff')
                put(started, dict(start=time.time(), scope=scope))
            mark = load(started)
            require(mark['scope'] == scope and mark['start'] < END, 'P51 timely execution receipt')
            out = Evidence(folder, scratch, verify=args.verify)
            summary = produce(args.stage, out, workers=args.workers)
            require(manifest(args.stage) == (spec, parents), 'P51 source drift')
            record = dict(run=folder.name, config=hashfile(folder / 'config.json'),
                          started=hashfile(started), spec=spec, summary=summary, files=out.files)
            receipt = dict(**record, stamp=digest(record))
            if args.verify:
                prior, _ = read(args.stage)
                require({k: v for k, v in prior.items() if k != 'sealed'} == receipt,
                        'P51 recomputation receipt mismatch')
            else:
                put(folder / 'accepted.json', dict(**receipt, sealed=time.time()))
            print('accepted P51', args.stage, args.verify, receipt['stamp'], summary, flush=True)


if __name__ == '__main__':
    main()
