"""P48 paired product replay, joint wins, and exact overlap with the signed P32 archive."""
from argparse import ArgumentParser
import fcntl
from functools import partial
import os

import numpy as np

import sm_grid as u
import sm_index as ix
import axis_replay as archived_replay
import du_replay as previous
from sm_index import DS, EXT, HERE, P33, REF, ROOT, draw, hashfile, require, run_dir

FIELDS = ('counts', 'against', 'mask')
COORDINATES = ('u', 'line', 'state')
SOURCES = ('PLAN.md', 'sm_grid.py', 'sm_run.py', 'sm_index.py', 'sm_points.py', 'sm_replay.py',
           '../dual_scale/du_replay.py', '../upper_action/ua_replay.py')
JointEvidence, compare_books, same_joint = previous.JointEvidence, previous.compare_books, previous.same_joint
check_offsets, lane_positions = previous.check_offsets, previous.lane_positions
score_alignment = previous.score_alignment


class IndexBinding:
    HERE = P33
    ROOT = ROOT
    check = staticmethod(ix.check)
    read_index = staticmethod(ix.read_index)
    library = staticmethod(partial(ix.library, signals=False))
    tag = staticmethod(ix.tag)

    @property
    def TOTAL(self):
        return ix.total()


def bind_stage(stem, prefix):
    stage = ix.private_stage(stem)
    require(tuple(stage.REF) == REF and tuple(stage.DS) == tuple(DS) and stage.draw is draw
            and (draw.REPS, draw.DRAWS) == (2000, 2001), 'P48 paired draw definition')
    stage.g = IndexBinding()
    stage.ROOT = ROOT
    stage.AUTH = u.AUTH
    stage.allocate = ix.allocate
    stage.tag = lambda dataset: f'{u.TAG}-{prefix}-{dataset}'
    original = stage.spec

    def spec(dataset):
        design = original(dataset)
        design['suppression_mixture'] = {name: hashfile(HERE / name) for name in SOURCES}
        return design

    stage.spec = spec
    return stage


boot = bind_stage('te_bootstrap', 'bootstrap')
boot.alerts = ix.private_stage('te_alarms')
boot.alerts.g = ix
boot.precision = ix.private_stage('te_precision')
joint = bind_stage('te_joint', 'joint')
joint.boot = boot


def receipt(tag):
    return run_dir(tag) / 'accepted.json'


def archived_index(dataset, fields):
    """Open only fields already sealed by P32's complete product replay."""
    from verification.archived import install
    archive = u.verify_archive() if hasattr(u, 'verify_archive') else install()
    t, extract, columns, actions = archived_replay.fold.binding('P32')
    stamp = archived_replay.check('P32', t, extract, draw)
    record, arrays = archived_replay.reopen(t, dataset, stamp, draw, fields)
    require(tuple(record['spec']['arm_ids']) == columns and tuple(t.REF) == REF
            and actions.shape == (len(t.ACTIONS), 3), 'P48 P32 score archive layout')
    return archive, t, extract, columns, record, arrays


def history_axis(t, risk, mask):
    name = u.prior_name(risk, mask)
    axis = int(name[2:]) - 1
    meta = u.MASKS[mask]
    old_risk, old_kind, old_rule, threshold = t.SETTINGS[axis]
    require(t.NAMES[axis] == name and (old_risk, old_kind, old_rule) == (risk, meta.kind, meta.rule)
            and np.float64(threshold).view(np.uint64) == np.float64(meta.threshold).view(np.uint64),
            f'P48 P32 threshold identity {risk} {mask}')
    return name, axis


def native_fields(dataset):
    columns = tuple(dataset + '_' + name for name in ('counts', 'rank', 'minimum'))
    return columns[:2] if dataset == u.K else columns


def history_mapping(dataset, grid, offsets, t, historical):
    """Match every signed P32 complete coordinate on the shared 42 actions."""
    jobs = ix.scan.tasks()
    check_offsets(offsets, jobs, ix.total(grid))
    location = historical['loc']
    require(location.dtype == np.int32 and location.ndim == 2 and location.shape[1] == 5
            and len(location) == len(historical['slots'])
            and np.all((location[:, 0] >= 0) & (location[:, 0] < len(t.NAMES)))
            and np.all((location[:, 1] >= 0) & (location[:, 1] < len(t.ACTIONS)))
            and np.all((location[:, 2] >= 0) & (location[:, 2] < u.STATE_COUNT))
            and np.isin(location[:, 3:], (0, 1)).all(), 'P48 signed P32 location layout')
    key = ((location[:, 0].astype(np.int64) * len(t.ACTIONS) + location[:, 1])
           * u.STATE_COUNT + location[:, 2])
    require(np.all(key[1:] > key[:-1]), 'P48 strictly ordered signed P32 locations')
    lines = tuple(u.HISTORY_LINES)
    require(len(lines) == len({a for a, _ in lines}) == 42
            and tuple(sorted({b for _, b in lines})) == tuple(b for _, b in lines)
            and all(t.ACTIONS[a] == (*u.TRIPLES[b], t.SIDES[0]) for a, b in lines), 'P48 P32 shared actions')
    fields = native_fields(dataset)
    count, rank = fields[:2]
    pairs, cases, seen = [], [], set()
    for j, job in enumerate(jobs):
        risk = job[0]
        if u.prior_name(risk, 0) is None:
            require(all(u.prior_name(risk, mask) is None for mask in range(u.WIDTH)), 'P48 P32 risk mapping')
            continue
        start, stop = map(int, offsets[j:j + 2])
        now = ix.scan.read(grid, job, (*COORDINATES, 'drop_fp', 'drop_both', *fields))
        require(stop - start == len(now['state']), 'P48 current tile index coverage')
        for mask in range(u.WIDTH):
            name, axis = history_axis(t, risk, mask)
            require(name not in seen, 'P48 duplicate signed P32 axis')
            seen.add(name)
            first, end = np.searchsorted(location[:, 0], (axis, axis + 1))
            old = location[first:end]
            matched = 0
            for before, after in lines:
                a = lane_positions(now, mask, after)
                b, c = np.searchsorted(old[:, 1], (before, before + 1))
                require(np.array_equal(now['state'][a], old[b:c, 2]),
                        f'P48 P32 complete coordinates {name} {before}/{after}')
                if a.start == a.stop:
                    continue
                require(np.array_equal(now['drop_fp'][a], old[b:c, 3])
                        and np.array_equal(now['drop_both'][a], old[b:c, 4]),
                        f'P48 signed P32 omission flags {name} {before}/{after}')
                native = historical['expected'][first + b:first + c]
                require(np.array_equal(now[count][a], native[:, :7])
                        and np.allclose(now[rank][a], native[:, 7:], atol=t.TOL, rtol=0)
                        and (len(fields) == 2 or np.allclose(
                            now[fields[2]][a], historical['least'][first + b:first + c], atol=t.TOL, rtol=0)),
                        f'P48 signed P32 native metrics {name} {before}/{after}')
                pairs.append((np.arange(start + a.start, start + a.stop, dtype=np.uint32),
                              np.arange(first + b, first + c, dtype=np.uint32)))
                matched += a.stop - a.start
            cases.append(dict(risk=risk, mask=int(mask), axis=name, points=int(matched)))
    require(len(cases) == len(seen) == 3 * u.WIDTH and pairs, 'P48 P32 shared axis coverage')
    left, right = (np.concatenate(group) for group in zip(*pairs, strict=True))
    require(np.all(left[1:] > left[:-1]) and len(np.unique(right)) == len(right),
            'P48 P32 one-to-one complete overlap')
    return left, right, cases


def prior(dataset, verify):
    folder = ROOT / 'overlap' / dataset
    if not verify:
        folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        grid = ix.scan.open_grid()
        record, _ = ix.read_index(dataset, ())
        codes = tuple(f'code{i:02d}' for i in range(len(record['categories'])))
        current_record, current = ix.read_index(dataset, ('index', 'offsets', 'slots', *codes))
        require(current_record == record, 'P48 current index changed')
        library = ix.library(dataset, grid, signals=False)
        products = score_alignment(record, library, dataset)
        fields = ('index', 'loc', 'expected', 'least', 'slots', *codes, *FIELDS)
        archive, t, extract, columns, old_record, old = archived_index(dataset, fields)
        signed = old_record['spec']
        require(signed['columns'] == len(old['loc']) and signed['distinct'] == len(old['counts'])
                and signed['product_sizes'] == [len(old[name]) for name in codes]
                and old['expected'].shape == (len(old['loc']), 13)
                and old['least'].shape == (len(old['loc']), 0 if dataset == u.K else 3)
                and old['counts'].shape == (signed['distinct'], 8) and old['counts'].dtype == np.int16
                and old['against'].shape == (signed['distinct'], len(REF)) and old['against'].dtype == np.int16
                and old['mask'].shape == (signed['distinct'], draw.REPS // 8) and old['mask'].dtype == np.uint8
                and old['slots'].dtype == np.uint32 and np.all(old['slots'] < signed['distinct']),
                'P48 P32 signed paired table layout')
        a, b, cases = history_mapping(dataset, grid, current['offsets'], t, old)
        before_cal, before_test, order = ix.fold.scores(t, dataset, columns)
        before = ix.fold.products(before_cal, before_test, order)
        before = score_alignment(signed, (before_cal, before_test, order, before), dataset)
        for part, earlier in zip(library[:2], (before_cal, before_test), strict=True):
            require(part.samples == earlier.samples and np.array_equal(part.labels, earlier.labels),
                    f'P48 P32 original scorer rows {dataset}')
        signed_joint = JointEvidence(dataset, u.TAG, ix.tag(dataset), record)
        compare_books(current, old, products, before, a, b, f'P48 P32 {dataset}')
        same_joint(signed_joint.read(current['slots'][a]), {name: old[name][old['slots'][b]] for name in FIELDS},
                   f'P48 P32 {dataset}')
        paths = dict(P48_scan=grid[0] / 'accepted.json', P48_joint=signed_joint.path,
                     P48_index=receipt(ix.tag(dataset)), P32_scan=receipt(t.TAG),
                     P32_paired=receipt(archived_replay.name(t, dataset)), P32_protocol=archived_replay.protocol(t),
                     P32_extract=extract.DEST / 'accepted.json')
        proof = dict(dataset=dataset, stamp=record['stamp'], controls=list(REF), fields=list(FIELDS),
                     counts={'P32': int(len(a))}, lanes=len(cases) * len(u.HISTORY_LINES), cases=cases,
                     sources={name: hashfile(path) for name, path in paths.items()}, archive=archive,
                     implementation={name: hashfile(HERE / name) for name in (*SOURCES,
                         '../operations/axis_replay.py', '../../verification/archived.py')})
        draw.fixed(folder / 'accepted.json', proof, verify)
    print('accepted P48 paired overlap', dataset, verify, proof['counts'], proof['lanes'], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('paired', 'joint', 'prior'))
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 1 <= args.workers <= 20, 'CPU only')
    ix.install()
    if args.action == 'prior':
        prior(args.dataset, args.verify)
    else:
        with (ROOT / (args.action + '-' + args.dataset + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stage = boot if args.action == 'paired' else joint
            stage.run(args.dataset, args.workers, args.verify)


if __name__ == '__main__':
    main()
