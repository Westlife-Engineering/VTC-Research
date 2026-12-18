"""P43 observed product metrics, omission margins and exact P39 point checks."""
from argparse import ArgumentParser
import fcntl
import time

import numpy as np

import mp_outcomes as paired
from mp_outcomes import DS, LABELS, NR, REF, ROOT, digest, draw, hashfile, ix, load, pos, pp, require, run_dir, s
from mp_shared import HERE, SCRATCH, mixture, prepare_cpu, private, reuse
import sp_points as original

native = private(ix.prior.P33, 'te_points')
native.SCRATCH = SCRATCH
K = pos.K
TOL = original.TOL
DEST = ROOT / 'points'
METRICS = original.METRICS
NUMBERS = (*original.NUMBERS, 'drop_fp')


def inputs(d):
    return dict(index=hashfile(run_dir(ix.tag(d)) / 'accepted.json'),
                outcomes=hashfile(run_dir(paired.tag(d)) / 'accepted.json'),
                paths=hashfile(run_dir(pos.TAG) / 'accepted.json'), plan=ix.check(),
                prior_index=hashfile(run_dir(mixture.ix.tag(d)) / 'accepted.json'),
                prior_points=hashfile(mixture.tm_points.DEST / d / 'accepted.json'),
                code={k: hashfile(HERE / k) for k in ('mp_points.py', '../structure_pressure/sp_points.py')},
                point_python=hashfile(native.HERE / 'te_points.py'),
                point_cpp=hashfile(native.HERE / 'te_points.cpp'),
                categories=load(run_dir(ix.tag(d)) / 'accepted.json')['categories'],
                columns=list(METRICS), roles=list(LABELS), tolerance=TOL, den=pos.h.hf.DEN[d])


_scope = dict(vars(original), __name__=__name__, __file__=__file__, ROOT=ROOT, HERE=HERE,
              ix=ix, pos=pos, paired=paired, native=native, DEST=DEST, NUMBERS=NUMBERS, inputs=inputs)
_batch = reuse(original.batch, _scope)
wins = original.wins
read = reuse(original.read, _scope)


def batch(d, local, prepared, omissions):
    result = _batch(d, local, prepared, omissions)
    result['drop_fp'] = (np.zeros_like(result['strong']) if d == K else
                         result['all_delete'] & (result['single_delete'][..., 1] >= 1))
    return result


def verify_w(table, rows, parent, parent_rows, title):
    """Check all seven integer fields and all original rank fields and cuts."""
    error = np.zeros(len(native.DETAIL), np.float64)
    for first, stop in mixture.blocks(len(rows), 1024):
        local = table[rows[first:stop]]
        old = parent[parent_rows[first:stop]]
        delta = native.compare(local, old, native.INT_COLUMNS, title)
        require(np.array_equal(local[:, -1].view(np.uint64), old[:, -1].view(np.uint64)),
                'P43 exact P39 W calibration threshold ' + title)
        error = np.maximum(error, delta)
    return error


def run(d, verify):
    now = time.monotonic()
    params = inputs(d)
    rec, x = ix.read_index(d)
    _, draws = paired.read(d, ('observ',))
    _, paths = pos.read(('loc', 'owner', 'p39_slots'))
    _, _, _, parts = ix.library(d)
    parent_record, parent_index = mixture.ix.read_index(d, ('index',))
    parent_points, prior_tables = mixture.tm_points.check(d)
    require(rec['categories'] == parent_record['categories'] == parent_points['design']['categories'],
            'P43 product point row order')
    selected = paths['loc'][paths['owner'], 1]
    n = rec['paths']
    idx = x['index'][:, len(REF):].reshape(len(parts), n, NR)
    target = DEST / d
    target.mkdir(exist_ok=True, parents=True)
    tables = []
    files = {}
    parent_error = np.zeros(len(native.DETAIL))
    for j, part in enumerate(parts):
        key = f'product{j:02d}'
        values = native.ProductPoints.prepare(part).evaluate(x[f'code{j:02d}'])
        require(np.isfinite(values).all(), 'P43 product point metrics')
        old = parent_index['index'][j]
        delta = verify_w(values, np.r_[x['index'][j, :len(REF)], idx[j, :, 0]], prior_tables[j],
                         np.r_[old[:len(REF)], old[len(REF) + selected]], d + ' ' + part.category)
        parent_error = np.maximum(parent_error, delta)
        files[key] = s.rs.stable_array(target / (key + '.npy'), values, verify)
        tables.append(values)
    refs, omissions = native.refs(tables, x['index'], pos.h.hf.DEN[d], d != K)
    files['controls'] = s.rs.stable_array(target / 'controls.npy', refs, verify)
    data = {}
    error = 0.
    flags = paths['loc'][paths['owner'], 5:]
    for a, b in mixture.blocks(n, 1024):
        local = np.stack([t[idx[j, a:b]] for j, t in enumerate(tables)])
        actual = batch(d, local, refs, omissions)
        vals = actual['observed']
        require(np.isfinite(vals).all() and actual['against24'][:, 0].all()
                and (d == K or actual['all_delete'][:, 0].all()), 'P43 W raw full or omissions')
        if d != K:
            require(np.array_equal(vals[:, :, :2], draws['observ'][a:b, :, :2]), 'P43 alarm identity')
            require(np.all(actual['drop_fp'][:, 0] >= flags[a:b, 0])
                    and np.all(actual['strong'][:, 0] >= flags[a:b, 1]), 'P43 raw omission flags')
        gap = np.max(np.abs(vals[:, :, 8 if d == K else 7] - draws['observ'][a:b, :, 2]), initial=0.)
        error = max(error, float(gap))
        require(error <= 1e-12, 'P43 ranking identity')
        for key, val in actual.items():
            if key not in data:
                data[key] = np.empty((n, *val.shape[1:]), val.dtype)
            data[key][a:b] = val
    for key, val in data.items():
        files[key] = s.rs.stable_array(target / (key + '.npy'), val, verify)
    require(inputs(d) == params, 'P43 point source changed')
    s.rs.fixed(target / 'accepted.json', dict(inputs=params, files=files, paths=n, dataset=d,
                                              delta=error, prior_delta=parent_error.tolist()), verify)
    print('accepted', d, verify, n, error, parent_error.tolist(), round(time.monotonic() - now, 2), flush=True)


def drop_flags(positions, datasets):
    """Recover both global omission flags for every complete P39 coordinate."""
    fields = ('drop_fp', 'strong')
    combined = np.column_stack([datasets[pos.V][k][:, 0] & datasets[pos.M][k][:, 0] for k in fields])
    flags = combined[positions['slot']]
    require(np.array_equal(flags, positions['loc'][:, 5:]), 'P43 both exact P39 omission flags')
    return flags


def check_flags():
    _, paths = pos.read(('loc', 'slot'))
    points = {d: read(d, ('drop_fp', 'strong'))[1] for d in (pos.V, pos.M)}
    return drop_flags(paths, points)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dataset', choices=(*DS, 'check-flags'))
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    prepare_cpu()
    if args.dataset == 'check-flags':
        flags = check_flags()
        print('validated P39 omission conditions', len(flags), flags.sum(0).tolist(), flush=True)
    else:
        DEST.mkdir(exist_ok=True, parents=True)
        with (DEST / (args.dataset + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.dataset, args.verify)
