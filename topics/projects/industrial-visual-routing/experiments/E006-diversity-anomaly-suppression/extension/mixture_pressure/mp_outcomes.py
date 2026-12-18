"""P43 same-draw comparisons with W and the 24 controls for every role."""
from argparse import ArgumentParser
import fcntl
import time

import numpy as np

import mp_index as ix
from mp_bootstrap import boot, joint
from mp_shared import HERE, P35, ROOT, SCRATCH, kernel_os, mixture, prepare_cpu, private
from mp_index import (AUTH, DS, LABELS, NR, REF, allocate, digest, draw, hashfile, load, pos,
                      pp, require, run_dir, s)

native = private(P35, 'sp_compare')
native.os = kernel_os('R', SCRATCH)
NAMES = ('observ', 'vs24', 'over', 'under', 'facets', 'average')
BYTES = ('vs24', 'over', 'under')
SOURCES = ('mp_outcomes.py', 'mp_shared.py', 'mp_bootstrap.py', 'test_mp_paired.py',
           '../structure_pressure/sp_compare.cpp', '../structure_pressure/sp_compare.py',
           '../tri_everywhere/te_joint.py', '../operations/axis_draw.py', '../authority.py')
BLOCK = 1024
WORK = None


def tag(d):
    return 'mixture-pressure-outcomes-' + d


def spec(d):
    tags = (pos.TAG, ix.tag(d), boot.tag(d), 'tri-frontier-paired-' + d,
            mixture.ix.tag(d), mixture.tm_replay.joint.tag(d))
    return dict(code={k: hashfile(HERE / k) for k in SOURCES}, authorization=AUTH, roles=list(LABELS),
                dataset=d, block=BLOCK, fields=list(NAMES), kernel=native.kernel()[1],
                inputs={name: hashfile(run_dir(name) / 'accepted.json') for name in tags})


def historic(d, slots):
    """Read signed P39 tiles for the selected positions with no legacy writes."""
    rec, _ = mixture.ix.read_index(d, ())
    source = mixture.Joint(mixture.tm_replay.joint, d, rec, mixture.tm_replay, rec['distinct'])
    require(slots.ndim == 1 and slots.dtype.kind == 'u' and np.all(slots < source.size), 'P39 slot bounds')
    out = dict(mask=np.empty((len(slots), native.MASK_BYTES), np.uint8),
               counts=np.empty((len(slots), len(pp.FIELDS)), np.int16),
               against=np.empty((len(slots), len(REF)), np.int16))
    for tile, ids in pp.groups(slots // source.width):
        first = tile * source.width
        data = source.tile(first)
        for key in out:
            out[key][ids] = data[key][slots[ids] - first]
    return out


def validate(out, prior, rates, d):
    require(set(out) == set(NAMES) and np.isfinite(out['observ']).all() and np.isfinite(out['average']).all(),
            'P43 finite output')
    require(np.array_equal(out['vs24'][:, 0], prior['mask'])
            and np.array_equal(pp.POPCOUNT[out['vs24'][:, 0]].sum(1), rates)
            and np.array_equal(rates, prior['counts'][:, 0]), 'P43 W P39 win bitmap and rate identity')
    if d != pos.K:
        facets = [pp.FIELDS.index(name) for name in ('pass_micro', 'pass_fp', 'pass_auc', 'only_fp')]
        require(np.array_equal(out['facets'][:, 0], prior['counts'][:, facets]), 'P43 W P39 draw facets')
    require(not np.any(out['over'] & out['under']) and not out['over'][:, 0].any()
            and not out['under'][:, 0].any(), 'P43 directional order')


def references(d, index, tables, den):
    raw = joint.gather(tables, index[:, :len(REF)], den)
    prior = draw.reference(d, REF)
    require(all(np.array_equal(new, prior[key].T) for new, key in
                zip(raw, (4,) if d == pos.K else (0, 1, 3), strict=True)), 'P43 24-control bootstrap')
    return joint.reference(raw)


def spans(n):
    return tuple((a, min(a + BLOCK, n)) for a in range(0, n, BLOCK))


def one(job):
    start = time.process_time()
    a, b = job
    d, stamp, idx, ptr, den, refs, folder, rates, control, verify = WORK
    root = folder / 'tiles' / f'{a:08d}'
    marker = root / 'accepted.json'
    key = dict(stamp=stamp, first=a, stop=b)
    if not verify and marker.exists():
        proof = load(marker)
        require(all(proof[k] == v for k, v in key.items()) and set(proof['files']) == set(NAMES),
                'P43 resumed outcome tile')
        draw.reopen(root, proof['files'])
    else:
        out = native.evaluate(np.ascontiguousarray(idx[a:b]), ptr, den, refs)
        validate(out, {k: v[a:b] for k, v in control.items()}, rates[a:b], d)
        files = {k: s.rs.stable_array(root / (k + '.npy'), out[k], verify) for k in NAMES}
        s.rs.fixed(marker, dict(key, files=files), verify)
    return str(a), hashfile(marker), time.process_time() - start


def run(d, workers, verify):
    global WORK
    start = time.monotonic()
    settings = spec(d)
    stamp = digest(settings)
    record, x = ix.read_index(d, ('index', 'owners', 'slots'))
    paths, r = pos.read(('owner', 'slot', 'rates', 'p39_slots'))
    joined = r['owner'][x['owners']]
    ds = DS.index(d)
    control = historic(d, r['p39_slots'][joined, ds])
    rates = r['rates'][joined, ds]
    require(record['paths'] == paths['paths'] == len(x['slots'])
            and np.array_equal(r['p39_slots'][joined, ds][x['slots']], r['p39_slots'][r['owner'], ds])
            and np.array_equal(rates[x['slots']], r['rates'][r['owner'], ds])
            and record['unique'] == len(joined), 'P43 comparison path map')
    tables, den = boot.read(d)
    ptr = joint.expand_ptr(tables)
    refs = references(d, x['index'], tables, den)
    dest = run_dir(tag(d)) if verify else allocate(tag(d), [run_dir(k).name for k in settings['inputs']],
                                                  stamp=stamp, dataset=d)
    active = x['index'][:, len(REF):].T.reshape(record['paths'], NR, len(ptr))[x['owners']]
    WORK = d, stamp, active, ptr, den, refs, dest, rates, control, verify
    tasks = spans(len(joined))
    print('ready', d, len(r['slot']), paths['paths'], len(joined), len(tasks), flush=True)
    cpu = 0.
    proof = {}
    try:
        for number, (key, sig, elapsed) in enumerate(draw.pool_map(one, tasks, workers), 1):
            cpu += elapsed
            proof[key] = sig
            if number == 1 or number % 10 == 0 or number == len(tasks):
                print('completed', d, number, len(tasks), round(cpu, 2), round(time.monotonic() - start, 2), flush=True)
    finally:
        WORK = None
    require(settings == spec(d) and len(proof) == len(tasks), 'P43 outcome coverage')
    data = dict(spec=settings, paths=paths['paths'], unique=len(joined), matched=len(r['slot']),
                run=dest.name, config=hashfile(dest / 'config.json'), tiles=proof)
    s.rs.fixed(dest / 'accepted.json', data, verify)
    print('accepted', verify, d, stamp, round(time.monotonic() - start, 2), flush=True)


def read(d, names=NAMES):
    """Verify each tile and return the P35-shaped arrays in P43 path order."""
    dest = run_dir(tag(d))
    mark = load(dest / 'accepted.json')
    require(mark['spec'] == spec(d) and mark['config'] == hashfile(dest / 'config.json')
            and mark['run'] == dest.name and set(names) <= set(NAMES), 'P43 draw receipt')
    if not names:
        return mark, {}
    index, x = ix.read_index(d, ('slots',))
    require(index['unique'] == mark['unique'] and index['paths'] == mark['paths'], 'P43 draw index')
    sig = digest(mark['spec'])
    out = {}
    slots = x['slots']
    tasks = spans(mark['unique'])
    require(len(tasks) == len(mark['tiles']), 'P43 draw tile count')
    groups = dict(pp.groups(slots // BLOCK))
    for a, b in tasks:
        root = dest / 'tiles' / f'{a:08d}'
        marker = root / 'accepted.json'
        rec = load(marker)
        require(hashfile(marker) == mark['tiles'][str(a)] and rec['stamp'] == sig
                and (a, b) == (rec['first'], rec['stop']), 'P43 draw tile')
        target = groups[a // BLOCK]
        for key, val in draw.reopen(root, {k: rec['files'][k] for k in names}).items():
            if key not in out:
                out[key] = np.empty((len(slots), *val.shape[1:]), val.dtype)
            out[key][target] = val[slots[target] - a]
    return mark, out


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('dataset', choices=DS)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    prepare_cpu(args.workers)
    with (ROOT / ('outcomes-' + args.dataset + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.dataset, args.workers, args.verify)
