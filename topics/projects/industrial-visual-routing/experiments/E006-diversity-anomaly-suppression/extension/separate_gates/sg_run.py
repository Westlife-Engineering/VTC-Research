"""Seal, compute, and read P63's exact paired CPU grid."""
from argparse import ArgumentParser
from dataclasses import replace
import fcntl
import os
import time

import numpy as np

import sg_data as s
import me_run as paired
import lk_replay as historical

from sg_data import DS, FORMAT, HERE, ROOT, TAG, CONTEXTS, draw, require, hashfile
from me_data import AUTH, END, R, allocate, digest, fixed, load, run_dir

LOCK = ROOT / 'protocol.json'
DISK_LIMIT = 500 * 2**20
TILE = 512
P58_FIELDS = ('line', 'u', 'state')
FILES = ('PLAN.md', 'sg_data.py', 'sg_run.py', 'test_sg.py',
         '../matched_exchange/me_data.py', '../matched_exchange/me_run.py',
         '../operations/axis_draw.py', '../operations/axis_fold.py',
         '../operations/action_statics.py', '../operations/compact_draws.py',
         '../linked_concentration/lk_grid.py', '../linked_concentration/lk_run.py',
         '../linked_concentration/lk_index.py', '../linked_concentration/lk_replay.py',
         '../../stats_bootstrap6.py')
fixed.STAGES['P58'] = ('linked_concentration', 'lk')


def tag(d):
    return TAG + '-' + d


def spec():
    grid = s.source()
    scans = dict(P58_scan=hashfile(grid[0] / 'accepted.json'),
                 P58_index=s.lk_index.check(grid), P60=paired.check())
    parents = {}
    for d in DS:
        paths = (s.lk_index.tag(d), historical.joint.tag(d), 'tri-frontier-paired-' + d)
        parents[d] = {name: hashfile(run_dir(name) / 'accepted.json') for name in paths}
        parents[d]['P58_common'] = hashfile(fixed.folder('P58', d) / 'accepted.json')
    return dict(stage='P63', authorization=AUTH, contexts=CONTEXTS, windows=s.WINDOWS,
                columns=FORMAT, modes={d: s.modes(d) for d in DS}, boundaries=s.BOUNDARIES,
                axis='inclusive first >= endpoint; CP31 >= cut routes to the upper action',
                equivalence='bit-exact FP64 calibration and test score vectors; independently across axes',
                references=list(s.lk_index.REF), statics=list(s.lk_index.STATIC), draws=draw.REPS, seed=draw.SEED,
                bitorder='big; primary, then public; observed score excluded', numpy=np.__version__,
                source=scans, parents=parents, code={name: hashfile(HERE / name) for name in FILES},
                alarms=paired.BOOT.alerts.prepare(), ap=paired.BOOT.precision.signature())


def check():
    saved = load(LOCK)
    require(saved['stamp'] == digest(saved['spec']) == digest(spec()), 'P63 signed protocol')
    return saved['stamp']


def seal(verify):
    current = spec()
    draw.fixed(LOCK, dict(stamp=digest(current), spec=current), verify)
    print('sealed P63', digest(current), flush=True)


def controls(d, parts):
    states = draw.state_order(parts)
    weights = [paired.BOOT.alerts.weights(p, k) for p, k in zip(parts, states, strict=True)]
    labels = [*range(24), *s.lk_index.STATIC_COLUMNS]
    tables, ids = zip(*(paired.compute(p, p.reps[labels], w, d == s.lk.K)
                       for p, w in zip(parts, weights, strict=True)), strict=True)
    den = np.stack([w[3] for w in weights])
    ref = fixed.pool(tables, np.stack(ids), den)
    old = draw.reference(d, s.lk_index.REF)
    for values, k in zip(ref, (4,) if d == s.lk.K else (0, 1, 3), strict=True):
        require(np.array_equal(values[:24], old[k].T), 'same signed 24 references and paired draws')
    return weights, den, tuple(draw.extrema(ref, np.arange(n)) for n in (24, 30))


def p58_inputs(d, n):
    grid = s.source()
    row = s.lk_scan.read(grid, s.lk_scan.tasks()[0], (*P58_FIELDS, d + '_counts', d + '_rank'))
    keys = ('index', 'slots', *(f'code{i:02}' for i in range(n)))
    rec, index = s.lk_index.read_index(d, keys)
    _, joint = historical.joint.read(d, ('counts', 'mask'))
    _, common = fixed.read('P58', d, ('counts', 'observed', 'bits'), modules=(s.lk_index, historical))
    require(len(index['slots']) == len(row['state']) and len(rec['categories']) == n, 'P58 signed scope')
    return row, rec['categories'], index, joint, common


def p58_alignment(d, g, inputs, archive, arrays):
    """Verify the three overlapping P58 lanes on all scores and every signed complete point."""
    row, categories, ix, joint, common = archive
    axis = inputs.axis
    center = int(s.window_indices(axis, (s.CENTER, s.CENTER))[0])
    v = np.arange(len(axis))
    u = (v, v*0 + center, v)
    w = (v, v, v*0 + center)
    proof = np.full((len(s.KINDS), len(axis)), -1, np.int32)
    for kind, line in enumerate(s.p58_lines(g)):
        lo, hi = s.lk.ACTIONS[line, :2]
        r, c = arrays['low_map'][u[kind]], arrays['high_map'][w[kind]]
        for i, p in enumerate(inputs.parts):
            ids = arrays['product_ids'][i, r, c]
            p63 = arrays[f'codes{i:02}'][ids]
            expect = np.where(inputs.cp[p.seq] < axis[:, None], p.reps[lo], p.reps[hi])
            require(np.array_equal(p63, expect) and p.category == categories[i],
                    f'P58 FP64 row score alignment {d} {line} {p.category}')
        lane = historical.lane_positions(row, 0, line)
        supported = row['state'][lane]
        full, here, _ = np.intersect1d(inputs.state_ids, supported, assume_unique=True, return_indices=True)
        require(len(full) > 0, 'P58 complete witnesses')
        pos = lane.start + np.searchsorted(supported, full)
        proof[kind, here] = pos
        for i in range(len(inputs.parts)):
            ids = arrays['product_ids'][i, r[here], c[here]]
            book = ix[f'code{i:02}'][ix['index'][i, 24 + pos]]
            require(np.array_equal(arrays[f'codes{i:02}'][ids], book), 'P58 signed product codebook')
        slot = ix['slots'][pos]
        out = arrays['main'][r[here], c[here]]
        bits = arrays['bits'][r[here], c[here]]
        require(np.array_equal(bits[:, 0], joint['mask'][slot])
                and np.array_equal(bits[:, 1], common['bits'][slot])
                and out[:, 4].all() and np.array_equal(out[:, 5], common['observed'][slot])
                and np.array_equal(out[:, 6], joint['counts'][slot, 0])
                and np.array_equal(out[:, 7], common['counts'][slot, 1]),
                f'P58 complete paired masks and original support {d} {line}')
        rank = row[d + '_rank'][pos, int(d == s.lk.K)]
        require(np.all(np.abs(out[:, 3 if d == s.lk.K else 2] - rank) <= 1e-14),
                f'P58 native rank {d} {line}')
        if d != s.lk.K:
            require(np.array_equal(out[:, :2], row[d + '_counts'][pos, :2]), 'P58 micro and FP')
    return proof


def verify_restore(inputs, g, mode, base, variant):
    """Check all product changes against an independent, row-local restore of unmodified scores."""
    lm, hm, orig, oi = base
    lv, hv, changed, vi = variant
    a, b = (np.unique(x, return_index=True)[1] for x in (lm, hm))
    require(np.array_equal(lv, lv[a][lm]) and np.array_equal(hv, hv[b][hm]),
            'restoration only merges existing threshold states')
    for i, part in enumerate(inputs.parts):
        v = vi[i][np.ix_(lv[a], hv[b])]
        pairs = np.unique(np.column_stack((oi[i].ravel(), v.ravel())), axis=0)
        expected = orig[i][pairs[:, 0]]
        for side, w in inputs.witnesses.items():
            if mode not in (side, 'both') or i != w['product_index']:
                continue
            j = w['product_row']
            action = s.lk_index.COLUMNS.index(w['contexts'][g]['restored'])
            expected[:, j] = part.reps[action, j]
        require(np.array_equal(expected, changed[i][pairs[:, 1]]), 'only the intended MVTec scores changed')


def variants(d, g, inputs):
    designs = {mode: s.code_grid(inputs, g, mode) for mode in s.modes(d)}
    for mode in s.modes(d)[1:]:
        verify_restore(inputs, g, mode, designs['none'], designs[mode])
    return designs


def product_tables(d, inputs, weights, designs):
    tables, lookup = [], []
    for j, (part, weight) in enumerate(zip(inputs.parts, weights, strict=True)):
        codes = [v[2][j] for v in designs.values()]
        data, indices = paired.compute(part, np.concatenate(codes), weight, d == s.lk.K)
        tables.append(data)
        lookup.append(np.split(indices, np.cumsum([len(c) for c in codes[:-1]])))
    return tables, tuple(zip(*lookup, strict=True))


def bytes_for(designs):
    return sum(low.nbytes + high.nbytes + ids.nbytes + sum(c.nbytes for c in codes)
               + ids[0].size * (8 * len(FORMAT) + 500)
               for low, high, codes, ids in designs.values())


def evaluate(d, g, inputs, weights, den, control, archive):
    designs = variants(d, g, inputs)
    tables, lookups = product_tables(d, inputs, weights, designs)
    center = int(s.window_indices(inputs.axis, (s.CENTER, s.CENTER))[0])
    central = None
    for (mode, (low, high, codes, ids)), lookup in zip(designs.items(), lookups, strict=True):
        shape = ids.shape[1:]
        points = np.empty((np.prod(shape), len(FORMAT)), np.float64)
        bits = np.empty((len(points), 2, 250), np.uint8)
        flat = ids.reshape(len(ids), -1)
        for start in range(0, len(points), TILE):
            block = slice(start, start + TILE)
            cols = np.stack([mp[idx] for mp, idx in zip(lookup, flat[:, block], strict=True)])
            points[block], bits[block] = paired.summarize(tables, cols, den, control)
        arrays = dict(axis=inputs.axis, state_ids=inputs.state_ids, low_map=low, high_map=high,
                      main=points.reshape(*shape, len(FORMAT)), bits=bits.reshape(*shape, 2, 250),
                      product_ids=ids, **{f'codes{i:02}': v for i, v in enumerate(codes)})
        a, b = low[center], high[center]
        observed = (arrays['main'][a, b], arrays['bits'][a, b])
        if mode == 'none':
            central = observed
            arrays['p58_position'] = p58_alignment(d, g, inputs, archive, arrays)
        else:
            require(all(np.array_equal(x, y) for x, y in zip(observed, central, strict=True)),
                    'central score and draw invariance under restoration')
        yield mode, arrays


def pilot_axis(inputs):
    states = np.linspace(0, len(inputs.axis) - 1, 7, dtype=np.int32)
    specials = np.searchsorted(inputs.axis, [s.CENTER, *s.BOUNDARIES.values()])
    states = np.unique(np.r_[states, specials - 1, specials, specials + 1])
    return replace(inputs, axis=inputs.axis[states], state_ids=inputs.state_ids[states])


def process(d, verify, pilot=False):
    begin = time.monotonic()
    if pilot:
        spec()
    else:
        stamp = check()
        if (R / 'control' / (tag(d) + '-id')).exists():
            path = run_dir(tag(d))
        else:
            require(not verify and time.time() < END, 'first P63 execution within authorized duration')
            path = allocate(tag(d), parents=tuple(run_dir(k).name for k in
                            (s.lk.TAG, s.lk_index.tag(d), historical.joint.tag(d))),
                            protocol=stamp, dataset=d)
        cfg = load(path / 'config.json')
        require(cfg['authorization'] == AUTH and cfg['created'] < END and cfg['run'] == path.name
                and cfg['scope'] == dict(protocol=stamp, dataset=d), 'registered P63 scope')
    inputs = s.library(d)
    for g in range(len(CONTEXTS)) if pilot else ():
        full = variants(d, g, inputs)
        print(' full shape', d, g, {k: v[3].shape[1:] for k, v in full.items()},
              'estimated bytes', bytes_for(full), flush=True)
        del full
    if pilot:
        print('restored test row witnesses', d, inputs.witnesses, flush=True)
        inputs = pilot_axis(inputs)
    weights, den, control = controls(d, inputs.parts)
    archive = p58_inputs(d, len(inputs.parts))
    total, blocks = 0, {}
    for g in range(len(CONTEXTS)):
        receipts = {}
        for mode, arrays in evaluate(d, g, inputs, weights, den, control, archive):
            size = sum(x.nbytes + 256 for x in arrays.values())
            total += size
            require(total <= DISK_LIMIT, 'P63 per-dataset output cap')
            print('grid', d, g, mode, arrays['main'].shape[:2], len(inputs.axis), size,
                  round(time.monotonic()-begin, 1), flush=True)
            if not pilot:
                directory = path / f'{g:02}' / mode
                files = draw.publish(directory, arrays, verify)
                draw.fixed(directory / 'accepted.json', dict(dataset=d, context=g, mode=mode, protocol=stamp,
                           files=files, categories=[p.category for p in inputs.parts], bytes=size,
                           witnesses=inputs.witnesses, shape=list(arrays['main'].shape), states=len(inputs.axis)), verify)
                receipts[mode] = hashfile(directory / 'accepted.json')
        if not pilot:
            blocks[str(g)] = receipts
    if not pilot:
        require(stamp == check(), 'P63 protocol drift')
        draw.fixed(path / 'accepted.json', dict(dataset=d, protocol=stamp, config=hashfile(path / 'config.json'),
            run=path.name, blocks=blocks, bytes=total), verify)
        print('accepted P63', d, verify, digest(blocks), total, flush=True)


def read(d, g, stamp, mode='none'):
    require(d in DS and 0 <= g < len(CONTEXTS) and mode in s.modes(d), 'P63 dataset and context')
    path = run_dir(tag(d))
    accepted = load(path / 'accepted.json')
    directory = path / f'{g:02}' / mode
    rec = load(directory / 'accepted.json')
    blocks = accepted['blocks']
    require(accepted['config'] == hashfile(path / 'config.json') and accepted['run'] == path.name
            and accepted['dataset'] == rec['dataset'] == d and rec['context'] == g and rec['mode'] == mode
            and accepted['protocol'] == rec['protocol'] == stamp
            and set(blocks) == set(map(str, range(len(CONTEXTS))))
            and all(set(x) == set(s.modes(d)) for x in blocks.values())
            and blocks[str(g)][mode] == hashfile(directory / 'accepted.json'), 'P63 signed data')
    keys = {'axis', 'state_ids', 'low_map', 'high_map', 'main', 'bits', 'product_ids',
            *(f'codes{i:02}' for i in range(len(rec['categories'])))}
    if mode == 'none':
        keys.add('p58_position')
    require(set(rec['files']) == keys, 'P63 array inventory')
    arrays = draw.reopen(directory, rec['files'])
    a, b, c = rec['shape']
    n = rec['states']
    require(arrays['axis'].shape == arrays['state_ids'].shape == arrays['low_map'].shape
            == arrays['high_map'].shape == (n,) and c == len(FORMAT)
            and arrays['main'].shape == (a, b, c) and arrays['bits'].shape == (a, b, 2, 250)
            and arrays['product_ids'].shape == (len(rec['categories']), a, b)
            and np.array_equal(np.unique(arrays['low_map']), np.arange(a))
            and np.array_equal(np.unique(arrays['high_map']), np.arange(b)), 'P63 reconstructible axes')
    return rec, arrays


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('seal', 'check', 'pilot', *DS))
    cli.add_argument('dataset', nargs='?', choices=DS)
    cli.add_argument('--verify', action='store_true')
    args = cli.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P63 CPU only')
    s.lk_index.install()
    if args.command == 'pilot':
        require(args.dataset is not None and not args.verify, 'pilot requires one dataset')
        process(args.dataset, False, pilot=True)
    else:
        require(args.dataset is None, 'unexpected dataset argument')
        ROOT.mkdir(parents=True, exist_ok=True)
        with (ROOT / (args.command + '.lock')).open('a') as fp:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == 'seal':
                seal(args.verify)
            elif args.command == 'check':
                print(check())
            else:
                process(args.command, args.verify)
