"""Extract the signed P29 complete intersection, one archive per H/CP cell."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'three_actions'))
import tri_collect as panel
import tri_data as td
import tri_engine as engine
import tri_identify as identify
import tri_publish as publish
import tri_select as select
from tri_data import DS, K, M, V, hashfile, load, require

DEST = td.R / 'extension/tri_frontier/extract'
KEYS = identify.KEYS
TRACK = panel.TRACK
FULL = publish.FULL
COUNT = td.COUNT
COUNTS = tuple(engine.TITLES[:7])
RANKS = tuple(engine.TITLES[7:])
MINIMUM = ('micro_gain', 'fp_reduction', 'auc_gain')
TOTAL = 12_848_475
UNIQUE = 10_877_086
FOURTH_MEASURED = 2_347
DUPLICATE_TOL = 1e-12
READOUTS = tuple(f'{d}_{k}' for d in DS for k in ('counts', 'rank'))
MINIMA = tuple(f'{d}_min' for d in (V, M))
FLAGS = (*TRACK, *engine.GATES, 'drop_four', 'control', 'single_factor')
SCALARS = dict(row='int32', side='uint8', state='int32', code='int64', three='bool',
               actions='uint8', U='int32', H='int32', left='float64', right='float64',
               over_W2B='int8', **dict.fromkeys(FLAGS, 'bool'))
FIELDS = tuple((*SCALARS, *READOUTS, *MINIMA))
OWNER = None


def authenticate():
    stamp, base, scan = panel.validation()
    reduced = panel.check()
    native = td.ROOT
    published = load(native / 'panorama/accepted.json')
    require(published['script'] == hashfile(publish.__file__)
            and published['panel'] == hashfile(panel.ROOTDIR / 'accepted.json')
            and published['fourth'] == hashfile(native / 'fourth/accepted.json'),
            'P29 published sources')
    for name in ('cells', 'distinct'):
        require(published['tables'][name]['sha256'] == hashfile(publish.DEST / (name + '.csv')),
                'P29 published ' + name)
    wins, fourth = publish.fourth()
    cells = {(r['key'], r['side']): r for r in td.csv_rows(publish.DEST / 'cells.csv')}
    distinct = td.csv_rows(publish.DEST / 'distinct.csv')
    require(set(cells) == {(k, side) for k in KEYS for side in td.LABEL}
            and scan['stats']['spare_iso_omit'] == TOTAL
            and reduced['columns']['unique'][panel.BASE.index('spare_iso_omit')] == UNIQUE
            and fourth['states'] == FOURTH_MEASURED
            and sum(map(len, wins.values())) == FOURTH_MEASURED
            and sum(win for trips in wins.values() for _, _, win in trips) == fourth['over_W2B_all'],
            'P29 signed census')
    roster = td.csv_rows(td.OUT / 'trials.csv')
    require(len(roster) == COUNT and all(int(r['row']) == i and
            tuple(r[k] for k in ('low', 'upper', 'other')) == td.TRIPLES[i]
            for i, r in enumerate(roster)), 'P29 roster')
    control = np.asarray([bool(r['control']) for r in roster])
    factor = np.asarray([bool(r['factor']) for r in roster])
    design = dict(stamp=stamp, authorization=td.AUTH, scan=hashfile(base / 'accepted.json'),
                  panels=published['panel'], panorama=hashfile(native / 'panorama/accepted.json'),
                  fourth=published['fourth'], sources={k: hashfile(HERE / k) for k in
                  ('PLAN.md', 'tf_extract.py', 'test_tf_extract.py', '../operations/control.py')},
                  order=list(KEYS), sides=list(td.LABEL), libraries=list(DS),
                  fields=list(FIELDS), counts=list(COUNTS), ranks=list(RANKS),
                  minima=list(MINIMUM), duplicate_rank_atol=DUPLICATE_TOL,
                  cohort_size=identify.N, point_order=['side', 'row', 'state'],
                  control='nominal L/U/B includes a P29 roster control',
                  single_factor='nominal L/U/B has a P29 roster factor (A, D, lambda or beta_C)',
                  intervals='left-open right-closed; outer endpoints are infinite',
                  W2B={'unmeasured': -1, 'loss': 0, 'win': 1})
    return design, base, scan, reduced, wins, cells, distinct, control, factor


def take_fourth(wins, samples, size, full_all):
    ref = np.asarray(wins, dtype=np.int64).reshape(-1, 3)
    line, state, outcome = ref.T
    found = line * size + state
    require(np.all((line >= 0) & (line < 2 * COUNT) & (state >= 0) & (state < size))
            and np.all((outcome == 0) | (outcome == 1))
            and np.array_equal(np.sort(found), samples[full_all]), 'fourth comparison coverage')
    value = np.full(len(samples), -1, np.int8)
    value[np.searchsorted(samples, found)] = outcome
    return value


def action_count(arms, upper, total):
    low, u, b = arms.T
    low_active = total < identify.N
    u_active = upper > 0
    b_active = upper < total
    new_u = u_active & (~low_active | (u != low))
    new_b = b_active & (~low_active | (b != low)) & (~u_active | (b != u))
    return low_active.astype(np.uint8) + new_u + new_b


def dimensions(key, book, samples, control, factor):
    z = book['z']
    line, state = divmod(samples, len(z))
    side, row = divmod(line, COUNT)
    used = book['used']
    upper = used[side, state]
    total = np.full(len(row), used[0, 0], np.int32)
    gate = td.NAMES.index(key.split('-')[0])
    code, three = identify.codes((gate, book['mask'], used, None), line, state)
    actions = action_count(td.IDS[row], upper, total)
    require(np.all((actions >= 1) & (actions <= 3)) and np.array_equal(three, actions == 3)
            and (code >= 0).all(), 'canonical routing ' + key)
    return dict(row=row.astype(np.int32), side=side.astype(np.uint8), state=state.astype(np.int32),
                code=code, three=three, actions=actions, U=upper, H=total,
                left=np.where(state == 0, -np.inf, z[state - 1]), right=z[state],
                control=control[row], single_factor=factor[row])


def direct_wins(d, count, rank, observed, opponent):
    a, b = observed
    x, y = opponent
    if d == K:
        return rank[a, b, 1] > rank[x, y, 1] + td.TOL
    return ((count[a, b, 0] > count[x, y, 0]) & (count[a, b, 1] <= count[x, y, 1])
            & (rank[a, b, 0] >= rank[x, y, 0] - td.TOL))


def gather_readings(f, axis, a, b, line, state, change):
    joint = axis['joint'][state]
    n = b - a
    side, row = divmod(line, n)
    w2 = td.FIRST[a + row] - a
    available = (w2 >= 0) & (w2 < n)
    comparisons = np.ones((len(line), 3), bool)
    values = {}
    for d in DS:
        count, rank = f[d + '_counts'], f[d + '_rank']
        native = axis[d]
        require(count.shape == (2 * n, len(native), len(COUNTS)) and count.dtype == np.int16
                and rank.shape == (2 * n, len(native), len(RANKS)) and rank.dtype == np.float64,
                'native readings ' + d)
        at = np.searchsorted(native, joint)
        values[d + '_counts'] = count[line, at]
        values[d + '_rank'] = rank[line, at]
        require(np.all(np.isfinite(values[d + '_rank'])), 'nonfinite rank ' + d)
        for j, stop in enumerate((0, -1)):
            comparisons[:, j] &= direct_wins(d, count, rank, (line, at), (row, stop))
        comparisons[available, 2] &= direct_wins(
            d, count, rank, (line[available], at[available]),
            (w2[available] + side[available] * n, at[available]))
    require(np.array_equal(comparisons[:, :2], change[:, :2])
            and np.array_equal(comparisons[available, 2], change[available, 2]),
            'native raw comparisons')
    return values


def decisions(upper, total, minima, change):
    micro = (minima[V][:, 0] >= 2) & (minima[M][:, 0] >= 2)
    drop_fp = (minima[V][:, 1] >= 1) & (minima[M][:, 1] >= 1)
    drop_both = micro & drop_fp
    gu, gb, w2 = change.T
    uw = gu & w2
    full = uw & gb
    middle = 20 * np.minimum(upper, total - upper) >= total
    return dict(spare_iso_omit=np.ones(len(upper), bool), drop_fp=drop_fp, drop_both=drop_both,
                full_U=gu, full_B=gb, full_W2=w2, full_U_W2=uw, full_all=full,
                drop_U_W2=uw & drop_both, drop_all=full & drop_both,
                inside=middle, inside_drop=middle & drop_both, inside_U_W2=middle & uw,
                inside_all=middle & full, inside_drop_U_W2=middle & uw & drop_both,
                inside_drop_all=middle & full & drop_both, over_U=gu, over_B=gb, over_W2=w2)


def extract_piece(folder, axis, receipt, a, b, expected):
    size = len(axis['joint'])
    with select.open_piece(folder, a, receipt) as f:
        full = f['diagnoses'][:, -1]
        line = f['line'][full].astype(np.int64)
        state = f['state'][full].astype(np.int64)
        side, offset = divmod(line, b - a)
        positions = (side * COUNT + a + offset) * size + state
        require(np.array_equal(positions, expected) and len(positions) == receipt['stats']['spare_iso_omit'],
                'P29 native complete coverage')
        starts, changes = f['change_first'], f['change_values']
        require(starts[0] == 0 and np.all(starts[1:] > starts[:-1])
                and changes.shape == (len(starts), len(engine.GATES)), 'native comparison runs')
        change = changes[np.searchsorted(starts, line * size + state, side='right') - 1]
        minima = {d: f[d + '_min'] for d in (V, M)}
        for d, val in minima.items():
            require(val.shape == (len(line), len(MINIMUM)) and val.dtype == np.float64
                    and np.isfinite(val).all() and td.pr.rs.ok(val).all()
                    and (val[:, :2] == np.rint(val[:, :2])).all(), 'native omission minima ' + d)
        flags = decisions(axis['used'][side, state], axis['used'][0, 0], minima, change)
        bits = f['strict'][full]
        require(all(np.array_equal(flags[name], ((bits >> j) & 1) != 0)
                    for j, name in enumerate(engine.EXTRA))
                and all(int(flags[name].sum()) == receipt['stats'][name] for name in TRACK),
                'signed layer decisions')
        values = gather_readings(f, axis, a, b, line, state, change)
    return dict(**values, **flags, **{d + '_min': val for d, val in minima.items()})


def cell_source(state, key):
    design, base, scan, reduced, _, cells, *_ = state
    folder, axis_hash, axis, receipt = select.axes(base, design['stamp'], key, scan)
    book = panel.read(key, reduced)
    z = axis['joint']
    require(np.array_equal(z, book['z']) and np.array_equal(axis['used'], book['used'])
            and z.dtype == np.float64 and np.isfinite(z[:-1]).all() and np.isposinf(z[-1])
            and np.all(z[1:] > z[:-1]) and book['used'].dtype == np.int32
            and np.array_equal(axis['inside'], 20 * np.minimum(book['used'],
                book['used'][0, 0] - book['used']) >= book['used'][0, 0]), 'signed routing axes ' + key)
    for i, side in enumerate(td.LABEL):
        line = slice(i * COUNT, (i + 1) * COUNT)
        published = cells[key, side]
        require(int(published['axis']) == len(z) and int(published['H']) == book['used'][0, 0]
                and all(np.array_equal(book[name][line].sum(0),
                    [int(published[field + '_' + name]) for field in panel.PANEL])
                    for name in publish.TYPES), 'published cell ' + key)
    require(all(book['counts'][:, j].sum() == receipt['stats'][name]
                for j, name in enumerate(panel.PANEL)), 'signed cell counts ' + key)
    return folder, axis_hash, axis, receipt, book


def build_cell(state, key):
    design, _, _, reduced, wins, _, _, control, factor = state
    folder, axis_hash, axis, receipt, book = cell_source(state, key)
    size = len(axis['joint'])
    samples = publish.unpack(book['cuts'], size, FULL)
    require(len(samples) == receipt['stats']['spare_iso_omit']
            and (samples[1:] > samples[:-1]).all(), 'signed point order ' + key)
    out = dimensions(key, book, samples, control, factor)
    values = {d + '_counts': np.empty((len(samples), len(COUNTS)), np.int16) for d in DS}
    values.update({d + '_rank': np.empty((len(samples), len(RANKS)), np.float64) for d in DS})
    values.update({d + '_min': np.empty((len(samples), len(MINIMUM)), np.float64) for d in (V, M)})
    values.update({name: np.empty(len(samples), bool) for name in (*TRACK, *engine.GATES)})
    pieces = {}
    for a, b in td.CHUNKS:
        lo, hi, rev_lo, rev_hi = np.searchsorted(samples, np.array([a, b, a + COUNT, b + COUNT]) * size)
        if hi == lo and rev_hi == rev_lo:
            continue
        require(td.CHUNKS[select.index(a)] == (a, b), 'native chunk index')
        doc, signature = select.receipt_for(folder, design['stamp'], a, b, axis_hash, receipt)
        take = np.r_[lo:hi, rev_lo:rev_hi]
        piece = extract_piece(folder, axis, doc, a, b, samples[take])
        for field, value in piece.items():
            values[field][take] = value
        pieces[str(a)] = signature
    out.update(values)
    for name in TRACK:
        j = panel.PANEL.index(name)
        require(np.array_equal(samples[out[name]], publish.unpack(book['cuts'], size, j))
                and int((out[name] & out['three']).sum()) == int(book['only_three'][:, j].sum()),
                'signed layer coverage ' + key + ' ' + name)
    out['over_W2B'] = take_fourth(wins.get(key, []), samples, size, out['full_all'])
    out['drop_four'] = (out['over_W2B'] == 1) & out['drop_all']
    sources = dict(scan=hashfile(folder / 'accepted.json'), axis=axis_hash,
                   panel=reduced['grid'][key]['files'], pieces=pieces)
    require(set(out) == set(FIELDS), 'archive fields')
    return {k: out[k] for k in FIELDS}, sources


def read(key, receipt, fields=None):
    """Read selected members of a hash-authenticated cell archive."""
    path = DEST / (key + '.npz')
    record = receipt['grid'][key]
    require(hashfile(path) == record['sha256'] and path.stat().st_size == record['bytes'],
            'extracted cell ' + key)
    with np.load(path, allow_pickle=False) as f:
        require(tuple(f.files) == FIELDS, 'archive fields ' + key)
        return {k: f[k] for k in (FIELDS if fields is None else fields)}


def check():
    """Verify the acceptance receipt against the currently signed P29 sources."""
    design, *_ = authenticate()
    record = load(DEST / 'accepted.json')
    require(record['design'] == design and set(record['grid']) == set(KEYS)
            and record['audit']['states'] == TOTAL and record['audit']['unique'] == UNIQUE,
            'extraction receipt')
    return record


def worker(key):
    state, verify = OWNER
    started = time.monotonic()
    manifest = DEST / (key + '.json')
    path = DEST / (key + '.npz')
    design = td.digest(state[0])
    if manifest.exists() and not verify:
        saved = load(manifest)
        require(saved['design'] == design and saved['key'] == key
                and saved['sha256'] == hashfile(path) and saved['bytes'] == path.stat().st_size,
                'resume extraction ' + key)
    else:
        arrays, sources = build_cell(state, key)
        proof = td.p.compress(path, arrays, verify)
        record = dict(key=key, design=design, sources=sources, sha256=proof,
                      bytes=path.stat().st_size, states=len(arrays['row']))
        saved = td.s.rs.fixed(manifest, record, verify)
    print(key, saved['states'], saved['bytes'], round(time.monotonic() - started, 2), flush=True)
    return key, saved


def flag_word(f):
    flags = np.zeros(len(f['code']), np.uint32)
    series = (f[k] for k in TRACK)
    for j, mask in enumerate((*series, f['over_W2B'] == 1, f['drop_four'], f['three'])):
        flags |= mask.astype(np.uint32) << j
    return flags


def duplicate_order(code):
    order = np.argsort(code, kind='stable')
    ranks = code[order]
    starts = np.r_[0, np.flatnonzero(ranks[1:] != ranks[:-1]) + 1]
    if not len(order):
        return order, np.empty(0, np.int64), 0
    size = np.diff(starts, append=len(order))
    repeated = size[size > 1]
    return order[np.repeat(size > 1, size)], np.cumsum(repeated) - repeated, len(size)


def audit_equal_counts(values, first, label):
    require(np.array_equal(np.minimum.reduceat(values, first, axis=0),
                           np.maximum.reduceat(values, first, axis=0)), 'duplicate ' + label)


def audit_equal_rank(values, first, label):
    width = np.maximum.reduceat(values, first, axis=0) - np.minimum.reduceat(values, first, axis=0)
    maximum = float(np.max(width, initial=0))
    require(maximum <= DUPLICATE_TOL, f'duplicate {label}, maximum difference {maximum}')
    return maximum


def audit_duplicates(archives, code):
    take, first, unique = duplicate_order(code)
    # Read each member once and keep raw readouts only for repeated assignments.
    positions = np.argsort(take)
    source = take[positions]
    ends = np.cumsum([archives['grid'][key]['states'] for key in KEYS])
    bounds = np.searchsorted(source, ends)
    counts = np.empty((len(take), len(DS) * len(COUNTS)), np.int16)
    rank = np.empty((len(take), len(DS) * len(RANKS)), np.float64)
    held = np.empty((len(take), len(MINIMA) * len(MINIMUM)), np.float64)
    previous_index = previous_end = 0
    for key, i, end in zip(KEYS, bounds, ends, strict=True):
        if i > previous_index:
            values = read(key, archives, (*READOUTS, *MINIMA))
            src = source[previous_index:i] - previous_end
            dest = positions[previous_index:i]
            counts[dest] = np.concatenate([values[d + '_counts'][src] for d in DS], axis=1)
            rank[dest] = np.concatenate([values[d + '_rank'][src] for d in DS], axis=1)
            held[dest] = np.concatenate([values[k][src] for k in MINIMA], axis=1)
        previous_index, previous_end = i, end
    require(previous_index == len(take) and previous_end == len(code), 'duplicate census')
    audit_equal_counts(counts, first, 'integer counts')
    audit_equal_counts(held[:, (0, 1, 3, 4)], first, 'integer omission margins')
    return dict(unique=unique, repeated_routes=len(first), repeated_states=len(take),
                max_rank_delta=audit_equal_rank(rank, first, 'native rank'),
                max_omission_auc_delta=audit_equal_rank(held[:, (2, 5)], first, 'omission AUROC'))


def audit(state, archives):
    _, _, scan, reduced, wins, _, published, *_ = state
    packed = []
    total = Counter()
    for key in KEYS:
        f = read(key, archives, ('code', 'three', 'over_W2B', 'drop_four', *TRACK))
        total.update(states=len(f['code']), three=int(f['three'].sum()),
                     W2B_measured=int((f['over_W2B'] >= 0).sum()), W2B_wins=int((f['over_W2B'] == 1).sum()))
        packed.append((f['code'], flag_word(f)))
    seen = {}

    def collect(name, rows):
        seen[name] = [{k: int(v) if k != 'rule' else v for k, v in r.items()} for r in rows]

    collect.fourth = sum(win for trips in wins.values() for _, _, win in trips)
    publish.distinct(packed, reduced, collect)
    expected = [{k: int(v) if k != 'rule' else v for k, v in r.items()} for r in published]
    require(seen['distinct'] == expected and total['states'] == TOTAL
            and total['three'] == reduced['columns']['only_three'][FULL]
            and total['W2B_measured'] == scan['stats']['full_all'] == FOURTH_MEASURED
            and total['W2B_wins'] == collect.fourth, 'published deduplication and coverage')
    repeated = audit_duplicates(archives, np.concatenate([code for code, _ in packed]))
    require(repeated['unique'] == UNIQUE, 'unique actual routes')
    return dict(**total, **repeated, distinct=seen['distinct'])


def smoke(state):
    design, _, _, _, wins, _, _, control, factor = state
    key = 'H08-CP36'
    a, b = td.CHUNKS[select.index(1584)]
    folder, axis_hash, axis, receipt, book = cell_source(state, key)
    size = len(axis['joint'])
    samples = publish.unpack(book['cuts'], size, FULL)
    rows = (samples // size) % COUNT
    members = (a <= rows) & (rows < b)
    expect = samples[members]
    doc, _ = select.receipt_for(folder, design['stamp'], a, b, axis_hash, receipt)
    extracted = extract_piece(folder, axis, doc, a, b, expect)
    locations = dimensions(key, book, expect, control, factor)
    fourth = take_fourth(wins[key], samples, size,
                         np.isin(samples, publish.unpack(book['cuts'], size, panel.PANEL.index('full_all'))))
    require(np.count_nonzero(fourth[members] >= 0) == 4 and len(locations['row']) == 770
            and all(len(v) == 770 for v in extracted.values()), 'bounded native extraction')
    print('smoke passed', key, a, b, len(locations['row']), flush=True)


def run(workers, verify, trial):
    global OWNER
    td.install()
    state = authenticate()
    if trial:
        smoke(state)
        return
    DEST.mkdir(exist_ok=True, parents=True)
    with (DEST / 'run.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        OWNER = state, verify
        try:
            with mp.get_context('fork').Pool(min(workers, len(KEYS))) as pool:
                grid = dict(pool.imap_unordered(worker, KEYS))
        finally:
            OWNER = None
        require(set(grid) == set(KEYS), '117 extracted cells')
        archives = dict(design=state[0], grid={k: grid[k] for k in KEYS})
        archives['audit'] = audit(state, archives)
        require(authenticate()[0] == archives['design'], 'upstream sources changed')
        td.s.rs.fixed(DEST / 'accepted.json', archives, verify)
        print('accepted', verify, TOTAL, UNIQUE, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    run(args.workers, args.verify, args.smoke)
