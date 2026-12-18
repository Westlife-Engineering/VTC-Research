"""P37 native intersection census, exact-score joins, and paired summaries."""
from argparse import ArgumentParser
from contextlib import nullcontext
import fcntl
from itertools import combinations
import os
from pathlib import Path
import time

import numpy as np

import sr_data as t
import sr_index as ix
from sr_data import CP, DS, FIELDS, HERE, LEVELS, LINES, R, REF, RISK, ROOT, WIDTH, h, hashfile, load, require
from sr_test import Witness
import paired_panels as pp

DEST = ROOT / 'summary'
NATIVE_FIELDS = ('u', 'line', 'state', 'drop_fp', 'drop_both', 'counts', 'change', 'decisions', 'conditions')
CRITERIA = ('best24', 'best21', 'AP192', 'single_min')
CRITERIA_ID = tuple(pp.FIELDS.index(key) for key in CRITERIA)
CONTROLS = (*CRITERIA, *(f'vs_{key}' for key in REF))
FIELDS_ID = {key: j for j, key in enumerate(FIELDS)}
DRAW_LIMIT = 2000
HALF = DRAW_LIMIT // 2
SOURCE_FILES = ('sr_results.py', 'sr_data.py', 'sr_run.py', 'sr_test.py', 'sr_index.py',
                'sr_points.py', 'sr_replay.py', '../operations/paired_panels.py')


def decimal(x):
    if np.isfinite(x):
        return float(x)
    require(np.isinf(x), 'undefined endpoint')
    return '+inf' if x > 0 else '-inf'


def interval(axis, first, last):
    """Present closed-right state intervals with exact unbounded endpoints."""
    require(0 <= first <= last < len(axis), 'interval bounds')
    lo = axis[first - 1] if first else -np.inf
    hi = axis[last]
    return decimal(lo), decimal(hi), decimal(hi - lo)


def risk_axes(grid, risks=RISK):
    axes = [grid[2][key] for key in risks]
    require(all(a.dtype == np.float64 and a.ndim == 1 and len(a) > 1 and
                np.isfinite(a[:-1]).all() and a[-1] == np.inf and np.all(a[1:] > a[:-1])
                for a in axes), 'ordered full risk cuts')
    return axes


def recount(row, states, levels=WIDTH, lines=len(LINES)):
    """Recover all fourteen intersections from accepted compressed decisions."""
    blocks = levels * lines
    pos = row['change'].astype(np.int64)
    group_starts = np.searchsorted(pos, np.arange(blocks) * states)
    require(row['counts'].shape == (levels, lines, len(FIELDS)) and
            len(pos) == len(row['decisions']) == len(row['conditions']) and
            np.all(pos[group_starts] == np.arange(blocks) * states) and
            np.all(pos[1:] > pos[:-1]) and pos[-1] < blocks * states and
            not np.any(row['conditions'] >> 10), 'native compressed layout')
    size = np.diff(pos, append=states * blocks)
    fields = (*h.ev.GROUPS.values(), h.HOST)
    expanded = [(row['decisions'] & np.uint64(bits)) == bits for bits in fields]
    expanded.extend((row['conditions'] & (1 << j)) != 0 for j in range(10))
    expected = np.stack([np.add.reduceat(np.where(flag, size, 0), group_starts)
                         for flag in expanded], axis=1).reshape(levels, lines, len(FIELDS))
    require(np.array_equal(expected, row['counts']), 'native intersection recount')
    return expected


def locate(row, width, risk, levels=WIDTH, lines=len(LINES)):
    loc = np.column_stack((row['u'].astype(np.int32) + risk * levels, row['line'], row['state'],
                           row['drop_fp'], row['drop_both']))
    require(np.all(row['u'] < levels) and np.all(row['line'] < lines) and np.all(row['state'] < width),
            'native full bounds')
    pos = ((row['u'].astype(np.int64) * lines + row['line']) * width + row['state'])
    require(np.all(pos[1:] > pos[:-1]), 'native full order')
    size = levels * lines
    band = loc[:, 0] % levels * lines + loc[:, 1]
    observed = np.column_stack([np.bincount(band, weights=weights, minlength=size)
                                for weights in (None, loc[:, 3], loc[:, 4])])
    require(np.array_equal(observed.reshape(levels, lines, 3), row['counts'][:, :, -3:]),
            'full and omission counts per band')
    flags = row['conditions'][np.searchsorted(row['change'], pos, side='right') - 1]
    require(np.all(flags & 128) and np.array_equal((flags & 256) != 0, loc[:, 3]) and
            np.array_equal((flags & 512) != 0, loc[:, 4]), 'native point flags')
    return loc


class Prior:
    """The complete P34 overlap, including CP labels inducing the same P34 state."""
    def __init__(self, old):
        self.grid = old
        self.witness = Witness(old)
        self.job_id = {job: n for n, job in enumerate(t.parent.tasks(old[2]))}
        self.rows = []
        self.mapping = []
        self.cp_idx = np.searchsorted(old[2][CP], LEVELS)

    def add(self, key, row, shared, offset):
        width = len(shared)
        cuts = self.grid[2][CP]
        # Reject any change in P34/P37 FP64 interpretation of the same risk feature.
        for i, (u, old_u) in enumerate(zip(LEVELS, self.cp_idx, strict=True)):
            a = int(old_u) // h.BATCH * h.BATCH
            job = (key, a, min(a + h.BATCH, len(cuts)))
            native = self.witness.part(key, a)
            na, nb = np.searchsorted(row['u'], [i, i + 1])
            oa, ob = np.searchsorted(native['u'], [old_u, old_u + 1])
            first = i * width * len(LINES)
            ra, rb = np.searchsorted(row['change'], [first, first + width * len(LINES)])
            point = {k: x[na:nb] for k, x in row.items() if k not in (*NATIVE_FIELDS[5:], 'shared')}
            point.update(counts=row['counts'][i:i + 1], change=row['change'][ra:rb] - first,
                         decisions=row['decisions'][ra:rb], conditions=row['conditions'][ra:rb])
            for k, val in row.items():
                if k.endswith(('_counts', '_rank', '_minimum')):
                    point[k] = val[na:nb]
            self.witness(key, i, u, shared, point)
            ta, tb, dt = interval(cuts, int(old_u), int(old_u))
            self.rows.append(dict(risk=key, cp_index=i, cp=u, P34_cp_index=int(old_u),
                                  cp_open=ta, cp_closed=tb, cp_width=dt, states=width * len(LINES),
                                  full=int(nb - na), P37_start=int(offset + na), P37_stop=int(offset + nb)))
            self.mapping.append((int(offset + na), int(offset + nb), self.job_id[job], int(oa), int(ob)))

    def indices(self, offsets, prior_total):
        require(offsets.shape == (len(self.job_id) + 1,) and offsets[0] == 0 and
                offsets[-1] == prior_total and np.all(np.diff(offsets) >= 0), 'P34 offsets')
        new, old = [], []
        for a, b, job, c, d in self.mapping:
            require(d <= offsets[job + 1] - offsets[job] and b - a == d - c, 'P34 mapping')
            new.append(np.arange(a, b, dtype=np.int64))
            old.append(np.arange(offsets[job] + c, offsets[job] + d, dtype=np.int64))
        return np.concatenate(new), np.concatenate(old)


def native_survey(grid, old):
    start = time.monotonic()
    axes = risk_axes(grid)
    cp = old[2][CP]
    require(np.array_equal(grid[2][CP], LEVELS) and cp.dtype == np.float64 and
            np.isfinite(cp[:-1]).all() and cp[-1] == np.inf and np.all(cp[1:] > cp[:-1]),
            'accepted CP31 threshold grids')
    n = ix.total(grid)
    native = np.empty((len(RISK), WIDTH, len(LINES), len(FIELDS)), np.uint16)
    loc = np.empty((n, 5), np.int32)
    offsets = np.zeros(len(RISK) + 1, np.int64)
    prior = Prior(old)
    for j, job in enumerate(ix.scan.tasks()):
        key = RISK[j]
        require(job == (key, 0, WIDTH), 'registered risk order')
        row = ix.scan.read(grid, job, None if key in h.RISK else NATIVE_FIELDS)
        width = len(axes[j])
        native[j] = recount(row, width)
        a = offsets[j]
        b = a + len(row['state'])
        require(b <= n, 'native census exceeds signed grid')
        offsets[j + 1] = b
        loc[a:b] = locate(row, width, j)
        if key in h.RISK:
            prior.add(key, row, axes[j], a)
        if (j + 1) % 400 == 0 or j + 1 == len(RISK):
            print('native', j + 1, len(RISK), int(b), round(time.monotonic() - start, 1), flush=True)
    receipt = grid[1]['counts']
    require(np.array_equal(native.sum((0, 1, 2)), [receipt[k] for k in FIELDS]) and offsets[-1] == n and
            WIDTH * len(LINES) * sum(map(len, axes)) == receipt['states'] and
            len(prior.rows) == prior.witness.matches == len(h.RISK) * WIDTH == receipt['prior'],
            'complete P37 census and P34 overlap')
    return axes, cp, native, loc, offsets, prior


def source(path, key, protected):
    proof = hashfile(path)
    protected[key] = (path, proof)
    return proof


def compare_exact(d, now, before, a, b):
    """Canonical codes refer to the same signed FP64 score matrix, row by row."""
    fields = ('cal', 'test', 'categories')
    require(all(now[k] == before[k] for k in fields), 'P34 score inputs ' + d)
    require(ix.COLUMNS == ix.surface.COLUMNS and np.array_equal(ix.ACTIONS, ix.surface.ACTIONS),
            'P34 action score code definition')
    books = tuple(f'code{j:02d}' for j in range(len(now['categories'])))
    _, cur = ix.read_index(d, ('index', *books))
    _, old = ix.surface.read_index(d, ('index', *books))
    a = np.r_[np.arange(len(REF)), a + len(REF)]
    b = np.r_[np.arange(len(REF)), b + len(REF)]
    for j, key in enumerate(books):
        x, y = cur[key], old[key]
        require(x.dtype == y.dtype == np.uint8 and x.shape[1] == y.shape[1], 'P34 score codebook ' + d)
        for start in range(0, len(a), 2048):
            span = slice(start, start + 2048)
            require(np.array_equal(x[cur['index'][j, a[span]]], y[old['index'][j, b[span]]]),
                    'P34 exact score vectors ' + d + ' ' + now['categories'][j])


def paired(grid, loc, offsets, prior, protected):
    import sr_points
    import sr_replay
    import su_replay

    n = len(loc)
    slots = np.empty((n, len(DS)), np.uint32)
    counts = np.empty((n, len(DS), len(pp.FIELDS)), np.int16)
    reports = {}
    for j, d in enumerate(DS):
        source(sr_points.DEST / d / 'accepted.json', f'points:{d}', protected)
        products, _ = sr_points.check(d)
        require(products['design']['points'] == n, 'accepted native points ' + d)
        for name, tag in (('index', ix.tag(d)), ('joint', sr_replay.joint.tag(d)),
                          ('P34_index', ix.surface.tag(d)), ('P34_joint', su_replay.joint.tag(d))):
            source(ix.run_dir(tag) / 'accepted.json', f'{name}:{d}', protected)
        now, x = ix.read_index(d, ('offsets', 'owners', 'slots'))
        info, r = sr_replay.joint.read(d, ('counts', 'against', 'mask'))
        require(tuple(info['spec']['columns']) == pp.FIELDS and
                tuple(info['spec']['reference']) == tuple(REF) and
                np.array_equal(x['offsets'], offsets) and x['slots'].shape == (n,) and
                len(r['counts']) == now['distinct'] and
                np.array_equal(x['slots'][x['owners']], np.arange(now['distinct'])), 'paired alignment ' + d)
        pp.verify_counts(r['counts'], r['against'], r['mask'], REF.index('AP192'), d == h.K)
        before, before_x = ix.surface.read_index(d, ('offsets', 'slots'))
        _, old = su_replay.joint.read(d, ('counts', 'against', 'mask'))
        a, b = prior.indices(before_x['offsets'], ix.surface.total(prior.grid))
        require(len(a) and len(a) == sum(row['full'] for row in prior.rows), 'P34 full matches')
        compare_exact(d, now, before, a, b)
        for field in ('counts', 'against', 'mask'):
            require(np.array_equal(r[field][x['slots'][a]], old[field][before_x['slots'][b]]),
                    'P34 paired overlap ' + d + ' ' + field)
        slots[:, j] = x['slots']
        counts[:, j] = r['counts'][slots[:, j]]
        reports[d] = r['against']
        print('paired overlap', d, len(a), len(np.unique(b)), now['distinct'], flush=True)
    pop = pp.Population(loc, slots, counts)
    return pop, reports


def score_groups(pop, reports):
    """Store each triple of exact score vectors once and retain native-display owners."""
    owner = np.empty(len(pop.first), dtype=np.int32)
    owner[pop.shared[pop.first]] = pop.first
    require(np.array_equal(pop.slots[owner][pop.shared], pop.slots), 'three-library score keys')
    each = np.stack([reports[d][pop.slots[owner, j]] for j, d in enumerate(DS)], axis=1)
    return owner, pop.counts[owner], each


def sample_summary(pop, ids):
    if pop is None or not len(ids):
        return {}
    result = pop.summary(ids)
    require(result.pop('positions') == len(ids), 'paired summary width')
    return result


def overview(counts, widths):
    return dict(states=int(np.sum(widths, dtype=np.uint64)),
                **{key: int(value) for key, value in zip(FIELDS, counts, strict=True)})


def bands(axes, native, offsets, loc, pop, cp_idx):
    for j, lab in enumerate(t.labels()):
        cut = axes[j]
        a, b = offsets[j:j + 2]
        ids = np.arange(a, b, dtype=np.int32)
        row = dict(risk_index=j, risk=lab['arm'], family=lab['family'], feature=lab['field'],
                   k=lab['level'], g=lab['value'], risk_states=len(cut), observed_t_min=cut[0],
                   observed_t_max=cut[-2], observed_t_width=cut[-2] - cut[0],
                   **overview(native[j].sum((0, 1)), len(cut) * WIDTH * len(LINES)))
        if a != b:
            left, right = pp.ranges(*loc[:, :3].T, ids)
            ranges = [interval(cut, int(loc[lo, 2]), int(loc[hi, 2])) for lo, hi in zip(left, right, strict=True)]
            finite = [width for _, _, width in ranges if isinstance(width, float)]
            row.update(full_t_states=int(len(np.unique(loc[ids, 2]))),
                       full_cp_labels=int(len(np.unique(loc[ids, 0]))),
                       full_cp_states=int(len(np.unique(cp_idx[loc[ids, 0] % WIDTH]))),
                       full_actions=int(len(np.unique(loc[ids, 1]))),
                       full_t_intervals=len(ranges), max_bounded_t_width=max(finite, default=''),
                       unbounded_t_intervals=len(ranges) - len(finite), **sample_summary(pop, ids))
        yield row


def grouped(axes, native, loc, pop):
    labels = t.labels()
    meta = [dict(family=v['family'], feature=v['field'], cohort='extended' if v['arm'] in t.NAMES else 'P27',
                 **(dict(g=v['value'], k=v['level'], layer=v['field']) if v['family'] == 'tail' else {}))
            for v in labels]
    dmeta = [dict(direction=row['arm'], background=f'LU{j // len(h.g.BKG) + 1}', window=row['other'])
             for j, row in enumerate(h.labels())]
    by_risk = native.sum(1, dtype=np.uint64)
    by_cp = native.sum(0, dtype=np.uint64)
    widths = np.asarray([len(a) for a in axes], np.uint64)
    risk, cp = np.divmod(loc[:, 0], WIDTH)
    line = loc[:, 1]
    axis_ids = np.arange(len(axes))
    lanes = np.arange(len(LINES))
    points = np.arange(len(loc), dtype=np.int32)
    all_cp = np.arange(WIDTH)

    def table(factors, levels, risk_ids, direction_ids, cp_ids):
        mask = np.isin(risk, risk_ids) & np.isin(line, direction_ids)
        if cp_ids is all_cp:
            counts = by_risk[np.ix_(risk_ids, direction_ids)].sum((0, 1))
            size = int(widths[risk_ids].sum()) * len(direction_ids) * WIDTH
        else:
            mask &= np.isin(cp, cp_ids)
            counts = by_cp[np.ix_(cp_ids, direction_ids)].sum((0, 1))
            size = int(widths.sum()) * len(direction_ids) * len(cp_ids)
        ids = points[mask]
        result = overview(counts, size)
        require(result[ix.TARGET] == len(ids), 'group census and paired join')
        return dict(factors='×'.join(factors), **dict(zip(factors, levels, strict=True)),
                    axes=len(risk_ids), cp_labels=len(cp_ids), directions=len(direction_ids),
                    **result, **sample_summary(pop, ids))

    def levels(rows, fields):
        blocks = {}
        for j, row in enumerate(rows):
            if all(k in row for k in fields):
                key = tuple(row[k] for k in fields)
                blocks.setdefault(key, []).append(j)
        return blocks.items()

    yield table(('population',), ('all',), axis_ids, lanes, all_cp)
    for k in ('direction', 'background', 'window'):
        for lv, j in levels(dmeta, (k,)):
            yield table((k,), lv, axis_ids, j, all_cp)
            for i, value in enumerate(LEVELS):
                yield table(('cp', k), (value, *lv), axis_ids, j, np.array([i]))
    for i, value in enumerate(LEVELS):
        yield table(('cp',), (value,), axis_ids, lanes, np.array([i]))
    risk_factors = [(k,) for k in ('cohort', 'family', 'feature', 'g', 'k', 'layer')]
    risk_factors.extend(combinations(('g', 'k', 'layer'), 2))
    for fields in risk_factors:
        for lv, j in levels(meta, fields):
            yield table(fields, lv, j, lanes, all_cp)
            if len(fields) == 1 and fields[0] != 'feature':
                for k in ('direction', 'background', 'window'):
                    for lv2, q in levels(dmeta, (k,)):
                        yield table((*fields, k), (*lv, *lv2), j, q, all_cp)


def cp_rows(cp, cp_idx):
    for i, u in enumerate(LEVELS):
        state = int(cp_idx[i])
        lo, hi, width = interval(cp, state, state)
        yield dict(cp_index=i, cp=u, native_state=state, cp_open=lo, cp_closed=hi, cp_width=width,
                   labels_in_state=int((cp_idx == state).sum()))


def spans(axes, cp, cp_idx, loc, pop):
    directions = h.labels()
    ids = np.arange(len(loc), dtype=np.int32)
    scopes = [('full', ids), ('full_drop_both', ids[loc[:, 4] > 0])]
    if pop is not None:
        scopes += [('majority', ids[pop.weak > HALF]),
                   ('majority_drop_both', ids[(pop.weak > HALF) & (pop.strong > 0)])]
    for label, active in scopes:
        left, right = pp.ranges(*loc[:, :3].T, active)
        for a, b in zip(left, right, strict=True):
            risk, u = divmod(int(loc[a, 0]), WIDTH)
            line = int(loc[a, 1])
            cstate = int(cp_idx[u])
            t_lo, t_hi, dt = interval(axes[risk], int(loc[a, 2]), int(loc[b, 2]))
            u_lo, u_hi, du = interval(cp, cstate, cstate)
            row = dict(sample=label, risk=RISK[risk], direction=directions[line]['arm'],
                       cp_index=u, cp=LEVELS[u], cp_native_state=cstate, first=int(a), last=int(b),
                       positions=int(b - a + 1), t_open=t_lo, t_closed=t_hi, t_width=dt,
                       cp_open=u_lo, cp_closed=u_hi, cp_width=du)
            if pop is not None:
                row.update(sample_summary(pop, ids[a:b + 1]))
            yield row


def distributions(pop, owner, by_score, against):
    stats = np.zeros((2, len(DS) + 1, len(CONTROLS), DRAW_LIMIT + 1), np.uint32)
    rows = []
    for k, key in enumerate(CONTROLS):
        counts = (by_score[:, :, CRITERIA_ID[k]] if k < len(CRITERIA)
                  else against[:, :, k - len(CRITERIA)])
        for j, library in enumerate((*DS, 'min')):
            unique = counts[:, j] if j < len(DS) else counts.min(axis=1)
            native = unique[pop.shared]
            for scope, wins in enumerate((native, unique)):
                stats[scope, j, k] = np.bincount(wins, minlength=DRAW_LIMIT + 1)
            peak = int(unique.max())
            ties = pop.pos[native == peak]
            best = pop.best(ties)
            stat = stats[0, j, k]
            require(stats[1, j, k].sum() == len(owner) and stat.sum() == len(pop.pos),
                    'complete histogram')
            rows.append(dict(comparison=key, dataset=library, position=best, peak=peak, ties=len(ties),
                             distinct_ties=int(stats[1, j, k, peak]), at_half=int(stat[HALF]),
                             strict=int(stat[HALF + 1:].sum()), strict_distinct=int(stats[1, j, k, HALF + 1:].sum()),
                             median=float(np.median(native)), distinct_median=float(np.median(unique)),
                             p90=float(np.quantile(native, .9)), distinct_p90=float(np.quantile(unique, .9)),
                             **{d: int(counts[pop.shared[best], di]) for di, d in enumerate(DS)}))
    return stats, rows


def chosen_points(pop, axes, cp, cp_idx):
    directions = h.labels()
    top = pop.weak.max()
    kinds = [('maxima', pop.pos[pop.weak == top])]
    for line, ids in pp.groups(pop.line):
        kinds.append((directions[line]['arm'], [pop.best(ids)]))
    for label, ids in kinds:
        for i in ids:
            risk, u = divmod(int(pop.axis[i]), WIDTH)
            state = int(pop.state[i])
            t_lo, t_hi, dt = interval(axes[risk], state, state)
            cstate = int(cp_idx[u])
            u_lo, u_hi, du = interval(cp, cstate, cstate)
            yield dict(sample=label, risk=RISK[risk], direction=directions[pop.line[i]]['arm'], cp=LEVELS[u],
                       t_open=t_lo, t_closed=t_hi, t_width=dt, cp_open=u_lo, cp_closed=u_hi, cp_width=du,
                       **pop.record(i))


def annotation(prior, pop):
    for row in prior.rows:
        ids = np.arange(row['P37_start'], row['P37_stop'], dtype=np.int32)
        yield dict(**row, **sample_summary(pop, ids))


def export(output, verify, scan_only):
    protected = {}
    for label, tag in (('P37_scan', t.TAG), ('P34_scan', h.TAG)):
        source(ix.run_dir(tag) / 'accepted.json', label, protected)
    grid = ix.scan.open_grid()
    old = t.parent.open_grid()
    axes, cp, native, loc, offsets, prior = native_survey(grid, old)
    t_bounds = np.empty((len(loc), 2), np.float64)
    for j, axis in enumerate(axes):
        a, b = offsets[j:j + 2]
        state = loc[a:b, 2]
        t_bounds[a:b, 0] = np.where(state == 0, -np.inf, axis[state - 1])
        t_bounds[a:b, 1] = axis[state]
    cp_idx = prior.cp_idx
    cp_bounds = np.c_[np.r_[-np.inf, cp][cp_idx], cp[cp_idx]]
    arrays = dict(native=native, loc=loc, offsets=offsets, t_bounds=t_bounds,
                  cp_levels=np.asarray(LEVELS, np.float64), cp_states=cp_idx, cp_bounds=cp_bounds)
    pop = None
    summary = overview(native.sum((0, 1, 2)), grid[1]['counts']['states'])
    settings = dict(draws=DRAW_LIMIT, references=list(REF), datasets=list(DS), risks=list(RISK),
                    directions=h.labels(), native_fields=list(FIELDS), paired_fields=list(pp.FIELDS),
                    histogram_fields=list(CONTROLS), histogram_scopes=['positions', 'distinct_scores'])
    files = {}
    tables = {}

    def save(key, rows):
        pp.public(output, key, rows, verify, tables)

    if not scan_only:
        pop, reports = paired(grid, loc, offsets, prior, protected)
        owner, counts, against = score_groups(pop, reports)
        hist, criteria = distributions(pop, owner, counts, against)
        complete = int((pop.weak > HALF).sum())
        summary.update(sample_summary(pop, pop.pos))
        summary.update(majority_positions=complete,
                       majority_distinct=int((counts[:, :, 0].min(1) > HALF).sum()),
                       active_risks=int((np.diff(offsets) > 0).sum()),
                       majority_risks=int(len(np.unique(pop.axis[pop.weak > HALF] // WIDTH))))
        arrays.update(score=pop.shared, owner=owner, slots=pop.slots, counts=counts, against=against, hist=hist)
        save('criteria', criteria)
        save('leaders', chosen_points(pop, axes, cp, cp_idx))
        save('floors', pop.thresholds())
    save('axes', bands(axes, native, offsets, loc, pop, cp_idx))
    save('groups', grouped(axes, native, loc, pop))
    save('cp', cp_rows(cp, cp_idx))
    save('intervals', spans(axes, cp, cp_idx, loc, pop))
    save('P34', annotation(prior, pop))
    for key, value in arrays.items():
        files[key] = h.s.rs.stable_array(output / (key + '.npy'), value, verify)
    require(all(hashfile(path) == proof for path, proof in protected.values()), 'summary source changed')
    receipt = dict(phase='P37', mode='native' if scan_only else 'paired', settings=settings,
                   sources={key: proof for key, (_, proof) in protected.items()}, files=files, tables=tables,
                   code={key: hashfile(HERE / key) for key in SOURCE_FILES}, summary=summary,
                   P34=dict(labels=len(prior.rows), native_cp_states=len(set(prior.cp_idx)), full=sum(
                       row['full'] for row in prior.rows), distinct_P34_positions=sum(
                       b - a for job, a, b in {row[2:] for row in prior.mapping})),
                   axes=len(RISK), cp_labels=WIDTH,
                   cp_native_states=len(set(cp_idx)))
    receipt['digest'] = t.digest(receipt)
    h.s.rs.fixed(output / 'accepted.json', receipt, verify)
    print('accepted', verify, output, summary, receipt['digest'], flush=True)
    return receipt


def read(fields=None, output=DEST):
    """Reopen an accepted export, verifying its manifest and requested array bytes."""
    receipt = load(output / 'accepted.json')
    contents = {key: value for key, value in receipt.items() if key not in ('digest', 'sealed')}
    require(receipt['digest'] == t.digest(contents) and receipt['phase'] == 'P37', 'P37 summary seal')
    wanted = receipt['files'] if fields is None else {key: receipt['files'][key] for key in fields}
    return receipt, ix.draw.reopen(output, wanted)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--scan-only', action='store_true')
    parser.add_argument('--output', type=Path, default=DEST)
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    output = args.output.resolve()
    require(output == DEST or (R / 'tmp') in output.parents, 'summary output must be formal or E006 scratch')
    require(not args.scan_only or output != DEST, 'scan-only output requires an isolated scratch directory')
    if not args.verify:
        output.mkdir(parents=True, exist_ok=True)
    ix.install()
    lock = (output / 'run.lock').open('a') if not args.verify else nullcontext(None)
    with lock as fd:
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        export(output, args.verify, args.scan_only)
