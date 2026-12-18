"""Whole-surface alignments. One row for every native full position, including identical scores."""
import time
from types import SimpleNamespace
import numpy as np

import su_replay as replay
from su_replay import ix, joint
from su_index import h, scan, hashfile, run_dir, require, REF, DS
import axis_replay as ar
import paired_panels as pp

OUT = h.OUT / 'paired'
METRICS = ('micro_tp','fp','tp','micro_inclusive','fp_inclusive','micro_strict','fp_strict',
           'auc','ap','micro05','rounded_auc','rounded_ap','rounded_micro05')


def outcomes(grid, verbose=True):
    total = ix.total(grid)
    slots = np.empty((total, len(DS)), np.uint32)
    counts = np.empty((total, len(DS), len(pp.FIELDS)), np.int16)
    reports, parents = {}, {}
    for j, d in enumerate(DS):
        begin = time.monotonic()
        rec, src = ix.read_index(d, ('offsets', 'owners', 'slots'))
        info, r = joint.read(d, ('counts', 'mask', 'against'))
        require(tuple(info['spec']['columns']) == pp.FIELDS and
                tuple(info['spec']['reference']) == tuple(REF), 'paired labels')
        pp.verify_counts(r['counts'], r['against'], r['mask'], REF.index('AP192'), d == h.K)
        require(len(r['counts']) == rec['distinct'] and
                np.array_equal(src['slots'][src['owners']], np.arange(len(r['counts']))), 'distinct owners')
        if j == 0:
            offsets = src['offsets']
        require(np.array_equal(src['offsets'], offsets) and offsets[0] == 0 and offsets[-1] == total and
                len(offsets) == len(scan.tasks(grid[2])) + 1, 'surface coverage')
        slots[:, j] = src['slots']
        counts[:, j] = r['counts'][slots[:, j]]
        reports[d] = r
        parents[d] = hashfile(run_dir(joint.tag(d)) / 'accepted.json')
        if verbose:
            print('paired', d, len(r['counts']), int(counts[:, j, 0].max()),
                  int((counts[:, j, 0] > 1000).sum()), round(time.monotonic() - begin, 1), flush=True)
    rates = counts[:, :, 0]
    floor = rates.min(1)
    if verbose:
        print('minimum', floor.max(), 'ties', int((floor == floor.max()).sum()), 'strict', int((floor > 1000).sum()),
              'first', int(floor.argmax()), rates[floor.argmax()], flush=True)
    return slots, counts, reports, offsets, parents


def locate(grid, offsets):
    axes = grid[2]
    n = len(axes[h.CP])
    width = len(axes[h.RISK[0]])
    require(all(len(axes[k]) == width and np.all(np.diff(axes[k]) > 0) for k in h.RISK) and
            np.all(np.diff(axes[h.CP]) > 0), 'strict endpoints')
    loc = np.empty((ix.total(grid), 5), np.int32)
    native = np.zeros((len(h.RISK), n, len(h.LINES), len(h.FIELDS)), np.uint16)
    for j, job in enumerate(scan.tasks(axes)):
        tag, a, b = job
        k = h.RISK.index(tag)
        p, q = offsets[j:j + 2]
        row = scan.read(grid, job, ('u', 'line', 'state', 'drop_fp', 'drop_both', 'counts'))
        require(len(row['u']) == q - p and np.all((row['u'] >= a) & (row['u'] < b)), 'tile offsets')
        native[k, a:b] = row['counts']
        loc[p:q] = np.column_stack((row['u'].astype(np.int32) + k * n, row['line'], row['state'],
                                    row['drop_fp'], row['drop_both']))
    require(np.array_equal(native.sum((0, 1, 2)), [grid[1]['counts'][key] for key in h.FIELDS]), 'aggregate')
    code = (loc[:, 0].astype(np.int64) * len(h.LINES) + loc[:, 1]) * width + loc[:, 2]
    require(np.all(code[1:] > code[:-1]) and np.array_equal(loc[:, 3:].sum(0),
            native[:, :, :, -2:].sum((0, 1, 2))), 'ordered joint positions')
    return loc, native


def validate_prior(grid, loc, slots, reports):
    """Compare every matching P31 raw coordinate, including duplicated absolute thresholds."""
    stamp = ar.check('P31', h.g, h.pre, ix.draw)
    axes = grid[2]
    old, parents = {}, {}
    for d in DS:
        _, old[d] = ar.reopen(h.g, d, stamp, ix.draw, ['loc', 'slots', 'counts', 'against', 'mask'])
        parents[d] = hashfile(run_dir(ar.name(h.g, d)) / 'accepted.json')
    before = old[h.V]['loc']
    require(all(np.array_equal(v['loc'], before) for v in old.values()), 'matched P31')
    cp = axes[h.CP]
    hits, rows = 0, []
    for i, (z, column, rule, cut) in enumerate(h.g.SETTINGS):
        if z not in h.RISK or column != h.CP or rule != 'absolute':
            continue
        u = np.searchsorted(cp, cut)
        band = h.RISK.index(z) * len(cp) + u
        a, b = np.searchsorted(loc[:, 0], [band, band + 1])
        m, n = np.searchsorted(before[:, 0], [i, i + 1])
        for line, legacy in enumerate(h.LINES):
            after = a + np.flatnonzero(loc[a:b, 1] == line)
            prev = m + np.flatnonzero(before[m:n, 1] == legacy)
            require(np.array_equal(loc[after, 2:], before[prev, 2:]), 'prior native order')
            for j, d in enumerate(DS):
                aa, bb = slots[after, j], old[d]['slots'][prev]
                for k in ('counts', 'against', 'mask'):
                    require(np.array_equal(reports[d][k][aa], old[d][k][bb]), 'P31 replay ' + k)
            rows.append(dict(axis=h.g.NAMES[i], risk=z, cp=cut, u=int(u), line=line, prior_line=legacy,
                             matched=len(prev), strict=int(np.all(np.column_stack(
                             [old[d]['counts'][old[d]['slots'][prev], 0] > 1000 for d in DS]), axis=1).sum())))
            hits += len(prev)
    require(len(rows) == len(h.RISK) * len(h.g.REAL) * len(h.LINES) and hits, 'prior axes')
    return rows, parents


def population():
    grid = scan.open_grid()
    slots, counts, reports, offsets, parents = outcomes(grid)
    loc, native = locate(grid, offsets)
    prior, inputs = validate_prior(grid, loc, slots, reports)
    print('P31 paired comparison', len(prior), sum(r['matched'] for r in prior),
          sum(r['strict'] for r in prior), flush=True)
    r = pp.Population(loc, slots, counts)
    r.grid, r.offsets, r.native, r.reports, r.prior = grid, offsets, native, reports, prior
    r.u = loc[:, 0] % len(grid[2][h.CP])
    r.z = loc[:, 0] // len(grid[2][h.CP])
    r.sources = dict(paired=parents, prior=inputs, native=hashfile(grid[0]/'accepted.json'))
    print('distinct', len(r.first), 'best', r.best(r.pos), 'strict-length', r.robust.max(), flush=True)
    return r


if __name__ == '__main__':
    h.install()
    r = population()
    print(r.summary(r.pos), flush=True)
    for j in range(len(h.TRIPLES)):
        for i, risk in enumerate(h.RISK):
            hit = r.pos[(r.line == j) & (r.z == i)]
            if len(hit):
                k = r.best(hit)
                print(risk, j, len(hit), k, r.rates[k].tolist(), r.weak[k], int((r.weak[hit]>1000).sum()),
                      r.grid[2][risk][r.state[k]], r.grid[2][h.CP][r.u[k]], flush=True)
