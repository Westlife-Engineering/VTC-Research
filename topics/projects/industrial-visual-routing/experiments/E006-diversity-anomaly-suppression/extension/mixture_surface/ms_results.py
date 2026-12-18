"""P44 signed summaries and representative points from the full paired population."""
from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import os

import numpy as np

import ms_ranges as ranges
import su_results as surface
from ms_ranges import DS, OUT, REF, a, finite, h, hashfile, ix, position, pp, require, scan

PROOF = h.ROOT / 'report.json'
KEYS = ('ms_results.py', 'ms_ranges.py', 'ms_population.py',
        '../threshold_surface/su_results.py', '../operations/paired_panels.py')
CP_LEVELS = (.435, .435696935861624, .44)
WINDOWS = (('TM0133', 1.26, (1.255, 1.265), ()),
           ('TM0148', 1.26, (1.255, 1.265), ()),
           ('TM0177', 1.30, (1.295, 1.305), (1.298, 1.301)))
THRESHOLD_FLOORS = tuple(sorted(set(pp.FLOORS) | {floor for floor in ranges.FLOORS if floor >= 0}))


def spec():
    return dict(code={f: hashfile(h.HERE / f) for f in KEYS},
                ranges=hashfile(ranges.ROOT / 'accepted.json'),
                thresholds=list(THRESHOLD_FLOORS),
                windows={risk: dict(center=center, edges=list(edges), narrow=list(narrow))
                         for risk, center, edges, narrow in WINDOWS},
                cp=list(CP_LEVELS))


def source():
    """Open the P34-compatible population with native coverage and per-control counts."""
    mark, x = ranges.read()
    r = pp.Population(x['loc'], x['slots'], x['counts'])
    a.attach_axes(r, scan.open_grid())
    r.route, r.high, r.upper = x['route'], x['n_high'], x['n_upper']
    require(np.all(r.high >= r.upper) and np.array_equal(r.shared, x['score'])
            and np.array_equal(r.weak, x['weak']) and np.array_equal(r.radius, x['radius'])
            and np.array_equal(r.robust, x['strict_width']) and r.summary(r.pos) == mark['summary'],
            'P44 population check')
    r.diffuse = r.high - r.upper
    r.jobs = scan.tasks(r.grid[2])
    r.offset = r.axis_bounds[[h.RISK.index(z) * len(r.uaxis) + first for z, first, _ in r.jobs]]
    r.offsets = np.r_[r.offset, r.n]
    _, r.native = a.locate(r.grid, r.offsets, with_positions=False)
    r.against = []
    for j, d in enumerate(DS):
        record, values = a.joint.read(d, ('counts', 'against'))
        require(record['unique'] == len(values['counts']) == len(values['against']), 'P44 paired groups ' + d)
        for q in a.blocks(r.n):
            require(np.array_equal(values['counts'][r.slots[q, j]], r.counts[q, j]), 'P44 paired source ' + d)
        r.against.append(values['against'])
    r.range_receipt = mark
    print('source', r.n, len(r.first), r.weak.max(), flush=True)
    return r


_results_env = dict(vars(surface), h=h, a=a, DS=DS, REF=REF, OUT=OUT, scan=scan, finite=finite, position=position)
for _name in ('native', 'panels', 'intervals', 'samples', 'controls', 'cases'):
    _results_env[_name] = ix.bind(getattr(surface, _name), _results_env)
    globals()[_name] = _results_env[_name]
thresholds = ix.bind(pp.Population.thresholds, dict(vars(pp), FLOORS=THRESHOLD_FLOORS))


def rectangle_table(r):
    for key, proof in sorted(r.range_receipt['tables'].items()):
        if key == 'rectangles' or key.startswith('rectangles-'):
            path = OUT / (key + '.csv')
            require(hashfile(path) == proof['sha256'], 'signed P44 rectangles ' + key)
            yield from h.csv_rows(path)


def window_points(r):
    line, = (i for i, label in enumerate(r.labs) if label['arm'] == 'RGD341')
    for risk, center, edges, narrow in WINDOWS:
        z = h.RISK.index(risk)
        for u in CP_LEVELS:
            for tag, risks in (('P39-window-center', (center,)), ('P39-window-edge', edges),
                               ('P39-narrow-edge', narrow)):
                for t in risks:
                    yield tag, z, line, u, t, position(r, z, line, u, t)


def selections(r, groups):
    picks, missing = defaultdict(list), []
    for i in np.flatnonzero(r.weak == r.weak.max()):
        picks[int(i)].append(('maximum', '', ''))
    for row in groups:
        if row['positions']:
            picks[int(row['best_position'])].append(('panel-' + str(row['line']), '', ''))
    for row in rectangle_table(r):
        picks[int(row['simple'])].append(('simple-' + row['method'] + '-' + row['scope'] + '-' + row['over'],
                                         float(row['u']), float(row['t'])))
    for tag, z, line, u, t, i in window_points(r):
        if i >= 0:
            picks[i].append((tag, u, t))
        else:
            missing.append((tag, z, line, u, t))
    return picks, missing


def representatives(r, picks, missing):
    columns = ()
    for row in cases(r, picks):
        columns = tuple(row)
        yield dict(status='full', **row)
    for tag, z, line, u, t in missing:
        t_axis = r.grid[2][h.RISK[z]]
        ui, ti = int(np.searchsorted(r.uaxis, u)), int(np.searchsorted(t_axis, t))
        row = dict.fromkeys(columns, '')
        row.update(sample=tag, risk=h.RISK[z], line=line, arm=r.labs[line]['arm'],
                   u=u, t=t, position=-1, state=ti,
                   u_open=finite(r.uaxis[ui - 1]) if ui else '-inf',
                   u_closed=finite(r.uaxis[ui]) if ui < len(r.uaxis) else '+inf',
                   t_open=finite(t_axis[ti - 1]) if ti else '-inf',
                   t_closed=finite(t_axis[ti]) if ti < len(t_axis) else '+inf')
        yield dict(status='outside_full', **row)


def publish(verify):
    settings = spec()
    r = source()
    tables = {}

    def save(name, rows):
        pp.public(OUT, name, rows, verify, tables, part=2400)
        print(name, flush=True)

    groups = list(panels(r))
    save('panels', groups)
    save('population', (dict(sample=key, routes=len(np.unique(r.route[ids])), **r.summary(ids))
                        for key, ids in samples(r)))
    save('majority', intervals(r))
    save('thresholds', thresholds(r))
    save('facets', (dict(sample=key, **row) for key, ids in samples(r) if len(ids) for row in r.facets(ids)))
    save('controls', (dict(sample=key, **row) for key, ids in samples(r) if len(ids) for row in controls(r, ids)))
    picks, missing = selections(r, groups)
    save('representatives', representatives(r, picks, missing))
    save('control_points', (dict(position=i, dataset=d,
                                **dict(zip(REF, map(int, r.against[j][r.slots[i, j]]), strict=True)))
                            for i in sorted(picks) for j, d in enumerate(DS)))
    require(spec() == settings, 'P44 result sources changed')
    h.s.rs.fixed(PROOF, dict(spec=settings, tables=tables), verify)
    print('accepted results', verify, len(tables), len(picks), 'outside_full', len(missing), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES'] == '', 'CPU only')
    h.install()
    with (h.ROOT / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(args.verify)
