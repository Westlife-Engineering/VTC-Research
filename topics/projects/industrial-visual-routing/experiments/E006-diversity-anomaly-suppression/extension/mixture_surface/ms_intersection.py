"""P44 common paired draws over complete threshold windows and rectangles."""
from argparse import ArgumentParser
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import os
import time

import numpy as np

import ms_ranges as ranges
import ms_results as results
import su_uniform as uniform
from ms_ranges import DS, OUT, REF, a, finite, h, hashfile, ix, pp, require, run_dir, scan

RECEIPT = h.ROOT / 'intersection.json'
SCRATCH = h.R / 'tmp' / 'mixture-surface-intersection'
FILES = ('PLAN.md', 'INTERSECTION.md', 'ms_intersection.py', 'test_ms_intersection.py',
         'ms_population.py', 'ms_ranges.py', 'ms_results.py', 'ms_replay.py',
         '../threshold_surface/su_uniform.py', '../threshold_surface/su_uniform.cpp',
         '../threshold_surface/su_boxes.py', '../operations/paired_panels.py')
FLOOR = 1000
FLOORS = tuple(sorted(set(range(1000, 1061, 10)) | {n for n in ranges.FLOORS if n >= FLOOR}))
DRAWS = 2000
BYTES = DRAWS // 8
POP = pp.POPCOUNT
CP_LEVELS = results.CP_LEVELS
ALL24 = (1 << len(REF)) - 1
NATIVE_FIELDS = ('change', 'decisions', 'conditions')
ARRAYS = ('loc', 'slots', 'weak', 'route', 'score')
WINDOW_ARM = 'RGD341'

_kernel_env = dict(vars(uniform), R=SCRATCH)
_build_kernel = ix.bind(uniform.kernel.__wrapped__, _kernel_env)


@lru_cache(maxsize=1)
def kernel():
    (SCRATCH / 'tmp').mkdir(parents=True, exist_ok=True)
    return _build_kernel()


_kernel_env['kernel'] = kernel
boxes = ix.bind(uniform.boxes, _kernel_env)


@dataclass(frozen=True)
class Band:
    z: int
    line: int
    cp: range | tuple
    first: int
    last: int

    @property
    def cells(self):
        return len(self.cp) * (self.last - self.first + 1)


def cell(axis, value):
    """An observed value closes its own state. Above the last finite cut maps to +inf."""
    result = int(np.searchsorted(axis, value, side='left'))
    require(result < len(axis) and not np.isnan(value), 'P44 threshold outside signed axis')
    return result


def closed_cells(axis, lo, hi):
    require(np.isfinite(lo) and np.isfinite(hi) and lo <= hi, 'P44 finite closed window')
    return cell(axis, lo), cell(axis, hi)


class Surface:
    def __init__(self, grid, arrays, bits=None, wins=None):
        self.grid = grid
        self.loc, self.slots, self.weak, self.route, self.score = (arrays[k] for k in ARRAYS)
        self.axis, self.line, self.state, self.fp, self.strong = self.loc.T
        self.uaxis = grid[2][h.CP]
        size = a.axis_size(grid[2])
        widths = np.asarray([len(grid[2][risk]) for risk in h.RISK])
        require(self.loc.dtype == np.uint32 and 0 < len(self.loc) < 2**31
                and self.axis[-1] < size, 'P44 uint32 coordinate layout')
        for q in a.blocks(len(self.loc)):
            axes, lines, states, fp, both = self.loc[q].T
            require(np.all(axes < size) and np.all(lines < len(h.LINES))
                    and np.all(states < widths[axes // len(self.uaxis)])
                    and np.all(both <= fp) and np.all(fp <= 1), 'P44 native coordinate bounds')
            key = (axes.astype(np.int64) * len(h.LINES) + lines) * 2**16 + states
            require(np.all(key[1:] > key[:-1])
                    and (not q.start or int(key[0]) > last), 'P44 signed coordinate order')
            last = int(key[-1])
        self.axis_bounds = np.searchsorted(self.axis, np.arange(size + 1, dtype=np.uint32))
        self.labs = h.labels()
        self.bits = bits
        self.wins = wins
        self._native = lru_cache(maxsize=3)(self._read_native)

    def t_axis(self, z):
        return self.grid[2][h.RISK[z]]

    def lane(self, z, line, u):
        k = z * len(self.uaxis) + u
        a0, b0 = self.axis_bounds[k:k + 2]
        bounds = a0 + np.searchsorted(self.line[a0:b0], [line, line + 1])
        return self.state[slice(*bounds)], int(bounds[0])

    def ids(self, band):
        spans = []
        for u in band.cp:
            axis, offset = self.lane(band.z, band.line, u)
            lo, hi = np.searchsorted(axis, (band.first, band.last + 1)) + offset
            if lo < hi:
                spans.append(np.arange(lo, hi, dtype=np.int32))
        return np.concatenate(spans) if spans else np.empty(0, dtype=np.int32)

    def positions(self, z, line, u, states):
        axis, offset = self.lane(z, line, u)
        result = np.full(len(states), -1, np.int32)
        if len(axis):
            idx = np.minimum(np.searchsorted(axis, states), len(axis) - 1)
            exact = axis[idx] == states
            result[exact] = idx[exact] + offset
        return result

    def panel(self, z, line):
        a0, b0 = self.axis_bounds[[z * len(self.uaxis), (z + 1) * len(self.uaxis)]]
        where = np.flatnonzero(self.line[a0:b0] == line).astype(np.int32)
        return where + np.int32(a0)

    def _read_native(self, z, first):
        stop = min(first + h.BATCH, len(self.uaxis))
        return scan.read(self.grid, (h.RISK[z], first, stop), NATIVE_FIELDS)

    def native(self, z, line, u, states):
        first = u // h.BATCH * h.BATCH
        row = self._native(z, first)
        return native_values(row, u - first, line, len(self.t_axis(z)), states)


def native_values(row, u, line, size, states):
    start = (int(u) * len(h.LINES) + int(line)) * size
    offsets = np.searchsorted(row['change'], start + np.asarray(states, np.int64), side='right') - 1
    require(np.all(offsets >= 0) and np.all(row['change'][offsets] >= start), 'P44 native lane archive')
    decisions, conditions = row['decisions'][offsets], row['conditions'][offsets]
    raw = decisions & np.uint64(ALL24) == ALL24
    full = (conditions & 128) != 0
    require(np.all(~full | raw), 'P44 native full subset')
    return decisions, conditions, raw, full


def slots_bank(grid):
    bits, wins = [], []
    for d, index, _ in a.index_sources(grid):
        reader = a.replay.SurfaceJoint(d, index)
        data = np.empty((reader.size, BYTES), dtype=np.uint8)
        counts = np.empty(reader.size, dtype=np.int16)
        for first, stop in a.joint.sizes(reader.size):
            tile = reader.tile(first)
            pp.verify_counts(tile['counts'], tile['against'], tile['mask'], REF.index('AP192'), d == h.K)
            data[first:stop] = tile['mask']
            counts[first:stop] = tile['counts'][:, 0]
        bits.append(data)
        wins.append(counts)
        print('P44 signed bitmap bank', d, len(data), flush=True)
    return bits, wins


def source():
    mark, arrays = ranges.read(ARRAYS)
    grid = scan.open_grid()
    require(set(CP_LEVELS) <= set(h.mixture.LEVELS)
            and grid[1]['counts']['prior'] == len(h.RISK) * len(h.mixture.LEVELS)
            and mark['summary']['positions'] == grid[1]['counts'][ix.TARGET]
            and mark['sources']['native'] == hashfile(grid[0] / 'accepted.json'), 'P44 signed scan population')
    bits, wins = slots_bank(grid)
    r = Surface(grid, arrays, bits, wins)
    for q in a.blocks(len(r.loc)):
        slots = r.slots[q]
        require(all(np.all(slots[:, j] < len(v)) for j, v in enumerate(wins)), 'P44 paired slot bounds')
        weak = np.minimum.reduce([v[slots[:, j]] for j, v in enumerate(wins)])
        require(np.array_equal(r.weak[q], weak), 'P44 pointwise floor matches signed paired wins')
    require(int(r.weak.max()) == mark['summary']['best_min'], 'P44 whole-grid peak')
    return r, mark


def count_bits(bits):
    return int(POP[bits].sum(dtype=np.int64))


def intersection(r, ids):
    """Keep draw identity within each library. Duplicate score slots are immaterial."""
    result = {}
    if not len(ids):
        for field in ('same_min', 'point_min', 'point_max', 'all_strong', 'routes', 'scores'):
            result[field] = ''
        for d in DS:
            for field in ('same', 'lowest', 'any'):
                result[f'{d}_{field}'] = ''
        return result
    same, lowest = [], []
    for j, d in enumerate(DS):
        draws, wins = r.bits[j], r.wins[j]
        slots = np.unique(r.slots[ids, j])
        both = np.full(BYTES, 255, dtype=np.uint8)
        either = np.zeros(BYTES, dtype=np.uint8)
        for start in range(0, len(slots), 32768):
            local = draws[slots[start:start + 32768]]
            np.bitwise_and(both, np.bitwise_and.reduce(local, axis=0), out=both)
            np.bitwise_or(either, np.bitwise_or.reduce(local, axis=0), out=either)
        n, low, high = count_bits(both), int(wins[slots].min()), count_bits(either)
        require(0 <= n <= low <= high <= DRAWS, 'nested P44 common draws')
        same.append(n)
        lowest.append(low)
        result.update({d + '_same': n, d + '_lowest': low, d + '_any': high})
    weak = r.weak[ids]
    require(min(lowest) == int(weak.min()), 'P44 pointwise and joint minima')
    return dict(same_min=min(same), point_min=min(lowest), point_max=int(weak.max()),
                all_strong=int(r.strong[ids].all()), routes=len(np.unique(r.route[ids])),
                scores=len(np.unique(r.score[ids])), **result)


def coordinate(r, z, line, u, t, pos):
    axis = r.t_axis(z)
    rates = [int(v[r.slots[pos, j]]) for j, v in enumerate(r.wins)] if pos >= 0 else [''] * len(DS)
    return dict(risk=h.RISK[z], line=line, arm=r.labs[line]['arm'], u_bin=u, t_state=t,
                u_open=finite(r.uaxis[u - 1]) if u else '-inf', u_closed=finite(r.uaxis[u]),
                t_open=finite(axis[t - 1]) if t else '-inf', t_closed=finite(axis[t]),
                position=pos, weak=int(r.weak[pos]) if pos >= 0 else '',
                route=int(r.route[pos]) if pos >= 0 else '', score=int(r.score[pos]) if pos >= 0 else '',
                drop_fp=int(r.fp[pos]) if pos >= 0 else '',
                drop_both=int(r.strong[pos]) if pos >= 0 else '',
                **dict(zip(DS, rates, strict=True)))


def at_position(r, pos):
    k, line, t = map(int, r.loc[pos, :3])
    z, u = divmod(k, len(r.uaxis))
    return coordinate(r, z, line, u, t, int(pos))


def fixed_windows(r):
    settings = {risk: (edges, narrow) for risk, _, edges, narrow in results.WINDOWS}
    pair = ('TM0133', 'TM0148')
    first = settings[pair[0]][0]
    require(first == settings[pair[1]][0], 'matched P44 paired weight interval')
    outer, inner = settings['TM0177']
    scopes = [(key, (key,), first) for key in pair]
    scopes.extend([('TM0133+TM0148', pair, first), ('TM0177-wide', ('TM0177',), outer),
                   ('TM0177-narrow', ('TM0177',), inner)])
    line, = (i for i, row in enumerate(r.labs) if row['arm'] == WINDOW_ARM)
    left, right = closed_cells(r.uaxis, CP_LEVELS[0], CP_LEVELS[-1])
    discrete = tuple(cell(r.uaxis, cut) for cut in CP_LEVELS)
    for name, risks, (lo, hi) in scopes:
        forms = [('continuous', range(left, right + 1), ()),
                 *(('historical', (u,), (cut,)) for u, cut in zip(discrete, CP_LEVELS, strict=True)),
                 ('historical-union', tuple(dict.fromkeys(discrete)), CP_LEVELS)]
        for scope, cp, requested in forms:
            bands = []
            for risk in risks:
                z = h.RISK.index(risk)
                first, last = closed_cells(r.t_axis(z), lo, hi)
                bands.append(Band(z, line, cp, first, last))
            key = name, scope, '/'.join(map(str, requested))
            info = dict(window=name, scope=scope, historical_cp=key[-1], t_lo=lo, t_hi=hi,
                        cp_lo=CP_LEVELS[0] if not requested else requested[0],
                        cp_hi=CP_LEVELS[-1] if not requested else requested[-1],
                        cp_first=cp[0], cp_last=cp[-1], cp_bins=len(cp), risks='/'.join(risks), arm=WINDOW_ARM)
            yield key, info, bands


def native_band(r, band):
    states = np.arange(band.first, band.last + 1, dtype=np.int32)
    for u in band.cp:
        pos = r.positions(band.z, band.line, u, states)
        decisions, conditions, raw, full = r.native(band.z, band.line, u, states)
        require(np.array_equal(pos >= 0, full), 'P44 native/materialized full positions')
        yield u, states, pos, decisions, conditions, raw, full


def window_summary(r, info, bands):
    expected = sum(b.cells for b in bands)
    raw = all12 = full = strict = drop_both = 0
    parts = []
    for band in bands:
        for _, _, pos, _, flags, pass_raw, pass_full in native_band(r, band):
            picked = pos[pass_full]
            if len(picked):
                parts.append(picked)
            raw += int(pass_raw.sum())
            all12 += int(np.count_nonzero(flags & 1))
            full += len(picked)
            strict += int(np.count_nonzero(r.weak[picked] > FLOOR))
            drop_both += int(r.strong[picked].sum())
    ids = np.concatenate(parts) if parts else np.empty(0, np.int32)
    require(expected >= raw >= all12 >= full >= strict and full == len(ids), 'P44 window conditions')
    detail = intersection(r, ids)
    if full < expected:
        status = 'incomplete_original'
    elif strict < expected:
        status = 'point_failure'
    elif detail['same_min'] <= FLOOR:
        status = 'joint_failure'
    else:
        status = 'stable'
    return dict(**info, expected=expected, raw=raw, all12=all12, full=full, strict=strict,
                drop_both=drop_both, status=status, **detail), ids


def window_failures(r):
    """Retain every native or single-point loss inside the predeclared scopes."""
    for key, _, bands in fixed_windows(r):
        for band in bands:
            for u, states, poses, decisions, flags, raw, full in native_band(r, band):
                failing = ~full.copy()
                failing[full] = r.weak[poses[full]] <= FLOOR
                for i in np.flatnonzero(failing):
                    point = coordinate(r, band.z, band.line, u, int(states[i]), int(poses[i]))
                    yield dict(window=key[0], scope=key[1], historical_cp=key[2],
                               failure='paired' if full[i] else 'original', raw=int(raw[i]), full=int(full[i]),
                               controls_hex=f'{int(decisions[i] & np.uint64(ALL24)):06x}',
                               decisions_hex=f'{int(decisions[i]):015x}',
                               conditions_hex=f'{int(flags[i]):03x}', **point)


def first_joint_loss(r, ids, j, floor=FLOOR):
    """First point in signed order where the running intersection loses the floor."""
    both = np.full(BYTES, 255, dtype=np.uint8)
    for start in range(0, len(ids), 8192):
        block = ids[start:start + 8192]
        slots = r.slots[block, j]
        gathered = r.bits[j][slots]
        gathered[0] &= both
        np.bitwise_and.accumulate(gathered, axis=0, out=gathered)
        n = POP[gathered].sum(axis=1, dtype=np.uint16)
        failed = int(np.searchsorted(-n.astype(np.int32), -floor, side='left'))
        if failed < len(block):
            prev = int(n[failed - 1]) if failed else count_bits(both)
            return int(block[failed]), prev, int(n[failed])
        both = gathered[-1]
    return None


def rectangle_band(z, line, border):
    ul, uh, tl, th = border
    return Band(z, line, range(ul, uh + 1), tl, th)


def bounds(r, band):
    ul, uh = band.cp[0], band.cp[-1]
    edges = ranges.rect.split(r.uaxis, r.t_axis(band.z), (ul, uh, band.first, band.last))
    u0, u1, t0, t1 = edges
    return dict(u_first=ul, u_last=uh, t_first=band.first, t_last=band.last,
                u_open=finite(u0), u_closed=finite(u1), t_open=finite(t0), t_closed=finite(t1),
                du=finite(u1 - u0), dt=finite(t1 - t0), area=finite((u1 - u0) * (t1 - t0)))


def known_rectangles(r, mark):
    """Re-evaluate each signed pointwise-optimal rectangle using the same draws."""
    r.range_receipt = mark
    for item in results.rectangle_table(r):
        risk, line = item['risk'], int(item['line'])
        border = tuple(int(item[k]) for k in ('u_first', 'u_last', 't_first', 't_last'))
        band = rectangle_band(h.RISK.index(risk), line, border)
        ids = r.ids(band)
        data = intersection(r, ids)
        require(band.cells == len(ids) == int(item['cells'])
                and [data[k] for k in ('routes', 'scores', 'point_min', 'point_max')]
                == [int(item[k]) for k in ('routes', 'scores', 'minimum', 'maximum')]
                and (item['scope'] == 'full' or data['all_strong']), 'P44 signed pointwise rectangle replay')
        floor = int(item['over'])
        yield dict(risk=risk, line=line, arm=item['arm'], scope=item['scope'], over=floor,
                   method=item['method'], cells=band.cells, **bounds(r, band),
                   simple=int(item['simple']), simple_min=int(item['simple_min']),
                   u=float(item['u']), t=float(item['t']), passes_floor=int(data['same_min'] > floor),
                   stable=int(data['same_min'] > FLOOR), **data)


def panel_masks(r, ids):
    """Allocate one contiguous solver input and gather packed draws in bounded pieces."""
    output = np.empty((len(ids), len(DS), BYTES), dtype=np.uint8)
    for start in range(0, len(ids), 32768):
        q = slice(start, min(start + 32768, len(ids)))
        for j, data in enumerate(r.bits):
            output[q, j] = data[r.slots[ids[q], j]]
    return output


def new_rectangles(r):
    for z, risk in enumerate(h.RISK):
        t_axis = r.t_axis(z)
        for line, label in enumerate(r.labs):
            panel = r.panel(z, line)
            strict = panel[r.weak[panel] > FLOOR]
            del panel
            if not len(strict):
                continue
            for scope, candidates in (('full', strict), ('drop_both', strict[r.strong[strict] > 0])):
                prior = None
                for floor in FLOORS:
                    ok = candidates[r.weak[candidates] > floor]
                    if not len(ok):
                        break
                    u = r.axis[ok] - z * len(r.uaxis)
                    t = r.state[ok]
                    print('P44 solving', risk, line, scope, floor, len(ok), flush=True)
                    search = boxes(r.uaxis, t_axis, u, t, panel_masks(r, ok), floor)
                    require('cells' in search, 'P44 exact solver lost eligible singleton')
                    cells = rectangle_band(z, line, search['cells']).cells
                    require(prior is None or cells <= prior, 'P44 nested same-draw floor')
                    prior = cells
                    for method, border in search.items():
                        band = rectangle_band(z, line, border)
                        ids = r.ids(band)
                        data = intersection(r, ids)
                        require(len(ids) == band.cells and data['same_min'] > floor
                                and (scope == 'full' or data['all_strong']), 'P44 exact rectangle replay')
                        edges = ranges.rect.split(r.uaxis, t_axis, border)
                        u0, t0 = ranges.simple(*edges[:2]), ranges.simple(*edges[2:])
                        pos = ranges.position(r, z, line, u0, t0)
                        require(pos >= 0 and pos in ids, 'P44 same-draw rectangle representative')
                        yield dict(risk=risk, line=line, arm=label['arm'], scope=scope, over=floor,
                                   method=method, eligible=len(ok), cells=band.cells, **bounds(r, band),
                                   simple=pos, simple_min=int(r.weak[pos]), u=finite(u0), t=finite(t0), **data)
            print('P44 same-draw rectangles', risk, line, len(strict), flush=True)


def first_face_failure(r, band, floor, strong):
    for u in band.cp:
        states = np.arange(band.first, band.last + 1, dtype=np.int32)
        pos = r.positions(band.z, band.line, u, states)
        good = pos >= 0
        take = pos[good]
        good[good] = (r.weak[take] > floor) & ((r.strong[take] > 0) | (not strong))
        bad = np.flatnonzero(~good)
        if len(bad):
            i = bad[0]
            return u, int(states[i]), int(pos[i])
    return -1, -1, -1


def rectangle_faces(r, rows):
    """Read each adjacent face and whether it extends a reported majority rectangle."""
    visited = set()
    for row in rows:
        if int(row['over']) != FLOOR:
            continue
        z = h.RISK.index(row['risk'])
        line, scope = int(row['line']), row['scope']
        ul, uh, tl, th = border = tuple(int(row[k]) for k in ('u_first', 'u_last', 't_first', 't_last'))
        identity = z, line, scope, border
        if identity in visited:
            continue
        visited.add(identity)
        base = r.ids(rectangle_band(z, line, border))
        faces = [('u-', (ul - 1, ul - 1, tl, th)), ('u+', (uh + 1, uh + 1, tl, th)),
                 ('t-', (ul, uh, tl - 1, tl - 1)), ('t+', (ul, uh, th + 1, th + 1))]
        for side, face in faces:
            a0, a1, b0, b1 = face
            if a0 < 0 or a1 >= len(r.uaxis) or b0 < 0 or b1 >= len(r.t_axis(z)):
                continue
            band = rectangle_band(z, line, face)
            ids = r.ids(band)
            good = len(ids) == band.cells and bool(np.all(r.weak[ids] > FLOOR))
            strong = scope == 'drop_both'
            good = good and (not strong or bool(r.strong[ids].all()))
            extended = intersection(r, np.r_[base, ids]) if good else {}
            first_u, first_t, first_pos = (-1, -1, -1) if good else first_face_failure(r, band, FLOOR, strong)
            require(good or first_u >= 0, 'P44 adjacent failing face witness')
            if first_u >= 0:
                why = 'original' if first_pos < 0 else 'paired' if r.weak[first_pos] <= FLOOR else 'drop_both'
                cond = r.native(z, line, first_u, [first_t])[1][0]
            else:
                why = ('base_joint' if row['same_min'] <= FLOOR else 'joint') if extended['same_min'] <= FLOOR else ''
                cond = ''
            yield dict(risk=row['risk'], line=line, arm=row['arm'], scope=scope, side=side,
                       u_first=ul, u_last=uh, t_first=tl, t_last=th,
                       adjacent_u_first=a0, adjacent_u_last=a1, adjacent_t_first=b0, adjacent_t_last=b1,
                       adjacent_cells=band.cells, adjacent_full=len(ids), base_same=row['same_min'], failure=why,
                       failure_u=first_u, failure_t=first_t, failure_position=first_pos,
                       failure_conditions_hex=f'{int(cond):03x}' if cond != '' else '',
                       extended_same=extended.get('same_min', ''),
                       **{d + '_extended_same': extended.get(d + '_same', '') for d in DS})


def peak_ids(r):
    peak = int(r.weak.max())
    groups = [np.flatnonzero(r.weak[q] == peak).astype(np.int32) + np.int32(q.start)
              for q in a.blocks(len(r.loc))]
    return peak, np.concatenate(groups)


def peak_rows(r, ids):
    """Record all tied coordinates, with route, score multiplicity and weakest library."""
    for pos in ids:
        point = at_position(r, pos)
        yield dict(**point, weakest='/'.join(d for d in DS if point[d] == point['weak']))


def point_stability(r, peaks):
    """One neighborhood per distinct peak vector, plus every registered P39 point."""
    _, pick = np.unique(r.score[peaks], return_index=True)
    anchors = []
    for pos in np.sort(peaks[pick]):
        k, line, t = map(int, r.loc[pos, :3])
        z, u = divmod(k, len(r.uaxis))
        anchors.append(('peak-score', z, line, u, t, '', ''))
    for tag, z, line, u, t, _ in results.window_points(r):
        anchors.append((tag, z, line, cell(r.uaxis, u), cell(r.t_axis(z), t), u, t))
    for source, z, line, u0, t0, query_u, query_t in anchors:
        anchor = int(r.positions(z, line, u0, [t0])[0])
        for direction, u, t in (('center', u0, t0), ('u-', u0 - 1, t0), ('u+', u0 + 1, t0),
                                 ('t-', u0, t0 - 1), ('t+', u0, t0 + 1)):
            if not (0 <= u < len(r.uaxis) and 0 <= t < len(r.t_axis(z))):
                continue
            pos = int(r.positions(z, line, u, [t])[0])
            decisions, conditions, raw, full = r.native(z, line, u, [t])
            require(bool(full[0]) == (pos >= 0), 'P44 point diagnostic materialization')
            outcome = 'outside_full' if pos < 0 else 'above_half' if r.weak[pos] > FLOOR else 'at_or_below_half'
            common = intersection(r, np.array([anchor, pos], dtype=np.int32)) if min(anchor, pos) >= 0 else {}
            yield dict(source=source, direction=direction, anchor=anchor, anchor_u=u0, anchor_t=t0,
                       query_u=query_u, query_t=query_t, outcome=outcome, raw=int(raw[0]),
                       decisions_hex=f'{int(decisions[0]):015x}', conditions_hex=f'{int(conditions[0]):03x}',
                       same_min=common.get('same_min', ''),
                       **{d + '_same': common.get(d + '_same', '') for d in DS},
                       **coordinate(r, z, line, u, t, pos))


def spec():
    return dict(files={k: hashfile(h.HERE / k) for k in FILES}, kernel=kernel()[1],
                ranges=hashfile(ranges.ROOT / 'accepted.json'),
                paired={d: hashfile(run_dir(a.joint.tag(d)) / 'accepted.json') for d in DS},
                historical={d: hashfile(h.ROOT / 'overlap' / d / 'accepted.json') for d in DS},
                floors=list(FLOORS), draws=DRAWS, references=list(REF), historical_cp=list(CP_LEVELS),
                windows={risk: dict(center=center, wide=list(wide), narrow=list(narrow))
                         for risk, center, wide, narrow in results.WINDOWS})


def run(verify):
    settings = spec()
    r, mark = source()
    tables = {}

    def save(key, rows):
        pp.public(OUT, key, rows, verify, tables, part=2400)
        print('P44', key, flush=True)

    fixed, witnesses = [], []
    for key, info, bands in fixed_windows(r):
        summary, ids = window_summary(r, info, bands)
        fixed.append(summary)
        if summary['status'] == 'joint_failure':
            for j, d in enumerate(DS):
                if summary[d + '_same'] <= FLOOR:
                    loss = first_joint_loss(r, ids, j)
                    require(loss is not None, 'P44 joint failure witness')
                    pos, before, after = loss
                    witnesses.append(dict(window=key[0], scope=key[1], historical_cp=key[2],
                                          dataset=d, common_before=before, common_after=after,
                                          **at_position(r, pos)))
    save('same_draw_windows', fixed)
    save('same_draw_window_failures', window_failures(r))
    save('same_draw_joint_failures', witnesses)
    older = list(known_rectangles(r, mark))
    save('same_draw_pointwise_rectangles', older)
    newer = list(new_rectangles(r))
    save('same_draw_rectangles', newer)
    save('same_draw_rect_neighbors', rectangle_faces(r, (*newer, *older)))
    peak, ids = peak_ids(r)
    peaks = dict(peak=peak, tied_positions=len(ids), tied_routes=len(np.unique(r.route[ids])),
                 tied_scores=len(np.unique(r.score[ids])))
    save('same_draw_peaks', peak_rows(r, ids))
    save('same_draw_point_stability', point_stability(r, ids))
    summary = dict(windows=len(fixed), stable=sum(row['status'] == 'stable' for row in fixed),
                   pointwise_rectangles=len(older), exact_rectangles=len(newer), **peaks)
    require(settings == spec(), 'P44 intersection source drift')
    h.s.rs.fixed(RECEIPT, dict(spec=settings, summary=summary, tables=tables), verify)
    print('accepted P44 intersection', verify, summary, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    h.install()
    with (h.ROOT / 'intersection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.verify)
