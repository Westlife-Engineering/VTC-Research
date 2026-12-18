"""Authenticate the shared P52–P55 observations on the P56 native thresholds."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import os
from pathlib import Path
import sys

import numpy as np

import pr_index as ix
import pr_replay as replay
import action_statics as statics
from paired_panels import POPCOUNT, verify_counts
from verification.archived import install as install_archive


STUDIES = {'P52': ('coverage_choice', 'cc'), 'P53': ('normal_switch', 'ns'),
           'P54': ('prefix_boundary', 'kb'), 'P55': ('joint_switch', 'js'),
           'P56': ('policy_range', 'pr')}
RECEIPT = ix.ROOT / 'history.json'
DEST = ix.HERE / 'results' / 'history'
DATASETS = tuple(ix.DS)
NATIVE = (*replay.COORDINATES, 'change', 'conditions', 'decisions', 'drop_fp', 'drop_both',
          *(k for d in DATASETS for k in replay.native_fields(d)))
LR, _, FR, FO, B3, _ = ix.STATIC
TOL = ix.u.mixture.g.TOL


def require(condition, message):
    ix.require(condition, message)


def finite_label(value):
    return float(value) if np.isfinite(value) else '+inf'


class Study:
    def __init__(self, stage):
        self.stage = stage
        folder, prefix = STUDIES[stage]
        sys.path.insert(0, str(ix.EXT / folder))
        self.index, self.replay, self.points = (import_module(prefix + '_' + stem)
                                                for stem in ('index', 'replay', 'points'))
        self.u = self.index.u
        self.grid = self.index.scan.open_grid()
        self.jobs = tuple(self.index.scan.tasks())
        self.job_id = {key: j for j, (key, _, _) in enumerate(self.jobs)}
        self.receipt = ix.u.load(self.u.LOCK)
        self.labels = self.receipt['spec']['actions']
        self.tiles = {}
        require(self.grid[1]['stamp'] == self.receipt['stamp'] and tuple(self.job_id) == self.u.RISK
                and len(self.labels) == len(self.u.TRIPLES) and tuple(self.index.STATIC) == ix.STATIC
                and tuple(self.index.REF) == ix.REF, f'{stage} signed scan layout')

    def tile(self, risk):
        if risk not in self.tiles:
            job = self.jobs[self.job_id[risk]]
            raw = self.index.scan.read(self.grid, job, (*NATIVE, 'counts'))
            self.index.scan.inspect(raw, len(self.grid[2][risk]))
            self.tiles[risk] = raw
        return self.tiles[risk]

    def provenance(self):
        paths = {'scan': self.grid[0] / 'accepted.json', 'inputs': self.grid[0] / 'inputs.json',
                 'protocol': self.u.LOCK, 'index_protocol': self.index.LOCK}
        for d in DATASETS:
            for name, tag in [('index', self.index.tag(d)), ('bootstrap', self.replay.boot.tag(d)),
                              ('joint', self.replay.joint.tag(d))]:
                paths[f'{name}_{d}'] = replay.receipt(tag)
            paths[f'points_{d}'] = self.points.DEST / d / 'accepted.json'
            paths[f'common_{d}'] = statics.folder(self.stage, d) / 'accepted.json'
        return {k: {'path': str(path.relative_to(ix.R)), 'sha256': ix.hashfile(path)}
                for k, path in paths.items()}

    def evidence(self, d):
        record, arrays = self.index.read_index(d)
        library = self.index.library(d, self.grid, signals=False)
        products = replay.score_alignment(record, library, d)
        report, tables = self.points.point.open_points(self.points.DEST / d,
                                                       self.points.design(d, record, self.grid))
        signed = replay.JointEvidence(d, self.u.TAG, self.index.tag(d), record)
        common_receipt, common = statics.read(self.stage, d, modules=(self.index, self.replay))
        offsets = arrays['offsets']
        replay.check_offsets(offsets, self.jobs, len(arrays['slots']))
        sizes = np.diff(offsets)
        require(all(sizes[self.job_id[key]] == len(row['state']) for key, row in self.tiles.items())
                and common_receipt['positions'] == report['design']['points'] == offsets[-1]
                and common_receipt['slots'] == signed.size == len(arrays['owners']),
                f'{self.stage} {d} scan, point and draw indexing')
        return record, arrays, library, products, tables, signed, common


@dataclass(frozen=True)
class Lane:
    risk: str
    level: int
    line: int
    old_risk: str
    old_level: int
    old_line: int
    nominal: np.ndarray
    old_states: np.ndarray


def upper_key(label, prefix):
    op = label['choose_fo']
    if prefix == 'P56':
        return label['upper'] if op == 'fixed' else (int(label['k']), int(label['h']), op)
    feature = label['feature'] if prefix == 'P52' else label['up_feature']
    threshold = label['threshold'] if prefix == 'P52' else label['up_threshold']
    if feature == 'fixed':
        return label['upper']
    if feature.startswith('swap_'):
        return int(feature[5:]), int(np.ceil(float(threshold))), op
    return feature, threshold, op


def line_map(now, old):
    current = {(r['low'], upper_key(r, 'P56'), r['other']): int(r['index']) for r in now.labels}
    if old.stage == 'P53':
        return tuple((current[key], j) for j, key in enumerate(old.u.TRIPLES) if key in current)
    out = []
    for r in old.labels:
        key = r['low'], upper_key(r, old.stage), r['other']
        if key in current:
            out.append((current[key], int(r['index'])))
    return tuple(out)


def native_routes(now, old, risk, nominal):
    axis = now.grid[2][risk]
    require(axis.dtype == np.float64 and np.all(axis[1:] > axis[:-1]) and np.isposinf(axis[-1]),
            f'P56 signed risk axis {risk}')
    selected = np.searchsorted(axis, nominal, side='left')
    require(np.all(selected < len(axis)) and np.all(axis[selected] >= nominal)
            and np.all((selected == 0) | (axis[np.maximum(selected - 1, 0)] < nominal)),
            f'{old.stage} {risk} cut location')
    for phase, d in ix.u.SPLITS:
        suffix = f'{phase}-{d}'
        left, right = now.grid[2], old.grid[2]
        raw = left[f'{risk}-{suffix}']
        cp = left[f'CP31-{suffix}']
        require(replay.exact_fp64(cp, right[f'CP31-{suffix}'])
                and np.array_equal(raw < nominal[:, None], raw < axis[selected, None])
                and np.array_equal(left[f'masks-{suffix}'], cp[:, None] >= np.asarray(ix.u.CP31)),
                f'{old.stage} {risk} {suffix} native dispatch')
        if old.stage != 'P54':
            earlier = right[f'{risk}-{suffix}']
            require(np.array_equal(raw < nominal[:, None], earlier < nominal[:, None])
                    and np.array_equal(left[f'masks-{suffix}'], right[f'masks-{suffix}']),
                    f'{old.stage} {risk} {suffix} archived dispatch')
    return selected


def lanes(now, old):
    if old.stage != 'P54':
        pairs = line_map(now, old)
        require(pairs and tuple(now.u.CP31) == tuple(old.u.CP31), f'{old.stage} shared CP31 and action rules')
        for risk in old.u.RISK:
            nominal = old.grid[2][risk]
            native_routes(now, old, risk, nominal)
            require(len(nominal) == 45 and np.all(nominal[1:] > nominal[:-1]), f'{old.stage} signed cut list')
            states = np.arange(len(nominal))
            for level in range(now.u.WIDTH):
                for line, old_line in pairs:
                    yield Lane(risk, level, line, risk, level, old_line, nominal, states)
        return

    settings = tuple((z, t, c, l, b) for z, t, c, l, b in old.u.SETTINGS if l == b == 0)
    for risk in sorted({gate[0] for gate in settings}):
        native_routes(now, old, risk, np.unique([t for z, t, *_ in settings if z == risk]))
    for gate, (risk, t, cut, low, background) in enumerate(old.u.SETTINGS):
        if low or background:
            continue
        level = now.u.CP31.index(cut)
        for line, rule in enumerate(now.u.OPS, start=2):
            k, h, op = rule
            yield Lane(risk, level, line, f'K{k:03}', 0, 2 * gate + int(op == 'lt'),
                       np.array([t]), np.array([h]))
        for k in range(1, 193):
            # At the two ends of the signed axis either orientation always chooses one action.
            for line, side, state in [(0, 0, 14), (0, 1, 0), (1, 0, 0), (1, 1, 14)]:
                yield Lane(risk, level, line, f'K{k:03}', 0, 2 * gate + side,
                           np.array([t]), np.array([state]))


def locate(row, level, line, selected):
    lane = replay.lane_positions(row, level, line)
    states = row['state'][lane]
    pos = np.searchsorted(states, selected)
    valid = pos < len(states)
    valid[valid] = states[pos[valid]] == selected[valid]
    return np.where(valid, lane.start + pos, -1)


def cross_lane(now, old, lane):
    risk, old_risk = lane.risk, lane.old_risk
    left, right = now.tile(risk), old.tile(old_risk)
    states = np.searchsorted(now.grid[2][risk], lane.nominal, side='left')
    scope = f'{old.stage} {risk}/{lane.level}/{lane.line} {old_risk}/{lane.old_level}/{lane.old_line}'
    words = replay.previous.decisions(left, lane.level, lane.line, states,
                                      now.u.STATE_COUNT, len(now.u.LINES))
    past = replay.previous.decisions(right, lane.old_level, lane.old_line, lane.old_states,
                                     old.u.STATE_COUNT, len(old.u.LINES))
    require(all(np.array_equal(a, b) for a, b in zip(words, past, strict=True)), scope + ' decision words')
    a = locate(left, lane.level, lane.line, states)
    b = locate(right, lane.old_level, lane.old_line, lane.old_states)
    complete = a >= 0
    require(np.array_equal(complete, b >= 0) and np.array_equal(complete, (words[1] & 128) != 0),
            scope + ' both complete supports')
    for key in NATIVE[6:]:
        v, w = left[key][a[complete]], right[key][b[complete]]
        equal = np.allclose(v, w, atol=TOL, rtol=0) if v.dtype.kind == 'f' else np.array_equal(v, w)
        require(v.dtype == w.dtype and v.shape == w.shape and equal, f'{scope} {key}')
    return states, a, b


def rule_provenance(now, old):
    if old.stage != 'P54':
        return
    # P54 embeds the old risk and CP31 split in both prefix endpoints.
    for phase, d in ix.u.SPLITS:
        samples, current = now.u.read_scores(d, phase)
        prior_samples, historical = old.u.read_scores(d, phase)
        require(now.u.keyset(samples) == now.u.keyset(prior_samples), f'P54 {phase} {d} cohort')
        suffix = f'{phase}-{d}'
        axes = now.grid[2]
        prefix = np.stack([old.grid[2][f'{k}-{suffix}'] for k in old.u.RISK])
        require(np.array_equal(prefix, old.u.visual.subset(old.u.observed(), phase, d, samples)['prefix'].T),
                f'P54 {phase} {d} signed prefix counts')
        for j, (risk, t, cut, low, bg) in enumerate(old.u.SETTINGS):
            if low or bg:
                continue
            low_mask = axes[f'{risk}-{suffix}'] < t
            high_mask = axes[f'CP31-{suffix}'] >= cut
            for up, column in zip((FR, FO), old.u.PAIRS[j], strict=True):
                values = np.where(low_mask, current[LR], np.where(high_mask, current[up], current[B3]))
                require(replay.exact_fp64(values, historical[column]), f'P54 {phase} {d} endpoints {j} {up}')
        for line, (k, h, op) in enumerate(now.u.OPS, start=2):
            use_fo = prefix[k - 1] >= h if op == 'ge' else prefix[k - 1] < h
            require(replay.exact_fp64(current[now.u.UPPER[line]], np.where(use_fo, current[FO], current[FR])),
                    f'P54 {phase} {d} shared prefix k={k}, h={h}, op={op}')


def matches(now, old):
    rule_provenance(now, old)
    packed = []
    coverage = {}
    for lane in lanes(now, old):
        states, a, b = cross_lane(now, old, lane)
        complete = a >= 0
        for key, value in [('gates', len(a)), ('complete', int(complete.sum()))]:
            group = coverage.setdefault((lane.risk, lane.level, lane.line, lane.old_line),
                                        {'gates': 0, 'complete': 0})
            group[key] += value
        for w, i, j in zip(np.flatnonzero(complete), a[complete], b[complete], strict=True):
            packed.append((now.job_id[lane.risk], lane.level, lane.line, int(states[w]), int(i),
                           old.job_id[lane.old_risk], lane.old_level, lane.old_line, int(lane.old_states[w]),
                           int(j), float(lane.nominal[w])))
    require(packed, f'{old.stage} overlap is populated')
    rows = [dict(stage=old.stage, risk=risk, u=now.u.CP31[level], mask=level, line=line, old_line=old_line,
                 **stats) for (risk, level, line, old_line), stats in sorted(coverage.items())]
    print(old.stage, 'actual gates', sum(r['gates'] for r in rows), 'complete', len(packed), flush=True)
    return np.asarray(packed, dtype=np.float64), rows


REPRESENTATIVES = {
    'P52': (('TM0177', 4, 30, 28, 69434), ('TM0711', 4, 30, 17, 122072)),
    'P53': (('TM0190', 4, 238, 31, 72463),),
    'P54': (('K180', 0, 8, 4, 152979), ('K041', 0, 39, 1, 34763),
            ('K041', 0, 45, 1, 34808)),
    'P55': (),
}


def gate_key(study, row, older):
    job, level, line, state = row[5:9] if older else row[:4]
    return study.jobs[int(job)][0], int(level), int(line), int(state)


def representatives(old, points):
    desired = {item[:4]: item[-1] for item in REPRESENTATIVES[old.stage]}
    if old.stage == 'P54':
        for j, (risk, t, u, low, bg) in enumerate(old.u.SETTINGS):
            if risk == 'TM0177' and t in (1.298, 1.3, 1.301) and not (low or bg):
                desired.setdefault(('K180', 0, j * 2, 4), None)
            if risk == 'TM0711' and t in (1.205, 1.2085) and not (low or bg):
                desired.setdefault(('K041', 0, j * 2 + 1, 1), None)
    if old.stage == 'P55':
        for row in points:
            risk, level, line, state = gate_key(old, row, True)
            if risk in ('TM0177', 'TM0190', 'TM0711', 'TM0148') and level in (3, 4, 5):
                if row[-1] == {'TM0177': 1.30, 'TM0190': 1.32, 'TM0711': 1.2085, 'TM0148': 1.26}[risk]:
                    desired[(risk, level, line, state)] = None
    result = {}
    for j, row in enumerate(points):
        key = gate_key(old, row, True)
        if key in desired:
            result[j] = desired.pop(key)
    require(not desired, f'{old.stage} representative incomplete {desired}')
    return result


def compare_endpoints(now, old, parts, earlier, dataset):
    if old.stage == 'P54':
        return
    pairs = line_map(now, old)
    shared = sorted({(a, b) for i, j in pairs for a, b in zip(now.u.TRIPLES[i], old.u.TRIPLES[j], strict=True)})
    columns = [now.u.COLUMNS.index(a) for a, _ in shared]
    before = [old.u.COLUMNS.index(b) for _, b in shared]
    for a, b in zip(parts, earlier, strict=True):
        require(replay.exact_fp64(a.values[:, columns], b.values[:, before]),
                f'{old.stage} {dataset} {a.category} calibrated endpoint scores')


def row_digest(*arrays):
    hasher = sha256()
    for a in arrays:
        hasher.update(np.ascontiguousarray(a).tobytes())
    return hasher.hexdigest()


def independent_draw_check(now, d, tables, den, code, outcomes, common):
    # Re-aggregate the signed product resamples for the displayed points.
    static_codes = code[:, len(ix.REF):len(ix.REF) + len(ix.STATIC)]
    original = now.replay.joint.gather(tables, code[:, :len(ix.REF)], den)
    fixed = now.replay.joint.gather(tables, static_codes, den)
    scores = now.replay.joint.gather(tables, code[:, len(ix.REF) + len(ix.STATIC):], den)
    wanted = ix.draw.reference(d, ix.REF)
    indices = (4,) if d == 'KSDD2' else (0, 1, 3)
    require(all(np.array_equal(v, wanted[i].T) for v, i in zip(original, indices, strict=True)),
            f'P56 {d} raw calibration draw control alignment')
    expected = ix.draw.compare_all(scores, original, ix.REF)
    for actual, predicted in zip((outcomes[k] for k in replay.FIELDS), expected, strict=True):
        require(np.array_equal(actual, predicted), f'P56 {d} recomputed 24-control draw results')
    extra = ix.draw.compare(scores, ix.draw.extrema(fixed, np.arange(len(ix.STATIC))))
    full_scores = tuple(np.vstack((a, b)) for a, b in zip(original, fixed, strict=True))
    extrema = ix.draw.extrema(full_scores, np.arange(len(ix.REF) + len(ix.STATIC)))
    both = ix.draw.compare(scores, extrema)
    require(np.array_equal(common['bits'], np.packbits(both[:, 1:], axis=1))
            and np.array_equal(common['observed'], both[:, 0])
            and np.array_equal(common['counts'][:, 0], extra[:, 1:].sum(1))
            and np.array_equal(common['counts'][:, 1], both[:, 1:].sum(1)),
            f'P56 {d} recomputed common draw results')


def native_record(now, old, d, row, a, b, joint, common):
    risk, level, line, state = gate_key(now, row, False)
    old_risk, old_level, old_line, old_state = gate_key(old, row, True)
    tile = now.tile(risk)
    n = int(row[4])
    count, rank, *omit = replay.native_fields(d)
    keys = ('micro', 'fp', 'tp', 'inclusive_micro', 'inclusive_fp', 'strict_micro', 'strict_fp')
    ranks = ('AUROC', 'AP', 'micro05', 'rounded_AUROC', 'rounded_AP', 'rounded_micro05')
    return dict(stage=old.stage, dataset=d, risk=risk, t=float(row[-1]), u=now.u.CP31[level],
                native_state=state, native_cut=finite_label(now.grid[2][risk][state]),
                native_lower_open=finite_label(now.grid[2][risk][state - 1]) if state else '-inf',
                line=line, position=a, old_risk=old_risk, old_mask=old_level, old_line=old_line,
                old_state=old_state, old_cut=finite_label(old.grid[2][old_risk][old_state]), old_position=b,
                drop_fp=int(tile['drop_fp'][n]), drop_both=int(tile['drop_both'][n]),
                **dict(zip(keys, map(int, tile[count][n]), strict=True)),
                **dict(zip(ranks, map(float, tile[rank][n]), strict=True)),
                **dict(zip(('least_micro', 'least_fp', 'least_AUROC'),
                           map(float, tile[omit[0]][n]) if omit else ('', '', ''), strict=True)),
                primary=int(joint['counts'][0]), public=int(common['counts'][1]),
                public_observed=int(common['observed']),
                joint_bitmap_sha256=row_digest(joint['mask']), public_bitmap_sha256=row_digest(common['bits']),
                per_control_sha256=row_digest(joint['against']))


def compare_dataset(now, old, d, points, selected, current, draws, den):
    _, idx, library, parts, tables, joint, common = current
    _, before, earlier_library, old_parts, old_tables, old_joint, old_common = old.evidence(d)
    for a, b in zip(library[:2], earlier_library[:2], strict=True):
        require(a.samples == b.samples and np.array_equal(a.labels, b.labels), f'{old.stage} {d} scorer rows')
    a = idx['offsets'][points[:, 0].astype(int)] + points[:, 4].astype(int)
    b = before['offsets'][points[:, 5].astype(int)] + points[:, 9].astype(int)
    scope = f'P56 {old.stage} {d}'
    compare_endpoints(now, old, parts, old_parts, d)
    replay.compare_books(idx, before, parts, old_parts, a, b, scope)
    replay.compare_static(idx, before, parts, old_parts, d)
    largest_error = 0.
    control = len(ix.REF)
    for j, (x, y) in enumerate(zip(tables, old_tables, strict=True)):
        left = np.r_[idx['index'][j, :control], idx['index'][j, control + a]]
        right = np.r_[before['index'][j, :control], before['index'][j, control + b]]
        delta = now.points.point.compare(x[left], y[right], 7, f'{scope} product {j} scores and calibration')
        largest_error = max(largest_error, float(delta.max()))
        delta = now.points.point.compare(x[idx['static'][j]], y[before['static'][j]], 7,
                                         f'{scope} product {j} static outcomes')
        largest_error = max(largest_error, float(delta.max()))
    s, past = idx['slots'][a], before['slots'][b]
    bits = joint.read(s)
    replay.same_joint(bits, old_joint.read(past), scope)
    verify_counts(bits['counts'], bits['against'], bits['mask'], ix.REF.index('AP192'), d == 'KSDD2')
    other = {k: x[s] for k, x in common.items()}
    require(all(np.array_equal(v, old_common[k][past]) for k, v in other.items())
            and np.array_equal(POPCOUNT[other['bits']].sum(1), other['counts'][:, 1])
            and np.all((other['bits'] & bits['mask']) == other['bits']), scope + ' six-fixed common draws')
    picked = np.asarray(list(selected), dtype=np.int64)
    require(all(selected[j] is None or b[j] == selected[j] for j in selected), scope + ' published position')
    code = np.column_stack((idx['index'][:, :control], idx['static'], idx['index'][:, control + a[picked]]))
    independent_draw_check(now, d, draws, den, code, {k: x[picked] for k, x in bits.items()},
                           {k: x[picked] for k, x in other.items()})
    rows = [native_record(now, old, d, points[j], int(a[j]), int(b[j]), {k: v[j] for k, v in bits.items()},
                          {k: v[j] for k, v in other.items()}) for j in picked]
    print(scope, 'verified', len(a), 'displays', len(rows), 'max product delta', largest_error, flush=True)
    proof = dict(complete=len(a), distinct_current=int(len(np.unique(a))),
                 distinct_earlier=int(len(np.unique(b))), display_reaggregations=len(rows),
                 max_product_delta=largest_error,
                 coordinates_sha256=row_digest(a, b),
                 primary_sha256=row_digest(*(bits[k] for k in replay.FIELDS)),
                 common_sha256=row_digest(other['counts'], other['observed'], other['bits']))
    return rows, proof


def run(verify):
    install_archive()
    ix.install()
    statics.STAGES.update(STUDIES)
    studies = {stage: Study(stage) for stage in STUDIES}
    now = studies.pop('P56')
    all_sources = {s.stage: s.provenance() for s in (now, *studies.values())}
    mappings, coverage, rows = {}, [], []
    hashes = {stage: {} for stage in studies}
    for stage, old in studies.items():
        points, lanes_csv = matches(now, old)
        mappings[stage] = points, representatives(old, points)
        coverage.extend(lanes_csv)
    for d in DATASETS:
        evidence = now.evidence(d)
        draws, den = now.replay.boot.read(d)
        for stage, old in studies.items():
            displays, proof = compare_dataset(now, old, d, *mappings[stage], evidence, draws, den)
            rows.extend(displays)
            hashes[stage][d] = proof
        del evidence, draws, den
    tables = {'coverage': ix.u.checked_csv(DEST / 'coverage.csv', coverage, verify),
              'representatives': ix.u.checked_csv(DEST / 'representatives.csv', rows, verify)}
    require(all_sources == {s.stage: s.provenance() for s in (now, *studies.values())}, 'receipt drift')
    ix.draw.fixed(RECEIPT, dict(source=all_sources, comparisons=hashes, tables=tables,
                                implementation=ix.hashfile(Path(__file__)), native_tolerance=TOL,
                                controls=list(ix.REF), statics=list(ix.STATIC), draws=ix.draw.REPS), verify)
    print('accepted P56 P52–P55 history', verify, tables, flush=True)


if __name__ == '__main__':
    args = ArgumentParser(description=__doc__)
    args.add_argument('--verify', action='store_true')
    selected = args.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) <= 4,
            'P56 history CPU only, at most four CPU threads')
    run(selected.verify)
