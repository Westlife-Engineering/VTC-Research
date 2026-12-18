"""P17 test mechanisms tied to the signed image, answer and cutoff records."""

from dataclasses import dataclass
from itertools import product

import numpy as np

import site_accept
import site_plan as plan
import site_routes as routes
from common6 import ALL, R, csv_rows, digest, hashfile, keyset, load, require, run_dir
from contract6 import read_row, unpack
from mechanism6 import auroc_rows
from site_session import REPLY, identity, normal_membership
from stage6 import load_scores as original_scores, read_index as original_index
from statistics6 import read_calibration


BASE = 'AP192'
ARMS = routes.ARMS
COLUMNS = (BASE, *ARMS)
ARM_FIELDS = tuple(routes.inventory()['arms'])
TEST_ARM_COLUMNS = {arm: j for j, arm in enumerate(plan.SCORED)}
TRUTH = ('normal', 'micro', 'other')
RISKS = ('all', 'low', 'high')
KSDD2_ROWS = {557: 'KSDD2/test/20624.png', 958: 'KSDD2/test/20452.png'}
MASK_TOL = 1.e-10


def source(ds, name, path):
    return dict(dataset=ds, source=name, path=path.relative_to(R).as_posix(), sha256=hashfile(path))


def frozen_risk(ds, query):
    """Check P4's frozen z and membership arrays in P17 test order."""
    root = R / 'extension/conditional'
    name = f'conditional-test-{ds}'
    bank_path = root / 'risk/complete.json'
    protocol_path = root / 'protocol.json'
    folder = bank_path.parent / name
    path = folder / 'gate.json'
    cal = run_dir(f'conditional-cal-{ds}') / 'accepted.json'
    protocol, bank, receipt, signed_cal = map(load, (protocol_path, bank_path, path, cal))
    spec = protocol['spec']
    keys = keyset(query)
    risk_stamp = protocol['stamp']
    require(digest(spec) == risk_stamp == bank['stamp'] == receipt['stamp'] == signed_cal['stamp']
            and spec['inventory']['gate'] == 'post_three_1_0' and spec['inventory']['z'] == 2.
            and spec['keys'][name] == receipt['order'] == keys
            and bank['files'][name] == hashfile(path) and signed_cal['decisions'] == hashfile(bank_path)
            and signed_cal['phase'] == 'cal' and signed_cal['dataset'] == receipt['dataset'] == ds
            and receipt['phase'] == 'test'
            and protocol['frozen'] <= receipt['sealed'] <= bank['sealed'] <= signed_cal['sealed']
            and set(receipt['hashes']) == {'gate', 'z'}, 'unbound P4 test risk')
    arrays = {}
    for field, sha in receipt['hashes'].items():
        file = folder / (field + '.npy')
        require(hashfile(file) == sha, 'changed P4 risk array')
        arrays[field] = np.load(file, allow_pickle=False)
    gate, z = arrays['gate'], arrays['z']
    high = z >= 2.
    require(gate.shape == (len(query), 5) and gate.dtype == np.int16
            and z.shape == (len(query),) and z.dtype == np.float64 and np.isfinite(z).all()
            and np.array_equal(gate[:, 0], high), 'wrong P4 z or gate')
    for category in {s['category'] for s in query}:
        mask = [s['category'] == category for s in query]
        require(len(np.unique(gate[mask, 1:3], axis=0)) == 1, 'changed P4 product gate')
    return z, high, [source(ds, label, file) for label, file in (
        ('p4_protocol', protocol_path), ('p4_risk_bank', bank_path),
        ('p4_gate', path), ('p4_cal_acceptance', cal))]


def pinned_receipt(tag, original_receipts):
    path = run_dir(tag) / 'accepted.json'
    require(hashfile(path) == original_receipts[tag], f'changed P17 parent {tag}')
    return path


def checked_cuts(ds, categories, stamp, base, original_receipts):
    tag = plan.tag('cal', ds)
    folder = run_dir(tag)
    path = folder / 'cuts.json'
    test = run_dir(plan.tag('test', ds))
    test_receipt = load(test / 'accepted.json')
    signed = load(folder / 'accepted.json')
    cuts = read_calibration(path)
    sha = hashfile(path)
    require(signed['experiment'] == test_receipt['experiment'] == stamp and signed['run'] == folder.name
            and signed['phase'] == 'cal' and signed['dataset'] == ds
            and sha == signed['cuts_sha256'] == test_receipt['cuts_sha256']
            == test_receipt['parents'][str(path)] and not path.stat().st_mode & 0o222
            and cuts.digest == signed['calibration_sha256'] and cuts.dataset == ds
            and cuts.arm_ids == plan.SCORED and not cuts.missing and set(cuts.cuts) == categories,
            'unbound P17 calibration')
    prior = pinned_receipt(plan.original('cal', ds), original_receipts)
    old_file = prior.with_name('cuts.json')
    old = read_calibration(old_file)
    old_mark = load(prior)
    require(old_mark['stamp'] == base and old_mark['phase'] == 'cal'
            and hashfile(old_file) == old_mark['cuts_sha256'] and old.digest == old_mark['calibration_sha256']
            and old.dataset == ds and old.arm_ids == ALL and set(old.cuts) == categories
            and all(cuts.cuts[c][BASE] == old.cuts[c][BASE] for c in categories),
            'AP192 cutoff differs from signed original calibration')
    return cuts.cuts, [source(ds, name, file) for name, file in (
        ('site_cal_acceptance', folder / 'accepted.json'), ('site_cutoffs', path),
        ('original_cal_acceptance', prior), ('original_cutoffs', old_file))]


def expected_normal(ds, stamp, original_receipts):
    """Recover paired normal offsets from independently accepted P1 and P17 answers."""
    from response_audit import responses as p1_scores
    from response_plan import ARMS as P1_ARMS

    normal_query, matrix = site_accept.load_scores('normal', plan.OMNI, stamp)
    index = site_accept.load_index('normal', plan.OMNI, stamp)
    identities = plan.identities('normal', plan.OMNI)
    require(normal_query == [s for s, _ in identities], 'P17 normal score order')
    normal = run_dir(plan.tag('normal', plan.OMNI)) / 'accepted.json'
    p1_path = pinned_receipt(plan.NORMAL, original_receipts)
    p1 = load(p1_path)
    p1_index_file = p1_path.with_name('index.json')
    require(p1['phase'] == 'normal_loo' and p1['run'] == p1_path.parent.name
            and tuple(p1['arms']) == P1_ARMS and BASE in p1['arms']
            and hashfile(p1_index_file) == p1['index_sha256'], 'unsigned P1 score source')
    p1_index = load(p1_index_file)
    require(p1_index.keys() == index.keys(), 'P1 and P17 normal identities differ')
    anchors = {}
    values = {}
    for (source_ds, cat), refs in plan.products().items():
        if source_ds == ds:
            anchors[cat] = p1_scores(ds, cat)[:, P1_ARMS.index(BASE)]
            values[cat] = []
    for j, (sample, held) in enumerate(identities):
        if sample['source'] != ds:
            continue
        cat = sample['category']
        key = plan.reference_key(sample, held)
        receipt = p1_index[key]
        p1_row = read_row(receipt)
        row = read_row(index[key])
        expected = normal_membership(sample, plan.products()[ds, cat], held)
        control = p1_row['outputs'][BASE]
        require(identity(sample, row) and identity(sample, p1_row) and row['phase'] == 'normal'
                and row['run'] == normal.parent.name
                and row['experiment'] == stamp and p1_row['experiment'] == p1['stamp']
                and p1_row['run'] == p1['run']
                and row['held'] == p1_row['excluded'] == held == len(values[cat])
                and row['normal'] == expected and p1_row['membership'] == expected['membership']
                and p1_row['template'] == expected['template']
                and row['ancestry']['p1'] == dict(run=p1_row['run'], sha=receipt['sha'])
                and row['mapping'] == p1_row['mapping']
                and row['library'] == p1_row['library'] == p1['products'][f'{ds}/{cat}']['library']
                and row['baseline']['order'] == control['selection_order']
                and sorted(control['selection_order']) == control['selected']
                and control['s'] == control['yes'] - control['no'] == anchors[cat][held],
                'wrong signed P1 AP192 holdout')
        np.testing.assert_array_equal(routes.ap192_order(unpack(row['baseline']['ap'])),
                                      control['selection_order'])
        require(set(row['outputs']) == set(ARMS), 'incomplete P17 normal arms')
        np.testing.assert_array_equal([row['outputs'][a]['s'] for a in ARMS], matrix[j])
        values[cat].append(np.r_[control['s'], matrix[j]])
    references = {c: np.stack(rows) for c, rows in sorted(values.items())}
    require(all(len(x) == len(anchors[c]) for c, x in references.items()), 'missing P17 normal responses')
    return references, [source(ds, 'site_normal_acceptance', normal), source(ds, 'p1_acceptance', p1_path)]


def truth_labels(query):
    require(all(s['gold'] in (0, 1) and (s['gold'] or not s.get('micro')) for s in query),
            'unexpected test labels')
    return np.asarray(['micro' if s.get('micro') else 'other' if s['gold'] else 'normal' for s in query])


def normal_offsets(reference):
    return {cat: (scores[:, 1:] - scores[:, :1]).mean(axis=0) for cat, scores in reference.items()}


@dataclass(frozen=True)
class Responses:
    dataset: str
    query: tuple
    scores: np.ndarray
    categories: np.ndarray
    truth: np.ndarray
    risk_z: np.ndarray
    high: np.ndarray
    cutoffs: dict
    references: dict
    sources: tuple

    def matrices(self, category=None):
        """Return aligned score, cutoff, paired response and alarm arrays for 56 arms."""
        mask = np.ones(len(self.query), dtype=bool) if category is None else self.categories == category
        require(mask.any(), f'unknown P17 product {category}')
        query = [s for s, keep in zip(self.query, mask, strict=True) if keep]
        categories = self.categories[mask]
        score = self.scores[mask][:, [TEST_ARM_COLUMNS[a] for a in ARMS]]
        ap192 = self.scores[mask, TEST_ARM_COLUMNS[BASE]]
        cutoff = np.asarray([[self.cutoffs[c][a] for a in ARMS] for c in categories])
        ap_cutoff = np.asarray([self.cutoffs[c][BASE] for c in categories])
        offsets = normal_offsets(self.references)
        normal = np.stack([offsets[c] for c in categories])
        raw = score - ap192[:, None]
        return dict(arms=ARMS, ids=tuple(s['id'] for s in query),
                    group_ids=tuple(s['group_id'] for s in query), category=categories,
                    truth=self.truth[mask], high=self.high[mask], risk_z=self.risk_z[mask],
                    score=score, ap192_score=ap192, cutoff=cutoff, ap192_cutoff=ap_cutoff,
                    raw_delta=raw, normal_adjusted_delta=raw - normal,
                    cutoff_adjusted_delta=raw - (cutoff - ap_cutoff[:, None]),
                    alarm=score > cutoff, ap192_alarm=ap192 > ap_cutoff)


def _responses(ds, stamp):
    protocol = load(plan.LOCK)
    require(protocol['stamp'] == stamp == digest(protocol['spec']), 'wrong P17 protocol stamp')
    ancestors = protocol['spec']['parents']
    base = ancestors['base']
    parent_receipts = ancestors['receipts']['accepted']
    original_tag = plan.original('test', ds)
    old_path = pinned_receipt(original_tag, parent_receipts)
    original_query, old = original_scores(original_tag, base)
    query, matrix = site_accept.load_scores('test', ds, stamp)
    require(query == original_query and all(s['source'] == ds and s['split'] == 'test' for s in query)
            and len({s['id'] for s in query}) == len(query), 'original/P17 test identity')
    np.testing.assert_array_equal(matrix[:, :len(ALL)], old)
    categories = np.asarray([s['category'] for s in query])
    labels = truth_labels(query)
    z, high, risk_sources = frozen_risk(ds, query)
    cutoffs, cut_sources = checked_cuts(ds, set(categories), stamp, base, parent_receipts)
    references, normal_sources = expected_normal(ds, stamp, parent_receipts)
    require(set(references) == set(categories), 'missing normal response product')
    site_test = run_dir(plan.tag('test', ds)) / 'accepted.json'
    sources = [source(ds, 'site_protocol', plan.LOCK), source(ds, 'site_test_acceptance', site_test),
               source(ds, 'original_test_acceptance', old_path),
               *risk_sources, *cut_sources, *normal_sources]
    return Responses(ds, tuple(query), matrix, categories, labels, z, high, cutoffs,
                     references, tuple(sources)), base


def response_matrices(ds, stamp, category=None):
    """Read test-only responses. All 2-D arrays share the fixed ARMS column order."""
    response, _ = _responses(ds, stamp)
    return response.matrices(category)


def mask_fractions(sample, keep):
    """Use each target cell's true projected mask area, including fragmented targets."""
    ids, mass = map(np.asarray, sample['target'])
    require(ids.ndim == mass.ndim == 1 and len(ids) == len(mass) > 0
            and np.issubdtype(ids.dtype, np.integer) and len(np.unique(ids)) == len(ids)
            and np.all((0 <= ids) & (ids < routes.CELLS)) and np.isfinite(mass).all()
            and np.all(mass > 0), 'invalid micro mask')
    present = keep[:, ids]
    area = present @ mass.astype(np.float64)
    total = mass.astype(np.float64).sum()
    return area, total


MASS_FIELDS = ('baseline_ap_mass', 'ap_mass', 'removed_ap_mass', 'added_ap_mass', 'ap_cost')
PAIR_FIELDS = ('ap_abs_error', 'ap_rank_distance')
SAME_FIELDS = ('site_pairs', 'control_pairs', 'site_alarm_disagreements',
               'control_alarm_disagreements', 'ap192_match', 'ap192_alarm_disagreement')


def paired_geometry(ap, ap_rank, diag, critical, removed, kind):
    pairs = diag['placebo_pairs']
    if kind != 'placebo':
        require(not pairs and diag['placebo_ap_abs_error_sum'] is None, 'unexpected placebo pairs')
        return np.zeros((2, len(PAIR_FIELDS)), dtype=np.float64)
    np.testing.assert_array_equal([p['critical'] for p in pairs], critical)
    np.testing.assert_array_equal([p['placebo'] for p in pairs], removed)
    errors = np.column_stack((abs(ap[critical] - ap[removed]), abs(ap_rank[critical] - ap_rank[removed])))
    np.testing.assert_array_equal(errors, [[p[field] for field in PAIR_FIELDS] for p in pairs])
    require(errors[:, 0].sum() == diag['placebo_ap_abs_error_sum'], 'placebo AP residual mismatch')
    return np.stack((errors.sum(axis=0), errors.max(axis=0)))


def verify_same(outputs, original, row, values, cutoffs):
    """Require identical answers for the same set and compare independent alarms."""
    by_input = {}
    replies = original['outputs'] | outputs
    for arm, out in replies.items():
        if arm in TEST_ARM_COLUMNS and len(out['selected']) == routes.BUDGET:
            by_input.setdefault(tuple(out['selected']), set()).add(arm)
    aliases = row['same_sets']['aliases']
    require(set(aliases) == set(ARMS), 'missing same-set rows')
    counts = []
    for arm in ARMS:
        out = outputs[arm]
        selected = tuple(out['selected'])
        same = set(aliases[arm])
        found = by_input[selected] - {arm}
        require(len(same) == len(aliases[arm]) and same <= TEST_ARM_COLUMNS.keys()
                and same == (same - replies.keys()) | found
                and set(row['diagnostics'][arm]['same_set_as']) == same.intersection(ARMS),
                'same-set identity differs')
        alarm = values[TEST_ARM_COLUMNS[arm]] > cutoffs[arm]
        site_pairs = control_pairs = site_disagree = control_disagree = 0
        ap_disagree = False
        for other in same:
            same_score = values[TEST_ARM_COLUMNS[other]] == values[TEST_ARM_COLUMNS[arm]]
            same_reply = other not in replies or all(out[k] == replies[other][k] for k in REPLY)
            require(same_score and same_reply, 'identical sets returned differing answers')
            disagrees = alarm != (values[TEST_ARM_COLUMNS[other]] > cutoffs[other])
            if other in outputs:
                site_pairs += 1
                site_disagree += int(disagrees)
            else:
                control_pairs += 1
                control_disagree += int(disagrees)
            if other == BASE:
                ap_disagree = bool(disagrees)
        counts.append([site_pairs, control_pairs, site_disagree, control_disagree, BASE in same, ap_disagree])
    return np.asarray(counts, dtype=np.int32)


def trace_image(sample, values, cutoffs, receipts, stamp, base):
    """Independently rejoin one signed image and calculate geometry from its row IDs."""
    site, prior = receipts
    row, original = read_row(site), read_row(prior)
    require(identity(sample, row) and identity(sample, original) and row['held'] is None
            and row['phase'] == original['phase'] == 'test' and row['experiment'] == stamp
            and original['stamp'] == base
            and row['ancestry']['e006'] == dict(run=original['run'], sha=prior['sha'])
            and row['mapping'] == original['mapping'] and row['bank'] == original['bank']
            and row['library'] == original['library'], 'original/P17 raw trace identity')
    control = original['outputs'][BASE]
    baseline = row['baseline']
    require(control['s'] == control['yes'] - control['no'] == values[TEST_ARM_COLUMNS[BASE]]
            and control['selection_order'] == baseline['order']
            and baseline['ap'] == original['signals']['ap192'], 'AP192 raw score, order or map differs')
    outputs = row['outputs']
    diag = row['diagnostics']
    require(set(outputs) == set(diag) == set(ARMS), 'missing P17 arms')
    np.testing.assert_array_equal([outputs[a]['s'] for a in ARMS], values[len(ALL):])
    ap_input, signal = unpack(baseline['ap']), unpack(baseline['signal'])
    require(ap_input.dtype == np.float32 and signal.dtype == np.float64, 'wrong P17 geometry dtype')
    ap_order = np.argsort(-ap_input, kind='stable')
    ap_rank = np.argsort(ap_order)
    signal_top = np.argsort(-signal, kind='stable')[:routes.K[-1]]
    ap = ap_input.astype(np.float64)
    orders = np.asarray([baseline['order'], *(outputs[a]['selection_order'] for a in ARMS)])
    require(orders.shape == (len(COLUMNS), routes.BUDGET) and np.issubdtype(orders.dtype, np.integer)
            and np.all((orders >= 0) & (orders < routes.CELLS)), 'P17 selected row bounds')
    np.testing.assert_array_equal(orders[0], ap_order[:routes.BUDGET])
    keep = np.zeros((len(COLUMNS), routes.CELLS), dtype=bool)
    keep[np.arange(len(COLUMNS))[:, None], orders] = True
    require(np.all(keep.sum(axis=1) == routes.BUDGET)
            and np.all(np.diff(ap_rank[orders], axis=1) > 0), 'P17 selected order mismatch')
    np.testing.assert_array_equal(np.sort(orders, axis=1),
                                  [control['selected'], *(outputs[a]['selected'] for a in ARMS)])
    retained = np.cumsum(keep[:, signal_top], axis=1)[:, np.asarray(routes.K) - 1]
    require(int(retained[0, routes.K.index(6)]) == baseline['top6'], 'AP192 U53 evidence')
    mass = []
    pairs = []
    for j, fields in enumerate(ARM_FIELDS, 1):
        k, arm, mode = fields['k'], fields['arm'], fields['remove']
        d = diag[arm]
        removed, added = np.asarray(d['removed']), np.asarray(d['added'])
        require(removed.shape == added.shape == (k,)
                and np.issubdtype(removed.dtype, np.integer) and np.issubdtype(added.dtype, np.integer),
                'wrong P17 substitution count')
        np.testing.assert_array_equal(np.sort(removed), np.flatnonzero(keep[0] & ~keep[j]))
        np.testing.assert_array_equal(np.sort(added), np.flatnonzero(~keep[0] & keep[j]))
        np.testing.assert_array_equal(retained[j], [d['retained_signal_top'][str(p)] for p in routes.K])
        masses = [ap[orders[0]].sum(), ap[orders[j]].sum(), ap[removed].sum(),
                  ap[added].sum(), (ap[removed] - ap[added]).sum()]
        np.testing.assert_array_equal(masses, [d[f] for f in MASS_FIELDS])
        mass.append(masses)
        critical = np.asarray(diag[f'SITE_{k}_critical_ap']['removed'])
        pairs.append(paired_geometry(ap, ap_rank, d, critical, removed, mode))
    same = verify_same(outputs, original, row, values, cutoffs)
    areas = mask_fractions(sample, keep) if sample.get('micro') else None
    return np.asarray(mass), np.asarray(pairs), retained, same, areas


def trace_test(response, stamp, base):
    ds = response.dataset
    index = site_accept.load_index('test', ds, stamp)
    orig = original_index(plan.original('test', ds), base)
    require(orig.keys() == index.keys(), 'original/P17 raw index differs')
    n, a = len(response.query), len(ARMS)
    mass = np.empty((n, a, len(MASS_FIELDS)), dtype=np.float64)
    pairs = np.empty((n, a, 2, len(PAIR_FIELDS)), dtype=np.float64)
    retained = np.empty((n, a + 1, len(routes.K)), dtype=np.int16)
    same = np.empty((n, a, len(SAME_FIELDS)), dtype=np.int32)
    area = np.zeros((n, a + 1), dtype=np.float64)
    total = np.zeros(n, dtype=np.float64)
    for j, sample in enumerate(response.query):
        sid = sample['id']
        raw = index[sid], orig[sid]
        mass[j], pairs[j], retained[j], same[j], coverage = trace_image(
            sample, response.scores[j], response.cutoffs[sample['category']], raw, stamp, base)
        if coverage is not None:
            area[j], total[j] = coverage
    return dict(mass=mass, pairs=pairs, retained=retained, same=same, area=area, total=total)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else ''


def geometry_summary(fields, mass, pairs, retained, baseline):
    n = len(mass)
    pair_n = n * fields['k'] if fields['remove'] == 'placebo' else 0
    result = dict(**{f'{name}_mean': ratio(mass[:, j].sum(), n) for j, name in enumerate(MASS_FIELDS)},
                  removed_ap_per_cell=ratio(mass[:, MASS_FIELDS.index('removed_ap_mass')].sum(),
                                            n * fields['k']),
                  added_ap_per_cell=ratio(mass[:, MASS_FIELDS.index('added_ap_mass')].sum(),
                                          n * fields['k']), placebo_pairs=pair_n)
    for j, f in enumerate(PAIR_FIELDS):
        result[f'placebo_{f}_mean'] = ratio(pairs[:, 0, j].sum(), pair_n)
        result[f'placebo_{f}_max'] = float(pairs[:, 1, j].max()) if pair_n else ''
    for j, prefix in enumerate(routes.K):
        result[f'top{prefix}_retained'] = int(retained[:, j].sum())
        result[f'top{prefix}_ap192_retained'] = int(baseline[:, j].sum())
        result[f'top{prefix}_possible'] = n * prefix
    return result


def response_summary(matrices, mask, j):
    arm = matrices['alarm'][mask, j]
    ap = matrices['ap192_alarm'][mask]
    result = dict(arm_alarm=int(arm.sum()), ap192_alarm=int(ap.sum()), alarm_rate=ratio(arm.sum(), len(arm)),
                  ap192_alarm_rate=ratio(ap.sum(), len(ap)), alarm_on=int((arm & ~ap).sum()),
                  alarm_off=int((~arm & ap).sum()))
    for field in ('raw_delta', 'normal_adjusted_delta', 'cutoff_adjusted_delta'):
        values = matrices[field][mask, j]
        result[f'{field}_mean'] = ratio(values.sum(), len(values))
        result[f'{field}_median'] = float(np.median(values)) if len(values) else ''
        result[f'{field}_positive'] = int((values > 0).sum())
        result[f'{field}_negative'] = int((values < 0).sum())
    return result


def same_summary(same):
    site, control, site_disagree, control_disagree, ap_same, ap_disagree = same.T
    return dict(same_set_images=int(((site + control) > 0).sum()),
                same_site_images=int((site > 0).sum()), same_control_images=int((control > 0).sum()),
                same_site_pairs=int(site.sum()), same_control_pairs=int(control.sum()),
                same_set_alarm_disagreement_images=int(((site_disagree + control_disagree) > 0).sum()),
                same_site_alarm_disagreement_pairs=int(site_disagree.sum()),
                same_control_alarm_disagreement_pairs=int(control_disagree.sum()),
                same_ap192_images=int(ap_same.sum()), same_ap192_alarm_disagreement=int(ap_disagree.sum()))


def coverage_summary(areas, reference, total, alarm, ap_alarm):
    require(np.all(total > 0), 'micro image is missing target coverage')
    n = len(areas)
    fraction, prior_fraction = areas / total, reference / total
    change = fraction - prior_fraction
    more, less = change > MASK_TOL, change < -MASK_TOL
    rescued, lost = alarm & ~ap_alarm, ~alarm & ap_alarm
    result = dict(total_mask_area=float(total.sum()), ap192_retained_area=float(reference.sum()),
                  retained_area=float(areas.sum()), mean_ap192_mask_fraction=ratio(prior_fraction.sum(), n),
                  mean_mask_fraction=ratio(fraction.sum(), n), mean_mask_fraction_delta=ratio(change.sum(), n),
                  no_coverage_ap192=int((reference == 0).sum()), no_coverage=int((areas == 0).sum()),
                  mask_coverage_on=int(((reference == 0) & (areas > 0)).sum()),
                  mask_coverage_off=int(((reference > 0) & (areas == 0)).sum()),
                  mask_fraction_gained=int(more.sum()), mask_fraction_lost=int(less.sum()),
                  mask_fraction_equal=int((~(more | less)).sum()), ap192_detected=int(ap_alarm.sum()),
                  detected=int(alarm.sum()), rescued=int(rescued.sum()), lost=int(lost.sum()))
    for label, events in (('rescued', rescued), ('lost', lost)):
        for name, subset in (('more', more), ('less', less), ('same', ~(more | less))):
            result[f'{label}_with_{name}_mask'] = int((events & subset).sum())
    return result


def aggregate(response, matrix, trace):
    """Summarize each arm by product, P4 risk and test truth, including empty blocks."""
    tables = {name: [] for name in ('site_geometry', 'site_response', 'site_same_set', 'site_micro_coverage')}
    n = len(response.query)
    for category, risk, truth in product((*sorted(response.cutoffs), 'ALL'), RISKS, ('all', *TRUTH)):
        mask = np.ones(n, dtype=bool)
        if category != 'ALL':
            mask &= response.categories == category
        if risk != 'all':
            mask &= (response.high == (risk == 'high'))
        if truth != 'all':
            mask &= response.truth == truth
        ids = np.flatnonzero(mask)
        spec = dict(dataset=response.dataset, category=category, risk=risk, truth=truth, images=len(ids))
        for j, arm in enumerate(ARM_FIELDS):
            row = dict(**spec, **arm)
            tables['site_geometry'].append(dict(**row, **geometry_summary(
                arm, trace['mass'][ids, j], trace['pairs'][ids, j],
                trace['retained'][ids, j + 1], trace['retained'][ids, 0])))
            tables['site_response'].append(dict(**row, **response_summary(matrix, mask, j)))
            tables['site_same_set'].append(dict(**row, **same_summary(trace['same'][ids, j])))
            if truth == 'micro':
                tables['site_micro_coverage'].append(dict(**row, **coverage_summary(
                    trace['area'][ids, j + 1], trace['area'][ids, 0], trace['total'][ids],
                    matrix['alarm'][ids, j], matrix['ap192_alarm'][ids])))
    return tables


def reference_summary(response):
    offsets = normal_offsets(response.references)
    return [dict(dataset=response.dataset, category=cat, **arm, images=len(x),
                 mean_ap192_score=float(x[:, 0].mean()), mean_score=float(x[:, j + 1].mean()),
                 mean_paired_delta=float(offsets[cat][j]),
                 paired_delta_std=float((x[:, j + 1] - x[:, 0]).std()))
            for cat, x in sorted(response.references.items()) for j, arm in enumerate(ARM_FIELDS)]


def verify_ksdd2_witness(query, ap192, z, prior_rows, masks, expected=KSDD2_ROWS):
    """Rebuild the midrank half and verify the two reviewed P15e rows by identity."""
    require(len(prior_rows) == len(query) and masks.shape == (5, len(query)) and masks.dtype == np.bool_
            and {row['category'] for row in query} == {'surface'}, 'wrong KSDD2 witness population')
    truth = truth_labels(query)
    high = z >= 2.
    require(np.all(masks == high), 'P15e realized risk mask differs from P4')
    order = keyset(query)
    raw = np.sort(ap192[truth == 'other'])
    lower = np.searchsorted(raw, ap192, side='left')
    upper = np.searchsorted(raw, ap192, side='right')
    upper_half = (lower + upper) // len(raw) == 1
    selected = (truth == 'other') & upper_half
    ids = np.flatnonzero(selected & ~high).tolist()
    require(ids == list(expected), 'different low-risk witnesses in upper half')
    for j, row in enumerate(prior_rows):
        sample = query[j]
        require(row['dataset'] == sample['source'] == 'KSDD2'
                and row['category'] == sample['category'] == 'surface'
                and int(row['row']) == j and row['keyset'] == order and row['truth'] == truth[j]
                and int(row['high']) == int(high[j]) and float(row['ap192']) == ap192[j],
                'P15e row differs from frozen KSDD2 image')
        if truth[j] == 'other':
            require(int(row['bin_2']) == int(upper_half[j])
                    and float(row['midrank']) == (lower[j] + upper[j] + 1) / 2.,
                    'P15e non-micro AP192-rank stratum differs')
    witnesses = []
    for j in ids:
        sample, row = query[j], prior_rows[j]
        require(sample['id'] == expected[j], 'KSDD2 witness ID changed')
        witnesses.append(dict(dataset='KSDD2', category='surface', row=j, image_id=sample['id'],
                              group_id=sample['group_id'], image_sha256=sample['sha256'],
                              order_sha256=order, truth=truth[j].item(), high=int(high[j]), risk_z=float(z[j]),
                              ap192_score=float(ap192[j]), p15e_bin_2=int(row['bin_2']),
                              p15e_midrank=float(row['midrank']), upper_half_other_images=int(selected.sum()),
                              upper_half_other_low_risk=len(ids)))
    return witnesses


def ksdd2_witness(response, matrix):
    folder = run_dir('rank-match-KSDD2')
    path = folder / 'accepted.json'
    receipt = load(path)
    references = csv_rows(plan.DIR.parent / 'rank_match/results/receipts.csv')
    records = [r for r in references if r['dataset'] == 'KSDD2']
    protocol_path = R / 'extension/rank_match/protocol.json'
    protocol = load(protocol_path)
    require(len(records) == 1 and records[0]['evidence'] == hashfile(path)
            and records[0]['stamp'] == receipt['scope']['stamp'] == protocol['stamp'] == digest(protocol['spec'])
            and records[0]['run'] == receipt['run'] == folder.name and receipt['scope']['dataset'] == 'KSDD2'
            and records[0]['files'] == str(len(receipt['files'])), 'unbound P15e KSDD2 acceptance')
    rows_file, mask_file = folder / 'rows.csv', folder / 'masks-surface.npy'
    rows_sig, mask_sig = (receipt['files'][p.name] for p in (rows_file, mask_file))
    require(hashfile(rows_file) == rows_sig['sha256'] and rows_file.stat().st_size == rows_sig['bytes']
            and rows_sig['rows'] == len(response.query) and hashfile(mask_file) == mask_sig['sha256'],
            'changed P15e witness evidence')
    masks = np.load(mask_file, mmap_mode='r', allow_pickle=False)
    require(str(masks.dtype) == mask_sig['dtype'] and list(masks.shape) == mask_sig['shape']
            == [5, 4096, len(response.query)], 'wrong P15e mask layout')
    witnesses = verify_ksdd2_witness(response.query, matrix['ap192_score'], response.risk_z,
                                     csv_rows(rows_file), masks[:, 0])
    require(all(r['upper_half_other_images'] == 53 for r in witnesses), 'P15e witness stratum size differs')
    return witnesses, [source('KSDD2', label, file) for label, file in (
        ('p15e_protocol', protocol_path), ('p15e_acceptance', path),
        ('p15e_product_rows', rows_file), ('p15e_assignment_masks', mask_file))]


def rank_metrics(values, gold):
    """Return threshold-block AP and midrank AUROC per score column."""
    require(gold.any() and (~gold).any(), 'empty AP or AUROC denominator')
    ap = []
    for scores in values.T:
        order = np.argsort(-scores, kind='stable')
        sorted_scores = scores[order]
        ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
        hits = np.cumsum(gold[order])[ends]
        positives = np.diff(np.r_[0, hits])
        ap.append(np.dot(positives, hits / (ends + 1)) / hits[-1])
    return np.asarray(ap), auroc_rows(values.T, gold)


def deletion_influence(matrix, witnesses):
    """Re-evaluate raw ranking after omitting the prespecified, historically reviewed rows."""

    truth = matrix['truth']
    keys = matrix['ids']
    values = np.column_stack((matrix['ap192_score'], matrix['score']))
    flags = np.column_stack((matrix['ap192_alarm'], matrix['alarm']))
    positions = tuple(r['row'] for r in witnesses)
    require(len(positions) == len(set(positions)) == 2
            and all(keys[r['row']] == r['image_id'] and truth[r['row']] == 'other' for r in witnesses),
            'incorrect KSDD2 deletion input')
    rows = []
    columns = (dict(arm=BASE, k=0, remove='', add=''), *ARM_FIELDS)
    for omitted in ((), positions[:1], positions[1:], positions):
        keep = np.ones(len(truth), dtype=bool)
        keep[list(omitted)] = False
        gold = truth[keep] != 'normal'
        a, u = rank_metrics(values[keep], gold)
        alarms = flags[keep]
        if not omitted:
            full_ap, full_auroc = a, u
        for j, fields in enumerate(columns):
            rows.append(dict(dataset='KSDD2', category='surface', **fields,
                             omitted_rows='+'.join(map(str, omitted)), omitted_ids='+'.join(keys[i] for i in omitted),
                             images=len(gold), positives=int(gold.sum()), negatives=int((~gold).sum()),
                             tp=int(alarms[gold, j].sum()), fp=int(alarms[~gold, j].sum()),
                             ap=float(a[j]), auroc=float(u[j]), ap_delta_from_full=float(a[j] - full_ap[j]),
                             auroc_delta_from_full=float(u[j] - full_auroc[j]),
                             ap_delta_vs_ap192=float(a[j] - a[0]), auroc_delta_vs_ap192=float(u[j] - u[0])))
    return rows


def tables(ds, stamp):
    """Return scalar mechanism tables for one accepted P17 test dataset."""
    response, base = _responses(ds, stamp)
    matrix = response.matrices()
    trace = trace_test(response, stamp, base)
    result = aggregate(response, matrix, trace)
    result['site_normal_reference'] = reference_summary(response)
    result['site_mechanism_sources'] = list(response.sources)
    if ds == 'KSDD2':
        witness, extra = ksdd2_witness(response, matrix)
        result['site_ksdd2_witness'] = witness
        result['site_ksdd2_influence'] = deletion_influence(matrix, witness)
        result['site_mechanism_sources'].extend(extra)
    return result
