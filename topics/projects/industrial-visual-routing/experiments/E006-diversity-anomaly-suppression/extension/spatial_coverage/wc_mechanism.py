"""Read accepted P19 image receipts and aggregate paired CPU diagnostics."""

import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from extension.spatial_coverage import wc_accept, wc_plan as plan, wc_routes
from extension.challengers import confirm
from challenger_plan import ARMS as P5_ARMS, SCORED as P5_SCORED, tag as p5_tag
from common6 import ALL, DS, R, digest, require, run_dir, verify_entry
from contract6 import read_row, unpack
from response_audit import response_path, responses as p1_scores
from response_plan import ARMS as P1_ARMS
import site_accept
from site_mechanism import mask_fractions, pinned_receipt
from site_session import REPLY, identity, normal_membership
from stage6 import load_scores as original_scores, read_index as original_index
from statistics6 import read_calibration


AP = 'AP192'
PLAIN = 'FL_plain'
ARMS = wc_routes.ARMS
REFERENCES = (AP, 'WC01', 'WC05', PLAIN)
ENDPOINTS = (*ARMS, AP, PLAIN)
REF_COLS = [ENDPOINTS.index(arm) for arm in REFERENCES]
CELLS = 576
BUDGET = 192
PREFIX = (32, 64, 192)
STRATA = ('all', 'normal', 'defect', 'micro', 'other')
SCOPES = ('all', 'same', 'different')
MASK_TOL = 1.e-10

DIAG_COUNTS = ('zero_steps', 'zero_gain', 'positive_C', 'clamped', 'dominant')
DIAG_NUMBERS = ('coverage', 'min_coverage', 'gain_sum', 'anomaly_sum',
                'anomaly_contribution', 'penalty', 'candidates')
DIAG_FLAGS = ('signal_fallback', 'fallback')
DIAG_VECTORS = {'weighted': PREFIX, 'gain_steps': (1, *PREFIX), 'top6': PREFIX}
GEOMETRY = ('ap_mass', *(f'top6_{i}' for i in PREFIX), 'top96')
ADJUSTED = ('normal_adjusted_delta_mean', 'cutoff_adjusted_delta_mean')
ALARMS = ('arm_alarms', 'reference_alarms', 'alarm_on_images', 'alarm_off_images',
          'coverage_gain_alarm_on_images', 'coverage_loss_alarm_off_images')


def _source(ds, name, path):
    return dict(dataset=ds, source=name, path=path.relative_to(R).as_posix(),
                sha256=plan.file_hash(path))


def _read_coverage_row(receipt, folder):
    """Hash the bytes that are decoded, keeping only one P19 receipt resident."""
    path = Path(receipt['path'])
    require(path.resolve() == path and path.is_relative_to(folder / 'jobs'),
            'wrong P19 raw receipt location')
    raw = path.read_bytes()
    require(len(raw) == receipt['nbytes'] and hashlib.sha256(raw).hexdigest() == receipt['sha'],
            'P19 raw receipt digest')
    row = json.loads(gzip.decompress(raw))
    require(row['id'] == receipt['id'] and row['fingerprint'] == receipt['fingerprint'],
            'P19 raw receipt key')
    gram = row.pop('gram')
    require(set(gram) == {'format', 'sha256', 'data'} and gram['format'] == plan.GRAM_FORMAT,
            'P19 raw Gram receipt format')
    return row


def _bound_row(row, sample, phase, held, folder, stamp):
    require(identity(sample, row) and row['held'] == held and row['phase'] == phase
            and row['run'] == folder.name and row['experiment'] == stamp,
            f"wrong {phase} receipt identity for {sample['id']}")


@dataclass(frozen=True)
class ParentImage:
    ap: np.ndarray
    signal: np.ndarray
    ap_output: dict
    plain_output: dict


class SignedPhase:
    """Resolve small signed manifests and join each source record in signed row order."""

    def __init__(self, ds, phase, stamp):
        self.ds, self.phase, self.stamp = ds, phase, stamp
        self.cohort = plan.OMNI if phase == 'normal' else ds
        self.folder = run_dir(plan.tag(phase, self.cohort))
        self.index = wc_accept.load_index(phase, self.cohort, stamp)
        query, self.scores = wc_accept.load_scores(phase, self.cohort, stamp)
        self.identities = plan.identities(phase, self.cohort)
        record = plan.read(self.folder / 'accepted.json')
        require(record['parents'] == plan.gates(phase, self.cohort, stamp),
                'P19 acceptance gates changed')
        paths = [('p19_protocol', plan.LOCK), (f'p19_{phase}_acceptance', self.folder / 'accepted.json')]

        parents = plan.read(plan.LOCK)['spec']['parents']
        self.site_stamp, self.p5_stamp = parents['p17'], parents['p5']
        self.site_folder = run_dir(plan.site_plan.tag(phase, self.cohort))
        self.p5_folder = run_dir(p5_tag(phase, self.cohort))
        self.site_index = site_accept.load_index(phase, self.cohort, self.site_stamp)
        self.p5_index = confirm.index(phase, self.cohort, self.p5_stamp)
        p5_query, p5_values = confirm.scores(phase, self.cohort, self.p5_stamp)
        self.plain_scores = p5_values[:, (P5_ARMS if phase == 'normal' else P5_SCORED).index(PLAIN)]
        require(query == p5_query == [sample for sample, _ in self.identities], 'P19/P5 score row mismatch')
        paths.extend((f'{study}_{phase}_acceptance', folder / 'accepted.json')
                     for study, folder in (('p17', self.site_folder), ('p5', self.p5_folder)))

        dependencies = plan.read(plan.site_plan.LOCK)['spec']['parents']
        self.base = dependencies['base']
        receipts = dependencies['receipts']['accepted']
        categories = {s['category'] for s in query if s['source'] == ds}
        if phase == 'normal':
            path = pinned_receipt(plan.site_plan.NORMAL, receipts)
            self.original = plan.read(path)
            index_path = path.with_name('index.json')
            require(self.original['run'] == path.parent.name and self.original['phase'] == 'normal_loo'
                    and tuple(self.original['arms']) == P1_ARMS
                    and plan.file_hash(index_path) == self.original['index_sha256'], 'unbound P1 normal index')
            self.ap_index = plan.read(index_path)
            require(self.ap_index.keys() == self.index.keys(), 'P19/P1 holdout row mismatch')
            self.ap_scores = {cat: p1_scores(ds, cat)[:, P1_ARMS.index(AP)] for cat in categories}
            self.cutoffs = {}
            paths.append(('p1_acceptance', path))
            paths.extend((f'p1_scores_{cat}', response_path(ds, cat)) for cat in sorted(categories))
        else:
            tag = plan.site_plan.original('test', ds)
            path = pinned_receipt(tag, receipts)
            original_query, original = original_scores(tag, self.base)
            require(query == original_query and np.array_equal(self.scores[:, :len(ALL)], original),
                    'P19/E006 inherited test score mismatch')
            self.ap_index = original_index(tag, self.base)
            self.ap_scores = original[:, ALL.index(AP)]
            self.cutoffs, cut_paths = _cutoffs(ds, categories, stamp, self.p5_stamp, receipts, record)
            paths.extend([('e006_test_acceptance', path), *cut_paths])
        self.sources = [_source(ds, name, path) for name, path in paths]

    def _controls(self, row, sample, held, key, index):
        site_rec, p5_rec, ap_rec = (items[key] for items in
                                  (self.site_index, self.p5_index, self.ap_index))
        site, p5, raw_ap = (read_row(receipt) for receipt in (site_rec, p5_rec, ap_rec))
        _bound_row(site, sample, self.phase, held, self.site_folder, self.site_stamp)
        _bound_row(p5, sample, self.phase, held, self.p5_folder, self.p5_stamp)
        require(identity(sample, raw_ap) and row['mapping'] == site['mapping']
                == p5['mapping'] == raw_ap['mapping'] and row['library'] == site['library']
                == p5['library'] == raw_ap['library'] and row['bank'] == site['bank']
                and p5['parent_row'] == ap_rec['sha'] and p5['parent_run'] == raw_ap['run'],
                'P19 readouts do not share their signed source input')
        if held is None:
            require(raw_ap['stamp'] == self.base and raw_ap['bank'] == row['bank']
                    and row['normal'] is None and site['normal'] is None, 'wrong E006 test anchor')
            ap_score = self.ap_scores[index]
            origin = 'e006'
        else:
            expected = normal_membership(sample, plan.site_plan.products()[self.ds, sample['category']], held)
            require(row['normal'] == site['normal'] == expected and raw_ap['excluded'] == held
                    and raw_ap['membership'] == expected['membership'] and raw_ap['template'] == expected['template']
                    and raw_ap['run'] == self.original['run'] and raw_ap['experiment'] == self.original['stamp']
                    and raw_ap['library'] == self.original['products'][f"{self.ds}/{sample['category']}"]['library'],
                    'wrong P1 leave-one anchor')
            ap_score = self.ap_scores[sample['category']][held]
            origin = 'p1'
        require(site['ancestry'][origin] == dict(run=raw_ap['run'], sha=ap_rec['sha']),
                'P17 AP192 anchor receipt changed')
        geometry = site['baseline']
        ap_out = raw_ap['outputs'][AP]
        plain = p5['outputs'][PLAIN]
        require(ap_out['s'] == ap_score and plain['s'] == self.plain_scores[index]
                and geometry['order'] == ap_out['selection_order']
                and (held is not None or geometry['ap'] == raw_ap['signals']['ap192']),
                'AP192 or P5 FL_plain evidence differs from its signed score or order')
        want = dict(p17=dict(run=site['run'], key=key, sha256=site_rec['sha']),
                    p5=dict(run=p5['run'], key=key, sha256=p5_rec['sha']),
                    ap_sha256=digest(geometry['ap']), signal_sha256=digest(geometry['signal']),
                    ap_order_sha256=digest(geometry['order']), ap_top6=geometry['top6'])
        require(row['bindings'] == want, 'P19 readout and geometry bindings changed')
        ap, signal = unpack(geometry['ap']), unpack(geometry['signal'])
        site_top6 = np.argsort(-signal, kind='stable')[:6]
        require(np.isin(site_top6, ap_out['selected']).sum() == geometry['top6'],
                'P17 AP192 top-six binding changed')
        return ParentImage(ap, signal, ap_out, plain)

    def observations(self):
        """Yield small numeric measurements, releasing the raw image before advancing."""
        start = 0 if self.phase == 'normal' else len(ALL)
        for i, (sample, held) in enumerate(self.identities):
            if sample['source'] != self.ds:
                continue
            key = plan.reference_key(sample, held)
            row = _read_coverage_row(self.index[key], self.folder)
            _bound_row(row, sample, self.phase, held, self.folder, self.stamp)
            parents = self._controls(row, sample, held, key, i)
            cutoffs = self.cutoffs.get(sample['category'])
            yield sample, _observe(row, sample, parents, self.scores[i, start:], cutoffs)


def _cutoffs(ds, categories, stamp, p5_stamp, receipts, test_record):
    def calibration(folder, record, arms):
        path = folder / 'cuts.json'
        cuts = read_calibration(path)
        require(not path.stat().st_mode & 0o222 and plan.file_hash(path) == record['cuts_sha256']
                and cuts.digest == record['calibration_sha256'] and cuts.dataset == ds
                and cuts.arm_ids == arms and cuts.cuts.keys() == categories and not cuts.missing,
                'unbound test cutoffs')
        return path, cuts

    folder = run_dir(plan.tag('cal', ds))
    p19 = plan.read(folder / 'accepted.json')
    path, cuts = calibration(folder, p19, plan.columns('cal'))
    require(p19['experiment'] == stamp and p19['run'] == folder.name and p19['phase'] == 'cal'
            and test_record['parents'][str(path)] == p19['cuts_sha256'], 'unbound P19 test cutoffs')
    p5_folder, p5_receipt, _, _ = confirm.accepted('cal', ds, p5_stamp)
    p5_path, p5_cuts = calibration(p5_folder, p5_receipt, P5_SCORED)
    p5_test = plan.read(run_dir(p5_tag('test', ds)) / 'accepted.json')
    require(p5_test['calibration_sha256'] == p5_cuts.digest, 'unbound P5 test cutoffs')
    original = pinned_receipt(plan.site_plan.original('cal', ds), receipts)
    old_path, old_cuts = calibration(original.parent, plan.read(original), ALL)
    require(all(cuts.cuts[c][AP] == p5_cuts.cuts[c][AP] == old_cuts.cuts[c][AP] for c in categories),
            'P19 AP192 cutoff differs from signed E006')
    by_product = {c: np.asarray([cuts.cuts[c][arm] for arm in (*ARMS, AP)] + [p5_cuts.cuts[c][PLAIN]])
                  for c in sorted(categories)}
    require(all(np.isfinite(x).all() for x in by_product.values()), 'nonfinite P19 comparison cutoff')
    return by_product, [('p19_cal_acceptance', folder / 'accepted.json'), ('p19_cutoffs', path),
                        ('p5_cal_acceptance', p5_folder / 'accepted.json'), ('p5_cutoffs', p5_path),
                        ('e006_cal_acceptance', original), ('e006_cutoffs', old_path)]


@dataclass(frozen=True)
class Observation:
    diagnostics: dict
    selection: dict
    response: dict
    same: np.ndarray


def _diag_arrays(diags, top, overlap_ap, signal_fallback):
    keys = {*DIAG_COUNTS, *DIAG_NUMBERS, *DIAG_FLAGS, *DIAG_VECTORS, 'top96', 'ap_selected'}
    require(all(d.keys() == keys for d in diags), 'P19 diagnostic fields')
    require(all(d['signal_fallback'] is signal_fallback and type(d['fallback']) is bool
                and all(type(d[k]) is int and 0 <= d[k] <= BUDGET for k in DIAG_COUNTS)
                and type(d['candidates']) is int and d['candidates'] >= 0
                and all(len(d[k]) == len(steps) for k, steps in DIAG_VECTORS.items())
                for d in diags), 'invalid P19 count, flag or prefix')
    metrics = {name + '_mean': np.asarray([d[name] for d in diags], dtype=float)
               for name in (*DIAG_COUNTS, *DIAG_NUMBERS, 'top96', 'ap_selected')}
    for name, steps in DIAG_VECTORS.items():
        metrics.update({f'{name}_{step}_mean': np.asarray([d[name][j] for d in diags], dtype=float)
                        for j, step in enumerate(steps)})
    require(all(np.isfinite(v).all() and (v >= 0).all() for v in metrics.values())
            and all(np.array_equal(metrics[f'top6_{step}_mean'], values[:len(ARMS)])
                    for step, values in zip(PREFIX, top[:-1], strict=True))
            and np.array_equal(metrics['top96_mean'], top[-1][:len(ARMS)])
            and np.array_equal(metrics['ap_selected_mean'], overlap_ap)
            and np.allclose(metrics['gain_sum_mean'] / CELLS, metrics['weighted_192_mean'], atol=1.e-12, rtol=0)
            and (metrics['min_coverage_mean'] <= metrics['coverage_mean'] + 1.e-12).all(),
            'P19 diagnostic/geometry mismatch')
    metrics.update({name + '_images': metrics[name + '_mean'] > 0 for name in (*DIAG_COUNTS, 'penalty')})
    metrics.update({name + '_images': np.asarray([d[name] for d in diags]) for name in DIAG_FLAGS})
    return metrics


def _check_same(row, outputs, same):
    aliases = row['same_sets']['aliases']
    require(aliases.keys() == set(ARMS), 'P19 same-set receipt inventory')
    plain = outputs[-1]
    plain_aliases = [arm for arm, yes in zip(ARMS, same[:, -1], strict=True) if yes]
    require(row['p5_plain'] == dict(selection_order_sha256=digest(plain['selection_order']),
                                    archived_output_sha256=digest(plain), same_inputs=plain_aliases),
            'P19 P5 same-set receipt mismatch')
    for i, arm in enumerate(ARMS):
        names = aliases[arm]
        reported = set(names)
        wanted = {a for a, yes in zip(REFERENCES, same[i], strict=True) if yes and a != arm}
        require(len(reported) == len(names) and reported.intersection(REFERENCES) == wanted,
                f'P19 same-set reference disagreement for {arm}')
        for j, yes in enumerate(same[i]):
            if yes:
                reference = outputs[REF_COLS[j]]
                require(all(outputs[i][key] == reference[key] for key in REPLY),
                        f'different P19 readout on identical 192 rows for {arm} / {REFERENCES[j]}')


def _observe(row, sample, controls, signed, cuts):
    outputs, diagnostics = row['outputs'], row['diagnostics']
    require(set(outputs) == set(diagnostics) == set(row['forward_order']) == set(ARMS)
            and tuple(row['forward_order']) == ARMS, 'P19 endpoint order changed')
    replies = [*(outputs[arm] for arm in ARMS), controls.ap_output, controls.plain_output]
    for out in replies:
        verify_entry(out, BUDGET)
    scores = np.asarray([o['s'] for o in replies])
    require(np.array_equal(scores[:len(ARMS)], signed), 'P19 raw and signed scores differ')

    _, _, signal_order, ap_order, signal_fallback = wc_routes.features(controls.ap, controls.signal)
    orders = np.asarray([o['selection_order'] for o in replies])
    require(np.array_equal(orders[-2], ap_order[:BUDGET]), 'incorrect AP192 stable top 192')
    positions = np.zeros((len(ENDPOINTS), CELLS), dtype=np.int16)
    positions[np.arange(len(ENDPOINTS))[:, None], orders] = np.arange(1, BUDGET + 1)
    keep = positions > 0
    top = [((positions[:, signal_order[:6]] > 0) & (positions[:, signal_order[:6]] <= n)).sum(axis=1)
           for n in PREFIX]
    top.append(keep[:, signal_order[:96]].sum(axis=1))
    overlap = np.count_nonzero(keep[:len(ARMS), None, :] & keep[REF_COLS][None, :, :], axis=-1)
    same = overlap == BUDGET
    _check_same(row, replies, same)
    diag = _diag_arrays([diagnostics[a] for a in ARMS], top, overlap[:, 0], signal_fallback)

    diff = orders[:len(ARMS), None, :] != orders[REF_COLS][None, :, :]
    order_equal = ~diff.any(axis=2)
    changed_step = np.where(order_equal, 0, diff.argmax(axis=2) + 1)
    selection = dict(same_set_images=same, same_order_images=order_equal, replaced_rows_mean=BUDGET - overlap,
                     first_different_step_mean=changed_step)
    for field, values in zip(GEOMETRY, (controls.ap[orders].sum(axis=1, dtype=np.float64), *top), strict=True):
        arm = values[:len(ARMS), None]
        ref = values[REF_COLS][None, :]
        selection.update({f'{field}_mean': np.broadcast_to(arm, same.shape),
                          f'reference_{field}_mean': np.broadcast_to(ref, same.shape),
                          f'{field}_delta_mean': arm - ref})

    def pair(values):
        return values[:len(ARMS), None], values[REF_COLS][None, :]

    micro = bool(sample.get('micro'))
    coverage_delta = np.zeros(same.shape)
    if micro:
        area, total = mask_fractions(sample, keep)
        covered, ref_covered = pair(area / total)
        coverage_delta = covered - ref_covered
        selection.update(micro_images=np.ones(same.shape, dtype=np.int16),
                         micro_coverage_mean=np.broadcast_to(covered, same.shape),
                         reference_micro_coverage_mean=np.broadcast_to(ref_covered, same.shape),
                         micro_coverage_delta_mean=coverage_delta,
                         micro_coverage_gained_images=coverage_delta > MASK_TOL,
                         micro_coverage_lost_images=coverage_delta < -MASK_TOL,
                         micro_zero_to_nonzero_images=(covered > 0) & (ref_covered == 0),
                         micro_nonzero_to_zero_images=(covered == 0) & (ref_covered > 0))

    arm_score, ref_score = pair(scores)
    delta = arm_score - ref_score
    response = dict(images=np.ones(same.shape, dtype=np.int16),
                    arm_score_mean=np.broadcast_to(arm_score, same.shape),
                    reference_score_mean=np.broadcast_to(ref_score, same.shape),
                    score_delta_mean=delta, score_increased_images=delta > 0,
                    score_decreased_images=delta < 0,
                    text_changed_images=np.asarray([[o['raw'] != replies[j]['raw'] for j in REF_COLS]
                                                    for o in replies[:len(ARMS)]]),
                    first_token_changed_images=np.asarray(
                        [[o['first_id'] != replies[j]['first_id'] for j in REF_COLS] for o in replies[:len(ARMS)]]),
                    token_sequence_changed_images=np.asarray(
                        [[o['generated_ids'] != replies[j]['generated_ids'] for j in REF_COLS]
                         for o in replies[:len(ARMS)]]))
    if cuts is not None:
        arm_cut, ref_cut = pair(cuts)
        alarms, ref_alarms = pair(scores > cuts)
        on = alarms & ~ref_alarms
        off = ~alarms & ref_alarms
        response.update(cutoff_adjusted_delta_mean=delta - (arm_cut - ref_cut),
                        arm_alarms=np.broadcast_to(alarms, same.shape),
                        reference_alarms=np.broadcast_to(ref_alarms, same.shape),
                        alarm_on_images=on, alarm_off_images=off)
        if micro:
            response.update(coverage_gain_alarm_on_images=on & (coverage_delta > MASK_TOL),
                            coverage_loss_alarm_off_images=off & (coverage_delta < -MASK_TOL))
    return Observation(diag, selection, response, same)


class Totals:
    """Accumulate small fixed-shape sums for one product/phase/stratum."""

    def __init__(self):
        self.images = 0
        self.diagnostics = {}
        self.selection = {}
        self.response = {scope: {} for scope in SCOPES}

    @staticmethod
    def _add(target, fields, mask=True):
        for name, values in fields.items():
            contribution = values * mask
            if name in target:
                target[name] += contribution
            else:
                target[name] = contribution.astype(np.float64)

    def add(self, observed, normal_shift):
        self.images += 1
        self._add(self.diagnostics, observed.diagnostics)
        self._add(self.selection, observed.selection)
        response = dict(observed.response)
        if normal_shift is not None:
            response['normal_adjusted_delta_mean'] = response['score_delta_mean'] - normal_shift
        for scope, mask in zip(SCOPES, (True, observed.same, ~observed.same), strict=True):
            self._add(self.response[scope], response, mask)

    def normal_shift(self):
        return self.response['all']['score_delta_mean'] / self.images


def _summarize(numbers, i, images, **denominators):
    fields = {}
    for name, values in numbers.items():
        if name.endswith('_mean'):
            n = denominators.get(name, images)
            fields[name] = float(values[i] / n) if n else None
        else:
            fields[name] = int(values[i])
    return fields


def _groups(phase, sample):
    gold = sample['gold']
    micro = sample.get('micro', False if not gold else None)
    cat = sample['category']
    require(gold in (0, 1) and micro in (0, 1) and (not micro or gold)
            and (phase == 'test' or not gold) and cat != 'ALL', 'invalid P19 analysis sample')
    strata = ('all',) if phase == 'normal' else (
        ('all', 'defect', 'micro' if micro else 'other') if gold else ('all', 'normal'))
    return [(phase, category, stratum) for category in ('ALL', cat) for stratum in strata]


def _publish(ds, grouped, sources):
    result = dict(wc_diagnostics=[], wc_selection=[], wc_response=[], wc_mechanism_sources=sources)
    for (phase, cat, stratum), totals in sorted(
            grouped.items(), key=lambda item: (item[0][:2], STRATA.index(item[0][2]))):
        group = dict(dataset=ds, category=cat, phase=phase, stratum=stratum)
        defaults = {field: None for field in (*ADJUSTED, *ALARMS)}
        micro_counts = totals.selection.get('micro_images')
        for j, arm in enumerate(ARMS):
            row = _summarize(totals.diagnostics, j, totals.images)
            result['wc_diagnostics'].append(dict(group, arm=arm, images=totals.images, **row))
            for k, reference in enumerate(REFERENCES):
                loc = j, k
                same_order = int(totals.selection['same_order_images'][loc])
                micro_images = 0 if micro_counts is None else int(micro_counts[loc])
                denominators = {field: micro_images for field in (
                    'micro_coverage_mean', 'reference_micro_coverage_mean', 'micro_coverage_delta_mean')}
                denominators['first_different_step_mean'] = totals.images - same_order
                row = dict(micro_images=0, micro_coverage_mean=None, reference_micro_coverage_mean=None,
                           micro_coverage_delta_mean=None, micro_coverage_gained_images=0,
                           micro_coverage_lost_images=0, micro_zero_to_nonzero_images=0,
                           micro_nonzero_to_zero_images=0)
                row.update(_summarize(totals.selection, loc, totals.images, **denominators))
                result['wc_selection'].append(
                    dict(group, arm=arm, reference=reference, images=totals.images, **row))
                for scope in SCOPES:
                    response = totals.response[scope]
                    n = int(response['images'][loc])
                    if n:
                        row = dict(defaults)
                        row.update(_summarize(response, loc, n))
                        result['wc_response'].append(
                            dict(group, arm=arm, reference=reference, selection_scope=scope, **row))
    return result


def tables(ds, stamp):
    """Return flat summaries of the accepted normal and test captures for one dataset."""
    require(ds in DS and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and stamp == plan.check(),
            'P19 mechanisms require CPU runtime, known dataset and verified protocol stamp')
    grouped = {}
    sources = {}
    for phase in ('normal', 'test'):
        signed = SignedPhase(ds, phase, stamp)
        for source in signed.sources:
            key = source['source']
            require(key not in sources or sources[key] == source, 'P19 mechanism source changed')
            sources[key] = source
        for sample, observed in signed.observations():
            shift = None if phase == 'normal' else grouped['normal', sample['category'], 'all'].normal_shift()
            for key in _groups(phase, sample):
                if key not in grouped:
                    grouped[key] = Totals()
                grouped[key].add(observed, shift)
    require(all((p, 'ALL', 'all') in grouped for p in ('normal', 'test')), 'incomplete P19 mechanisms')
    return _publish(ds, grouped, list(sources.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=DS)
    args = parser.parse_args()
    results = tables(args.dataset, plan.check())
    print(json.dumps({key: len(rows) for key, rows in results.items()}, sort_keys=True))
