"""Read signed P25 responses and summarize paired selection, rank and language changes."""

import argparse
from dataclasses import dataclass
from itertools import product
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

from extension.residual_scale import rs_accept, rs_effects, rs_plan as plan
from extension.residual_scale.rs_session import Parents, witness_evidence
from analysis6 import tabulate
from common6 import ALL, DS, HERE, R, digest, encode, hashfile, publish, require, run_dir, sha, verify_entry
from contract6 import read_row
from history6 import Archive
from site_mechanism import rank_metrics
from site_session import REPLY, identity
from site_support import distribution, strata
from statistics6 import calibrate, read_calibration


AP = rs_effects.AP
ZERO = rs_effects.ZERO
ARMS = (*rs_effects.ENDPOINTS, AP)
COLUMN = {arm: i for i, arm in enumerate(ARMS)}
ANCHORS = tuple(plan.anchors())
CELLS = rs_effects.SELECTOR.CELLS
BUDGET = rs_effects.SELECTOR.BUDGET
SIDE = 24
OUT = plan.ROOT / 'support-v1'
COUNTS = {('smoke', 'KSDD2'): 16, ('dev', 'KSDD2'): 631, ('normal', plan.OMNI): 876,
          **{(phase, ds): n for phase, numbers in (('cal', (6932, 2908, 1668)),
                                                   ('test', (2162, 1725, 1004)))
             for ds, n in zip(DS, numbers, strict=True)}}
require(sum(COUNTS.values()) - 16 == plan.IMAGES and len(ARMS) == 87, 'P25 support inventory')
FAMILIES = {**rs_effects.comparisons(), 'zero': tuple((arm, ZERO) for arm in ARMS if arm not in (ZERO, AP))}
PAIRS = tuple((family, left, right) for family, pairs in FAMILIES.items() for left, right in pairs)
LEFT = np.asarray([COLUMN[left] for _, left, _ in PAIRS])
RIGHT = np.asarray([COLUMN[right] for _, _, right in PAIRS])
PAIR_COUNTS = {'adjacent': 170, 'AP192': 86, 'same_state_lambda4': 81, 'same_lambda_off': 68, 'zero': 85}
require({family: len(pairs) for family, pairs in FAMILIES.items()} == PAIR_COUNTS
        and len(PAIRS) == len(set(PAIRS)) and np.all(LEFT != RIGHT), 'P25 support comparison inventory')
ANSWERS = ('other', 'no', 'yes')
ANSWER_PREFIX = re.compile(r'^\s*(no|yes)\b', re.IGNORECASE)
FLAG_FIELDS = ('order_changed', 'first_id_changed', 'tokens_changed', 'text_changed', 'full_reply_changed')
FEATURES = dict(common='<u2', shared_step_distance='<u2', first_divergent_step='<u2',
                centroid_row_sum_delta='<i2', centroid_col_sum_delta='<i2', flags='u1')


@dataclass(frozen=True)
class SignedPhase:
    folder: Path
    query: list
    scores: np.ndarray
    index: dict
    sources: dict


def signed_phase(phase, ds, stamp, *, raw=True):
    folder = run_dir(plan.tag(phase, ds))
    mark = folder / 'accepted.json'
    record = plan.read(mark)
    query, scores = rs_accept.load_scores(phase, ds, stamp)
    index = rs_accept.load_index(phase, ds, stamp) if raw else {}
    count = COUNTS[phase, ds]
    reused = COUNTS['smoke', 'KSDD2'] if phase == 'dev' else 0
    repeats = {'smoke': 2, 'normal': 28}.get(phase, 0)
    require(len(query) == record['images'] == count
            and record['images_new'] == record['geometry_exact_orders_new'] == count - reused
            and record['witness_orders_new'] == (count - reused) * len(ANCHORS)
            and record['scored_new'] == (count - reused) * len(plan.arms())
            and record['extra_forwards'] == repeats * len(plan.arms())
            and record['parents'] == plan.gates(phase, ds, stamp), 'P25 signed phase scope')
    paths = [mark, folder / 'jobs.json', folder / 'scores.npy']
    if raw:
        paths.append(folder / 'index.json')
    if phase == 'cal':
        paths.append(folder / 'cuts.json')
    return SignedPhase(folder, query, scores, index, {path: plan.file_hash(path) for path in paths})


def validate_smoke(smoke, dev):
    positions = {sample['id']: i for i, sample in enumerate(dev.query)}
    keys = [sample['id'] for sample in smoke.query]
    require(len(positions) == len(dev.query) and len(set(keys)) == len(keys)
            and set(keys) == smoke.index.keys() < dev.index.keys() == positions.keys()
            and all(smoke.index[key] == dev.index[key] for key in keys), 'P25 dev smoke reuse')
    selected = [positions[key] for key in keys]
    require([dev.query[j] for j in selected] == smoke.query
            and dev.scores[selected].tobytes() == smoke.scores.tobytes(), 'P25 dev smoke score or metadata drift')


def selected_replies(receipt, folder, sample, phase, held, stamp, expected, values):
    """Use accepted choices and the signed witnesses without re-running GPU geometry."""
    path = Path(receipt['path'])
    require(path.is_relative_to(folder / 'jobs') and path.resolve() == path
            and receipt == plan.read(path.with_name(path.name + '.ok')), 'P25 row receipt location')
    row = read_row(receipt)
    require(identity(sample, row) and row['held'] == expected['held'] == held
            and row['phase'] == phase and row['run'] == folder.name and row['experiment'] == stamp
            and all(row[key] == expected[key] for key in ('mapping', 'bank', 'library', 'normal', 'bindings'))
            and set(row['outputs']) == set(plan.arms()) and tuple(row['forward_order']) == plan.arms(),
            f'P25 row provenance: {sample["id"]}')
    old = expected['controls']
    if held is None:
        np.testing.assert_array_equal(values[:len(ALL)], expected['original_values'])
    new = row['outputs']
    require(np.array_equal(values[-len(new):], [new[arm]['s'] for arm in plan.arms()]),
            'P25 signed score and raw readout disagree')
    # rs_accept has replayed these orders from exact GPU geometry. Bind its
    # witness hashes to the original signed outputs before using either.
    orders = {arm: np.asarray(old[arm]['selection_order']) for arm in ANCHORS}
    require(row['witnesses'] == witness_evidence(orders, row['diagnostics'], expected),
            'P25 archived anchor witnesses changed')
    replies = [new[arm] if arm in new else old[arm] for arm in ARMS]
    groups = {}
    for reply in replies:
        verify_entry(reply, BUDGET)
        key = tuple(reply['selected'])
        fields = tuple(reply[field] for field in REPLY)
        require(groups.setdefault(key, fields) == fields, 'P25 identical selection produced different readout')
    return replies


def reply_classes(replies):
    answer = np.zeros(len(replies), dtype=np.uint8)
    first = np.empty(len(replies), dtype='<i4')
    token_groups, text_groups, reply_groups = {}, {}, {}
    tokens, texts, full = [], [], []
    for i, reply in enumerate(replies):
        raw = reply['raw']
        match = ANSWER_PREFIX.match(raw)
        if match:
            answer[i] = ANSWERS.index(match[1].lower())
        first[i] = reply['first_id']
        sequence = tuple(reply['generated_ids'])
        tokens.append(token_groups.setdefault(sequence, len(token_groups)))
        texts.append(text_groups.setdefault(raw, len(text_groups)))
        fields = (reply['yes'], reply['no'], sequence, raw, reply['stop'])
        full.append(reply_groups.setdefault(fields, len(reply_groups)))
    return answer, first, np.asarray(tokens), np.asarray(texts), np.asarray(full)


def pair_features(orders, first, tokens, texts, full, left=LEFT, right=RIGHT):
    """Pair all comparisons by cell ID; selector step is one-based."""
    rows = np.arange(len(orders))[:, None]
    ranks = np.zeros((len(orders), CELLS), dtype=np.int16)
    ranks[rows, orders] = np.arange(1, BUDGET + 1)
    a = orders[left]
    b = orders[right]
    common_ranks = ranks[right[:, None], a]
    shared = common_ranks != 0
    common = shared.sum(axis=1)
    shift = np.abs(common_ranks - np.arange(1, BUDGET + 1, dtype=np.int16))
    difference = a != b
    first_step = np.where(difference.any(axis=1), difference.argmax(axis=1) + 1, 0)
    flags = np.zeros(len(left), dtype=np.uint8)
    for bit, condition in enumerate((first_step != 0, first[left] != first[right],
                                     tokens[left] != tokens[right], texts[left] != texts[right],
                                     full[left] != full[right])):
        flags |= condition.astype(np.uint8) << bit
    require(not np.any((common == BUDGET) & ((flags >> 1) != 0)), 'same-set P25 reply changed')
    return dict(common=common, shared_step_distance=np.where(shared, shift, 0).sum(axis=1),
                first_divergent_step=first_step,
                centroid_row_sum_delta=(a // SIDE).sum(axis=1) - (b // SIDE).sum(axis=1),
                centroid_col_sum_delta=(a % SIDE).sum(axis=1) - (b % SIDE).sum(axis=1), flags=flags)


def sample_masks(query, phase):
    ds = np.asarray([s['source'] for s in query])
    cats = np.asarray([s['category'] for s in query])
    _, subsets = strata(query)
    subsets['high_texture_normal'] = subsets['normal'] & np.asarray([s.get('texture') == 'high' for s in query])
    if phase in ('normal', 'cal'):
        require(subsets['normal'].all(), 'P25 signed normals include positive images')
        subsets = {'all': subsets['all']}
    if phase == 'normal':
        yield 'all', 'ALL', 'ALL', 'all', subsets['all']
    for dataset in dict.fromkeys(ds):
        by_ds = ds == dataset
        for name, by_label in subsets.items():
            if (mask := by_ds & by_label).any():
                yield 'dataset', dataset, 'ALL', name, mask
        for category in dict.fromkeys(cats[by_ds]):
            by_product = by_ds & (cats == category)
            for name, by_label in subsets.items():
                if (mask := by_product & by_label).any():
                    yield 'product', dataset, category, name, mask


def twice_ranks(scores, query):
    """One is the highest score rank. Ties receive the average ordinal."""
    ranks = np.empty(scores.shape, dtype='<i4')
    groups = {}
    for i, sample in enumerate(query):
        groups.setdefault((sample['source'], sample['category']), []).append(i)
    for rows in groups.values():
        for j in range(scores.shape[1]):
            _, lookup, counts = np.unique(-scores[rows, j], return_inverse=True, return_counts=True)
            ranks[rows, j] = (2 * counts.cumsum() - counts + 1)[lookup]
    return ranks


def collect(phase, signed, smoke, parents, ds, stamp):
    rows = plan.identities(phase, ds)
    n = len(rows)
    require(signed.query == [sample for sample, _ in rows] and len({s['id'] for s, _ in rows}) == n
            and all(s['gold'] in (0, 1) and s.get('micro', False) in (0, 1)
                    and (s['gold'] or not s.get('micro')) and s['source'] in DS
                    for s, _ in rows), 'P25 support official sample order or labels')
    if phase != 'normal':
        require(all(s['source'] == ds and s['split'] == phase for s, _ in rows), 'P25 query split mismatch')
    values = np.empty((n, len(ARMS)), dtype='<f8')
    answers = np.empty(values.shape, dtype='u1')
    first_ids = np.empty(values.shape, dtype='<i4')
    effects = {name: np.empty((n, len(PAIRS)), dtype=dtype) for name, dtype in FEATURES.items()}
    for i, (sample, held) in enumerate(rows):
        key = plan.reference_key(sample, held)
        origin, folder = ('smoke', smoke.folder) if smoke and key in smoke.index else (phase, signed.folder)
        expected = parents.get(sample, phase, held)
        if held is None:
            *_, location, original, _ = parents.phase_data(phase, ds)
            expected['original_values'] = original[location[key]]
        replies = selected_replies(signed.index[key], folder, sample, origin, held, stamp, expected, signed.scores[i])
        values[i] = [reply['s'] for reply in replies]
        orders = np.asarray([reply['selection_order'] for reply in replies], dtype=np.int16)
        answers[i], first_ids[i], tokens, texts, full = reply_classes(replies)
        for name, feature in pair_features(orders, first_ids[i], tokens, texts, full).items():
            effects[name][i] = feature
        if (i + 1) % 250 == 0:
            print('P25 support', phase, ds, i + 1, n, flush=True)
    return dict(scores=values, answer_class=answers, first_id=first_ids,
                twice_product_score_rank=twice_ranks(values, signed.query), **effects)


def projected_calibration(ds, signed):
    cuts = read_calibration(signed.folder / 'cuts.json')
    record = plan.read(signed.folder / 'accepted.json')
    require(cuts.digest == record['calibration_sha256']
            and cuts == calibrate(ds, signed.query, signed.scores, arm_ids=plan.columns('cal')),
            'P25 calibration no longer reproduces')
    factorial_tag = plan.f155.tag('cal', ds)
    f155 = plan.read(plan.LOCK)['spec']['parents']['f155']
    q, factorial = plan.f155_rows.load_scores('cal', ds, f155)
    factorial_cuts = read_calibration(run_dir(factorial_tag) / 'cuts.json')
    require(q == signed.query and factorial[:, :len(ALL)].tobytes() == signed.scores[:, :len(ALL)].tobytes()
            and cuts.cuts.keys() == factorial_cuts.cuts.keys()
            and factorial_cuts.dataset == ds and set(ANCHORS) <= set(factorial_cuts.arm_ids), 'P25 F155 calibration alignment')
    by_arm = [plan.columns('cal').index(arm) if arm not in ANCHORS else -1 for arm in ARMS]
    by_factor = {arm: factorial_cuts.arm_ids.index(arm) for arm in ANCHORS}
    projected = np.column_stack([signed.scores[:, j] if j >= 0 else factorial[:, by_factor[arm]]
                                 for arm, j in zip(ARMS, by_arm, strict=True)])
    thresholds = {cat: np.asarray([row[arm] if arm in row else factorial_cuts.cuts[cat][arm] for arm in ARMS])
                  for cat, row in cuts.cuts.items()}
    cats = np.asarray([sample['category'] for sample in signed.query])
    for cat, threshold in thresholds.items():
        values = projected[cats == cat]
        k = (95 * len(values) + 99) // 100 - 1
        require(np.array_equal(threshold, np.partition(values, k, axis=0)[k]), 'P25 projected calibration drift')
    return projected, thresholds


def bind_cal_test(ds, cal_query, test_query):
    require(all(sample['source'] == ds and sample['split'] == 'cal' and sample['gold'] == 0
                for sample in cal_query)
            and all(sample['source'] == ds and sample['split'] == 'test' for sample in test_query)
            and {sample['category'] for sample in cal_query} == {sample['category'] for sample in test_query},
            'P25 cal/test dataset or products differ')
    for field in ('id', 'group_id', 'sha256', 'pixel_sha'):
        require({s[field] for s in cal_query}.isdisjoint(s[field] for s in test_query),
                f'P25 cal/test leakage in {field}')


def operating_features(query, values, cal_query, cal_scores, thresholds):
    """Calculate strict alarm and empirical normal percentile on the signed cutoff cohort."""
    categories = np.asarray([sample['category'] for sample in query])
    cal_categories = np.asarray([sample['category'] for sample in cal_query])
    alarms = np.empty_like(values, dtype=bool)
    twice_cdf = np.empty_like(values, dtype='<u2')
    cal_n = np.empty(len(values), dtype='<u2')
    for cat, cuts in thresholds.items():
        use = categories == cat
        cal = np.sort(cal_scores[cal_categories == cat], axis=0)
        require(0 < len(cal) < 32768 and use.any(), 'P25 calibration product size')
        alarms[use] = values[use] > cuts
        cal_n[use] = len(cal)
        for j in range(len(ARMS)):
            x = values[use, j]
            twice_cdf[use, j] = np.searchsorted(cal[:, j], x, side='left') + np.searchsorted(cal[:, j], x, side='right')
    return dict(alarm=alarms, twice_cal_midcdf_count=twice_cdf, cal_product_count=cal_n)


def pair_catalog(scores, calibration=None):
    signatures = [sha(values.astype('<f8').tobytes()) for values in scores.T]
    if calibration is not None:
        signatures = [digest([sha(values.astype('<f8').tobytes()), test])
                      for values, test in zip(calibration.T, signatures, strict=True)]
    rows = []
    for i, (family, left, right) in enumerate(PAIRS):
        specs = tuple(rs_effects.SPECS.get(arm, {}) for arm in (left, right))
        setting = {f'{side}_{f}': spec.get(f, '') for side, spec in zip(('left', 'right'), specs, strict=True)
                   for f in ('lam', 'b', 'c')}
        rows.append(dict(pair=i, family=family, left=left, right=right,
                         unordered_arm_pair=' '.join(sorted((left, right))),
                         score_pair=digest(sorted((signatures[LEFT[i]], signatures[RIGHT[i]]))),
                         score_alias=int(signatures[LEFT[i]] == signatures[RIGHT[i]]), **setting))
    return rows


def comparison_table(phase, query, data):
    rank = data['twice_product_score_rank']
    score = data['scores']
    answer = data['answer_class']
    gold, _ = strata(query)
    for grouping, ds, cat, subset, use in sample_masks(query, phase):
        n = int(use.sum())
        positives = int(gold[use].sum())
        selected = data['common'][use]
        replacement = BUDGET - selected
        shared_step_distance = data['shared_step_distance'][use]
        matched = selected.sum(axis=0)
        first_diff = data['first_divergent_step'][use]
        rank_delta = rank[use][:, LEFT] - rank[use][:, RIGHT]
        matrix = score[use]
        difference = matrix[:, LEFT] - matrix[:, RIGHT]
        preference_left, preference_right = np.sign(matrix[:, LEFT]), np.sign(matrix[:, RIGHT])
        preference_changed = (preference_left != preference_right).sum(axis=0)
        better_rank = (rank_delta < 0).sum(axis=0)
        worse_rank = (rank_delta > 0).sum(axis=0)
        rank_abs = np.abs(rank_delta).mean(axis=0) / 2
        increased = (difference > 0).sum(axis=0)
        decreased = (difference < 0).sum(axis=0)
        row_delta = data['centroid_row_sum_delta'][use]
        col_delta = data['centroid_col_sum_delta'][use]
        centroid_l1 = (np.abs(row_delta) + np.abs(col_delta)).mean(axis=0) / BUDGET
        row_delta = row_delta.mean(axis=0) / BUDGET
        col_delta = col_delta.mean(axis=0) / BUDGET
        q05, median, q95 = np.quantile(difference, (.05, .5, .95), axis=0)
        transition = 3 * answer[use][:, RIGHT] + answer[use][:, LEFT]
        counts = {(before, after): (transition == 3 * a + b).sum(axis=0)
                  for (a, before), (b, after) in product(enumerate(ANSWERS), repeat=2)}
        flags = data['flags'][use]
        changes = {name: ((flags >> bit) & 1).sum(axis=0) for bit, name in enumerate(FLAG_FIELDS)}
        if 'alarm' in data:
            alarm = data['alarm'][use]
            hit = 2 * alarm[:, RIGHT] + alarm[:, LEFT]
            alarm_counts = [(hit == k).sum(axis=0) for k in range(4)]
        else:
            alarm_counts = None
        for i, (family, left, right) in enumerate(PAIRS):
            row = dict(phase=phase, grouping=grouping, dataset=ds, product=cat, stratum=subset,
                       pair=i, family=family, left=left, right=right, images=n, positive=positives,
                       set_changed=int(np.count_nonzero(replacement[:, i])),
                       replaced_cells_mean=float(replacement[:, i].mean()),
                       replaced_cells_max=int(replacement[:, i].max()), common_cells=int(matched[i]),
                       shared_abs_step_change_mean=(float(shared_step_distance[:, i].sum() / matched[i])
                                                    if matched[i] else ''),
                       first_changed_step_mean=(float(first_diff[first_diff[:, i] > 0, i].mean())
                                                if changes['order_changed'][i] else ''),
                       centroid_row_delta_mean=float(row_delta[i]), centroid_col_delta_mean=float(col_delta[i]),
                       centroid_l1_delta_mean=float(centroid_l1[i]),
                       score_rank_up=int(better_rank[i]), score_rank_down=int(worse_rank[i]),
                       score_rank_same=int(n - better_rank[i] - worse_rank[i]),
                       score_rank_abs_delta_mean=float(rank_abs[i]),
                       score_up=int(increased[i]), score_down=int(decreased[i]),
                       score_same=int(n - increased[i] - decreased[i]),
                       preference_changed=int(preference_changed[i]),
                       paired_score_delta_mean=float(difference[:, i].mean()),
                       paired_score_delta_q05=float(q05[i]), paired_score_delta_median=float(median[i]),
                       paired_score_delta_q95=float(q95[i]))
            row.update({name: int(values[i]) for name, values in changes.items()})
            row.update({f'{before}_to_{after}': int(values[i]) for (before, after), values in counts.items()})
            if alarm_counts is not None:
                row.update({f'alarm_{name}': int(values[i]) for name, values in
                            zip(('neither', 'gain', 'loss', 'both'), alarm_counts, strict=True)})
            yield row


def score_table(phase, query, data):
    gold, _ = strata(query)
    scores = data['scores']
    for grouping, ds, cat, subset, use in sample_masks(query, phase):
        if subset not in ('all', 'normal', 'high_texture_normal'):
            continue
        values, labels = scores[use], gold[use]
        has_rank = labels.any() and (~labels).any()
        if has_rank:
            ap, auroc = rank_metrics(values, labels)
        for j, arm in enumerate(ARMS):
            ap_values = dict(ap=float(ap[j]), auroc=float(auroc[j])) if has_rank else dict(ap='', auroc='')
            yield dict(phase=phase, grouping=grouping, dataset=ds, product=cat, stratum=subset, arm=arm,
                       images=len(labels), positives=int(labels.sum()), **ap_values,
                       **distribution(values[:, j], 'score'),
                       **distribution(values[:, j] - values[:, COLUMN[AP]], 'delta_AP192'))


def cal_test_table(ds, test_query, data, cal_query, cal_scores, thresholds):
    cal_cat = np.asarray([sample['category'] for sample in cal_query])
    test_cat = np.asarray([sample['category'] for sample in test_query])
    normal = np.asarray([sample['gold'] == 0 for sample in test_query])
    cal = operating_features(cal_query, cal_scores, cal_query, cal_scores, thresholds)['alarm']
    for cat in ('ALL', *thresholds):
        c = np.ones(len(cal_cat), dtype=bool) if cat == 'ALL' else cal_cat == cat
        t = normal if cat == 'ALL' else normal & (test_cat == cat)
        for j, arm in enumerate(ARMS):
            cal_values, test_values = cal_scores[c, j], data['scores'][t, j]
            cal_dist = distribution(cal_values, 'cal')
            test_dist = distribution(test_values, 'test')
            gaps = {f'test_minus_cal_{key}': (test_dist['test_' + key] - cal_dist['cal_' + key] if t.any() else '')
                    for key in ('mean', 'std', 'median', 'q95', 'nearest_rank_q95')}
            yield dict(dataset=ds, product=cat, arm=arm, cal_images=int(c.sum()), test_normal_images=int(t.sum()),
                       cutoff=float(thresholds[cat][j]) if cat != 'ALL' else '',
                       cal_alarms=int(cal[c, j].sum()), test_normal_alarms=int(data['alarm'][t, j].sum()),
                       **cal_dist, **test_dist, **gaps)


def source_paths(stamp, phase, ds, signed, smoke, calibration, history):
    protocol = plan.read(plan.LOCK)
    sealed = protocol['spec']['parents']['files']
    paths = plan.parent_files()
    sources = {plan.LOCK: plan.file_hash(plan.LOCK)}
    picks = [plan.phase_files(phase, ds)]
    if smoke:
        picks.append(plan.phase_files('smoke', ds))
    if calibration:
        picks.append(plan.phase_files('cal', ds))
    for name in ('e006_protocol', 'f155_protocol', 'p16_protocol', 'p1_protocol', 'e006_archive'):
        sources[paths[name]] = sealed[name]
    if phase == 'normal':
        sources.update({path: sealed[key] for key, path in paths.items() if key.startswith('p1/')})
    for names in picks:
        sources.update({path: sealed[name] for name, path in names.items()})
    for run in (signed, smoke, calibration):
        if run:
            sources.update(run.sources)
    if history is not None:
        sources[run_dir('history') / 'accepted.json'] = plan.file_hash(run_dir('history') / 'accepted.json')
        sources[history.path / 'history.sqlite'] = history.audit['index_sha']
        sources[history.path / 'banks.json'] = history.audit['banks_sha']
    for path in (Path(__file__), Path(__file__).with_name('test_rs_support.py'),
                 Path(__file__).with_name('SUPPORT.md'), HERE / 'runtime.sh',
                 HERE / 'analysis6.py', Path(rs_effects.__file__),
                 HERE / 'extension/site_intervention/site_support.py',
                 HERE / 'extension/site_intervention/site_mechanism.py', HERE / 'mechanism6.py',
                 HERE / 'verification/archived.py', HERE / 'statistics6.py'):
        sources[path] = plan.file_hash(path)
    require(protocol['stamp'] == stamp, 'P25 support seal changed')
    return sources


def source_table(sources):
    for path, checksum in sorted(sources.items()):
        if path.is_relative_to(R):
            root, name = R, 'execution'
        else:
            root, name = HERE, 'E006'
        yield dict(root=name, path=path.relative_to(root).as_posix(), sha256=checksum)


def save_stage(folder, tables, arrays, record, *, verify=False, check_inputs=None):
    """Stage files off to the side and publish the exact-byte receipt last."""
    if verify:
        require((folder / 'accepted.json').is_file(), 'P25 support signature required for verification')
    else:
        folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='rs-support-') as scratch:
        scratch = Path(scratch)
        files = {}
        for name, rows in tables.items():
            path = scratch / f'{name}.csv'
            rows = list(rows)
            path.write_bytes(tabulate(rows))
            files[path.name] = dict(rows=len(rows))
        path = scratch / 'images.npz'
        np.savez(path, **arrays)
        files[path.name] = dict(arrays={name: dict(shape=list(array.shape), dtype=array.dtype.str)
                                       for name, array in arrays.items()})
        for name, entry in files.items():
            path = scratch / name
            entry.update(sha256=hashfile(path), bytes=path.stat().st_size)
        receipt = scratch / 'accepted.json'
        receipt.write_bytes(encode(dict(record, files=files)) + b'\n')
        if check_inputs is not None:
            check_inputs()
        for name in (*files, receipt.name):
            src, dst = scratch / name, folder / name
            if not verify and not dst.exists():
                # TMPDIR from runtime.sh normally shares this filesystem, but use
                # a sibling staging file even when the operator changes TMPDIR.
                with tempfile.NamedTemporaryFile(prefix='.support-', dir=folder, delete=False) as target:
                    partial = Path(target.name)
                    try:
                        with src.open('rb') as stream:
                            shutil.copyfileobj(stream, target)
                        target.close()
                        partial.chmod(0o400)
                        try:
                            publish(partial, dst)
                        except FileExistsError:
                            pass
                    finally:
                        partial.unlink(missing_ok=True)
            require(dst.is_file() and not dst.stat().st_mode & 0o222 and hashfile(src) == hashfile(dst),
                    f'P25 support byte mismatch: {dst}')
    return hashfile(folder / 'accepted.json')


def run(phase, ds, verify):
    from verification.archived import install

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'P25 support is CPU-only')
    folder = OUT / f'{phase}-{ds}'
    if verify:
        require((folder / 'accepted.json').is_file(), 'P25 support signature required for verification')
    base = install()
    stamp = plan.check()
    protocol = plan.read(plan.LOCK)['spec']['parents']
    require(base == protocol['base'], 'P25 support archive stamp mismatch')
    signed = signed_phase(phase, ds, stamp)
    smoke = signed_phase('smoke', ds, stamp) if phase == 'dev' else None
    if smoke:
        validate_smoke(smoke, signed)
    cal = (signed if phase == 'cal' else signed_phase('cal', ds, stamp, raw=False)) if phase in ('cal', 'test') else None
    if phase == 'test':
        bind_cal_test(ds, cal.query, signed.query)
    history = None if phase == 'normal' else Archive(validate=True)
    try:
        sources = source_paths(stamp, phase, ds, signed, smoke, cal, history)
        data = collect(phase, signed, smoke, Parents(protocol, history), ds, stamp)
    finally:
        if history is not None:
            history.conn.close()
    arrays = dict(keys=np.asarray([plan.reference_key(sample, held) for sample, held in plan.identities(phase, ds)]),
                  arms=np.asarray(ARMS), **data)
    projected = None
    tables = dict(paired=comparison_table(phase, signed.query, data),
                  scores=score_table(phase, signed.query, data),
                  sources=source_table(sources))
    if cal:
        projected, thresholds = projected_calibration(ds, cal)
        if phase == 'cal':
            require(projected.tobytes() == data['scores'].tobytes(), 'P25 cal support row scores differ')
        data.update(operating_features(signed.query, data['scores'], cal.query, projected, thresholds))
        arrays.update({key: value for key, value in data.items() if key not in arrays})
    if phase == 'test':
        tables['cal_test_normal'] = cal_test_table(ds, signed.query, data, cal.query, projected, thresholds)
    tables['comparisons'] = pair_catalog(data['scores'], projected if phase == 'test' else None)
    def check_inputs():
        require(plan.check() == stamp and all(plan.file_hash(path) == checksum for path, checksum in sources.items()),
                'P25 support inputs or code changed during analysis')

    record = dict(schema='e006-p25-support-v1', experiment=stamp, phase=phase, dataset=ds,
                  images=len(signed.query), scientific_endpoints=len(ARMS) - 1,
                  comparisons=PAIR_COUNTS, order=plan.query_keys(phase, ds),
                  python=sys.version.split()[0], numpy=np.__version__, source_sha256=digest(list(source_table(sources))))
    checksum = save_stage(folder, tables, arrays, record, verify=verify, check_inputs=check_inputs)
    print('verified' if verify else 'accepted', folder, len(signed.query), checksum, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('dev', 'normal', 'cal', 'test'))
    parser.add_argument('dataset', choices=(*DS, plan.OMNI))
    parser.add_argument('--verify', action='store_true', help='recompute and require identical accepted bytes')
    args = parser.parse_args()
    if (args.phase, args.dataset) not in COUNTS:
        parser.error('use dev KSDD2, normal all, cal DATASET or test DATASET')
    run(args.phase, args.dataset, args.verify)


if __name__ == '__main__':
    main()
