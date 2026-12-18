"""Rebuild P21g CSVs from the signed single-pair exchange run.

The reporting unit is an original winning direction by a non-original
assignment. A pair can appear at several nested AP192 matching levels.
The original assignment contributes the reference only.
"""
from argparse import ArgumentParser
from dataclasses import dataclass
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

import ep_compute as ep
from analysis6 import sha, tabulate

ee = ep.ee
require = ep.require
HERE = Path(__file__).resolve().parent
PRECISIONS = (*ep.MODES, 'both_precisions')
FAMILIES = ('grid', 'scale')
WEIGHTINGS = ('pair_equal', 'low_equal', 'high_equal')
FOCUS = (557, 958)
EXCLUSIONS = {'all': (), 'without_557': (557,), 'without_958': (958,),
              'without_557_958': FOCUS}
PATTERNS = ('none', 'high_only', 'low_only', 'high_low', 'whole_only', 'high_whole',
            'low_whole', 'high_low_whole')
EXIT_FIELDS = (*(f'{label}_lost' for label in ep.FLAGS),
               *(f'exit_{label}' for label in PATTERNS))
QUANTITIES = (*ep.CHANNELS, *ep.COMPARISONS)
ATTR_CHANNELS = (*ep.CHANNELS, *ep.COMPARISONS[:2])
ATTR_FIELDS = (*ep.TERMS, 'ap_delta', 'high_first', 'low_second', 'low_first',
               'high_second', 'high_order_average', 'low_order_average',
               'abs_direct', 'abs_retained', 'abs_retained_gt_abs_direct', 'retained_adverse', 'direct_adverse',
               'retained_alone_crosses', 'direct_alone_crosses')
JOINT = ep.FLAGS.index('joint')
LOW_AP = ep.FLAGS.index('low_ap')
K_LOW = ATTR_CHANNELS.index('low_L-U')
K_WHOLE = QUANTITIES.index('whole_W-W0')
AP, AUROC = (ee.ss.METRICS.index(metric) for metric in ('ap', 'auroc'))


@dataclass(frozen=True)
class Cell:
    level: str
    truth: str
    cohort: str
    candidate_pairs: int
    idx: np.ndarray
    actors: np.ndarray

    def fields(self):
        high, low = (len(np.unique(self.actors[:, side])) for side in range(2))
        support = ('undetermined_zero' if len(self.idx) == 0 else
                   'undetermined_sparse' if min(high, low) < 2 else 'descriptive')
        return dict(matching=self.level, truth=self.truth, cohort=self.cohort,
                    candidate_pairs=self.candidate_pairs, pairs=len(self.idx),
                    high_objects=high, low_objects=low, support=support)

    def weights(self):
        """Probabilities for each signed pair under the three estimands."""
        if not len(self.idx):
            return np.empty((3, 0))
        probs = [np.full(len(self.idx), 1 / len(self.idx))]
        for side in (1, 0):
            _, inverse, counts = np.unique(self.actors[:, side], return_inverse=True,
                                            return_counts=True)
            probs.append(1 / (len(counts) * counts[inverse]))
        return np.stack(probs)


def cells(data):
    assignment = data['assignment']
    routes = data['source_route']
    require(np.array_equal(assignment[0], [-1, -1]) and routes[0] == 0
            and np.all(np.diff(routes) > 0), 'original and ordered source assignments')
    hi, lo = assignment[1:].T
    require(np.all(data['gate'][hi] & ~data['gate'][lo])
            and np.array_equal(data['truth'][hi], data['truth'][lo]), 'signed actor sides and truth')
    for j, level in enumerate(ee.LEVELS):
        for t, truth in enumerate(ee.TRUTH):
            base = data['truth'][hi] == t
            for cohort, skip in EXCLUSIONS.items():
                if skip and truth != 'other':
                    continue
                eligible = base & ~np.isin(lo, skip)
                idx = 1 + np.flatnonzero(eligible & data['matching'][1:, j])
                yield Cell(level, truth, cohort, int(eligible.sum()), idx, assignment[idx])


def geometric_support(data, selected):
    """Resolve image and AP192 stratum support to the P21f assignment coordinates."""
    rows, actors = [], []
    for cell in selected:
        if cell.cohort != 'all':
            continue
        j, t = ee.LEVELS.index(cell.level), ee.TRUTH.index(cell.truth)
        band = data['bands'][j]
        members = np.flatnonzero(data['truth'] == t)
        strata = np.unique(band[members]) if cell.level == 'exact' else range(int(cell.level))
        high = np.bincount(cell.actors[:, 0], minlength=len(band))
        low = np.bincount(cell.actors[:, 1], minlength=len(band))
        for image in members:
            gate = bool(data['gate'][image])
            n = high[image] if gate else low[image]
            actors.append(dict(matching=cell.level, truth=cell.truth, image=image,
                               side='high' if gate else 'low', ap192=data['ap192'][image],
                               band=band[image], eligible=int(data['singleton'][image]),
                               partners=n))
        for k in strata:
            subset = members[band[members] == k]
            in_high = data['gate'][subset]
            eligible = data['singleton'][subset]
            hh, ll = high[subset], low[subset]
            require(hh.sum() == ll.sum(), 'stratum pair closure')
            rows.append(dict(matching=cell.level, truth=cell.truth, band=k,
                             exact_ap192=data['ap192'][subset[0]] if cell.level == 'exact' else '',
                             original_high=int(in_high.sum()), original_low=int((~in_high).sum()),
                             eligible_high=int((eligible & in_high).sum()),
                             eligible_low=int((eligible & ~in_high).sum()),
                             pairs=int(hh.sum()), high_objects=int(np.count_nonzero(hh)),
                             low_objects=int(np.count_nonzero(ll))))
    return rows, actors


def exits(part):
    lost = np.concatenate((part['precision_lost'], part['lost'][:, None]), axis=1)
    require(np.array_equal(lost[..., JOINT], ~np.concatenate(
        (part['precision_flags'][..., JOINT], part['flags'][:, None, JOINT]), axis=1)),
        'each direction starts as an original joint winner')
    high, low, whole = (lost[..., ep.FLAGS.index(key)] for key in ('high', 'low', 'whole'))
    pattern = high.astype(np.uint8) + 2 * low.astype(np.uint8) + 4 * whole.astype(np.uint8)
    require(np.array_equal(pattern != 0, lost[..., JOINT]), 'nonexclusive and exclusive exits')
    return np.concatenate((lost, pattern[..., None] == np.arange(len(PATTERNS))), axis=-1)


def quantities(part):
    metrics = part['metrics']
    return np.concatenate((np.stack([metrics[..., e, r, :] for e, r in ep.CHANNEL_COORDS],
                                    axis=-2), part['margins']), axis=-2)


def attribution(part):
    """Expand the two real intermediate paths and retain the signed accounting."""
    channel_ap = np.stack([part['metrics'][..., e, r, AP] for e, r in ep.CHANNEL_COORDS],
                          axis=-1)
    initial = channel_ap[0]
    mid = part['intermediate_ap']
    terms = part['ap_terms']
    steps = np.stack((channel_ap - initial,
                      mid[..., 0] - initial, channel_ap - mid[..., 0],
                      mid[..., 1] - initial, channel_ap - mid[..., 1],
                      part['order_average'][..., 0], part['order_average'][..., 1]), axis=-1)
    raw = np.concatenate((terms, steps), axis=-1)
    signed = ep.signed_ap(raw)[..., :2, :]
    result = np.concatenate((raw, signed), axis=-2)
    direct, retained = result[..., 2], result[..., 3]
    delta, first_h, second_l, first_l, second_h, avg_h, avg_l = np.moveaxis(
        result[..., 4:11], -1, 0)
    ep.close(direct + retained, delta, 'report direct + retained')
    ep.close(first_h + second_l, delta, 'report high then low')
    ep.close(first_l + second_h, delta, 'report low then high')
    ep.close((first_h + second_h) / 2, avg_h, 'report high order average')
    ep.close((first_l + second_l) / 2, avg_l, 'report low order average')
    margins = part['margins'][0, ..., :2, AP]
    crosses = np.zeros((*delta.shape, 2))
    crosses[..., -2:, 0] = margins + retained[..., -2:] <= ep.TOL
    crosses[..., -2:, 1] = margins + direct[..., -2:] <= ep.TOL
    status = np.stack((np.abs(retained) > np.abs(direct) + ep.TOL,
                       retained < -ep.TOL, direct < -ep.TOL), axis=-1)
    magnitudes = np.stack((np.abs(direct), np.abs(retained)), axis=-1)
    return np.concatenate((result, magnitudes, status, crosses), axis=-1)


def means(value, idx, weights):
    """Weighted means with any trailing dimensions carried through."""
    tail = value.shape[1:]
    if not len(idx):
        return np.full((len(weights), *tail), np.nan)
    return (weights @ value[idx].reshape(len(idx), -1)).reshape(len(weights), *tail)


def csv_number(value):
    if np.isnan(value):
        return ''
    return float(value)


def outcome_rows(fields, rates, counts):
    for mode, rate, count in zip(PRECISIONS, rates, counts):
        yield dict(**fields, precision=mode,
                   **{f'{key}_n': int(value) for key, value in zip(EXIT_FIELDS, count)},
                   **{f'{key}_rate': csv_number(value) for key, value in zip(EXIT_FIELDS, rate)})


def effect_rows(fields, starting, after, changes, absolute):
    for m, mode in enumerate(ep.MODES):
        for k, quantity in enumerate(QUANTITIES):
            for a, metric in enumerate(ee.ss.METRICS):
                before = starting[m, k, a]
                mean = after[m, k, a]
                yield dict(**fields, precision=mode, quantity=quantity, metric=metric,
                           observed=before, mean_after=csv_number(mean),
                           mean_change=csv_number(mean - before),
                           mean_absolute_change=csv_number(absolute[m, k, a]),
                           decreased_rate=csv_number(changes[m, k, a, 0]),
                           increased_rate=csv_number(changes[m, k, a, 1]))


def attribution_rows(fields, condition, average, scope_mass, support):
    for m, mode in enumerate(ep.MODES):
        for k, channel in enumerate(ATTR_CHANNELS):
            row = dict(**fields, precision=mode, quantity=channel, condition=condition,
                       condition_weight=csv_number(scope_mass[m]), **support[m])
            for a, key in enumerate(ATTR_FIELDS):
                # A crossing threshold has meaning only for the two signed margins.
                available = a < len(ATTR_FIELDS) - 2 or k >= len(ep.CHANNELS)
                measure = 'rate' if a >= ATTR_FIELDS.index('abs_retained_gt_abs_direct') else 'mean'
                row[f'{measure}_{key}'] = csv_number(average[m, k, a]) if available else ''
            yield row


def checked_bytes(path, payload, verify):
    if not path.exists() and not verify:
        # Publish only after every byte has been written. A concurrent identical
        # report may win the link; the same byte comparison verifies that case.
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix='.ep-report-') as stream:
            stream.write(payload)
            stream.flush()
            try:
                os.link(stream.name, path)
            except FileExistsError:
                pass
    require(path.read_bytes() == payload, f'report differs: {path}')


class Tables:
    def __init__(self, path, verify):
        self.path = path
        self.verify = verify
        self.files = {}

    def write(self, title, rows):
        if not rows:
            return
        name = f'{title}.csv'
        require(name not in self.files, f'duplicate report {name}')
        payload = tabulate(rows)
        require(len(payload) < 5_000_000, f'report file exceeds CSV cap {name}')
        checked_bytes(self.path / name, payload, self.verify)
        self.files[name] = dict(rows=len(rows), bytes=len(payload), sha256=sha(payload))

    def close(self, source):
        inventory = {str(p.relative_to(self.path)) for p in self.path.rglob('*.csv')}
        require(inventory == set(self.files), 'P21g CSV inventory differs')
        path = self.path / 'tables.json'
        payload = (json.dumps(dict(**source, csv=self.files), sort_keys=True, allow_nan=False)
                   + '\n').encode()
        checked_bytes(path, payload, self.verify)


class Family:
    """Sum unsummarized direction values before weighting repeated pairs or actors."""
    def __init__(self, n):
        self.directions = 0
        self.exit = np.zeros((n, len(PRECISIONS), len(EXIT_FIELDS)), dtype=np.int16)
        self.any_exit = np.zeros((n, len(PRECISIONS)), dtype=bool)
        shape = (n, len(ep.MODES), len(QUANTITIES), len(ee.ss.METRICS))
        self.values = np.zeros(shape)
        self.change = np.zeros((*shape, 2), dtype=np.int16)
        self.absolute = np.zeros(shape)
        shape = (n, len(ep.MODES), len(ATTR_CHANNELS), len(ATTR_FIELDS))
        self.attrib = np.zeros(shape)
        self.low_loss_attrib = np.zeros(shape)

    def add(self, lost, values, change, absolute, attrib):
        self.directions += 1
        self.exit += lost
        self.any_exit |= lost[..., JOINT]
        self.values += values
        self.change += change
        self.absolute += absolute
        self.attrib += attrib
        self.low_loss_attrib += attrib * lost[:, :len(ep.MODES), LOW_AP, None, None]


def jackknife(cell, family, fields):
    """Delete each supported low-side object under low-object equal weighting."""
    if cell.cohort != 'all' or not len(cell.idx):
        return
    low, inv, counts = np.unique(cell.actors[:, 1], return_inverse=True, return_counts=True)
    metrics = np.concatenate((
        family.exit[cell.idx].reshape(len(cell.idx), -1),
        (family.values[cell.idx, :, K_WHOLE, AP] -
         family.values[0, :, K_WHOLE, AP]),
        family.attrib[cell.idx, :, K_LOW, 2:5].reshape(len(cell.idx), -1),
    ), axis=-1)
    labels = [f'{mode}_{label}_rate' for mode in PRECISIONS for label in EXIT_FIELDS]
    labels += [f'{mode}_whole_W_ap_mean_change' for mode in ep.MODES]
    labels += [f'{mode}_low_ap_{name}_mean' for mode in ep.MODES
               for name in ('direct', 'retained', 'delta')]
    per_low = np.zeros((len(low), metrics.shape[-1]))
    np.add.at(per_low, inv, metrics)
    per_low /= counts[:, None] * family.directions
    sums = per_low.sum(axis=0)
    unique_high, hidx, high_counts = np.unique(cell.actors[:, 0], return_inverse=True,
                                             return_counts=True)
    for k, image in enumerate(low):
        removed = inv == k
        lost_high = np.count_nonzero(np.bincount(hidx[removed], minlength=len(unique_high))
                                    == high_counts)
        left_high = len(unique_high) - lost_high
        left_low = len(low) - 1
        left_pairs = len(cell.idx) - counts[k]
        support = ('undetermined_zero' if not left_pairs else
                   'undetermined_sparse' if min(left_high, left_low) < 2 else 'descriptive')
        row = dict(**fields, weighting='low_equal', deleted_low_image=image,
                   deleted_pairs=counts[k],
                   remaining_pairs=left_pairs, remaining_low_objects=left_low,
                   remaining_high_objects=left_high, remaining_support=support,
                   remaining_comparisons=left_pairs * family.directions)
        average = ((sums - per_low[k]) / left_low if left_low else
                   np.full(len(labels), np.nan))
        yield dict(**row, **{key: csv_number(value) for key, value in zip(labels, average)})


def direction_report(tables, root, receipt, inputs, reader, selected):
    p21f_groups = ee.groups()
    roster = {i: next(f for f in FAMILIES if i in p21f_groups[f]) for i in inputs.directions}
    families = {f: Family(len(inputs.arrays['assignment'])) for f in FAMILIES if f in roster.values()}
    directions = []
    all_selected = [cell for cell in selected if cell.cohort == 'all']
    direction_baseline = []
    control_index = ee.s.REF.index('AP192')
    weights = [cell.weights()[:1] for cell in all_selected]
    for i, label in roster.items():
        part = reader(root, receipt, i)
        source_piece = ep.load(ep.part_path(root, i) / 'accepted.json')
        direction = dict(group=label, direction=i, arm=ee.ARMS[i],
                         p21d_index=int(inputs.arrays['index'][i]),
                         p21f_group_index=int(np.flatnonzero(p21f_groups[label] == i)[0]),
                         p21f_direction_universe=len(p21f_groups[label]),
                         p21f_joint_original=1,
                         ap192_p22_three_datasets=int(inputs.arrays['control'][i, control_index]),
                         native_piece_sha256=receipt['pieces'][str(i)],
                         p21f_piece_sha256=source_piece['native_piece'])
        directions.append(direction | ee.s.POLICY[ee.ARMS[i]])
        lost = exits(part)
        observed = quantities(part)
        delta = observed - observed[0]
        signs = np.stack((delta < -ep.TOL, delta > ep.TOL), axis=-1)
        absolute = np.abs(delta)
        families[label].add(lost, observed, signs, absolute, attribution(part))
        base_fields = dict(group=label, direction=i, arm=ee.ARMS[i], directions=1,
                           weighting='pair_equal')
        for m, precision in enumerate(ep.MODES):
            for k, quantity in enumerate(QUANTITIES):
                direction_baseline.append(dict(group=label, direction=i, arm=ee.ARMS[i],
                                               precision=precision, quantity=quantity,
                                               ap=observed[0, m, k, AP],
                                               auroc=observed[0, m, k, AUROC]))
        response, effects = [], []
        for cell, weight in zip(all_selected, weights):
            fields = dict(**base_fields, **cell.fields(), comparisons=len(cell.idx))
            count = lost[cell.idx].sum(axis=0)
            response.extend(outcome_rows(fields, means(lost, cell.idx, weight)[0], count))
            effects.extend(effect_rows(fields, observed[0], means(observed, cell.idx, weight)[0],
                                       means(signs, cell.idx, weight)[0],
                                       means(absolute, cell.idx, weight)[0]))
        tables.write(f'direction_exit/{i:03d}', response)
        tables.write(f'direction_effects/{i:03d}', effects)
    tables.write('directions', directions)
    tables.write('direction_baseline', direction_baseline)
    return families


def conditional_support(actors, counts):
    active = actors[counts > 0]
    return dict(condition_comparisons=int(counts.sum()), condition_pairs=len(active),
                condition_high_objects=len(np.unique(active[:, 0])),
                condition_low_objects=len(np.unique(active[:, 1])))


def family_report(tables, name, family, selected):
    n = family.directions
    effects, outcome, contribution, conditional, removed = [], [], [], [], []
    for cell in selected:
        idx = cell.idx
        weights = cell.weights()
        counts = family.exit[idx].sum(axis=0)
        any_exit = family.any_exit[idx].sum(axis=0)
        fields = dict(group=name, directions=n, **cell.fields(), comparisons=n * len(idx))
        exit_means = means(family.exit, idx, weights) / n
        after_means = means(family.values, idx, weights) / n
        change_means = means(family.change, idx, weights) / n
        absolute_means = means(family.absolute, idx, weights) / n
        attr_means = means(family.attrib, idx, weights) / n
        trigger = family.exit[:, :len(ep.MODES), LOW_AP]
        flipped = [conditional_support(cell.actors, trigger[idx, m])
                   for m in range(len(ep.MODES))]
        all_support = [conditional_support(cell.actors, np.full(len(idx), n))] * len(ep.MODES)
        conditional_mass = means(trigger, idx, weights) / n
        conditional_weighted = means(family.low_loss_attrib, idx, weights) / n
        denom = conditional_mass[..., None, None]
        flip_means = np.divide(conditional_weighted, denom,
                               out=np.full_like(conditional_weighted, np.nan), where=denom > 0)
        for w, method in enumerate(WEIGHTINGS):
            key = dict(**fields, weighting=method)
            for m, row in enumerate(outcome_rows(key, exit_means[w], counts)):
                outcome.append(dict(**row, assignments_with_any_joint_loss=int(any_exit[m])))
            effects.extend(effect_rows(key, family.values[0] / n, after_means[w],
                                       change_means[w], absolute_means[w]))
            full_mass = np.full(len(ep.MODES), 1.0 if len(idx) else np.nan)
            contribution.extend(attribution_rows(key, 'all', attr_means[w], full_mass,
                                                 all_support))
            conditional.extend(attribution_rows(key, 'low_ap_lost_in_precision', flip_means[w],
                                                conditional_mass[w], flipped))
        removed.extend(jackknife(cell, family, fields))
    tables.write(f'exits/{name}', outcome)
    tables.write(f'effects/{name}', effects)
    tables.write(f'attribution/{name}', contribution)
    tables.write(f'attribution_low_ap_lost/{name}', conditional)
    for start in range(0, len(removed), 1000):
        tables.write(f'leave_one_low/{name}_{start // 1000:02d}', removed[start:start + 1000])


def produce(tables, root, receipt, inputs, reader=ep.read_part):
    selection = list(cells(inputs.arrays))
    strata, actors = geometric_support(inputs.arrays, selection)
    tables.write('support', [cell.fields() for cell in selection])
    tables.write('strata', strata)
    tables.write('actor_support', actors)
    families = direction_report(tables, root, receipt, inputs, reader, selection)
    for label, family in families.items():
        family_report(tables, label, family, selection)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--input', type=Path, help='explicit signed run, including a smoke run')
    cli.add_argument('--dest', type=Path, default=HERE / 'results')
    cli.add_argument('--verify', action='store_true', help='rebuild and compare every file')
    args = cli.parse_args()
    dest = args.dest.resolve()
    root, receipt, inputs = ep.open_run(args.input)
    spec = ep.load(root / 'protocol.json')['spec']
    if dest == root or root in dest.parents:
        cli.error('place report tables outside the signed evidence run')
    if spec['smoke'] and Path('/tmp') not in dest.parents:
        cli.error('a smoke report requires an independent destination below /tmp')
    if not args.verify:
        dest.mkdir(parents=True, exist_ok=True)
    tables = Tables(dest, args.verify)
    produce(tables, root, receipt, inputs)
    tables.close(dict(schema=1, signed_run=root.name, stamp=receipt['stamp'],
                      accepted_sha256=ep.hashfile(root / 'accepted.json'),
                      report_sha256=ep.hashfile(Path(__file__)), smoke=spec['smoke'],
                      p21d_receipt=spec['p21d_receipt'], p21f_receipt=spec['p21f_receipt'],
                      p21f_stamp=spec['p21f_stamp'], source_routes='source_route.npy',
                      source_assignment='assignment.npy', source_ap192_matching='matching.npy',
                      p21f_direction_table='../exact_exchange/results/directions.csv',
                      p21f_image_table='../exact_exchange/results/images.csv',
                      p21f_strata_table='../exact_exchange/results/strata.csv',
                      p21f_assignments='../exact_exchange/results/assignments/',
                      comparison_denominator='pair count times original winning directions',
                      selected_condition='normalization follows the cell weighting and restriction to rows with low AP lost',
                      overlap='AP192 levels are nested; the same signed pair can enter several rows',
                      positive_denominators=dict(
                          high=int(np.count_nonzero(inputs.arrays['y'] & inputs.arrays['gate'])),
                          low=int(np.count_nonzero(inputs.arrays['y'] & ~inputs.arrays['gate'])),
                          whole=int(np.count_nonzero(inputs.arrays['y']))),
                      cutoff=ep.TOL,
                      low_equal='each supported low object has equal mass split across its partners',
                      high_equal='each supported high object has equal mass split across its partners',
                      after='the same comparison or endpoint after a single signed exchange',
                      direct_retained='signed difference of endpoints for a margin; raw terms for an endpoint',
                      step_actor='high and low refer to the original actor side in either edit order',
                      unit='metric proportion; multiply differences by 100 for percentage points'))
    print(f'P21g CSVs {len(tables.files)} directions {len(inputs.directions)} '
          f'assignments {spec["routes"]} verify {args.verify} {dest}', flush=True)


if __name__ == '__main__':
    main()
