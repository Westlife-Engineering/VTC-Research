"""P21f descriptive tables and exact attribution to the two actors in each swap."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import ee_compute as ee
from analysis6 import tabulate
from ee_compute import ARMS, FOCUS_IMAGES, LEVELS, OUT, TRUTH, groups, hashfile, require, s, se, ss

MAX_CSV_BYTES = 4_900_000
SWAP_ROWS = 4_000
JOINT = se.NAMES.index('joint')
MAJOR = tuple(se.NAMES.index(k) for k in ('high', 'low', 'both', 'whole', 'joint'))


class Tables:
    def __init__(self, root, verify):
        self.root = root
        self.verify = verify
        self.receipts = {}

    def write(self, title, rows):
        name = title + '.csv'
        require(name not in self.receipts and len(tabulate(rows)) < MAX_CSV_BYTES,
                f'P21f CSV limit or duplicate {name}')
        self.receipts[name] = s.checked_csv(self.root / name, rows, self.verify)

    def check_inventory(self):
        found = {str(p.relative_to(self.root)) for p in self.root.rglob('*.csv')}
        require(found == set(self.receipts), 'P21f report CSV inventory')

    def close(self, output, source):
        self.check_inventory()
        s.rs.fixed(output, dict(**source, csv=self.receipts), self.verify)


@dataclass(frozen=True)
class Interventions:
    data: dict
    cases: np.ndarray

    @property
    def assignments(self):
        return self.data['assignment'][self.cases]

    def select(self):
        hi = self.assignments[:, 0]
        match = self.data['matching'][self.cases].copy()
        match[0] = False
        truth = self.data['truth'][hi]
        return {(j, label): np.flatnonzero(match[:, j] & (truth == k))
                for j in range(len(LEVELS)) for k, label in enumerate(TRUTH)} | {
                    (j, 'all_truth'): np.flatnonzero(match[:, j]) for j in range(len(LEVELS))
                }

    def strata(self, level, label, selected):
        truth = self.data['truth']
        band = self.data['bands'][level]
        rows = np.flatnonzero(truth == TRUTH.index(label))
        if LEVELS[level] == 'exact':
            keys = np.unique(band[rows])
        else:
            keys = np.arange(int(LEVELS[level]))
        high, low = self.assignments[selected].T
        require(np.array_equal(band[high], band[low]), 'same-stratum table')
        for k in keys:
            members = rows[band[rows] == k]
            if len(members) and LEVELS[level] == 'exact':
                score = self.data['ap192'][members[0]]
            else:
                score = ''
            yield int(k), selected[band[high] == k], members, score


def category(rows, gate, singleton):
    return dict(images=len(rows), original_high=int(gate[rows].sum()),
                original_low=int((~gate[rows]).sum()),
                eligible_high=int((gate[rows] & singleton[rows]).sum()),
                eligible_low=int((~gate[rows] & singleton[rows]).sum()))


def support(n, high, low):
    if not n:
        return 'undetermined_zero'
    if min(high, low) < 2:
        return 'undetermined_sparse'
    return 'descriptive'


def image_support(n):
    return support(n, n, n)


def distribution(values, observed):
    if len(values):
        span = np.quantile(values, [.025, .5, .975])
        magnitude = dict(minimum=values.min(), q025=span[0], median=span[1], q975=span[2],
                         maximum=values.max(), mean=values.mean())
    else:
        magnitude = dict(minimum='', q025='', median='', q975='', maximum='', mean='')
    return dict(observed=observed, **magnitude, higher=int((values > observed).sum()),
                equal_count=int((values == observed).sum()), lower=int((values < observed).sum()),
                at_least=int((values >= observed).sum()))


class Counts:
    """Changes from the original assignment in a single roster of directions."""

    def __init__(self, flags, original):
        require(flags.shape[0] == len(original), 'direction membership')
        self.base = original.sum(0, dtype=np.int16)
        self.after = flags.sum(0, dtype=np.int16)
        self.lost = (~flags & original[:, None]).sum(0, dtype=np.int16)
        self.gained = (flags & ~original[:, None]).sum(0, dtype=np.int16)
        self.retained = self.base - self.lost
        self.net = self.gained - self.lost
        require(np.array_equal(self.after, self.retained + self.gained)
                and np.array_equal(self.after - self.base, self.net), 'outcome accounting')

    def summarize(self, selected, k):
        after = self.after[selected, k]
        loss = self.lost[selected, k]
        gain = self.gained[selected, k]
        return dict(**distribution(after, self.base[k]),
                    retained_total=int(self.retained[selected, k].sum()),
                    losses_total=int(loss.sum()), gains_total=int(gain.sum()),
                    net_total=int(self.net[selected, k].sum()),
                    any_loss=int(np.count_nonzero(loss)), any_gain=int(np.count_nonzero(gain)),
                    all_original_preserved=int(np.count_nonzero(loss == 0)),
                    gains_without_losses=int(np.count_nonzero((loss == 0) & (gain > 0))),
                    equal_count_turnover=int(np.count_nonzero((loss == gain) & (loss != 0))),
                    unchanged_roster=int(np.count_nonzero((loss == 0) & (gain == 0))))


def bitrows(flags, original):
    """Return packed group-local joint winners, losses and gains in direction CSV order."""
    return [np.packbits(x.T, axis=1, bitorder='little')
            for x in (flags, original[:, None] & ~flags, ~original[:, None] & flags)]


def write_inputs(tables, inputs, design, arms):
    data = inputs.arrays
    group_indices = groups()
    original = []
    for i in arms:
        arm = ARMS[i]
        prior = data['prior'][i]
        family = next(k for k in ('grid', 'scale', ss.FOCUS) if i in group_indices[k])
        original.append(dict(index=i, parent_index=ee.INDEX[i], group=family,
                             group_index=int(np.flatnonzero(group_indices[family] == i)[0]),
                             all_index=i if family != ss.FOCUS else '',
                             p21d_pass=int(prior[-1]), ap192_p22_three_datasets=int(
                                 data['control'][i, s.REF.index('AP192')]), **s.POLICY[arm]))
    tables.write('directions', original)
    images = []
    for i, row in enumerate(inputs.queries):
        images.append(dict(image=i, image_id=row['id'], group_id=row['group_id'],
                           image_sha256=row['sha256'], pixel_sha256=row['pixel_sha'],
                           source_revision=row['revision'], truth=TRUTH[data['truth'][i]],
                           original_side='high' if data['gate'][i] else 'low',
                           singleton=int(data['singleton'][i]), ap192=data['ap192'][i],
                           midrank=data['ranks'][i], focus=int(i in FOCUS_IMAGES),
                           **{f'band_{label}': data['bands'][j, i] for j, label in enumerate(LEVELS)}))
    tables.write('images', images)
    rows = []
    for i, (hi, lo) in enumerate(design.assignments):
        row = dict(assignment=design.cases[i], original_high=hi, original_low=lo,
                   truth=TRUTH[data['truth'][hi]] if i else 'observed',
                   **{f'match_{level}': int(data['matching'][design.cases[i], j])
                      for j, level in enumerate(LEVELS)})
        rows.append(row)
        if len(rows) == SWAP_ROWS or i + 1 == len(design.cases):
            tables.write(f'assignments/part_{i // SWAP_ROWS:02d}', rows)
            rows = []


def direction_tables(tables, arms, flags, selection):
    for offset in range(0, len(arms), 30):
        rows = []
        for ordinal in range(offset, min(offset + 30, len(arms))):
            i = arms[ordinal]
            before = flags[ordinal, 0]
            for (j, label), selected in selection.items():
                after = flags[ordinal, selected]
                row = dict(index=i, arm=ARMS[i], matching=LEVELS[j], truth=label,
                           exchanges=len(selected))
                for k, name in enumerate(se.NAMES):
                    wins = after[:, k].sum()
                    row.update({f'{name}_observed': int(before[k]), f'{name}_wins': wins,
                                f'{name}_lost': len(selected) - wins if before[k] else 0,
                                f'{name}_gained': 0 if before[k] else wins})
                rows.append(row)
        tables.write(f'direction_response/part_{offset // 30:02d}', rows)


def exchange_tables(tables, family, design, selection, counts, joint_bits):
    data = design.data
    assignments = design.assignments
    for j, label in enumerate(LEVELS):
        selected = np.r_[0, selection[j, 'all_truth']]
        for offset in range(0, len(selected), SWAP_ROWS):
            rows = []
            for i in selected[offset:offset + SWAP_ROWS]:
                high, low = assignments[i]
                row = dict(assignment=design.cases[i], original_high=high, original_low=low,
                           truth=TRUTH[data['truth'][high]] if i else 'observed',
                           band=data['bands'][j, high] if i else '',
                           high_ap192=data['ap192'][high] if i else '',
                           low_ap192=data['ap192'][low] if i else '',
                           focus_high=int(high in FOCUS_IMAGES), focus_low=int(low in FOCUS_IMAGES))
                for k in MAJOR:
                    name = se.NAMES[k]
                    row.update({name: counts.after[i, k], name + '_net': counts.net[i, k]})
                row.update(joint_retained=counts.retained[i, JOINT], joint_lost=counts.lost[i, JOINT],
                           joint_gained=counts.gained[i, JOINT],
                           joint_winners_bits_le=joint_bits[0][i].tobytes().hex(),
                           joint_lost_bits_le=joint_bits[1][i].tobytes().hex(),
                           joint_gained_bits_le=joint_bits[2][i].tobytes().hex())
                rows.append(row)
            tables.write(f'exchanges/{family}/{label}/part_{offset // SWAP_ROWS:02d}', rows)


def image_tables(tables, family, design, selection, counts):
    data = design.data
    assignment = design.assignments
    focus = []
    for j, label in enumerate(LEVELS):
        selected = selection[j, 'all_truth']
        order = ({}, {})
        for i in selected:
            for axis, image in enumerate(assignment[i]):
                order[axis].setdefault(int(image), []).append(i)
        rows = []
        for image, truth in enumerate(data['truth']):
            high = data['gate'][image]
            active = np.asarray(order[0 if high else 1].get(image, []), dtype=np.intp)
            row = dict(image=image, side='high' if high else 'low', truth=TRUTH[truth],
                       matching=label, band=data['bands'][j, image], ap192=data['ap192'][image],
                       partners=len(active), singleton=int(data['singleton'][image]),
                       support=image_support(len(active)), focus=int(image in FOCUS_IMAGES),
                       **counts.summarize(active, JOINT))
            # The exact opponents resolve through the exchange tables by the side and row.
            rows.append(row)
            if image in FOCUS_IMAGES:
                focus.append(dict(group=family, **row))
        tables.write(f'image_response/{family}/{label}', rows)
    return focus


def group_tables(family, n, design, selection, counts, margin):
    data = design.data
    assignments = design.assignments
    group_rows, strata_rows, effects = [], [], []
    for (j, label), selected in selection.items():
        high, low = assignments[selected].T
        nh, nl = len(np.unique(high)), len(np.unique(low))
        row = dict(group=family, directions=n, matching=LEVELS[j], truth=label,
                   exchanges=len(selected), high_actors=nh, low_actors=nl,
                   support=support(len(selected), nh, nl))
        for k, name in enumerate(se.NAMES):
            group_rows.append(dict(**row, condition=name, **counts.summarize(selected, k)))
        for h, mode in enumerate(ss.MODES):
            for k, key in enumerate(se.KEYS):
                original = margin[0, h, k]
                values = margin[selected, h, k]
                # Margin ties use P21d's tolerance. The other summaries count integer directions.
                stats = distribution(values, original)
                if len(values):
                    shift = values - original
                    stats.update(higher=int((shift > ss.TOL).sum()),
                                 equal_count=int((abs(shift) <= ss.TOL).sum()),
                                 lower=int((shift < -ss.TOL).sum()),
                                 at_least=int((shift >= -ss.TOL).sum()),
                                 mean_change=shift.mean())
                else:
                    stats['mean_change'] = ''
                effects.append(dict(**row, precision=mode, metric=key, **stats))
        if label == 'all_truth':
            continue
        for band, ids, members, ap192 in design.strata(j, label, selected):
            h, l = assignments[ids].T
            cell = category(members, data['gate'], data['singleton'])
            a, b = len(np.unique(h)), len(np.unique(l))
            strata_rows.append(dict(group=family, directions=n, matching=LEVELS[j], truth=label,
                                    band=band, exact_ap192=ap192, **cell, high_actors=a, low_actors=b,
                                    exchanges=len(ids), support=support(len(ids), a, b),
                                    **counts.summarize(ids, JOINT)))
    return group_rows, strata_rows, effects


def conditional_tables(tables, family, inputs, baseline, flags):
    data = inputs.arrays
    level, draw = data['condition_draws'].T
    counts = Counts(flags, baseline)
    summary = []
    rows = []
    for lv, idx in enumerate(ss.LEVELS):
        selected = np.flatnonzero(level == lv)
        for k, name in enumerate(se.NAMES):
            summary.append(dict(group=family, matching=LEVELS[idx], condition=name,
                                directions=len(baseline), draws=len(selected),
                                condition_on='P21e positive only, normal and micro unchanged',
                                **counts.summarize(selected, k)))
        for i in selected:
            row = dict(matching=LEVELS[idx], p21e_draw=draw[i],
                       other_pairs=data['condition_changes'][i])
            row.update({key: counts.after[i, j] for j, key in enumerate(se.NAMES)})
            row.update(joint_retained=counts.retained[i, JOINT], joint_lost=counts.lost[i, JOINT],
                       joint_gained=counts.gained[i, JOINT], joint_net=counts.net[i, JOINT])
            rows.append(row)
    tables.write(f'conditional_draws/{family}', rows)
    return summary


def produce(tables, inputs, cases, arms, reader):
    data = inputs.arrays
    design = Interventions(data, cases)
    selection = design.select()
    by = {family: np.flatnonzero(np.isin(arms, ids)) for family, ids in groups().items()}
    flags = np.empty((len(arms), len(cases), len(se.NAMES)), dtype=bool)
    conditional = np.empty((len(arms), len(data['condition_draws']), len(se.NAMES)), dtype=bool)
    sums = {family: np.zeros((len(cases), len(ss.MODES), len(se.KEYS))) for family in by}
    for ordinal, i in enumerate(arms):
        part = reader(i)
        response = ee.contrasts(part['metrics'], part['pairs'])
        require(np.array_equal(part['flags'], se.flags(response)), 'P21f native outcome flags')
        flags[ordinal] = part['flags']
        conditional[ordinal] = part['conditional_flags']
        for family, local in by.items():
            if ordinal in local:
                sums[family] += response
    if len(arms) == len(ARMS):
        ee.audit_baseline(flags[:, 0])
    write_inputs(tables, inputs, design, arms)
    direction_tables(tables, arms, flags, selection)
    aggregate, strata, effects, reference, focus, baseline = [], [], [], [], [], []
    for family, local in by.items():
        require(len(local) > 0, 'P21f report group support')
        scores = flags[local]
        starting = scores[:, 0]
        counts = Counts(scores, starting)
        for k, name in enumerate(se.NAMES):
            baseline.append(dict(group=family, directions=len(local), condition=name,
                                 original=counts.base[k]))
        bits = bitrows(scores[..., JOINT], starting[..., JOINT])
        exchange_tables(tables, family, design, selection, counts, bits)
        focus.extend(image_tables(tables, family, design, selection, counts))
        group, layers, margins = group_tables(family, len(local), design, selection, counts,
                                               sums[family] / len(local))
        aggregate.extend(group)
        strata.extend(layers)
        effects.extend(margins)
        reference.extend(conditional_tables(tables, family, inputs, starting, conditional[local]))
    for name, rows in (('baseline', baseline), ('groups', aggregate), ('strata', strata),
                       ('effects', effects), ('conditional_reference', reference),
                       ('focus_images', focus)):
        tables.write(name, rows)
    if len(arms) == len(ARMS):
        target = {(r['matching'], r['condition']): r for r in reference if r['group'] == 'scale'}
        require(target['1', 'joint']['maximum'] == 15 and target['1', 'joint']['at_least'] == 0
                and target['8', 'joint']['at_least'] == 167, 'P21e conditional comparator anchors')
    print('report: baseline both/joint',
          [(r['group'], r['condition'], r['original']) for r in baseline
           if r['condition'] in ('both', 'joint')], flush=True)


def main():
    cli = ArgumentParser()
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--verify', action='store_true')
    group.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    if args.smoke:
        inputs = ee.load_inputs()
        cases, parts = ee.smoke(inputs)
        with TemporaryDirectory(prefix='vtc-e006-p21f-report-', dir='/tmp') as scratch:
            path = Path(scratch)
            for verify in (False, True):
                tables = Tables(path, verify)
                produce(tables, inputs, cases, tuple(parts), parts.__getitem__)
                tables.check_inventory()
        return
    root, receipt, inputs = ee.open_run()
    tables = Tables(OUT, args.verify)
    produce(tables, inputs, np.arange(len(inputs.arrays['assignment'])),
            tuple(range(len(ARMS))), lambda i: ee.read_part(root, receipt, i))
    tables.close(ee.ARCHIVE / 'tables.json',
                 dict(run=root.name, stamp=receipt['stamp'],
                      accepted=hashfile(root / 'accepted.json')))
    print('accepted CSVs', len(tables.receipts), 'verify', args.verify, flush=True)


if __name__ == '__main__':
    main()
