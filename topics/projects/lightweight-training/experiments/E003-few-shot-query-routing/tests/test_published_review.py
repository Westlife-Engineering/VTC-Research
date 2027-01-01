"""Reconcile the locked E003 tables and the counts in the report, without run caches."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from unittest import TestCase

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE / 'results' / 'confirmation'
SPLITS = ('dev1', 'dev2')
# Cumulative filters in results/confirmation/README.md, applied within each split and jointly.
EXPECTED = {
    SPLITS[:1]: (100, 51, 28, 11, 2, 2, 0),
    SPLITS[1:]: (100, 39, 21, 3, 0, 0, 0),
    SPLITS: (100, 23, 8, 2, 0, 0, 0),
}


def read(folder, name):
    source = 'manifest.json' if folder == 'overview' else 'source.json'
    expected = json.loads((ROOT / folder / source).read_bytes())['outputs'][name]
    file = ROOT / folder / name
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Published table changed: {file}')
    with file.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def contrast(r):
    return r['base'], r['other']


class PublishedReview(TestCase):
    def test_strata_reproduce_totals(self):
        focus = {tuple(k) for k in json.loads((HERE / 'configs/dev2-focus.json').read_bytes())}
        self.assertEqual(len(focus), 191)
        for split in SPLITS:
            main = {contrast(r): r for r in read(split, 'pairs.csv')}
            groups = defaultdict(list)
            for row in read(split, 'strata.csv'):
                groups[contrast(row), row['group']].append(row)
            expected = {(k, g) for k in focus for g in
                        ('by_camera', 'by_product', 'by_defect', 'by_mask_size', 'by_selection')
                        if g != 'by_selection' or all('pool' not in side for side in k)}
            self.assertEqual(groups.keys(), expected)
            for (key, group), sub in groups.items():
                with self.subTest(split=split, key=key, group=group):
                    self.assertEqual(len(sub), len({r['value'] for r in sub}))
                    fields = dict(n='n', rescued='rescued', lost='lost', retained='retained',
                                  base_count='before', net='net')
                    for column, total in fields.items():
                        self.assertEqual(sum(int(r[column]) for r in sub), int(main[key][total]), column)
                    for r in sub:
                        self.assertEqual(int(r['rescued']) - int(r['lost']), int(r['net']))
                        self.assertEqual(int(r['retained']) + int(r['lost']), int(r['base_count']))
                    if group in ('by_product', 'by_camera', 'by_selection'):
                        for field in ('normal', 'invisible'):
                            self.assertEqual(sum(int(r[field]) for r in sub), 48)
                            self.assertEqual(sum(int(r['delta_' + field]) for r in sub),
                                             int(main[key][field + '_fpr']))

    def load_overview(self):
        plan = json.loads((HERE / 'configs/dev2-selection.json').read_bytes())
        self.conditions = {r['tag']: r for r in plan['conditions']}
        self.review = {contrast(r): r['family'] for r in plan['deployment_pairs']}
        rows = read('overview', 'arms.csv')
        self.arms = {(r['split'], r['condition'], r['arm']): r for r in rows}
        self.assertEqual(len(self.arms), len(rows))
        self.assertEqual(set(self.arms), {(s, t, a) for t, r in self.conditions.items()
                                         for a in r['arms'] for s in SPLITS})
        self.assertEqual(len(self.arms), 2 * 989)
        self.pairs = read('overview', 'pairs.csv')
        self.assertEqual([list(contrast(r)) for r in self.pairs], self.conditions['main']['design']['pairs'])
        self.assertEqual({contrast(r): r['review_family'] for r in self.pairs if r['review_family']},
                         self.review)

    def test_all_condition_differences(self):
        self.load_overview()
        for t, item in self.conditions.items():
            planned = {tuple(k) for k in item['design']['pairs']}
            for split in SPLITS:
                prefix = split + '_' + ('' if t == 'main' else t + '_')
                for r in self.pairs:
                    k = contrast(r)
                    for column, field in (('net', 'visible_joint'), ('normal_fpr', 'normal_fpr'),
                                          ('invisible_fpr', 'invisible_fpr')):
                        value = r[prefix + column]
                        if k not in planned:
                            self.assertEqual(value, '')
                            continue
                        a, b = (int(self.arms[split, t, n][field]) for n in k)
                        self.assertEqual(int(value), b-a, (split, t, k, column))
                        if t == 'main' and field.endswith('_fpr'):
                            x, y = (int(self.arms[split, t, n]['threshold_' + field]) for n in k)
                            self.assertEqual(int(r[prefix + 'gate_' + field]), y-x)

    def stages(self, r, s):
        def n(field):
            return int(r[s + '_' + field])

        def alarms(tag):
            return max(n(tag + t + '_fpr') for t in ('normal', 'invisible')) <= 0

        repeats = all(n(t + '_net') > 0 and alarms(t + '_') for t in ('support', 's43', 's44'))
        stable = n('options_net') >= 0 and (not r[s + '_b1_net'] or n('b1_net') >= 0)
        equal = n('gate_normal_fpr') == n('gate_invisible_fpr') == 0
        cap = max(int(self.arms[s, 'main', k]['threshold_normal_fpr']) for k in contrast(r)) <= 4
        tests = [True, n('net') > 0, alarms(''), repeats, float(r[s + '_ci_lo']) > 0, stable, equal and cap]
        return tuple(all(tests[:i+1]) for i in range(len(tests)))

    def test_deployment_counts(self):
        self.load_overview()
        rows = [r for r in self.pairs if contrast(r) in self.review]
        self.assertEqual(len(rows), 100)
        for subset, expected in EXPECTED.items():
            flags = []
            for r in rows:
                row = tuple(map(all, zip(*(self.stages(r, s) for s in subset))))
                if subset == SPLITS:
                    self.assertEqual(row[4], r['raw_screen'] == 'strict_screen')
                    self.assertEqual(row[-1], r['expansion_screen'] == 'strict_screen')
                flags.append(row)
            self.assertEqual(tuple(map(sum, zip(*flags))), expected, subset)
        names = {name for pair in self.review for name in pair}
        self.assertEqual(len(names), 87)
        self.assertEqual([sum(int(self.arms[s, 'main', n]['threshold_normal_fpr']) > 4 for n in names)
                          for s in SPLITS], [0, 69])

    def test_positive_in_every_repeat(self):
        self.load_overview()
        review = {contrast(r): r for r in self.pairs if contrast(r) in self.review}
        by_tag = ('', 'support_', 'options_', 's43_', 's44_')
        repeated = {k for k, r in review.items()
                    if all(int(r[s+'_'+t+'net']) > 0 for s in SPLITS for t in by_tag)}
        self.assertEqual(repeated, {
            ('k16.wide_ab', 'k16.t2_wide_p5_peak_centered'),
            ('k16.r2_ab', 'k16.t2_r2_p5_peak'),
            ('k16.ct_single_ab', 'k16.t3_wide_p0'),
            ('k16.wide_ab', 'k16.early_vis_wide_ab'),
        })
        b1 = {k for k, r in review.items() if all(r[s+'_b1_net'] for s in SPLITS)}
        self.assertEqual(len(b1), 36)
        self.assertTrue(repeated <= b1)
        self.assertTrue(all(int(review[k][s+'_b1_net']) > 0 for k in repeated for s in SPLITS))

    def test_calibration_table(self):
        self.load_overview()
        file = ROOT / 'README.md'
        text = file.read_text(encoding='utf-8')
        for s in SPLITS:
            gate = {}
            for r in read('gate-'+s, 'gate-pairs.csv'):
                for side in ('base', 'other'):
                    name = r[side]
                    hits = r['visible_joint_'+side+'_count']
                    self.assertEqual(gate.setdefault(name, hits), hits)
            for label, name in (
                ('T1 完整', 'k256.full'), ('T1 Wide A', 'k16.wide_a'), ('T1 Wide AB', 'k16.wide_ab'),
                ('T2 Wide 去均值 P5', 'k16.t2_wide_p5_peak_centered'), ('T3 Wide AB', 'k16.t3_wide_p0'),
                ('T1 R2 AB', 'k16.r2_ab'), ('T2 R2 完整 P5', 'k16.t2_r2_p5_peak'),
                ('T3 R2 AB', 'k16.t3_r2_p0'), ('Wide AB 按题切换', 'k16.early_vis_wide_ab'),
            ):
                rows = [r.split(' | ') for r in text.splitlines() if r.startswith('| '+label+' | ')]
                self.assertEqual(len(rows), 1)
                row = rows[0]
                a = self.arms[s, 'main', name]
                self.assertEqual(float(row[1]), float(a['threshold']))
                values = [col.rstrip(' |').split(' / ')[SPLITS.index(s)] for col in row[2:]]
                self.assertEqual(values, [gate[name], a['threshold_visible_recall'],
                                          a['threshold_normal_fpr'], a['threshold_invisible_fpr'],
                                          format(float(a['auroc']), '.3f')])
