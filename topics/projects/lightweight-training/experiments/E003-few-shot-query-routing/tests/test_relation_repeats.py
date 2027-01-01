"""CPU-only synthetic checks for matched relationship permutations."""
from copy import deepcopy
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import engine as e
import quality
import relation_repeats as rr
from test_formal_stats import adaptive_predictions, make_row


class RelationshipRepeatsTests(unittest.TestCase):
    def setUp(self):
        self.weights = dict(weights='/synthetic/t1-s42/weights', sha256='a' * 64)
        self.fits = {'t1-s42': dict(final=self.weights, spec=dict(seed=42))}
        self.specs, self.pairs = rr.design()

    def test_arms_and_pairs(self):
        new = rr.arms(self.fits)
        self.assertEqual(len(new), 14)
        self.assertEqual(set(rr.SEEDS), set(range(4201, 4208)))
        self.assertEqual({arm['name'] for arm in new},
                         {f'k{k}.r2_shuffle_s{seed}' for seed in rr.SEEDS for k in (16, 64)})
        self.assertEqual([(arm['k'], arm['mode']) for arm in new],
                         [self.specs[arm['name']] for arm in new])
        self.assertTrue(all(arm['model'] == {'weights': self.weights, 'seed': 42}
                            and arm['which'] == 'AB' for arm in new))
        self.assertEqual(len(self.specs), 20)
        self.assertEqual(len(set(self.pairs)), 34)
        for k in (16, 64):
            base, wide = f'k{k}.r2_ab', f'k{k}.wide_ab'
            self.assertIn((wide, base), self.pairs)
            for seed in rr.PERMUTATIONS:
                shuffled = f'k{k}.{rr.shuffle_tag(seed)}'
                self.assertIn((base, shuffled), self.pairs)
                self.assertIn((wide, shuffled), self.pairs)

    def test_reject_unmatched_condition_and_denominator(self):
        rows = [dict(visibility=state) for state, size in rr.DENOMINATORS.items() for _ in range(size)]
        panel = quality.Panel('dev1', 42, False, rows)
        model = dict(seed=42, weights=self.weights)
        for name, (k, mode) in self.specs.items():
            panel.specs[name] = dict(name=name, k=k, mode=mode, model=model, which='AB')
            panel.pred[name] = {}
            panel.layout[name] = {}
        rr._validate(panel, self.specs)
        for key, value in (('weight', .5), ('which', 'BA'), ('position', 'shift'),
                           ('model', dict(seed=42, weights={'weights': 'wrong', 'sha256': 'b' * 64}))):
            altered = deepcopy(panel)
            altered.specs['k64.r2_shuffle_s4207'][key] = value
            with self.assertRaisesRegex(RuntimeError, 'changed matched condition'):
                rr._validate(altered, self.specs)
        panel.rows.pop()
        with self.assertRaisesRegex(RuntimeError, 'denominators'):
            rr._validate(panel, self.specs)

    def test_preflight_rejects_off_protocol_job_before_loading(self):
        with TemporaryDirectory() as tmp, patch('quality.collect') as collect:
            path = Path(tmp)
            job = dict(module='study', split='dev1', support_seed=42, reorder=True)
            e.write(path / 'config.json', dict(spec=dict(jobs=[job]), manifests={'dev1.jsonl': 'test'}))
            with self.assertRaisesRegex(RuntimeError, 'original dev1'):
                rr._collect([path], self.specs)
            collect.assert_not_called()

    def test_average_by_workpiece_and_rescue_overlap(self):
        panel, coverage = self._synthetic_panel()
        scored = panel.result(draws=0)
        compact = {name: {key: score['overall'][key]['numerator'] for key in rr.QA_METRICS}
                   for name, score in scored['arms'].items()}
        with patch('formal_stats._resampled_delta', wraps=rr.stats._resampled_delta) as bootstrap:
            detail, summary = rr._tables(panel, scored['thresholds'], coverage, compact)
        self.assertEqual(len(detail), 18)
        self.assertEqual(len(summary), 16)
        self.assertEqual((detail[0]['visible_joint'], detail[1]['visible_joint']), (2, 3))
        self.assertEqual((detail[1]['changed_layouts'], detail[1]['swapped_cells']), (5, 5))
        self.assertEqual((detail[1]['mask_hit_workpieces'], detail[1]['selected_positive_cells']), (1, 2))
        self.assertEqual((detail[2]['visible_joint_rescued'], detail[2]['visible_joint_lost']), (1, 1))
        joint = summary[0]
        self.assertEqual((joint['permutations_above'], joint['permutations_tied'], joint['permutations_below']),
                         (1, 6, 1))
        self.assertEqual(joint['workpieces_increased_any'], 1)
        self.assertEqual(joint['workpieces_increased_at_least_two'], 1)
        self.assertEqual(joint['workpieces_decreased_at_least_two'], 1)
        self.assertEqual(joint['mean_delta'], 0.0)
        delta, products, draws = bootstrap.call_args_list[0].args
        np.testing.assert_array_equal(delta, [0.25, -0.25, 0])
        np.testing.assert_array_equal(products, ['p1', 'p2', 'p2'])
        self.assertEqual(draws, 2000)
        self.assertEqual(joint['ci_lo'], -0.125)
        self.assertEqual(joint['ci_hi'], 0.25)

    def _synthetic_panel(self):
        rows = [make_row('rescue', 'visible', category='p1'),
                make_row('loss', 'visible', category='p2'),
                make_row('unchanged', 'visible', category='p2'),
                make_row('normal', 'normal', category='p1'),
                make_row('invisible', 'invisible', category='p2')]
        panel = quality.Panel('dev1', 42, False, rows)
        for row in rows:
            row['role'] = 'design'
        coverage = dict(mask_grid={row['group_id']: dict(occupied=[])
                                  for row in rows})
        coverage['mask_grid']['rescue']['occupied'] = [0, 1, 2]
        baseline_correct = {'loss', 'unchanged'}
        for name, (k, mode) in self.specs.items():
            correct = (baseline_correct | {'rescue'} if mode == 'r2_shuffle'
                       else {'rescue', 'unchanged'} if mode == 'r2_shuffle_s4201'
                       else {'unchanged'} if mode == 'r2_shuffle_s4202'
                       else baseline_correct)
            index = list(range(1, k + 1)) if mode == 'r2_shuffle' else list(range(k))
            panel.specs[name] = dict(name=name, k=k, mode=mode, which='AB',
                                     model=dict(seed=42, weights=self.weights))
            panel.layout[name] = {row['group_id']: dict(idx=index, shot=2) for row in rows}
            panel.pred[name] = adaptive_predictions(name, rows, correct=correct)
            for pred in panel.pred[name].values():
                pred['kq'] = k
        return panel, coverage

    def test_report_and_publishable_receipt_from_synthetic_panel(self):
        panel, coverage = self._synthetic_panel()
        masks = {row['group_id']: dict(cells={i: 1 for i in
                                             coverage['mask_grid'][row['group_id']]['occupied'] or [0]},
                                       main=0, pixels=1, quadrant_counts=[1, 0, 0, 0], tiny=True)
                 for row in panel.rows if row['visibility'] == 'visible'}
        for item in masks.values():
            item['pixels'] = item['quadrant_counts'][0] = len(item['cells'])
        panel.sources = [dict(path='/synthetic/attempt-01/worker-0', arms=list(self.specs))]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask = root / 'dev1-masks.jsonl'
            mask.write_text('synthetic mask manifest')
            (root / 'data-prep').mkdir()
            (root / '.ops-20270101').mkdir()
            e.write(root / 'data-prep' / 'mask-lock.json', dict(files={mask.name: dict(sha256=e.digest(mask))}))
            e.write(root / '.ops-20270101' / 'latest.json', dict(remaining=20))
            out, report = root / 'analysis', root / 'report'
            with patch.object(e, 'ROOT', root), patch.object(e, 'MAN', root), \
                    patch.object(rr, '_collect', return_value=panel), \
                    patch.object(rr, 'DENOMINATORS', dict(visible=3, normal=1, invisible=1)), \
                    patch('diagnostics._locked_masks', return_value=(masks, e.digest(mask))):
                rr.run(out, report, [])
            receipt = e.read(out / 'receipt.json')
            self.assertEqual(receipt['sources'], panel.sources)
            self.assertEqual(receipt['draws'], 2000)
            self.assertEqual(receipt['permutation_seeds'], list(rr.PERMUTATIONS))
            self.assertEqual(receipt['report']['sha256'], e.digest(report / 'receipt.json'))
            self.assertEqual(receipt['outputs'], {name: e.digest(out / name) for name in
                                                 ('relationship.csv', 'relationship-summary.csv')})
            self.assertEqual(len(e.read(report / 'receipt.json')['coverage']), 34)
            with (report / 'pairs.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 34)


if __name__ == '__main__':
    unittest.main()
