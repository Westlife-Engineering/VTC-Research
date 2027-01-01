from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import location_splice as splice
from quality import Panel
from test_formal_stats import adaptive_predictions, make_row, prediction


class LocationSpliceTests(TestCase):
    def setUp(self):
        self.rows = [
            make_row('ties', 'visible', category='product-a'),
            make_row('strict', 'visible', category='product-b'),
            make_row('normal', 'normal'),
            make_row('invisible', 'invisible'),
        ]
        self.panel = Panel('dev1', 42, False, self.rows)
        for route in splice.ROUTES:
            baseline, raw, center, opposite, *_ = splice.names(route)
            for name in (baseline, raw, center, opposite):
                spec = dict(name=name, k=16, mode=route, which='AB')
                if name == baseline:
                    spec['model'] = dict(seed=42, weights=dict(step=384))
                else:
                    spec['model'] = dict(seed=42, weights=dict(step=96), head='p5', input_mode='peak')
                if name in (center, opposite):
                    spec['controls'] = dict(output_mode='centered' if name == center else 'centered_opposite')
                self.panel.specs[name] = spec
                preds = adaptive_predictions(name, self.rows)
                for row in self.rows:
                    for field in splice.ties.FIELDS:
                        qid = row['questions'][field]['question_id']
                        if field == 'loc' and row['visibility'] == 'visible':
                            values = ([2, 2, 0] if row['group_id'] == 'ties' else [2, 1, 0]
                                      ) if name == center else [0, 2, 1]
                            preds[qid] = prediction(name, row, field, values)
                        if name == center and field == 'vis':
                            values = [1, 2] if row['visibility'] != 'visible' else [2, 1]
                            preds[qid] = prediction(name, row, field, values)
                        if name == center and field == 'type':
                            preds[qid] = prediction(name, row, field, [0, 2, 1])
                        preds[qid].update(layout_id=f"{name}-{row['group_id']}",
                                          positions='same', spans=[[1, 17], [18, 34]], length=40)
                self.panel.pred[name] = preds
                self.panel.layout[name] = {
                    row['group_id']: dict(group_id=row['group_id'], view_id=row['view_id'],
                                          arm=name, layout_id=f"{name}-{row['group_id']}")
                    for row in self.rows
                }

    def test_location_reads_selected_source_and_preserves_visibility_and_type(self):
        splice.verify_predictions(self.panel)
        before = deepcopy(self.panel)
        pairs = splice.analyze(self.panel, draws=10)
        self.assertEqual(self.panel, before)
        self.assertEqual(len(pairs), 16)
        for route in splice.ROUTES:
            base, _, centered, _, only, opposite = splice.names(route)
            lookup = {(item['base'], item['other']): item for item in pairs}
            result = lookup[base, only]
            self.assertEqual(result['first_joint_net'], 2)
            self.assertEqual(result['strict_joint_net'], 1)
            self.assertEqual(result['first_joint_rescued_target_tie'], 1)
            self.assertEqual(result['first_loc_net'], 2)
            self.assertEqual(result['first_type_net'], 0)
            self.assertEqual(result['visible_recall_net'], 0)
            self.assertEqual(result['normal_fpr_net'], 0)
            self.assertEqual(result['invisible_fpr_net'], 0)
            self.assertEqual(result['normal_fpr_base'], 0)
            self.assertEqual(lookup[base, centered]['invisible_fpr_net'], 1)
            self.assertEqual(lookup[opposite, only]['first_joint_ci_hi'], 1.0)

    def test_mismatched_layout_coordinates_are_rejected(self):
        opposite = splice.names('wide')[3]
        pred = self.panel.pred[opposite]['ties-loc']
        pred['layout_id'] = 'wrong'
        with self.assertRaisesRegex(RuntimeError, 'prediction layout differs'):
            splice.verify_predictions(self.panel)
        pred['layout_id'] = self.panel.layout[opposite]['ties']['layout_id']
        pred['spans'] = [[2, 18], [19, 35]]
        with self.assertRaisesRegex(RuntimeError, 'different packed question'):
            splice.verify_predictions(self.panel)

    def test_incorrect_opposite_control_and_unmatched_batch_are_rejected(self):
        opposite = splice.names('wide')[3]
        self.panel.specs[opposite]['controls']['output_mode'] = 'centered_lr'
        with self.assertRaisesRegex(RuntimeError, 'wrong T1/P5 deployment'):
            splice.verify_models(self.panel)

        a = dict(split='dev1', module='study', action='evaluate', support_seed=42, reorder=False)
        config = dict(spec=dict(jobs=[a, dict(a, batch=1)]), manifests={})
        with patch.object(splice, 'gate'), patch.object(splice.e, 'read', return_value=config):
            with self.assertRaisesRegex(RuntimeError, 'one shared dev1 condition'):
                splice._preflight([Path('/attempt')])
            config['spec']['jobs'] = [dict(a, split='dev2')]
            with self.assertRaisesRegex(RuntimeError, 'dev1 evaluation only'):
                splice._preflight([Path('/attempt')])
