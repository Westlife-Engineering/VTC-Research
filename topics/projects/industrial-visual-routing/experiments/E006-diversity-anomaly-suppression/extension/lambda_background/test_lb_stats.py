"""CPU-only synthetic checks for P29d point and paired table calculations."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock

import numpy as np

import lb_stats as s

lb = s.lb


def grid():
    gates = [dict(cell=f'H05-{k}', t=0.5) for k in lb.CODES]
    historical = [dict(pattern=''.join(map(str, t)), column=j, cell=g['cell'])
                  for g in gates for j, t in enumerate(lb.product(lb.LAM, repeat=3))]
    return [{k: str(v) for k, v in r.items()} for r in lb.grid_rows(gates, historical)]


def bootstrap_example():
    draws = {key: np.zeros((5, s.NREF + 3)) for key in lb.METRICS}
    draws['micro_tp'][1:, 0] = [2, 0, 2, 1]
    draws['micro_tp'][1:, 1] = [0, 2, 2, 1]
    draws['micro_tp'][1:, s.NREF] = [1, 1, 2, 2]
    draws['micro_tp'][1:, s.NREF + 1] = [0, 1, 3, 2]
    draws['fp'][1:, s.NREF + 1] = [0, 0, 1, 0]
    return draws


class TablesTest(TestCase):
    def test_same_draw_intersection_and_contrasts(self):
        draws = bootstrap_example()
        with mock.patch.object(s, 'REPS', 4):
            aux, individual = s.paired_controls(s.V, draws)
            point, win, counts = s.paired(s.V, draws, [s.NREF], [s.NREF + 1])
        self.assertEqual(individual[s.NREF, :2].tolist(), [2, 2])
        self.assertEqual(aux['best24'][s.NREF], 1)
        self.assertEqual(win[:, 0].tolist(), [True, False, False, False])
        self.assertEqual(tuple(int(c[0]) for c in counts), (1, 0, 2, 1))
        self.assertEqual(point['micro_tp'][:, 0].tolist(), [1, 0, -1, 0])

    def test_reading_masks_keep_synchronized_auroc_and_ap(self):
        panels = {
            s.V: {'bits': np.array([[31, 27, 29, 30, 28]], dtype=np.uint32)},
            s.M: {'bits': np.array([[30, 31, 30, 31, 24]], dtype=np.uint32)},
            s.K: {'bits': np.array([[31, 27]], dtype=np.uint32)},
        }
        # Raw alarm, raw AUROC, raw AP; then change only AP; then change AUROC.
        expected = [30, 26, 24, 24, 26, 26, 24, 24, 28, 24, 24, 24]
        self.assertEqual(s.joint_readings(panels).tolist(), [expected])

    def test_assignment_and_single_coordinate_edges(self):
        rows = grid()
        structure = s.structure(rows)
        gates = np.tile(np.arange(3, dtype=np.int8), (4, 1))
        aliases = s.route_owners(rows, gates)
        self.assertEqual(len(set(aliases)), len(lb.ACTIONS))
        self.assertEqual(aliases[len(lb.ACTIONS)], 0)
        self.assertEqual(rows[structure['all_B'][85]]['upper'], rows[85]['other'])
        self.assertEqual(len(list(s.factor_layout())), 39)
        for axis, label, candidates, controls in s.factor_layout():
            self.assertEqual(len(candidates), 900)
            for i, j in zip(candidates, controls, strict=True):
                a, b = rows[i], rows[j]
                self.assertEqual((a['cell'], a['low'], a['other']), (b['cell'], b['low'], b['other']))
                self.assertNotEqual(a['upper'], b['upper'])
                if axis == 'lambda':
                    self.assertEqual(a['background'], b['background'])
                else:
                    self.assertEqual(a['pattern'], b['pattern'])

    def test_main_conjunction_checks_screw_and_action_identity(self):
        rows = grid()
        pairs = s.effects.list_pairs(rows)
        first = pairs[:1]
        case = rows[first[0, 0]]['case']
        base = dict(raw_micro_both=1, raw_fp_both=0, rounded_micro_both=1,
                    rounded_fp_both=0, raw_no_screw=1, rounded_no_screw=0,
                    raw_improve=1, rounded_improve=1)
        a = {s.M: {'effects': {(case, key): base for key in s.effects.ALTS}},
             s.K: {'effects': {(case, key): dict(ap_delta=0) for key in s.effects.ALTS}},
             s.V: {'aux': {'best24': np.full(len(rows), 1000)}}}
        out = list(s.main_group_rows(rows, first, a))
        self.assertEqual([r['joint_pass'] for r in out], [0, 0, 0])
        self.assertEqual(out[0]['alternative_U_equals_B'], 1)
        self.assertEqual(out[0]['MVTec_both_improve'], 1)
        base['rounded_no_screw'] = 1
        self.assertEqual([r['joint_pass'] for r in s.main_group_rows(rows, first, a)], [1, 1, 1])
        mixed = next(p for p in pairs if rows[p[0]]['background'] == 'FO-FR-FO')
        self.assertNotEqual(rows[mixed[1]]['upper'], rows[mixed[1]]['other'])
        self.assertEqual(rows[mixed[3]]['upper'], rows[mixed[3]]['other'])

    def test_overview_uses_one_configuration_and_a_strict_majority(self):
        rows = grid()[:3]
        indices = np.arange(3)
        panels = {}
        rates = ((1001, 2000, 2000), (1001, 1000, 2000), (1001, 2000, 0))
        for dataset, retention in zip(s.DS, rates, strict=True):
            bits = np.full((3, 2 if dataset == s.K else 5), s.ALL, dtype=np.uint32)
            panels[dataset] = dict(bits=bits, points=np.zeros((3, len(s.QUALITY))),
                flags={k: np.ones(3, bool) for k in s.FLAGS}, aux=dict(best24=np.array(retention)),
                names=np.array([r['case'] for r in rows]), slots=indices + 24, routes=indices,
                structure={k: dict(point=np.zeros(3, bool), wins=np.zeros(3, int)) for k in s.STRUCTURE})
            panels[dataset]['structure']['all_simpler'] = np.zeros(3, int)
        overview = list(s.overview_rows(rows, panels, indices, {k: indices for k in s.STRUCTURE}))
        self.assertEqual([r['min_wins24'] for r in overview], [1001, 1000, 0])
        self.assertEqual([r['all_strict_majority'] for r in overview], [1, 0, 0])
        self.assertTrue(all(r['all_readings'] and r['readings_pass'] == 12 for r in overview))

    def test_factor_intervals_average_the_same_draw_over_held_contexts(self):
        rows = grid()
        axis, label, a, b = next(s.factor_layout())
        a, b = a[:2], b[:2]
        slots = np.full(len(rows), 24)
        slots[a] = [25, 26]
        q = np.zeros((27, len(s.QUALITY)))
        q[[25, 26], 0] = [1, 2]
        draws = {k: np.zeros((5, 27)) for k in lb.METRICS}
        draws['micro_tp'][1:, 25] = [0, 1, 2, 3]
        draws['micro_tp'][1:, 26] = [3, 2, 1, 0]
        collected, summary = {}, []
        with mock.patch.object(s, 'REPS', 4), mock.patch.object(s, 'factor_layout',
                return_value=[(axis, label, a, b)]):
            edges = list(s.factor_rows(s.V, rows, dict(slots=slots, quality=q), draws,
                                       dict(best24=np.zeros(27)), summary, collected))
        self.assertEqual(len(edges), 2)
        self.assertEqual([r['point_win'] for r in edges], [1, 1])
        self.assertEqual([r['draw_wins'] for r in edges], [3, 3])
        self.assertEqual(summary[0]['micro_tp_draw_low'], 1.5)
        self.assertEqual(summary[0]['micro_tp_draw_high'], 1.5)

    def test_csv_receipt_checks_contents_and_missing_outputs(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            rows = [dict(case=i, count=i + 1) for i in range(3)]
            actual = s.Tables(path, False)
            actual.add('scores', rows, chunk=2)
            self.assertEqual(list(actual.proofs), ['scores.csv', 'scores-002.csv'])
            verify = s.Tables(path, True)
            verify.add('scores', rows, chunk=2)
            self.assertEqual(actual.proofs, verify.proofs)
            with self.assertRaises(ValueError):
                verify.add('scores', rows[:1], chunk=2)
            with self.assertRaises(FileNotFoundError):
                verify.add('omissions', rows)
            self.assertFalse((path / 'omissions.csv').exists())


if __name__ == '__main__':
    main()
