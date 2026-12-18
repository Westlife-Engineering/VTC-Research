"""CPU regressions for the P8 and P16 D1 evidence comparison."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import d1_replay as replay


class D1ReplayTests(unittest.TestCase):
    def test_controls_match_lower_index_and_are_used_once(self):
        key = lambda i: ('VisA', 'candle', i)
        anchors = {key(i): {'same_set': '0' if i in (3, 5) else '1'} for i in (2, 3, 4, 5, 6)}
        anchors[('VisA', 'cashew', 3)] = {'same_set': '1'}
        self.assertEqual(replay.pair_cases(anchors), {key(3): key(2), key(5): key(4)})

    def test_neighbor_report_separates_permutation_and_membership(self):
        cpu = np.tile(np.arange(20), (2, 1))
        gpu = cpu.copy()
        gpu[0, 1:3] = gpu[0, 1:3][::-1]
        gpu[1, 9:11] = gpu[1, 9:11][::-1]
        ordered, missing = replay.neighbor_changes(cpu, gpu, 10)
        np.testing.assert_array_equal(np.argwhere(ordered), [[0, 1], [0, 2], [1, 9]])
        np.testing.assert_array_equal(np.argwhere(missing), [[1, 9]])
        refs = [dict(id='held'), dict(id='near')]
        cpu_d = np.tile(np.arange(20, dtype=np.float32), (2, 1)) / 16
        gpu_d = cpu_d + np.float32(.01)
        counts, rows = replay.neighbor_evidence('test', refs, 0, cpu, cpu_d,
                                                dict(indices=gpu, nearest=gpu_d),
                                                np.take_along_axis(cpu_d, gpu, axis=1), {})
        row = next(x for x in rows if x['site'] == 'top10_first_cpu_only' and x['rank'] == 10)
        self.assertEqual((row['query_cell'], row['cpu_row'], row['gpu_row']), (1, 9, 10))
        self.assertEqual((row['cpu_id'], row['gpu_id'], row['gpu_library_index']), ('near', 'near', 1))
        self.assertEqual((row['cpu_rank_of_gpu_row'], row['gpu_rank_of_cpu_row']), (11, 11))
        self.assertEqual(row['cpu_distance_of_gpu_row'], cpu_d[1, 10])
        self.assertEqual(row['gpu_distance_of_cpu_row'], gpu_d[1, 10])
        self.assertEqual(counts['top10_query_set_differences'], 1)
        self.assertEqual(counts['top20_query_set_differences'], 0)
        self.assertEqual(replay.bank_row(575, [dict(id='before'), *refs], 1)['id'], 'before')
        self.assertEqual(replay.bank_row(576, [dict(id='before'), *refs], 1)['id'], 'near')

    def test_matrix_metrics_keep_first_maximum_coordinate_and_signed_values(self):
        x = np.array([[0, 2], [4, 0]], np.float32)
        y = np.array([[0, 3], [3, 0]], np.float32)
        self.assertEqual(replay.matrix_metrics(x, y),
                         dict(max_abs=1., rms=np.sqrt(.5), differing_values=2,
                              row=0, col=1, cpu_value=2., gpu_value=3.))

    def test_swaps_trace_same_prefix_after_a_real_selector_divergence(self):
        rng = np.random.default_rng(72)

        def gram():
            x = rng.standard_normal((replay.CELLS, 16), dtype=np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            return x @ x.T

        p8, p16 = gram(), gram()
        p8_b, p16_b = np.float32(1) - p8, np.float32(1) - p16
        p8_r, p16_r = np.float32(1) - gram(), np.float32(1) - gram()
        a0 = np.full(replay.CELLS, .1, dtype=np.float32)
        cpu = replay.p8.selection(p8, p8_b, a0, p8_r)[0]
        gpu = replay.p8.selection(p16, p16_b, a0, p16_r)[0]
        rows, picks = replay.swapped_paths('test', dict(p8_cpu=(p8, p8_b), p16_gpu=(p16, p16_b)),
                                           dict(p8_cpu=p8_r, p16_gpu=p16_r, cpu_fixed_p16_neighbors=p8_r),
                                           dict(shared_gpu=a0, cpu_nearest=a0), cpu, gpu)
        self.assertEqual(len(rows), 12)
        first = replay.p8.difference(cpu, gpu)['first_different_step']
        self.assertEqual(picks, {'p8': cpu[first - 1], 'p16': gpu[first - 1]})
        for row in rows:
            self.assertEqual(row['common_prefix_length'], first - 1)
        observed = {(r['gram'], r['residual'], r['a0']): r for r in rows}
        left = observed['p8_cpu', 'p8_cpu', 'shared_gpu']
        right = observed['p16_gpu', 'p16_gpu', 'shared_gpu']
        self.assertEqual(left['common_prefix_next_cell'], picks['p8'])
        self.assertEqual(right['common_prefix_next_cell'], picks['p16'])
        self.assertGreaterEqual(left['p8_minus_p16_priority'], 0)
        self.assertLessEqual(right['p8_minus_p16_priority'], 0)
        self.assertEqual((left['vs_p8_same_order'], right['vs_p16_same_order']), (1, 1))

    def test_cohort_requires_order_evidence_even_when_sets_match(self):
        order = np.roll(np.arange(replay.BUDGET), 1)
        rec = dict(path=str(replay.R / 'sample.json.gz'), sha='receipt')
        prior = dict(id='sample', image='image', library='bank')
        fresh = dict(phase='full')
        anchor = dict(same_order='0', same_set='1', different_cells='0', first_different_step='1')
        scan = dict(order_sha256=replay.p8._order_hash(np.arange(replay.BUDGET)))
        args = (('VisA', 'cashew', 0), 'control', anchor, scan, rec, rec, prior, fresh, order, order)
        row = replay.cohort_row(*args)
        self.assertEqual((row['p16_vs_p8_same_order'], row['p16_vs_p8_same_set']), (0, 1))
        self.assertEqual(row['p16_vs_p8_first_different_step'], 1)
        totals = replay.summary([row])[0]
        self.assertEqual((totals['images'], totals['p16_vs_p1_same_order'], totals['p16_vs_p8_same_order']), (1, 1, 0))
        scan['order_sha256'] = replay.p8._order_hash(order)
        with self.assertRaisesRegex(ValueError, 'P8 anchor mismatch'):
            replay.cohort_row(*args)

    def test_publication_checks_size_and_rejects_changed_tables(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = Path(directory) / 'd1'
            tables = {'summary': [dict(images=876)]}
            with patch.object(replay, 'MAX_BYTES', 5):
                with self.assertRaisesRegex(ValueError, 'exceeds 5 MB'):
                    replay.publish(tables, path)
            self.assertFalse(path.exists())
            replay.publish(tables, path)
            replay.publish(tables, path, verify=True)
            (path / 'summary.csv').write_text('images\n2\n')
            with self.assertRaisesRegex(ValueError, 'table changed'):
                replay.publish(tables, path)
