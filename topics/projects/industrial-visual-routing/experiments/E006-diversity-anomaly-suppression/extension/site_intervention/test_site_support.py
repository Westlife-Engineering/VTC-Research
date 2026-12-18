"""CPU tests for P17 support tables and the independent position check."""

import hashlib
import unittest

import numpy as np

import site_routes as routes
import site_support as support
from contract6 import packet


def position_digest(rows):
    return hashlib.sha256(rows.astype('<i8').tobytes()).hexdigest()


def synthetic_mapping():
    # Build the model's three position axes column by column for one 48x48 image grid.
    start, end = 2, 578
    columns = [(p, p, p) for p in range(start)]
    columns.extend((start, start + y, start + x) for y in range(24) for x in range(24))
    columns.extend((p, p, p) for p in range(start + 24, start + 24 + 35))
    positions = np.asarray(columns, dtype='<i8').T
    mapping = dict(input_ids=[12] * start + [support.IMAGE_TOKEN] * 576 + [34] * 35,
                   grid=[[1, 48, 48]], position_hash=position_digest(positions))
    return mapping, positions, start, end


def response(order, positions, start, stop, score=1.):
    order = order.tolist()
    selected = sorted(order)
    keep = [*range(start), *(start + i for i in selected), *range(stop, positions.shape[1])]
    length = support.TEXT_ROWS + routes.BUDGET
    return dict(selected=selected, selection_order=order, position_hash=position_digest(positions[:, keep]),
                raw='Yes', yes=score, no=0., s=score, first_id=1, generated_ids=[1], nt=1, stop='eos',
                layer_lengths=[length] * 28, kv_shape=[1, 4, length, 128],
                kv_bytes=28 * 2 * 4 * length * 128 * 2)


class SupportTests(unittest.TestCase):
    def test_masked_mrope_retains_original_positions_in_raster_order(self):
        mapping, expected, start, stop = synthetic_mapping()
        positions, first, last = support.position_grid(mapping)
        self.assertEqual((first, last), (start, stop))
        np.testing.assert_array_equal(positions, expected)
        ordering = np.arange(191, -1, -1)
        output = response(ordering, expected, start, stop)
        support.check_readout(output, ordering, positions, first, last)
        wrong = np.r_[np.arange(first), first + ordering, np.arange(last, positions.shape[1])]
        output['position_hash'] = position_digest(positions[:, wrong])
        with self.assertRaisesRegex(ValueError, 'selected P17 M-RoPE'):
            support.check_readout(output, ordering, positions, first, last)
        mapping['position_hash'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'full P17 M-RoPE'):
            support.position_grid(mapping)

    def test_same_set_requires_entire_answer_and_canonical_aliases(self):
        mapping, positions, start, stop = synthetic_mapping()
        ap = np.arange(576, dtype=np.float32)
        signal = ap.astype(np.float64)
        baseline = routes.ap192_order(ap)
        orders, diag = routes.choose(ap, signal)
        control = response(baseline, positions, start, stop)
        outputs = {a: response(orders[a], positions, start, stop) for a in routes.ARMS}
        aliases = {a: diag[a]['same_set_as'][:] for a in routes.ARMS}
        top6 = int(np.isin(np.argsort(-signal)[:6], baseline).sum())
        row = dict(mapping=mapping, baseline=dict(ap=packet(ap), signal=packet(signal),
                                                  order=baseline.tolist(), top6=top6),
                   forward_order=list(routes.ARMS), outputs=outputs, diagnostics=diag,
                   same_sets=dict(aliases=aliases))
        values = np.ones(len(support.COLUMNS))
        _, _, _, _, same = support.check_trace(row, control, values)
        self.assertTrue(all(other_add for _, _, _, other_add in same))
        first = routes.ARMS[0]
        outputs[first]['raw'] = 'Different'
        with self.assertRaisesRegex(ValueError, 'same input returned'):
            support.check_trace(row, control, values)
        outputs[first]['raw'] = 'Yes'
        aliases[first].clear()
        with self.assertRaisesRegex(ValueError, 'same-set identity'):
            support.check_trace(row, control, values)

    def test_development_arm_deltas_include_ties(self):
        y = np.array([False, True, False, True])
        x = np.zeros((4, len(support.COLUMNS)))
        x[:, 1] = y
        rows = list(support.development_rows(x, y))
        self.assertEqual([r['arm'] for r in rows], list(support.COLUMNS))
        self.assertEqual(rows[0]['ap'], .5)
        self.assertEqual(rows[0]['auroc'], .5)
        self.assertEqual(rows[1]['ap_difference'], .5)
        self.assertEqual(rows[1]['auroc_difference'], .5)

    def test_normal_tail_shift_and_paired_delta_are_distinct(self):
        x = np.zeros((2, len(support.COLUMNS)))
        x[:, 0] = [0., 10.]
        x[:, 1] = [10., 0.]
        first = next(support.normal_rows(dict(dataset='ALL'), x))
        self.assertEqual(first['ap192_score_std'], 5.)
        self.assertEqual(first['ap192_score_q95'], 9.5)
        self.assertEqual(first['ap192_score_nearest_rank_q95'], 10.)
        self.assertEqual(first['q95_difference'], 0.)
        self.assertEqual(first['paired_delta_q95'], 9.)
        self.assertEqual(first['paired_delta_nearest_rank_q95'], 10.)
        self.assertEqual((first['positive'], first['negative'], first['unchanged']), (1, 1, 0))

    def test_contrast_families_cover_all_doses(self):
        rows = list(support.contrast_design())
        self.assertEqual(len(rows), 42 + 28 + 21)
        self.assertEqual(len({labels for labels, _, _ in rows}), len(rows))
        self.assertTrue(all(set(arms) <= set(routes.ARMS) and sum(w) == 0 for _, arms, w in rows))
        x = np.zeros((2, len(support.COLUMNS)))
        x[:, support.COLUMNS.index('SITE_1_critical_signal')] = [2., 4.]
        table = list(support.contrast_rows(dict(dataset='ALL'), x))
        influence = next(row for row in table
                         if (row['contrast'], row['remove'], row['k']) == ('interaction', 'placebo', 1))
        self.assertEqual(influence['paired_delta_mean'], 3.)
        self.assertEqual(influence['ap_difference'], '')


if __name__ == '__main__':
    unittest.main()
