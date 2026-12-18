"""P21d synthetic AP, AUROC, group lock and evidence checks."""
from contextlib import ExitStack
import io
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import ts_compute as c
import ts_metrics as m


def sklearn_pair(labels, score):
    return np.array([average_precision_score(labels, score), roc_auc_score(labels, score)])


class Metrics(unittest.TestCase):
    def test_shared_assignments_with_exact_and_merged_ties(self):
        rng = np.random.default_rng(42)
        y = np.r_[np.ones(6, dtype=np.int64), np.zeros(8, dtype=np.int64)]
        draws = np.zeros((c.m.DRAW_BLOCK + 5, len(y)), dtype=bool)
        for draw in draws:
            draw[rng.choice(np.arange(6), 3, replace=False)] = True
            draw[rng.choice(np.arange(6, len(y)), 4, replace=False)] = True
        x = rng.integers(-3, 5, len(y))/8 + rng.integers(0, 2, len(y))*1.e-8
        for score in (x, c.hc.m.rounded(x), np.zeros(len(y))):
            computed = m.assignment_metrics(y, score, draws)
            reference = np.array([[sklearn_pair(y[side], score[side])
                                   for side in (draw, ~draw)] for draw in draws])
            np.testing.assert_allclose(computed, reference, rtol=0, atol=1.e-15)
            np.testing.assert_allclose(m.score_metrics(y, score), sklearn_pair(y, score),
                                       rtol=0, atol=1.e-15)

    def test_classless_side_is_explicit_error(self):
        y = np.array([0, 0, 1, 1])
        with self.assertRaisesRegex(ValueError, 'both label classes'):
            m.assignment_metrics(y, y.astype(float), np.array([[False, False, True, True]]))

    def test_all_omissions_on_both_sides(self):
        y = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1])
        high = np.arange(len(y)) < 6
        x = np.column_stack((np.linspace(0, 2, len(y)), np.arange(len(y)) % 3 / 8))
        for side, keep in enumerate((high, ~high)):
            old = np.flatnonzero(keep)
            direct = []
            for full_x in (x, c.hc.m.rounded(x)):
                remain = [np.delete(old, i) for i in range(len(old))]
                reference = np.array([[sklearn_pair(y[j], full_x[j, col]) for j in remain]
                                      for col in range(2)])
                values = np.stack([c.hc.m.endpoint(y[keep], full_x[keep, col])[1] for col in range(2)])
                np.testing.assert_allclose(values, reference, rtol=0, atol=1.e-15)
                direct.append((values[1]-values[0]) * (1 if side == 0 else -1))
            diff = np.stack(direct)
            extremes, ids, counts = m.omission_summary(diff, old, y[keep])
            np.testing.assert_array_equal(extremes, np.stack((diff.min(axis=1), diff.max(axis=1)), -1))
            np.testing.assert_array_equal(ids, old[np.stack((diff.argmin(axis=1), diff.argmax(axis=1)), -1)])
            for label in (0, 1):
                np.testing.assert_array_equal(counts[:, :, label].sum(axis=-1), (y[keep] == label).sum())

    def test_stage_requires_each_side_each_resolution_and_each_whole_endpoint(self):
        point = np.ones((2, 2, 2))
        extremes = np.ones((2, 2, 2, 2))
        full = np.zeros((2, 4, 2))
        full[:, 2, 0] = 1.0
        np.testing.assert_array_equal(m.stage_flags(point, extremes, full), True)
        point[1, 1, 1] = m.TOL
        extremes[0, 1, 0, 0] = -1
        full[0, 1, 0] = 1.0
        np.testing.assert_array_equal(m.stage_flags(point, extremes, full),
                                      [True, False, False, True, True, False, False])

    def test_all_pair_regions_and_switch_margins(self):
        y = np.array([1, 0, 1, 0, 0, 1, 0, 1])
        high = np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=bool)
        x = np.array([[.375, 0], [0, 1], [.375, -.125], [.125, 1],
                      [.375, .375], [.25, -.125], [.375, .25], [.125, .5]])
        with_switch = np.column_stack((x, np.where(high, x[:, 1], x[:, 0])))
        rank_signs = [m.signs(y, x[:, j]) for j in range(2)]
        got = m.pair_contributions(y, x, rank_signs, m.pair_regions(y, high))
        want = np.zeros_like(got)
        order = ((True, True), (False, False), (True, False), (False, True))
        for p, n in itertools.product(np.flatnonzero(y), np.flatnonzero(1-y)):
            j = order.index((high[p], high[n]))
            signs = np.sign(with_switch[p]-with_switch[n]).astype(int) + 1
            for k, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
                want[k, j, signs[a], signs[b]] += 1
        np.testing.assert_array_equal(got, want)
        np.testing.assert_allclose(c.hc.m.margin_auc(got[1].sum(axis=0)),
                                   [roc_auc_score(y, with_switch[:, j]) for j in (0, 2)],
                                   rtol=0, atol=1.e-15)

    def test_oriented_random_counts_and_zero_tails(self):
        differences = np.broadcast_to(np.array([[0.0, 0.0], [.2, .1], [.1, -.2], [0.0, m.TOL],
                                                  [-.5, .4], [-m.TOL, 0]])[None, :, :, None, None],
                                       (3, 6, 2, 2, 2))
        out = m.summarize(differences)
        reverse = m.summarize(-differences)
        np.testing.assert_array_equal(out['random_observed'], 0)
        np.testing.assert_array_equal(out['random_exceed'][0, :, 0, 0], [2, 2])
        np.testing.assert_array_equal(out['random_tied'][0, :, 0, 0], [2, 2])
        np.testing.assert_array_equal(out['random_exceed'] + reverse['random_exceed'] + out['random_tied'], 5)
        np.testing.assert_array_equal(out['random_both'], 1)
        np.testing.assert_array_equal(out['random_both_tail'], 3)
        np.testing.assert_array_equal(out['random_all'], 1)
        np.testing.assert_array_equal(out['random_mean'], -reverse['random_mean'])


class Evidence(unittest.TestCase):
    def test_rank_ties_locked_groups_actual_switch_counts_and_determinism(self):
        truth = np.repeat(np.arange(3), 8)
        score = np.tile([0., 0., .125, .25, .25, .25+1.e-8, .5, 1.], 3)
        singleton = np.tile([True, True, True, False, False, True, True, True], 3)
        gate = np.array([np.tile([True, False] * 4, 3), np.tile([False, True] * 4, 3)])
        ranks, bands = c.rank.strata(score, truth)
        self.assertEqual(ranks[0], 1.5)
        np.testing.assert_array_equal(bands[:, 0], bands[:, 1])
        self.assertNotEqual(bands[-1, 4], bands[-1, 5])
        masks, changed, cells = c.assignments(truth, bands, singleton, gate, score)
        masks2, changed2, cells2 = c.assignments(truth, bands, singleton, gate, score)
        np.testing.assert_array_equal(masks, masks2)
        np.testing.assert_array_equal(changed, changed2)
        self.assertEqual(cells, cells2)
        np.testing.assert_array_equal(masks[:, :, 0], np.broadcast_to(gate[:, None], masks[:, :, 0].shape))
        locked = masks[..., ~singleton]
        np.testing.assert_array_equal(locked, np.broadcast_to(gate[:, None, None, ~singleton], locked.shape))
        for g in range(len(gate)):
            for j in range(len(c.LEVELS)):
                for k in range(len(c.TRUTH)):
                    selected = truth == k
                    np.testing.assert_array_equal(masks[g, j, :, selected].sum(axis=0), gate[g, selected].sum())
                    np.testing.assert_array_equal(changed[g, j, :, k],
                                                  (masks[g, j][:, selected] != gate[g, selected]).sum(1))
        self.assertGreater(changed[0, 0].max(), 0)
        self.assertTrue(all(p['exchangeable'] == 0 for p in cells if not (p['eligible_high'] and p['eligible_low'])))
        self.assertTrue(all(p['sampled_changed'] == 0 for p in cells if not p['exchangeable']))

    def test_synthetic_shards_independent_worker_replay_and_corruption(self):
        y = np.array([1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1])
        high = np.arange(len(y)) < 6
        gate = np.stack((high, np.roll(high, 2)))
        raw = np.array([np.arange(12) % 4, np.arange(12)[::-1] % 5, np.arange(12)[::-1] % 4]).T/8
        rng = np.random.default_rng(5)
        draws = np.broadcast_to(gate[:, None, None, :], (2, len(c.LEVELS), 13, len(y))).copy()
        for values in draws:
            for value in values:
                value[1:, :] = rng.permuted(value[1:, :], axis=1)
                for mask in value[1:]:
                    if min(y[mask].sum(), y[~mask].sum()) < 2:
                        mask[:] = value[0]
        dirs = ((0, 1), (1, 2))
        end_parts = ((0, 0, 2), (0, 2, 3), (1, 0, 2), (1, 2, 3))
        replacements = dict(COLUMNS=('left', 'right', 'AP192'), ASSIGNMENTS=13,
                            ENDPOINT_PIECES=end_parts, DIRECTION_PIECES=dirs, F=('F', 'R'),
                            I={'F': 0, 'R': 1}, FOCUS=('F', 'R'),
                            LOW=np.array([0, 1]), HIGH=np.array([1, 0]), AP192=2)

        def stable_array(path, value, verify):
            stream = io.BytesIO()
            np.save(stream, value, allow_pickle=False)
            if not path.exists() and not verify:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(stream.getvalue())
            self.assertEqual(path.read_bytes(), stream.getvalue())
            return c.hashfile(path)

        def write_json(path, value):
            self.assertFalse(path.exists())
            path.write_text(json.dumps(value), encoding='utf8')

        with tempfile.TemporaryDirectory(prefix='vtc-p21d-test-', dir='/tmp') as tmp, ExitStack() as stack:
            folder = Path(tmp)
            for k, v in replacements.items():
                stack.enter_context(patch.object(c, k, v))
            stack.enter_context(patch.object(c.s, 'GATE', np.array([0, 0])))
            stack.enter_context(patch.object(c.ov, 'pairs', lambda: (np.array([0]), np.array([1]))))
            stack.enter_context(patch.object(c.s.rs, 'stable_array', stable_array))
            stack.enter_context(patch.object(c, 'put', write_json))
            stack.enter_context(patch.object(c, 'END', float('inf')))
            c.parallel_parts(c.endpoint_part, end_parts, (folder, 'fake', False, y, gate, raw, draws), 2)
            c.parallel_parts(c.endpoint_part, end_parts, (folder, 'fake', True, y, gate, raw, draws), 1)
            bank = c.EndpointBank(folder, 'fake', gate)
            x = np.stack((raw, c.hc.m.rounded(raw)))
            static = np.array([[m.score_metrics(y, z) for z in values.T] for values in x]).transpose(1, 0, 2)
            signs = np.array([[m.signs(y, z) for z in values.T] for values in x])
            gates = [dict(index=g, high=h, images=(np.flatnonzero(h), np.flatnonzero(~h)))
                     for g, h in enumerate(gate)]
            regions = [m.pair_regions(y, h) for h in gate]
            params = (y, x, static, signs, gates, regions, bank)
            c.parallel_parts(c.direction_part, dirs, (folder, 'fake', False, *params), 2)
            c.parallel_parts(c.direction_part, dirs, (folder, 'fake', True, *params), 1)
            got = c.directions(folder, 'fake')
            np.testing.assert_allclose(got['random_observed'][0],
                                       np.broadcast_to(got['preference'][0], (len(c.LEVELS), 2, 2, 2)),
                                       rtol=0, atol=m.TOL)
            np.testing.assert_array_equal(got['preference'][0], -got['preference'][1])
            np.testing.assert_array_equal(got['random_exceed'][0] + got['random_exceed'][1] +
                                          got['random_tied'][0], c.ASSIGNMENTS-1)
            before, after = 0, 1
            expected = [sklearn_pair(y, a) for a in (raw[:, before], raw[:, after],
                       np.where(gate[0], raw[:, after], raw[:, before]), raw[:, 2])]
            np.testing.assert_allclose(got['full'][0, 0], expected, rtol=0, atol=1.e-15)
            np.testing.assert_array_equal(got['pair_transitions'][0, 0].sum(axis=(1, 2, 3)),
                                          int(y.sum()*(len(y)-y.sum())))
            previous = SimpleNamespace(metrics=got['metrics'][:, 0], extrema=got['extrema'][:, 0],
                                       omission_counts=got['omission_counts'][:, 0],
                                       extrema_query=got['extrema_query'][:, 0],
                                       transitions=got['pair_transitions'][:, :, 0, 0],
                                       heads=got['full'][:, :, [0, 2, 3], 0].swapaxes(1, 2)[..., None])
            p21 = np.array([[sklearn_pair(y, score) for score in (raw[:, a], raw[:, b],
                            np.where(high, raw[:, b], raw[:, a]), raw[:, 2])]
                            for a, b in ((0, 1), (1, 0))])
            audit = c.audit_directions(previous, dict(gate=gate, y=y, p21_points=p21,
                                      p22_joint=np.zeros((2, len(c.s.REF)), dtype=bool),
                                      p21_w_vs=np.zeros((2, 3, 2), dtype=bool)), got)
            self.assertEqual(audit['reverse_pairs'], 1)
            self.assertLessEqual(audit['p21_point_max_abs'], m.TOL)
            path = folder / c.direction_prefix(0) / 'stage.npy'
            path.write_bytes(path.read_bytes() + b'drift')
            with self.assertRaisesRegex(ValueError, 'receipt drift'):
                c.directions(folder, 'fake')
