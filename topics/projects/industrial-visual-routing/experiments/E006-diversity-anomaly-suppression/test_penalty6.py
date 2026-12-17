import copy
import json
import unittest

import numpy as np

import penalty6 as beta
import routes


def _directed_neighbors(gram):
    local = np.zeros_like(beta.NEIGHBOR, dtype=beta.F32)
    source, offset = np.nonzero(beta.VALID)
    local[source, offset] = gram[source, beta.NEIGHBOR[source, offset]]
    return local


def _fixture():
    rng = np.random.default_rng(819)
    gram = rng.uniform(-0.35, 0.85, size=(beta.CELLS, beta.CELLS)).astype(beta.F32)
    np.fill_diagonal(gram, 1.0)
    a0 = rng.integers(0, 64, beta.CELLS).astype(beta.F32) / beta.F32(64)
    arms = tuple(arm.id for arm in beta._arms() if arm.id not in ("ST", "DY"))
    prior = routes.select_e005(sim=gram, a0=a0, methods=("ST", "DY"))
    native = routes.select_routes(sim=gram, a0=a0, config_ids=arms)

    def encode(order):
        return dict(selection_order=order.tolist(), selected=np.sort(order).tolist())

    identity = dict(source="VisA", split="test", id="example")
    s = dict(identity, micro=True, gold=1)
    history = dict(identity, a0=a0.tolist(), arms={arm: encode(order) for arm, order in prior.items()})
    row = dict(identity, outputs={arm: encode(order) for arm, order in native.orders.items()},
               route_diagnostics=native.diagnostics)
    return s, history, row, gram


def _one(rows, **values):
    return next(row for row in rows if all(row[key] == expected for key, expected in values.items()))


class PenaltyStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = _fixture()

    def test_real_route_code_and_four_aggregations_agree(self):
        sample, old, row, gram = self.fixture
        local = _directed_neighbors(gram)
        self.assertTrue(np.any(local != _directed_neighbors(gram.T)))
        study = beta.PenaltyStudy("VisA")
        study.add(sample, old, row, sim=local)
        study.add(dict(sample, id="normal", micro=False, gold=0), dict(old, id="normal"),
                  dict(row, id="normal"), sim=local)
        tables = study.tables()
        self.assertEqual(set(tables), {"beta_spatial", "beta_timing", "beta_stages", "beta_vs_dy"})
        json.dumps(tables, allow_nan=False)
        self.assertEqual({r["subset"] for r in tables["beta_vs_dy"]}, {"all", "micro", "normal"})
        self.assertEqual(len(tables["beta_vs_dy"]), 16 * 3)
        self.assertTrue(all(r["dataset"] == "VisA" for rows in tables.values() for r in rows))
        spatial = tables["beta_spatial"]
        selected = _one(spatial, subset="micro", arm="B6", population="selected", region="all")
        self.assertEqual(selected["decision_count"], 192)
        candidates = _one(spatial, subset="all", arm="B6", population="candidates", region="all")
        self.assertEqual(candidates["decision_count"], 2 * sum(range(385, 577)))
        corner = _one(spatial, subset="all", arm="B6", population="candidates", region="corner")
        self.assertEqual(corner["beta_at_one_rate"], 0)
        st = _one(spatial, subset="micro", arm="ST", population="selected", region="all")
        self.assertEqual(st["deduction_sum"], 0)
        dy = _one(spatial, subset="micro", arm="DY", population="candidates", region="all")
        self.assertEqual(dy["beta_at_one_rate"], 1)
        self.assertGreater(dy["deduction_sum"], 0)

        timeline = [r for r in tables["beta_timing"] if r["subset"] == "micro" and r["arm"] == "B4"]
        self.assertEqual(len(timeline), 192)
        self.assertEqual(timeline[0]["mean_deduction"], 0)
        self.assertEqual(timeline[0]["mean_cover"], 0)
        self.assertEqual(timeline[-1]["mean_beta"], 0.5)
        stages = [r for r in tables["beta_stages"] if r["subset"] == "micro" and r["arm"] == "B4"]
        self.assertEqual([(r["first_pick"], r["last_pick"]) for r in stages], list(beta.STAGES))
        self.assertAlmostEqual(sum(r["mean_stage_deduction"] for r in stages),
                               timeline[-1]["mean_cumulative_deduction"])
        paired = _one(tables["beta_vs_dy"], subset="micro", arm="B4")
        self.assertAlmostEqual(paired["mean_total_deduction_delta_vs_dy"],
                               timeline[-1]["mean_cumulative_deduction_delta_vs_dy"])
        paired_end = _one(tables["beta_vs_dy"], subset="all", arm="DY")
        self.assertEqual(paired_end["mean_overlap_at_192"], 192)
        self.assertEqual(paired_end["mean_total_deduction_delta_vs_dy"], 0)
        self.assertIsNone(paired_end["mean_first_divergence_pick"])

    def test_mismatched_saved_statistics_do_not_add_partial_image(self):
        sample, old, row, gram = self.fixture
        invalid = copy.deepcopy(row)
        invalid["route_diagnostics"]["B6"]["penalty"]["candidates"]["edge"]["deduction_sum"] += 0.03125
        study = beta.PenaltyStudy("VisA")
        with self.assertRaisesRegex(ValueError, "B6/candidates/edge: deduction_sum"):
            study.add(sample, old, invalid, sim=_directed_neighbors(gram))
        self.assertTrue(all(not records for records in study.tables().values()))
        with self.assertRaisesRegex(ValueError, "deduction_sum"):
            study.add(sample, old, row, sim=_directed_neighbors(gram.T))
        study.add(sample, old, row, sim=_directed_neighbors(gram))
        with self.assertRaisesRegex(ValueError, "duplicate beta test record"):
            study.add(sample, old, row, sim=_directed_neighbors(gram))

    def test_local_beta_counts_high_neighbors_and_covers_all_neighbors(self):
        arm = next(arm for arm in beta._arms() if arm.id == "B_local_count_scale_2")
        target = 25
        sources = [24, 26]
        picks = np.array(sources + [target], dtype=np.int64)
        order = np.r_[picks, np.setdiff1d(np.arange(beta.CELLS), picks)[:189]]
        contribution = np.zeros(beta.NEIGHBOR.shape, dtype=beta.F32)
        contribution[sources[0], 4] = 0.5
        anomaly = np.zeros(beta.CELLS, dtype=beta.F32)
        anomaly[target] = 0.4
        high = np.zeros(beta.CELLS, dtype=bool)
        high[sources[1]] = True
        steps, spatial, _ = beta._measure(arm, order, anomaly, contribution, high)
        np.testing.assert_array_equal(steps[:3, 2], [0.5, 0.5, 1.0])
        self.assertEqual(spatial[0, 2, 1], 1.0)
        self.assertEqual(spatial[1, 2, 1], 1.0)

    def test_off_grid_similarity_and_join_mismatch(self):
        sample, old, row, gram = self.fixture
        sim = _directed_neighbors(gram)
        sim[0, 0] = 0.25
        study = beta.PenaltyStudy("VisA")
        with self.assertRaisesRegex(ValueError, "invalid directed eight-neighbor Gram"):
            study.add(sample, old, row, sim=sim)
        with self.assertRaisesRegex(ValueError, "unmatched beta test record"):
            study.add(sample, dict(old, split="cal"), row, sim=_directed_neighbors(gram))


if __name__ == "__main__":
    unittest.main()
