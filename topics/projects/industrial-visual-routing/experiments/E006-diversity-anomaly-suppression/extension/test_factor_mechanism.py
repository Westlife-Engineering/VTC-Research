"""CPU checks for the extension mechanism report and its evidence bindings."""

import base64
import copy
import json
import unittest

import numpy as np

from contract6 import packet
import factor_mechanism as fm
from mechanism6 import order_tables


A = np.arange(192, dtype=np.int16)
B = np.arange(192, 384, dtype=np.int16)
HISTORICAL = tuple(a for a in fm.ALL if a in fm.COMPRESSED)


def _item(order, score):
    return dict(selection_order=order.tolist(), selected=np.sort(order).tolist(),
                s=score, yes=score - 3.0, no=-3.0, position_hash="1" * 64, generated_ids=[4])


def _axes():
    return dict(rank_scale_fallback=0, rank_scale_fallback_steps=0, small_residual_fallback_cells=0)


def _cross():
    return {
        **{name: 0 for name in fm.COUNTS},
        **{name: 0.0 for name in (*fm.SAVED_SUMS, fm.MAXIMUM)},
    }


def _fixture():
    query, rows = [], []
    old_orders = np.repeat(A[None, None], 3 * len(HISTORICAL), axis=0).reshape(3, len(HISTORICAL), 192)
    old_orders[:, HISTORICAL.index("AP192")] = B
    scores = np.full((3, len(fm.COMBINED)), -1.0)
    scores[1, fm.COMBINED.index("AP192")] = 1.0
    new_on = A.copy()
    new_on[0], new_on[70] = 200, 0
    # Rows zero and seventy otherwise both contain the same target or duplicate an unneeded index.
    for i in range(3):
        sample = dict(id=f"image-{i}", source="VisA", split="test", category="b" if i == 2 else "a",
                      group_id=f"group-{i}", sha256=str(i) * 64, gold=int(i < 2), micro=i == 0)
        if i < 2:
            sample["target"] = [[0, 200], [1.0, 3.0]]
        ref = np.full(576, 0.5, dtype=np.float32)
        normal = np.linspace(0.5, 1.0, 576, dtype=np.float32)
        features = dict(ref16=packet(ref), residual10=packet(normal), top1024="2" * 64, distinct="3" * 64)
        outputs = {arm: _item(A, -1.0) for arm in fm.ADDED}
        if i == 0:
            outputs["K_2"] = _item(new_on, 1.0)
            scores[i, fm.COMBINED.index("K_2")] = 1.0
        rows.append(dict(sample, phase="test", image=sample["sha256"], features=features, outputs=outputs,
                         diagnostics={arm: _axes() if arm in fm.AXES else _cross() for arm in fm.ADDED},
                         parent_run=f"old-{i}", bank="bank", library="lib", mapping={"input": i}))
        query.append(sample)
    cuts = {cat: {arm: 0.0 for arm in fm.COMBINED} for cat in ("a", "b")}
    return query, scores, cuts, rows, old_orders


def _find(rows, **keys):
    return next(row for row in rows if all(row.get(k) == value for k, value in keys.items()))


class FactorMechanismTests(unittest.TestCase):
    def test_coverage_transitions_prefixes_and_empty_product(self):
        query, scores, cuts, rows, old = _fixture()
        tables = fm.analyze("VisA", query, scores, cuts, iter(rows), old, HISTORICAL)
        json.dumps(tables, allow_nan=False)
        prefixes = [_find(tables["factor_coverage"], arm="K_2", subset="micro", prefix=k) for k in (32, 64, 192)]
        self.assertEqual([x["area"] for x in prefixes], [0.75, 0.75, 1.0])
        self.assertEqual([x["all_cells"] for x in prefixes], [0, 0, 1])
        self.assertEqual([x["tp"] for x in prefixes], [None, None, 1])
        self.assertEqual(prefixes[-1]["full_but_missed"], 0)
        st = _find(tables["factor_selection_order"], arm="K_2", subset="micro", prefix=192)
        self.assertEqual((st["intersection_mean"], st["first_step_mean_if_changed_192"]), (191, 1))
        ap = _find(tables["factor_coverage_transitions"], left="K_2", right="AP192", subset="positive")
        self.assertEqual((ap["rescued"], ap["lost"], ap["rescued_gain_full"]), (1, 1, 1))
        self.assertEqual((ap["rescued_mean_area_delta"], ap["lost_mean_area_delta"]), (0.25, -0.5))
        empty = _find(tables["factor_coverage_by_product"], arm="K_2", subset="micro", category="b")
        self.assertEqual((empty["n"], empty["tp"], empty["area"]), (0, 0, None))
        l = next(a for a, pair in fm.AXES.items() if pair[0] == "L")
        missing = _find(tables["factor_selector_checks"], arm=l, subset="micro")
        self.assertEqual(missing["deduction_source"], "unrecorded")
        self.assertIsNone(missing["deduction_at_192"])
        audit = tables["factor_mechanism_audit"][0]
        self.assertEqual(audit["bound_new_scores"], 3 * 155)
        self.assertGreater(audit["same_set_score_comparisons"], 0)

    def test_directed_coverage_replay_matches_stepwise_reference(self):
        rng = np.random.default_rng(91)
        a0 = (rng.integers(0, 33, fm.CELLS) / 16).astype(np.float32)
        edges = (rng.integers(-4, 9, fm.NEIGHBOR.shape) / 8).astype(np.float32)
        edges[fm.NEIGHBOR == fm.CELLS] = 0
        order = np.stack([rng.permutation(fm.CELLS)[:192] for _ in range(2)])
        rank = order_tables(order, ref=0)[0]
        got, got_total = fm._base_coverage(rank, order, a0, edges)
        expected = np.empty_like(got)
        totals = np.zeros(2)
        for index, seq in enumerate(order):
            cover = np.zeros(fm.CELLS, dtype=np.float32)
            eligible = np.ones(fm.CELLS, dtype=bool)
            for step, win in enumerate(seq):
                expected[index, step] = cover[win]
                totals[index] += cover[eligible].sum(dtype=np.float64)
                eligible[win] = False
                for direction, target in enumerate(fm.NEIGHBOR[win]):
                    if target != fm.CELLS:
                        cover[target] = max(cover[target], max(np.float32(0), edges[win, direction]) * a0[win])
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(got_total, totals)

    def test_optional_parents_replay_linear_and_check_cross_deduction(self):
        query, scores, cuts, rows, old = _fixture()
        sample = query[1]
        ext = copy.deepcopy(rows[1])
        a0 = np.linspace(0.5, 1.0, 576, dtype=np.float32)
        edges = np.zeros(fm.NEIGHBOR.shape, dtype=np.float32)
        edges[0, 4] = 0.5
        edges[1, 3] = 0.875  # This reverse edge points back to an already selected cell.
        parent = dict(
            sample, run=ext["parent_run"], mapping=ext["mapping"], phase=ext["phase"], image=ext["image"],
            bank=ext["bank"], library=ext["library"], outputs={"ST": _item(A, -1.0), "AP192": _item(B, 1.0)},
            signals={"a0": packet(a0), "a2_block16": packet(a0), "a2_block24": packet(a0), "ap192": packet(0.75 * a0)},
            neighbor_cosines=base64.b64encode(edges.tobytes()).decode("ascii"),
        )
        for arm, spec in fm.NEW.items():
            fields = ext["diagnostics"][arm]
            for c in fm.C_SUMS:
                fields[c] = 0.25
            b = fm._beta(spec["b"], spec["strength"])
            fields["sum_min"] = float(b[1] * np.float32(0.25))
        args = ("VisA", [sample], scores[1:2], cuts, iter((ext,)), old[1:2], HISTORICAL)
        tables = fm.analyze(*args, parent_rows=iter((parent,)))
        l, (_, final) = next((a, p) for a, p in fm.AXES.items() if p[0] == "L")
        actual = _find(tables["factor_selector_checks"], arm=l, subset="positive")
        expected = float(np.float32(final / 191) * np.float32(0.25))
        self.assertEqual(actual["deduction_source"], "replayed")
        self.assertEqual(actual["sum_candidates_c0"], 0.25)
        self.assertEqual(actual["sum_min"], expected)
        self.assertEqual([actual[k] for k in fm.WEIGHTED], [4 * expected] * 3)
        cross = next(a for a, p in fm.NEW.items() if p["c"] == "base" and p["b"] == "fixed")
        ext["diagnostics"][cross]["sum_min"] += 0.1
        args = (*args[:4], iter((ext,)), *args[5:])
        with self.assertRaisesRegex(ValueError, "actual base deductions differ"):
            fm.analyze(*args, parent_rows=iter((parent,)))

    def test_rejects_score_drift_order_drift_and_truncated_stream(self):
        query, scores, cuts, rows, old = _fixture()
        with self.assertRaisesRegex(ValueError, "zip.*shorter"):
            fm.analyze("VisA", query, scores, cuts, iter(rows[:2]), old, HISTORICAL)
        wrong = scores.copy()
        wrong[0, fm.COMBINED.index("K_2")] = 0.5
        with self.assertRaisesRegex(ValueError, "score matrix differs"):
            fm.analyze("VisA", query, wrong, cuts, iter(rows), old, HISTORICAL)
        wrong = scores.copy()
        wrong[0, fm.COMBINED.index("AN")] = 0.5
        with self.assertRaisesRegex(ValueError, "same historical selected set changed score"):
            fm.analyze("VisA", query, wrong, cuts, iter(rows), old, HISTORICAL)
        rows[0]["outputs"]["K_2"]["selection_order"][1] = rows[0]["outputs"]["K_2"]["selection_order"][0]
        with self.assertRaisesRegex(ValueError, "repeated selected cell"):
            fm.analyze("VisA", query, scores, cuts, iter(rows), old, HISTORICAL)


if __name__ == "__main__":
    unittest.main()
