from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ap_trace import analyze, deletion_stats, effects
from artifacts import publish, table
from trace_lower import (CURVE_PREFIX, DELETE_HEADER, MODES, RANK_HEADER, DatasetInputs,
                         analyze_dataset)


def brute(y, high, score):
    """Independent inclusive comparison of each positive with every ranked image."""
    if not y.any():
        return np.full(3, np.nan)
    parts = [Fraction(0), Fraction(0)]
    for i in np.flatnonzero(y):
        included = score >= score[i]
        parts[int(high[i])] += Fraction(int((included & y).sum()), int(included.sum()) * int(y.sum()))
    return np.array([*parts, sum(parts)], dtype=float)


class APTests(unittest.TestCase):
    def test_full_tie_blocks_and_two_orders(self):
        y = np.array([1, 1, 0, 0], bool)
        high = np.array([1, 0, 0, 0], bool)
        base = np.array([2., 3., 2., 1.])
        lower = np.array([2., 1., 1., 3.])
        ranks, deleted = analyze(y, high, base, lower)
        self.assertEqual([r.at_or_above_pos[0] for r in ranks], [2, 2, 1, 1])
        self.assertEqual([r.at_or_above_neg[0] for r in ranks], [1, 1, 1, 1])
        self.assertEqual([r.tied_neg[0] for r in ranks], [1, 0, 1, 0])
        delta, normal, anomaly = effects([r.ap[1] for r in ranks])
        self.assertAlmostEqual(delta, -1/12)
        self.assertAlmostEqual(normal, 0.)
        self.assertAlmostEqual(anomaly, delta)
        self.assertAlmostEqual(deleted[3, 0], 1/6)
        self.assertAlmostEqual(deleted[3, 1], 5/24)
        self.assertEqual(deletion_stats(delta, deleted[~y, 0])["sign_reversals"], 1)
        self.assertEqual(deletion_stats(normal, deleted[~y, 1])["sign_reversals"], 0)
        self.assertEqual(deletion_stats(normal, deleted[~y, 1])["from_zero"], 2)

    def test_deletion_matches_brute_force_with_ties_and_empty_groups(self):
        rng = np.random.default_rng(1123)
        for n in range(2, 21):
            for high_pct in (0., .5, 1.):
                y = rng.random(n) < .4
                y[:2] = (True, False)
                high = rng.random(n) < high_pct
                base = rng.integers(-2, 3, size=n).astype(float)
                lower = np.where(high, base, rng.integers(-2, 3, size=n))
                normal = np.where(~y & ~high, lower, base)
                anomaly = np.where(y & ~high, lower, base)
                ranks, deleted = analyze(y, high, base, lower)
                states = (base, normal, anomaly, lower)
                for r, score in zip(ranks, states, strict=True):
                    np.testing.assert_allclose(r.ap, brute(y, high, score), rtol=0, atol=1e-13)
                    for i in range(n):
                        use = np.arange(n) != i
                        np.testing.assert_allclose(r.deleted_ap[i], brute(y[use], high[use], score[use]),
                                                   rtol=0, atol=1e-13)
                expected = effects([r.deleted_ap[:, 1] for r in ranks])
                np.testing.assert_allclose(deleted, np.column_stack(expected[:2]), atol=1e-13, rtol=0)

    def test_denominator_and_reject_moving_high_scores(self):
        y = np.array([1, 0, 0], bool)
        high = np.array([1, 0, 0], bool)
        same = np.ones(3)
        ranks, deleted = analyze(y, high, same, same)
        np.testing.assert_array_equal(ranks[0].credit, [1/3, 0., 0.])
        self.assertTrue(np.isnan(deleted[0]).all())
        self.assertEqual(deletion_stats(0., deleted[y, 0])["defined"], 0)
        with self.assertRaisesRegex(ValueError, "score swap"):
            analyze(y, high, same, same * 2)


class Rows:
    def __init__(self):
        self.values = []

    def write(self, row):
        self.values.append(row)


class OutputTests(unittest.TestCase):
    def test_product_macro_rollup_and_detail(self):
        ds = "fixture"
        grid = (0., 1., 2., 4.)
        pairs = [(f"B{j}", f"L{j}") for j in range(len(grid))]
        q = [dict(category=cat, id=str(i), sha256="1" * 64, gold=gold)
             for i, (cat, gold) in enumerate(zip("aaaabbbb", (1, 1, 0, 0, 1, 0, 1, 0), strict=True))]
        labels = np.array([r["gold"] for r in q], bool)
        levels = np.array([[3, 3, 1, 0], [3, 2, 1, 0], [3, 1, 1, 0], [3, 0, 0, 0]] * 2)
        lower = np.maximum(0, levels - (levels < 3))
        rng = np.random.default_rng(42)
        base_scores = rng.integers(0, 4, size=(len(q), len(grid), len(MODES))).astype(float)
        lower_scores = np.where((levels != lower)[:, :, None],
                                rng.integers(0, 4, size=base_scores.shape), base_scores)
        scores = np.stack((base_scores, lower_scores), axis=-1)
        endpoints = ("endpoint0", "endpoint1", "endpoint2", "endpoint3")
        selected = np.stack((levels, lower), axis=-1)
        quality, curves, products, transfers = {}, {}, {}, {}
        average_delta = {mode: [] for mode in MODES}
        for j, (t, pair) in enumerate(zip(grid, pairs, strict=True)):
            high = levels[:, j] == 3
            for arm, state in zip(pair, ("base", "lower"), strict=True):
                curves[ds, arm] = dict(rule=state, base=pair[0], threshold=t)
            for k, (mode, prefix) in enumerate(MODES.items()):
                public = CURVE_PREFIX[mode]
                for place, arm in enumerate(pair):
                    local = []
                    for cat, subset in (("a", slice(4)), ("b", slice(4, 8))):
                        y, h = labels[subset], high[subset]
                        parts = brute(y, h, scores[subset, j, k, place])
                        products[cat, prefix + arm] = dict(ap=parts[2], normal=(~y).sum(), positive=y.sum())
                        local.append(parts)
                        if mode == "answer":
                            changed = place * (levels[subset, j] != lower[subset, j]).sum()
                            transfers[cat, arm] = dict(base=pair[0], top_pos=(h & y).sum(), top_n=h.sum(),
                                                        drop=0, level_change=changed, endpoint_change=changed,
                                                        low_ap=parts[0], high_ap=parts[1])
                    mean = np.mean(local, axis=0)
                    quality[prefix + arm,] = dict(ap=mean[2])
                    curves[ds, arm][public + "ap"] = mean[2]
                    if mode == "answer":
                        curves[ds, arm].update(low_ap=mean[0], high_ap=mean[1])
                first, last = [curves[ds, arm] for arm in pair]
                last[public + "d_ap"] = last[public + "ap"] - first[public + "ap"]
                if mode == "answer":
                    for metric in ("low_ap", "high_ap"):
                        last["d_" + metric] = last[metric] - first[metric]
                if 1 <= t <= 3:
                    average_delta[mode].append(last[public + "d_ap"])
        central = {mode: dict(delta=np.mean(v)) for mode, v in average_delta.items()}
        public_central = {(ds, mode): row for mode, row in central.items()}
        data = DatasetInputs(q, levels, lower, selected, endpoints, scores, quality, products,
                             transfers, central, {})
        sinks = {k: Rows() for k in ("products", "overall", "deletion_summary", "high_positive", "leave_one_out")}
        analyze_dataset(data, ds, grid, pairs, curves, public_central, sinks)
        self.assertEqual(len(sinks["products"].values), 2 * 3 * 6)
        self.assertEqual(len(sinks["overall"].values), 3 * 6)
        self.assertEqual(len(sinks["deletion_summary"].values), 3 * 3 * 6 * 4)
        self.assertEqual(len(sinks["high_positive"].values), int(((levels == 3) & labels[:, None]).sum()) * 3)
        self.assertEqual(set(sinks["high_positive"].values[0]), set(RANK_HEADER))
        self.assertEqual(set(sinks["leave_one_out"].values[0]), set(DELETE_HEADER))
        details = [r for r in sinks["leave_one_out"].values if r["score"] == "answer" and r["gold"] == 0
                   and r["threshold"] in (1., 2.)]
        expected = [sum(r["high_ap_delta_shift"] for r in details if r["id"] == row["id"]) / 4
                    for row in q if not row["gold"]]
        result = next(r for r in sinks["deletion_summary"].values if r["score"] == "answer"
                      and r["scope"] == "central_1_to_3" and r["category"] == "ALL"
                      and r["target"] == "high_ap_delta" and r["label"] == "normal")
        self.assertEqual(result["defined"], 4)
        self.assertAlmostEqual(result["shift_min"], min(expected))
        self.assertAlmostEqual(result["shift_max"], max(expected))

    def test_gzip_and_receipt_publication_is_immutable(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            published = root / "dest" / "rank.csv.gz"
            for attempt in ("first", "again", "verify"):
                source = root / (attempt + ".csv.gz")
                with table(source, ("image", "value")) as out:
                    out.write(dict(image="some,image", value=0.75))
                publish([(source, published)], verify=attempt == "verify")
            wrong = root / "wrong.csv.gz"
            with table(wrong) as out:
                out.write(dict(image="other", value=0.5))
            unused = root / "dest" / "unused.csv.gz"
            with self.assertRaisesRegex(ValueError, "byte verification"):
                publish([(wrong, unused), (wrong, published)], verify=False)
            self.assertFalse(unused.exists())
            with self.assertRaisesRegex(ValueError, "byte verification"):
                publish([(wrong, published)], verify=True)


if __name__ == "__main__":
    unittest.main()
