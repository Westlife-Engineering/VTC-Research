"""F3 score-only tests on artificial four-batch cohorts, independent of torch."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from e002 import inc_fuse as f, inc_fuse_stats as s

ARMS = ("arm.one", "arm.two")


def cohort(name, n_batches):
    rng = np.random.default_rng(n_batches)
    pairs = {}
    data = {(sup, arm): {} for sup in s.SUPPORTS for arm in (*ARMS, f.FEATURE)}
    for b in range(n_batches):
        for g in range(18):
            for i in range(2+(g+b) % 2):
                pid = f"{name}/{b}/{g:02d}/{i}"
                pairs[pid] = dict(batch=str(b), product=str(g), camera="C1", code="A", bin="tiny",
                                  support=dict(R1="a", R2="b"), normal=dict(view_id=pid+"N"),
                                  visible=dict(view_id=pid+"V"))
                for scores in data.values():
                    # Discrete values to force ties. Batch offsets make pooling detectable.
                    scores[pid] = tuple(20*b + rng.integers(0, 10, size=2) + [3, 0])
    return pairs, data


def save(folder, rows, folds):
    meta = dict(feature=f.FEATURE, targets=f.TARGETS, arms=ARMS, pairs=180,
                batches={str(i): 45 for i in range(4)}, sha={})
    for name, records in (("cases.csv", rows), ("folds.csv", folds)):
        path = folder/name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            writer.writeheader()
            writer.writerows(reversed(records))
        meta["sha"][name] = f.sha(path.read_bytes())
    (folder/"audit.json").write_text(json.dumps(meta))


def oracle(rows, indices, method):
    """Scalar evaluation after literally expanding the resampled product list."""
    result = np.zeros((len(indices), 4), bool)
    x = np.array([[[float(r[k+"_"+side]) for k in ("margin", "strength")] for side in ("v", "n")]
                  for r in rows])[indices]
    parts = np.array([(r["batch"], r["product"]) for r in rows])[indices]
    for batch, product in set(map(tuple, parts)):
        here = parts[:, 0] == batch
        same = parts[:, 1] == product
        train = x[here & ~same, 1]
        fn = f.transform(train, method)
        for j, target in enumerate(f.TARGETS):
            t = f.cutoff(fn(train), target)
            result[here & same, 2*j:2*j+2] = fn(x[here & same]) > t
    return result


class FusionStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pairs, data = cohort("x", 4)
        parent, prior = cohort("p", 1)
        rows, folds = f.evaluate(pairs, parent, data, prior, ARMS, s.SUPPORTS)
        cls.rows, cls.folds = [[r for r in group if r["method"] in ("m", "z")] for group in (rows, folds)]

    def test_repeated_products_and_paired_intervals(self):
        with TemporaryDirectory() as tmp:
            save(Path(tmp), self.rows, self.folds)
            pairs, cases, folds = s.load(Path(tmp), ARMS, {})
        ids = sorted(pairs)
        _, g = np.unique([pairs[i][1] for i in ids], return_inverse=True)
        weights = s.bootstrap(18, 9, 42)
        self.assertGreater(weights.max(), 1)
        scores = {}
        for arm, method in ((ARMS[0], "m"), (ARMS[0], "z"), (ARMS[1], "z")):
            for sup in s.SUPPORTS:
                key = arm, "batch", method, sup
                rows = [cases[key][i] for i in ids]
                flags, valid = s.decisions(rows, folds[key], g, weights, method, "batch")
                self.assertTrue(valid.all())
                for i, w in enumerate(weights):
                    repeat = np.repeat(np.arange(len(g)), w[g])
                    expected = oracle(rows, repeat, method)
                    np.testing.assert_array_equal(flags[i, repeat], expected)
                    scores[arm, method, sup, i] = expected
        table, audit = s.estimate(pairs, cases, folds, ARMS, ARMS, 9, 42)
        self.assertFalse(audit["skipped"])
        for ref, method in ((ARMS[0], "m"), (ARMS[1], "z")):
            for j, metric in enumerate(s.METRICS):
                def joint(arm, method, i):
                    a, b = [scores[arm, method, sup, i][:, j] for sup in s.SUPPORTS]
                    return (a & b if metric.startswith("hit") else a | b).mean()
                diff = [joint(ARMS[0], "z", i)-joint(ref, method, i) for i in range(len(weights))]
                row, = [r for r in table if r["policy"] == "batch" and r["support"] == "joint"
                        and r["method"] == "z" and r["arm"] == ARMS[0] and r["reference"] == ref
                        and r["metric"] == metric]
                self.assertAlmostEqual(diff[0], row["contrast"])
                self.assertEqual(row["count"]-row["ref_count"], row["add"]-row["drop"])
                np.testing.assert_allclose([row["lo"], row["hi"]], np.quantile(diff[1:], [.025, .975]),
                                           atol=1e-14)

    def test_missing_and_frozen(self):
        with TemporaryDirectory() as tmp:
            rows = [r for r in self.rows if not (r["arm"] == ARMS[1] and r["support"] == "R2")]
            save(Path(tmp), rows, self.folds)
            data = s.load(Path(tmp), ARMS, {})
        table, audit = s.estimate(*data, ARMS, ARMS, 24, 42)
        self.assertEqual(len(audit["skipped"]), 4)
        self.assertTrue(all(r["support"] == "R1" for r in table if ARMS[1] in (r["arm"], r["reference"])))
        pairs, cases, _ = data
        ids = sorted(pairs)
        _, g = np.unique([pairs[i][1] for i in ids], return_inverse=True)
        mult = s.bootstrap(18, 24, 42)[:, g]
        for r in table:
            if r["policy"] == "parent" and r["support"] != "joint" and not r["reference"]:
                saved = cases[r["arm"], "parent", r["method"], r["support"]]
                counts = mult @ np.array([int(saved[i][r["metric"]]) for i in ids])
                rates = counts / mult.sum(1)
                np.testing.assert_allclose([r["lo"], r["hi"]], np.quantile(rates[1:], [.025, .975]))

    def test_incomplete_parent_fit_only_blocks_affected_series(self):
        with TemporaryDirectory() as tmp:
            save(Path(tmp), self.rows, self.folds)
            data = s.load(Path(tmp), ARMS, {})
        key = ARMS[1], "parent", "z", "R1"
        next(iter(data[2][key].values()))["status"] = "partial_fit"
        table, audit = s.estimate(*data, ARMS, ARMS, 3, 42)
        self.assertEqual(audit["skipped"], [dict(key=key, absent=0, cases={}, folds={"partial_fit": 1})])
        supports = {(r["policy"], r["support"]) for r in table
                    if r["method"] == "z" and ARMS[1] in (r["arm"], r["reference"])}
        self.assertEqual(supports, {("batch", "R1"), ("batch", "R2"), ("batch", "joint"), ("parent", "R2")})

    def test_reject_corruption(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            save(tmp, self.rows + [self.rows[0]], self.folds)
            with self.assertRaisesRegex(ValueError, "duplicate case"):
                s.load(tmp, ARMS, {})
            (tmp/"cases.csv").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                s.load(tmp, ARMS, {})
            save(tmp, self.rows, self.folds)
            data = s.load(tmp, ARMS, {})
        for policy in ("batch", "parent"):
            rows = data[1][ARMS[0], policy, "m", "R1"]
            add, drop = [next(r for r in rows.values() if r["hit10"] == b) for b in ("0", "1")]
            add["hit10"], drop["hit10"] = "1", "0"
            with self.assertRaisesRegex(ValueError, "per-pair decision"):
                s.estimate(*data, ARMS, ARMS, 2, 42)
            add["hit10"], drop["hit10"] = "0", "1"


if __name__ == "__main__":
    unittest.main()
