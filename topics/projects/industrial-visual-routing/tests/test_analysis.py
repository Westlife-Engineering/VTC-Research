"""Small, non-experimental fixtures for the final table builders."""

from quality import *
from sklearn.metrics import roc_auc_score, average_precision_score
import unittest


class TestTables(unittest.TestCase):
    def test_calibrator(self):
        p = [0.1, 0.4, 0.1, 0.8, 0.8, 0.7]
        w = np.array([[1, 1, 1, 1, 1, 1], [15, 6, 0, 0, 0, 1], [7, 0, 2, 13, 3, 1]])
        got = bootstrap_cutoffs(p, w)
        self.assertEqual(list(got), [cutoff(np.repeat(p, z)) for z in w])

    def test_rank_macro(self):
        samples = []
        cals = []
        arms = {}
        calarms = {}
        for c in ("a", "b"):
            for j, x in enumerate([0, 1, 0, 1, 1, 0, 0, 1]):
                samples.append(
                    dict(id=c + str(j), category=c, group_id=c + str(j), gold=x, source="fixture")
                )
            for j in range(100):
                cals.append(dict(category=c, group_id=c + "cal" + str(j), gold=0))
        for l, per in [
            ("D", [0.1, 0.6, 0.9, 0.7, 0.5, 0.1, 0.5, 0.3]),
            ("C", [0.3, 0.5, 0.7, 0.1, 0.4, 0.5, 0.6, 0.2]),
        ]:
            rates = np.tile(per, 2)
            calarms[l] = [{"s": 0.4} for s in cals]
            arms[l] = [
                dict(
                    s=p,
                    ok=int((p > 0.4) == s["gold"]),
                    natural=1,
                    valid=1,
                    nt=1,
                    kv_bytes=4,
                    dense_threshold=0.4,
                    alarm=p > 0.4,
                    at_dense=p > 0.4,
                    threshold=0.4,
                    k=spec(l).k,
                    n=576,
                )
                for p, s in zip(rates, samples, strict=True)
            ]
        stats, out = matched_values(
            samples,
            arms,
            cals,
            calarms,
            weights(samples, 40),
            dict(source="fixture", scale="demo"),
            None,
        )
        for label, a in arms.items():
            p = column(a, "s")
            y = column(samples, "gold")
            self.assertAlmostEqual(stats[label]["auroc"][0], roc_auc_score(y, p))
            self.assertAlmostEqual(stats[label]["ap"][0], average_precision_score(y, p))
            self.assertAlmostEqual(stats[label]["recall"][0], (p[y == 1] > 0.4).mean())
            self.assertAlmostEqual(stats[label]["fpr"][0], (p[y == 0] > 0.4).mean())
        self.assertEqual(len(out["quality"]), 2)

    def test_tables(self):
        # Only pilot rows and artificial metadata, no industrial model answers.
        for d in ("TRODO", "KSDD2"):
            samples = prepared(d, "pilot")
            if d == "TRODO":
                samples = samples + [dict(samples[0], gold=None, id="unique", group_id="unique")]
            by = {}
            for l in ["D", "Z", "U", "B", "C", "L", "N", "Q", "LD", "LP", "UD", "UP"]:
                items = []
                for s in samples:
                    a = spec(l)
                    r = dict(
                        k=a.k,
                        n=a.n,
                        arm=l,
                        source=d,
                        nt=3,
                        kv_bytes=4,
                        raw="122",
                        gold=s["gold"],
                        numeric=s.get("numeric"),
                        stop="eos",
                        selected=list(range(a.k)),
                    )
                    if d == "TRODO":
                        r.update(reading(r))
                    else:
                        r.update(valid=1, s=0.1, alarm=1, at_dense=1, ok=int(s["gold"]), natural=1)
                    if s["gold"]:
                        r.update(coverage(s, r))
                    items.append(r)
                by[l] = items
            meta = dict(source=d, scale="fixture")
            masks = slices(samples)
            w = weights(samples, 80)
            tables = pair_tables(samples, by, masks, w, meta)
            if d == "TRODO":
                stats, tab = trodo_values(samples, by, w, meta, masks)
                self.assertEqual(tab["quality"][0]["verified"], 64)
            self.assertGreater(len(tables["transitions"]), 10)
            self.assertTrue(
                any(x["arm"] == "LD-LP" and x["reference"] == "UD-UP" for x in tables["slice_ci"])
            )
            for t in tables["transitions"]:
                self.assertEqual(t["gain"] + t["loss"], 0)
                self.assertEqual(t["both_right"] + t["both_wrong"], t["n"])


if __name__ == "__main__":
    unittest.main()
