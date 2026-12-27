"""Synthetic D118 checks only. No imports from the execution environment."""
from io import StringIO
import json
import unittest

import numpy as np

import paired
import peak_budget as pb


def sample(i, role="A"):
    positive = role == "A" and i % 3 != 0
    return dict(id=f"{role}{i}", dataset="d", product="p", group_id=f"{role}_{i}",
                role=role, label=int(positive), tiny=positive and i % 3 == 1,
                branch="H" if i % 2 else "L", short=float((11*i) % 8),
                long=float((3*i) % 6), tie=False,
                counts={pb.ALIGNED: int(i % 4 < 2)*2, pb.SHIFT: int(i % 5 == 0)*2})


class TestPeaks(unittest.TestCase):
    def test_fp64_and_tie(self):
        x = np.zeros((4, 576), np.float32)
        x[0, [3, 6, 12]] = 1.
        x[1, 12] = 2**-26
        self.assertEqual(pb.peaks(x), ((12, 3), (2+2**-26)*8, True))
        x[1, 3] = 2**-26
        self.assertEqual(pb.peaks(x)[::2], ((3, 12), False))
        rng = np.random.default_rng(44)
        x = rng.random((4, 576), dtype=np.float32)
        z = [sum(map(float, v)) for v in x.T]
        i, j = sorted(range(576), key=lambda k: (-z[k], k))[:2]
        self.assertEqual(pb.peaks(x), ((i, j), (z[i]+z[j])*8, False))
        for bad in (x.T, x.astype(float), -x, np.full_like(x, np.nan)):
            with self.assertRaises(AssertionError):
                pb.peaks(bad)

    def test_prefix(self):
        keep = list(range(575, 503, -1))
        counts = pb.retain((575, 504), keep)
        self.assertEqual(counts, {pb.ALIGNED: 2, pb.SHIFT: 0})
        self.assertEqual(pb.retain((287, 216), keep), {pb.ALIGNED: 0, pb.SHIFT: 2})
        self.assertFalse(pb.choose(pb.ALIGNED, "H", pb.retain((575, 503), keep)))
        for b in ("L", "H"):
            self.assertTrue(pb.choose(pb.ALIGNED, b, counts))
            self.assertFalse(pb.choose(pb.SHIFT, b, counts))
            self.assertEqual(pb.choose("b109_H_short", b, counts), b == "H")
        for bad in (keep[:71], [575]*72, keep[:-1]+[-1]):
            with self.assertRaises(AssertionError):
                pb.retain((0, 1), bad)

    def test_majority(self):
        items = [sample(i) for i in range(200)]
        def record():
            return next(r for r in pb.costs(items, {s["id"] for s in items})
                        if (r["dataset"], r["pool"], r["branch"], r["arm"]) ==
                        ("combined", "latency_A", "all", pb.ALIGNED))
        x = record()
        self.assertEqual((x["k_avg"], x["majority"]), (132., False))
        items[2]["counts"][pb.ALIGNED] = 2
        self.assertTrue(record()["majority"])

    def test_mixed_groups(self):
        records = [sample(i) for i in range(6)]
        for i, r in enumerate(records):
            r["group_id"] = str(i//2)
            if i >= 4:
                r["branch"] = "L"
        v, sims, detail = pb.draw(records, 99, np.random.default_rng(42))
        self.assertEqual(sims.shape, (2, 99, 6))
        self.assertTrue((sims[:, :, 4:] == v[:, None, 4:]).all())
        self.assertTrue((sims[:, :, ::2].sum(-1) == v[:, None, ::2].sum(-1)).all())
        self.assertTrue((sims[:, :, 1::2].sum(-1) == v[:, None, 1::2].sum(-1)).all())
        self.assertTrue((sims != v[:, None]).any())
        for trial in sims.transpose(1, 0, 2):
            moved = trial[0, 0] != v[0, 0]
            expected = [2, 3, 0, 1, 4, 5] if moved else list(range(6))
            np.testing.assert_array_equal(trial, v[:, expected])
        self.assertTrue(all(not r["movable"] for r in detail if r["L"] == 2))

    def test_recalibrate(self):
        rows = [sample(i) for i in range(9)]
        cal = [sample(i, "calibration") for i in range(20)]
        masks = np.array([[s["tiny"], bool(s["label"]), not s["label"]] for s in rows]).T
        def switches(seq):
            v = np.array([s["counts"][pb.ALIGNED] == 2 for s in seq])
            return v, np.stack([v, np.roll(v, 1), np.roll(v, 2)])
        da, dc = switches(rows), switches(cal)
        def selected(seq, choose):
            return np.array([s["short" if b else "long"] for s, b in zip(seq, choose, strict=True)])
        actual = selected(rows, da[0])
        old = sorted(s["long"] for s in cal)[18]
        cut = sorted(selected(cal, dc[0]))[18]
        threshold, table = pb.simulate(rows, cal, da, dc, masks, old)
        self.assertEqual(threshold, cut)
        for i in range(3):
            new = sorted(selected(cal, dc[1][i]))[18]
            score = selected(rows, da[1][i])
            calls = dict(A=score > cut, calibration=actual > new, both=score > new,
                         fixed_long=score > old)
            for mode, sim in calls.items():
                truth = actual > (old if mode == "fixed_long" else cut)
                original, counts = table[mode]
                for j, mask in enumerate(masks):
                    self.assertEqual(original[j], sum(mask & truth))
                    gain, loss = sum(mask & truth & ~sim), sum(mask & sim & ~truth)
                    if j == 2:
                        gain, loss = loss, gain
                    self.assertEqual(tuple(counts[i, j]), (sum(mask & sim), gain, loss))

    def test_against_paired(self):
        items = [sample(i) for i in range(12)]+[sample(i, "calibration") for i in range(20)]
        pred = {a: {} for a in pb.POLICIES}
        for r in items:
            for a, scores in pred.items():
                short = pb.choose(a, r["branch"], r["counts"])
                v = r["short" if short else "long"]
                hit = 1 if r["label"] else None
                scores[r["id"]] = v if r["role"] == "calibration" else (v, r["branch"], hit, hit, 1)
        d = dict(arms=list(pred), pairs=[[pb.ALIGNED, pb.LONG], [pb.SHIFT, pb.LONG]])
        summary, details = paired.quality({r["id"]: r for r in items}, pred, d, StringIO())
        result = pb.shuffle(items, 51, 42)
        self.assertEqual(result, pb.shuffle(items[::-1], 51, 42))
        strata, metrics, cuts = result
        json.dumps([strata, metrics], allow_nan=False)
        truth = {v["arm"]: v["numerator"] for v in summary["quality"]}
        for arm in pb.NEW:
            self.assertEqual(cuts["d", "p", arm], details["products"][0]["thresholds"][arm]["point"])
        for r in metrics:
            if r["shuffle"] != "fixed_long":
                self.assertEqual(r["observed"], truth[r["direction"]][r["metric"]])
        with self.assertRaises(ValueError):
            pb.shuffle(items+[items[0]], 5, 42)


if __name__ == "__main__":
    unittest.main()
