"""Synthetic D96 score, source-order and old-cut checks. No study outputs."""
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np

import early_fields as ef
from control import digest
import map_store as maps


def normal(n):
    return np.random.default_rng(n).random((n, 4, 576), dtype=np.float32)


class Scores(unittest.TestCase):
    def test_parent_and_two_peaks(self):
        for n in (12, 32):
            bank = normal(n)
            x = np.concatenate([bank, normal(5)])
            got = ef.score(x, ef.fit(bank))
            self.assertEqual(tuple(got), ef.FIELDS)
            for v in got.values():
                self.assertEqual((v.dtype, v.shape), (np.float64, (n+5,)))
            for width, key in ((1, "PKB_m"), (4, "PKB_p")):
                fit = ef.old.fit(bank[:, :width])
                expected = [ef.old.policy(r[:width], fit, 192)[2]["PKB0131"] for r in x]
                np.testing.assert_array_equal(got[key], expected)
            for i, name in enumerate(("d8", "d16", "d24"), 1):
                ranked = np.sort(x[:, i].astype(float))
                np.testing.assert_array_equal(got[name], ranked[:, -2:].mean(1))
            zs = []
            for i in (1, 2):
                b = bank[:, i].astype(float)
                mu = np.median(b)
                zs.append((x[:, i].astype(float)-mu)/np.median(abs(b-mu)))
            expected = np.sort((zs[0]+zs[1])/2)[:, -2:].mean(1)
            np.testing.assert_array_equal(got["d8d16"], expected)

    def test_disjoint_peaks_and_floor(self):
        fit = ef.fit(np.zeros_like(normal(12)))
        x = np.zeros_like(normal(2))
        x[:, 1, :2] = 1
        x[0, 2, :2] = x[1, 2, 2:4] = 1
        x[:, 3, :2] = [1, np.nextafter(np.float32(1), np.float32(2))]
        got = ef.score(x, fit)
        np.testing.assert_array_equal(got["d8d16"], [1e8, 5e7])
        self.assertTrue(np.all(got["d24"] > 1))  # round only after promotion
        for v in (-0.1, 2.1, np.nan, np.inf):
            x[0, 1, 0] = v
            with self.assertRaises(AssertionError):
                ef.score(x, fit)
        with self.assertRaises(AssertionError):
            ef.fit(normal(12).astype(float))

    def test_cues_and_tied_cut(self):
        rows = [dict(dataset="D", product="p", role=r) for r in ["A"]+["calibration"]*20]
        v = np.array([1]+[0]*17+[1, 1, 2], float)
        scores = {"PKB_p": v, "PKB_m": -v}
        data = dict(cue_names=["PKB_p", "PKB_m", "ag_r"], cues=np.column_stack([v, -v, v]))
        base = dict(dataset="D", product="p", n_cal=20)
        summary = dict(thresholds=[
            dict(**base, arm="PKB_p", cut=dict(point=1), equal_cal=2, over_cal=1, tied_A=1),
            dict(**base, arm="PKB_m", cut=dict(point=0), equal_cal=17, over_cal=0, tied_A=0)])
        self.assertEqual(ef._witness(rows, data, scores, summary), 2)
        data["cues"][0, 0] = np.nextafter(1., 0.)
        with self.assertRaises(AssertionError):
            ef._witness(rows, data, scores, summary)
        data["cues"][0, 0] = 1
        summary["thresholds"][0]["over_cal"] = 3
        with self.assertRaises(AssertionError):
            ef._witness(rows, data, scores, summary)


class Source(unittest.TestCase):
    def test_signed_blocks_and_scatter(self):
        key = ("D", "p")
        bank = normal(12)
        fit = ef.fit(bank)
        support = {key: ef.score(bank, fit)}
        from pathlib import Path
        source = maps.Evidence.__new__(maps.Evidence)
        source.root = Path("synthetic")
        source.handles = {maps.folder(source.root, i)/maps.FILES[0]: BytesIO() for i in range(2)}
        source.index = {}
        rows, cache = [], {}
        for i in range(4):
            sid, shard = str(i), i % 2
            r = dict(dataset="D", product="p", role="calibration" if i == 0 else "A",
                     id=sid, sha256=sid)
            rows.append(r)
            sig = dict(grid=[24, 24], n=576, text_rows=37, visual_hash=sid)
            cache[sid] = dict(signature=sig, id=sid, image=sid, file="prompt")
            sim = np.zeros((12, maps.WIDTH), dtype=np.float32)
            sim[0, 576::4] = .5
            sim[1, 578::4] = .75
            sim[0, 577::4] = sim[1, 579::4] = 1
            sim[:, :576] = i/4
            meta = maps.save_block(source.handles[maps.folder(source.root, shard)/maps.FILES[0]], sim)
            x = np.full((4, 576), .5, np.float32)
            x[0] = 1-i/4
            source.index[sid] = dict(n=12, role=r["role"], key="D/p", id=sid, image=sid,
                support_index=None, physical=0, subsets={}, merger_check={}, cached="prompt",
                signature=digest(sig), visual=sid, maps=ef.sha_array(x), maxima=meta,
                shard=shard, template=ef.sha_array(np.ones(576, np.float32)))

        def collect():
            return ef._collect(rows[::-1], source, cache, {key: fit}, support, lambda: None)

        with source, patch.object(source, "read", wraps=source.read) as read:
            result, size = collect()
            self.assertEqual(size, 4*12*maps.WIDTH*4)
            self.assertEqual([c.args[0]["id"] for c in read.call_args_list], list("0213"))
            np.testing.assert_array_equal(result["d8"], [.5]*4)
            self.assertTrue(np.all(np.diff(result["PKB_m"]) > 0))
            q = source.index["1"]
            for obj, key1, value in [(q, "physical", 24), (q, "maps", "?"), (q, "role", "support"),
                                      (q, "support_index", 0), (q, "signature", "?"),
                                      (q["maxima"], "sha256", "?"), (q["maxima"], "offset", 4)]:
                with patch.dict(obj, {key1: value}), self.assertRaises(AssertionError):
                    collect()


if __name__ == "__main__":
    unittest.main()
