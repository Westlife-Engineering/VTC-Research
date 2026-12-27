"""No real study imports or data reads. Synthetic IDs, maps, products and predictions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from shuffle_risk import ARMS, MAPS, check_one, permute, read_maps, risk_rows, support


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synthetic():
    normal = np.zeros((4, 4, 576), np.float32)
    normal[:, 0, :2] = np.array([.25, .25, .5, .75])[:, None]
    maps = np.zeros((4, 576), np.float32)
    maps[0, 1:3] = .25
    preds = {}
    for arm in ARMS:
        preds[arm] = dict(original_r=.25, r=.25 if arm not in ("ff", "fg") else .4375,
                          steps=192 if arm in ("ag", "fg") else 2, branch="single",
                          action=arm, x=None, k=192, order=list(range(1, 193)))
    for arm, layers in (("merger-only", 1), ("P61-160510", 4)):
        preds[arm] = dict(maps_sha=hashlib.sha256(maps[:layers].tobytes()).hexdigest())
    return normal, maps, preds


class ShuffleTests(unittest.TestCase):
    def test_loo_ties(self):
        normal, maps, preds = synthetic()
        bank = support(normal)
        self.assertEqual(bank, ((.25, .25, .5, .75), .4375))
        self.assertEqual(check_one(maps, bank, preds), .25)
        normal[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            support(normal)

    def test_bad_signals(self):
        for arm, field, value in [("ag", "original_r", .5), ("ff", "r", .5), ("fg", "steps", 2),
                                  ("mean", "r", .75), ("af", "order", [1, 3]*96),
                                  ("P61-160510", "maps_sha", "bad"), ("merger-only", "maps_sha", "")]:
            normal, maps, preds = synthetic()
            preds[arm][field] = value
            with self.subTest(arm=arm, field=field), self.assertRaises(ValueError):
                check_one(maps, support(normal), preds)

    def test_permutation(self):
        entries = [(f"{ds}/{p}/{role}/{i:02}", ds, p, role, 0.01*i + (0.5 if role == "A" else 0.))
                   for ds in ("ds1", "ds2") for p in ("x", "y") for role in ("calibration", "A")
                   for i in range(24)]
        original = permute(entries)
        self.assertEqual(original, permute(entries[::-1]))
        results, strata = original
        self.assertEqual(len(strata), 8)
        self.assertEqual(len({s["seed_sha256"] for s in strata}), 8)
        for i in range(0, len(entries), 24):
            table = entries[i:i+24]
            self.assertEqual(sorted(results[r[0]] for r in table), sorted(r[-1] for r in table))
            one, _ = permute(table)
            self.assertEqual(one, {row[0]: results[row[0]] for row in table})
        self.assertEqual(set(results), {r[0] for r in entries})

    def test_ties_and_singleton(self):
        rows = [(str(i), "ds", "x", "A", .25) for i in range(50)]
        rows.append(("only", "ds", "y", "A", 1.))
        _, groups = permute(rows)
        self.assertEqual(groups[0]["changed"], 0)
        self.assertEqual(groups[0]["fixed_ids"] + groups[0]["tied_unmoved"], 50)
        self.assertEqual(groups[1]["fixed_ids"], 1)

    def test_guard(self):
        valid = ("i", "ds", "x", "A", 1.)
        for rows in ([], [valid, valid], [(*valid[:3], "B", 0.)], [(*valid[:4], float("nan"))]):
            with self.assertRaises(ValueError):
                permute(rows)

    def test_file_and_role(self):
        normal, maps, preds = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            sid = "synthetic-image"
            key = hashlib.sha256(sid.encode()).hexdigest()
            file = base / "cache/prompts" / key[:2] / (key + ".safetensors")
            file.parent.mkdir(parents=True)
            save_file(dict(zip(MAPS, maps)), str(file), metadata=dict(id=sid, bank="b", model="m"))
            rec = dict(id=sid, file=sha(file), signature={"n": 576}, image="img")
            actual = read_maps(base, sid, rec, "b", "m", sha)
            np.testing.assert_array_equal(maps, actual)
            with self.assertRaises(ValueError):
                read_maps(base, sid, rec, "other", "m", sha)
            with self.assertRaises(ValueError):
                read_maps(base, sid, dict(rec, file="bad"), "b", "m", sha)
            path = base / "synthetic.jsonl"
            sample = {sid: ("ds", "x", "A", "img")}

            def run():
                return list(risk_rows([path], sample, list(preds), {sid: rec},
                                      lambda *args: (actual, support(normal))))

            def write(rows):
                path.write_text("".join(json.dumps(p)+"\n" for p in rows))

            rows = [dict(id=sid, arm=a, role="A", sha256="img", n=576, **p) for a, p in preds.items()]
            write(rows)
            self.assertEqual(run(), [(sid, "ds", "x", "A", .25)])
            for r in rows:
                r.update(label=1, score=-99, hit=7)
            write(rows)
            self.assertEqual(run(), [(sid, "ds", "x", "A", .25)])
            for invalid in [rows[:-1], rows[::-1], rows*2, [], [dict(r, role="calibration") for r in rows]]:
                write(invalid)
                with self.assertRaises(ValueError):
                    run()


if __name__ == "__main__":
    unittest.main()
