"""U1. Synthetic CPU checks with every donor, support, arm, menu and side."""
import csv
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from e002 import inc_shared_stats as u
from e002.config import digest
from e002.inc_account import table


def cases():
    for p, size in enumerate([3]*10 + [4]*8):
        for j, s, r, a, t in product(range(size), u.SUPPORTS, u.ROLES, u.ARMS, u.TARGETS):
            i = f"p{p}_{j}"
            x = a[:-1].removeprefix("d")
            normal = r == "normal"
            cross = (x, t) in (("b", "ts"), ("t", "b"))
            effect = -2 if cross and not normal else 2
            if a.startswith("d"):
                effect /= 2
            if x in ("bt", "j"):
                effect = 0
            score = 1 + effect*((a[-1] == "+") - (a[-1] == "-"))
            correct = int(j == 0)
            if a in ("b+", "t+") and cross and not normal:
                correct = int(j == 3)
            none = correct if normal else (1-correct)
            yield dict(pair_id=i, donor_id=f"p{p}_{(j+1)%size}", product=f"p{p}", camera="C2",
                       batch="one", bin="large", code="A", role=r, view_id=i+r, support=s, arm=a, target=t,
                       score=score, separation=-score if normal else score if t == "b" else 5,
                       correct=correct, none=none, invalid=0, tie=0, changed_tie=0,
                       strict_correct=correct, period_correct=correct, library_first_correct=correct,
                       first_in_candidates=1, pred="A" if correct else "B")


def one(rows, **wanted):
    z, = [z for z in rows if all(z[k] == v for k, v in wanted.items())]
    return z


class Shared(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(cases())

    def test_complete_input_and_tables(self):
        self.assertEqual(len(self.rows), 26040)
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp)
            out = root/"summary/shared-stats"
            src = root/"summary/shared"
            src.mkdir(parents=True)
            table(src/"cases.csv", self.rows[::-1])
            meta = dict(max_drift=.05, min_angle=.8/64, max_angle=1.2/64, max_norm_error=.005,
                        manifest=u.X_MANIFEST, source=str(root/"dataset"), n=62,
                        sha={"cases.csv": digest(src/"cases.csv")})
            (src/"audit.json").write_text(json.dumps(meta))
            u.run(root, out)
            audit = json.loads((out/"audit.json").read_text())
            self.assertEqual(audit["sha"], {p.name:digest(p) for p in out.glob("*.csv")})
            self.assertEqual(audit["rows"], dict(answers=420, effects=120, product=648, strata=96,
                                                  primary=8, mixture=48, decision=2))
            harm, good = audit["decision"]
            self.assertTrue(harm["harmful_candidate"] and harm["other_mix_improves"])
            self.assertFalse(harm["prefer_split"] or harm["pair_mix_improves"] or harm["j_improves"])
            self.assertTrue(good["local_transfer"] and not good["cross_net_gain"])
            def get(name, **keys):
                with (out/(name+".csv")).open(newline="") as f:
                    return one(csv.DictReader(f), support="R1", **keys)
            z = get("primary", source="b", target="ts")
            self.assertEqual((z["gain"], z["loss"], z["net"]), ("8", "18", "-10"))
            self.assertEqual([float(z[k]) for k in ("effect", "corrected", "self_lo")], [-2, -1, 2])
            orig = get("effects", role="visible", source="b", target="t")
            self.assertEqual(float(orig["effect"]), 2)
            n = get("effects", role="normal", source="b", target="ts")
            self.assertEqual([float(n[k]) for k in ("effect", "separation", "corrected")], [2, -2, 1])
            plus = get("answers", role="visible", arm="b+", target="ts")
            self.assertEqual((plus["none_gain"], plus["none_loss"]), ("18", "8"))
            self.assertEqual(float(plus["separation_delta"]), 0)
            self.assertEqual((plus["correct_to_none"], plus["none_to_correct"]), ("18", "8"))
            s = get("strata", role="visible", source="b", target="ts", split="target", baseline_correct="1")
            self.assertEqual((s["loss"], s["n"]), ("18", "18"))
            with self.assertRaises(ValueError):
                u.run(root, out)
            with (src/"cases.csv").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "provenance"):
                u.load(root)

    def test_dose_gate(self):
        z = dict(max_drift=.05, max_norm_error=.005, min_angle=.8/64, max_angle=1.2/64)
        u.dose_check(z)
        for k, value in zip(z, (.051, .0051, .79/64, 1.21/64)):
            with self.assertRaisesRegex(ValueError, "nomination"):
                u.dose_check(dict(z, **{k: value}))

    def test_other_option_swap(self):
        z = dict(pred=np.array(["A","B","C"]), none=np.array([1,0,0]), correct=np.array([1,0,0]),
                 invalid=np.zeros(3))
        changes = u.transitions(dict(z, pred=np.array(["A","C","C"])), z)
        self.assertEqual([changes[k] for k in ("none_to_none","other_to_other","other_option_swap")],
                         [1, 2, 1])

    def test_corrupt_rows(self):
        row = self.rows[0]
        for bad in (dict(score="nan"), dict(separation=99), dict(correct="2"), dict(none=1),
                    dict(changed_tie=1), dict(arm="x"), dict(target="b2"), dict(role="V"),
                    dict(support="R3"), dict(view_id=""), dict(product="changed")):
            with self.assertRaises(ValueError):
                u.index([dict(row, **bad), *self.rows[1:]])
        with self.assertRaisesRegex(ValueError, "identity"):
            u.index([row, *self.rows])
        with self.assertRaisesRegex(ValueError, "coverage"):
            u.index(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "donor"):
            u.index(dict(z, donor_id=z["pair_id"]) for z in self.rows)

    def test_literal_cluster_resampling(self):
        labels = np.repeat(np.arange(18), [3]*10+[4]*8)
        values = np.arange(len(labels), dtype=float)**2
        w = u.weights(labels)
        np.testing.assert_array_equal(w, u.weights(labels))
        draws = u.inc_stats.bootstrap(18, 4000, 42)
        expected = []
        for a in draws[1:]:
            expected.append(np.repeat(values, a[labels]).mean())
        out = u.intervals(w, effect=values)
        self.assertEqual(out["effect"], values.mean())
        np.testing.assert_allclose([out["effect_lo"], out["effect_hi"]], np.quantile(expected, [.025,.975]))

    def test_strict_bounds_and_common_mix(self):
        by, labels = u.index(self.rows)
        out = u.summarize(by, labels)
        def decision():
            out["decision"].clear()
            out["primary"].clear()
            u.decisions(out)
            return out["decision"]
        def row(source, target):
            return one(out["effects"], support="R2", role="visible", source=source, target=target)
        for source, target, field in (("b", "ts", "effect_hi"), ("t", "b", "corrected_hi"),
                                      ("t", "t", "effect_lo")):
            z = row(source,target)
            old, z[field] = z[field], 0
            self.assertFalse(decision()[0]["local_conflict"])
            z[field] = old
        row("l","b")["corrected_lo"] = 0
        self.assertFalse(decision()[1]["local_transfer"])
        z = one(out["answers"], support="R2", role="visible", arm="t+", target="b")
        z["net"] = 0
        result = decision()[0]
        self.assertTrue(result["local_conflict"] and not result["harmful_candidate"])
        z["net"] = -10
        by["R1","visible"]["bl+","ts"]["score"][:] = 1
        for s, arm, expect_split in (("R1","bt+",True), ("R2","j+",True), ("R1","j+",False)):
            by[s,"visible"][arm,"ts"]["score"][:] = 2
            by[s,"visible"][arm,"b"]["score"][:] = 2
            out["mixture"].clear()
            for sup in u.SUPPORTS:
                u.mixture(by[sup,"visible"], dict(support=sup, role="visible"), out["mixture"])
            self.assertEqual(decision()[0]["prefer_split"], expect_split)
        by["R1","visible"]["j+","ts"]["correct"][:] = 0
        rows = []
        u.mixture(by["R1","visible"], {}, rows)
        self.assertFalse(one(rows, arm="j+", target="ts")["improves"])


if __name__ == "__main__":
    unittest.main()
