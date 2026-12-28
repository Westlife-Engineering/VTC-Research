"""V4 synthetic B4 checks and static path/config alignment."""
import unittest

import numpy as np

from lt import tune_path_eval as tp


def synthetic():
    rows, arm = [], {}
    for idx, state in enumerate(["visible", "visible", "normal", "invisible"] * 3):
        questions = {}
        for f in ("vis", "type", "loc"):
            options = (["No", "Yes"] if f == "vis" else ["x", "y", "no-visible-defect"])
            letters = list("ABC"[:len(options)])
            positive = state == "visible"
            if f == "vis":
                target = int(positive)
                logits = [0., float(positive)]
            else:
                target = 0 if positive else 2
                logits = [1., 1., 2.] if f == "type" else [3., 1., 4.]
            qid = f+str(idx)
            questions[f] = dict(question_id=qid, letters=letters, option_ids=dict(zip(letters,options)),
                                target=target, answer=letters[target])
            arm[qid] = dict(logits=logits, pred=letters[target], option_order=options)
        rows.append(dict(group_id=str(idx), category=str(idx//4),
                         visibility=state, questions=questions))
    return rows, arm


class TestPath(unittest.TestCase):
    def test_design_configs(self):
        plan, early = tp.design(), tp.design(True)
        self.assertEqual((len(plan), len(early)), (36, 12))
        self.assertEqual(len(set(k for ids in plan.values() for k in ids)), 40)
        self.assertEqual(plan["V4-v3-fresh-v_peak-48"],
                         [("V3-fresh", "v_peak", 48), ("V3-repeat", "v_peak", 48)])
        self.assertEqual(plan["V1-dev-v_delta"], [("V2-fresh","v_delta",48), ("V2-repeat","v_delta",48)])
        jobs = [job for p in (tp.REGISTER.parent.parent/"configs").glob("v4-v[23]-*.json")
                for job in tp.read(p)["jobs"]]
        self.assertEqual(len(jobs), 24)
        self.assertEqual({j["label"] for j in jobs}, plan.keys() - early.keys())
        for j in jobs:
            tag, feature, step = plan[j["label"]][0]
            self.assertEqual(j["adapter"], f"{tag.lower().replace('-', '_')}_{feature}_{step}")
            self.assertTrue(j["init"].endswith(f"/step-{step:05d}.pt"))

    def test_triple_interaction(self):
        keys = [k for cells in tp.design().values() for k in cells]
        values = np.zeros(len(keys))
        for tag,f,step,x in (("V3-mixed", "v_peak", 192, .5),
                             ("V3-fresh", "v_peak", 192, .3),
                             ("V3-mixed", "v_delta", 192, .4),
                             ("V3-fresh", "v_delta", 192, .1),
                             ("V3-mixed", "v_peak", 144, .6),
                             ("V3-fresh", "v_delta", 144, .2)):
            values[keys.index((tag,f,step))] = x
        effects = {(name,f,step):tp.difference(values,ids)
                   for name,f,step,*ids in tp.comparisons(keys)}
        self.assertAlmostEqual(effects["pool","interaction",192], -.1)
        self.assertAlmostEqual(effects["late_V3-mixed","v_peak",192], -.1)
        self.assertAlmostEqual(effects["late_pool","interaction",192], -.9)
        with self.assertRaisesRegex(ValueError, "contrast order"):
            tp.difference(values, [0,1,2])

    def test_tie_margin_and_actual_separate(self):
        rows, arm = synthetic()
        arm["type0"]["pred"] = "C"
        data = {k:vals for k,_,vals in tp.metrics(rows, {"a":arm})}
        self.assertEqual(data["singles"].sum(), 5)
        self.assertEqual(data["strict"].sum(), 0)
        np.testing.assert_equal(data["split"], .5)
        np.testing.assert_equal(data["margin"], 0.)
        np.testing.assert_equal(data["auc"].ravel(), [1.,1.,0.,0.] * 3)
        self.assertEqual(data["invisible_alarm"].sum(), 0)

    def test_synthetic_all_arms(self):
        rows, arm = synthetic()
        arms = {k:arm for cells in tp.design().values() for k in cells}
        edited = dict(arm)
        edited["vis0"] = dict(arm["vis0"], pred="A", logits=[1.,0.])
        arms["V3-mixed","v_peak",192] = edited
        tables = dict(arm=[], paired=[])
        tp.score("dev", rows, arms, tables, 100, 42)
        self.assertEqual(len(tables["arm"]), 40*8*2)
        self.assertEqual(len(tables["paired"]), (5*4*3+11)*8*2)
        for r in tables["paired"]:
            if r["contrast"] == "late_V3-mixed" and r["feature"] == "v_peak":
                if r["metric"] == "singles":
                    self.assertEqual((r["up"], r["down"]), (0, 1))
                    self.assertAlmostEqual(r["delta"], -1/6)
                    self.assertEqual(r["clusters"], 3 if r["unit"] == "category" else 6)
                elif r["metric"] == "auc":
                    self.assertIsNone(r["up"])
                    self.assertAlmostEqual(r["delta"], -1/6)
            if r["contrast"] == "late_pool" and r["metric"] == "singles":
                self.assertAlmostEqual(r["delta"], -1/6)
                self.assertIsNone(r["down"])
        with self.assertRaisesRegex(ValueError, "duplicate workpiece"):
            tp.score("dev", rows+[rows[0]], arms, tables, 100, 42)
