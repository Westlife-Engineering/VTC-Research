"""V7f. Synthetic CPU checks only, no runs, model files or panels required."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from lt import temporal_shift as ts
from lt.score_io import NONE


def panel():
    rows, arm = [], {}
    for i, vis in enumerate(ts.ev.BASE * 2):
        questions = {}
        for f in ts.FIELDS[:3]:
            choices = ("Yes", "No") if f == "vis" else ("X", "Y", NONE)
            letters = list("ABC"[:len(choices)])
            qid = f + str(i)
            target = 0 if vis == "visible" else len(choices)-1
            questions[f] = dict(question_id=qid, option_ids=dict(zip(letters, choices)),
                                letters=letters, target=target, answer=letters[target])
            arm[qid] = dict(pred=letters[target], logits=[int(n == target) for n in range(len(choices))],
                            first_id=32+target, option_order=list(choices))
        rows.append(dict(group_id=str(i), visibility=vis, questions=questions))
    return rows, {k:deepcopy(arm) for k in ts.ARMS}


class TemporalTests(unittest.TestCase):
    def test_mean_order(self):
        def branch(s):
            return {"down.weight":torch.ones(1,8), "down.bias":torch.zeros(1),
                    "up.weight":torch.full((3584,1),s), "up.bias":torch.full((3584,),s)}
        states = dict(L=branch(1.), E=branch(3.))
        x = torch.zeros(2,64,8)
        x[0,:,0] = 1.
        expected = 2 + torch.nn.functional.gelu(torch.tensor(1.))
        d = ts.tm.estimate(x, states)
        torch.testing.assert_close(d, expected.expand_as(d))
        reverse = ts.tm.estimate(x, dict(L=states["E"], E=states["L"]))
        self.assertTrue(torch.equal(d, -reverse))

    def test_bias_only(self):
        state = {k:torch.arange(4).float() for k in ts.tx.BASE+ts.tx.MAP+ts.tx.CONTENT}
        states = dict(E=state, L={k:v if k in ts.tx.BASE else v+3 for k,v in state.items()})
        original = deepcopy(states)
        d = torch.arange(4).float()
        for mode, m, sign in (("plus","L",1), ("minus","E",-1)):
            w = ts.intervene(states, mode, d)
            for k, v in w.items():
                expected = original[m if k in ts.tx.MAP else "L"][k]
                self.assertTrue(torch.equal(v, expected+sign*d if k == "up.bias" else expected))
            for arm, weights in states.items():
                for k,v in weights.items():
                    self.assertTrue(torch.equal(v, original[arm][k]))
        for bad in (torch.ones(3), torch.zeros(4), torch.full((4,), float("nan")), d.double()):
            with self.assertRaisesRegex(ValueError, "invalid shift"):
                ts.intervene(states, "plus", bad)
        with self.assertRaisesRegex(ValueError, "mode"):
            ts.intervene(states, "scale", d)

    def test_grid(self):
        with patch.object(ts.tx, "native", return_value={
                x:dict(init="/run/trajectory/"+x, init_sha256=x) for x in ("E","L")}), \
             patch.object(ts, "baseline", side_effect=lambda f,cell:dict(run_id=f+cell)):
            spec = ts.spec()
            self.assertEqual(len(set(j["label"] for j in spec["jobs"])), 4)
            for job in spec["jobs"]:
                self.assertEqual(job["content_sha256"], "L")
                self.assertEqual(job["init_sha256"], "L" if job["shift_mode"] == "plus" else "E")
                cfg = {**ts.COMMON, **ts.tx.DEFAULTS, **job}
                with self.assertRaisesRegex(ValueError, "extra V7f"):
                    ts.validate(dict(cfg, control="off"))
                with self.assertRaisesRegex(ValueError, "content_sha256"):
                    ts.validate(dict(cfg, content_sha256="E"))
                with self.assertRaisesRegex(ValueError, "shift_source"):
                    ts.validate(dict(cfg, shift_source="changed"))

    def test_paired_effects(self):
        rows, arms = panel()
        for name in ("LL", "minus"):
            arms[name]["vis0"].update(pred="<eos>", first_id=42)
        arms["minus"]["vis3"].update(pred="B", first_id=33, logits=[0,1])
        records = list(ts.effects("dev1", "v_peak", rows, arms, 20))
        def pick(metric, subset="visible", arm="plus", base="LL"):
            r, = [v for v in records if (v["metric"], v["subset"], v["arm"], v["base"]) ==
                  (metric, subset, arm, base)]
            return r
        a = pick("actual")
        self.assertEqual((a["before"], a["after"], a["up"], a["down"]), (1,2,1,0))
        self.assertEqual((a["mismatch"], a["first_id_mismatch"]), (1,1))
        self.assertAlmostEqual(pick("valid", "all")["delta"], 1/6)
        self.assertEqual(pick("strict_attrs")["mismatch"], 0)
        self.assertEqual(pick("menu")["delta"], 0)
        self.assertEqual(pick("actual", arm="minus", base="EL")["down"], 2)
        self.assertEqual(pick("auc", "all")["delta"], 0)
        self.assertLess(pick("auc", "all", "minus", "LL")["delta"], 0)

    def test_alignment(self):
        rows, arms = panel()
        rows[0]["group_id"] = rows[1]["group_id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(ts.effects("dev1", "v_peak", rows, arms))
        del arms["minus"]
        with self.assertRaisesRegex(ValueError, "missing"):
            list(ts.effects("dev1", "v_peak", rows, arms))


if __name__ == "__main__":
    unittest.main()
