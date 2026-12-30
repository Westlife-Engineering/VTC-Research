"""Synthetic CPU-only tests for M9. No model, dataset or result directory is opened."""
from copy import deepcopy
import csv
import io
import unittest

import numpy as np

from e002 import inc_terminal_stats as m


def case(i, model="ad", support="R1", arm="a"):
    cells = (6 if i < 292 else 5) if i < 355 else 0
    size, total = m.MIXED[support]
    selected = (3 if i < total-2*size else 2) if i < size else 0
    drop = 0
    if model == "ad" and arm != "a" and arm[1] == "0":
        drop = {"A": 3, "F": 2, "J": 4}[arm[0]] * (-1 if arm.endswith("-") else 1)
    v, n = 1-drop, 0
    rank = .5 - .125*drop
    z = dict(model=model, support=support, arm=arm, pair_id=str(i), product="p"+str(i//20),
             camera="c"+str(i%5), batch=str((i//10)%2), bin="tiny" if i%3 == 0 else "small", code="t",
             n_mixed=cells, n_selected=selected, v=v, n=n, D=v-n, C=(v+n)/2,
             rank=int(v > n), both_binary=int(v > n), h31=0 if cells else "", selected31=0 if selected else "",
             h32=rank if cells and arm in m.angle.NATURAL else "",
             selected32=rank if selected and arm in m.angle.NATURAL else "")
    for k in m.QUESTIONS:
        truth = {"V_binary": "Yes", "N_binary": "No"}.get(k, "A")
        if k == "V_location" and i < 32:
            truth = ""
        pred = "No" if k == "V_binary" and v <= 0 else truth
        if k == "V_type" and i%7 == 0:
            pred = ""
        z[k] = str(int(pred == truth)) if truth else ""
        z[k+"_truth"], z[k+"_pred"] = truth, pred
        z[k+"_tie"] = z[k+"_library_changed"] = "0" if truth else ""
    z.update(N_joint=1, V_joint=z["V_type"] if z["V_location"] else "")
    return {k: str(v) for k, v in z.items()}


class Fixture:
    def __init__(self):
        out = io.StringIO()
        writer = csv.DictWriter(out, list(case(0)))
        writer.writeheader()
        for model in m.MODELS:
            for support in m.SUPPORTS:
                for arm in m.angle.ARMS:
                    ids = range(360) if arm == "a" else reversed(range(360))
                    writer.writerows(case(i, model, support, arm) for i in ids)
        self.text = out.getvalue()

    def open(self, **kwargs):
        return io.StringIO(self.text, **kwargs)


def find(rows, **keys):
    x, = [z for z in rows if all(z[k] == v for k, v in keys.items())]
    return x


class TerminalStudy(unittest.TestCase):
    def test_complete_study(self):
        gates = {k: dict(R1=True, R2=True) for k in m.MODELS}
        out = m.analyze(Fixture(), gates, draws=13)
        self.assertGreater(len(out["arms"]), 3000)
        self.assertEqual(len(out["answers"]), 148*6)
        for c in m.COMPONENTS:
            for model in m.MODELS:
                d = find(out["decision"], model=model, component=c)
                self.assertEqual(d["passed"], model == "ad")
                self.assertEqual(d["auxiliary"], model == "ad")
        self.assertEqual(find(out["decision"], model="ad", component="A-F")["priority"], "A")
        for support in m.SUPPORTS:
            head = dict(model="ad", support=support, component="J")
            for effect in m.PRIMARY:
                d = find(out["contrasts"], **head, effect=effect, metric="D")
                self.assertEqual((d["value"], d["n"], d["lo"], d["hi"], d["draws"]), (4, 360, 4, 4, 13))
            for k, size in (("h32", 355), ("selected32", m.MIXED[support][0]), ("tiny_hit10", 120)):
                self.assertEqual(find(out["contrasts"], **head, effect="net", metric=k)["n"], size)
            diff = find(out["cross"], support=support, component="J", effect="loss", metric="within_auc")
            self.assertEqual(diff["value"], 1)
        self.assertTrue(all(z["metric"] not in ("D", "C", "tiny_D") for z in out["cross"]))
        self.assertFalse(any(z["effect"].startswith("angle") and z["metric"] in m.RANK
                             for z in out["contrasts"]))
        keys = dict(model="ad", support="R1", arm="A0")
        event = find(out["changes"], **keys, reference="a", metric="V_binary")
        self.assertEqual((event["added"], event["lost"]), (0, 360))
        self.assertEqual(find(out["answers"], **keys, question="V_location")["n"], 328)
        self.assertEqual(find(out["answers"], **keys, question="V_type")["invalid"], 52)
        self.assertEqual(len(out["joint"]), 4*3*3*4)
        self.assertEqual(sum(z["n"] for z in out["joint"]), 360*4*3*3)
        self.assertTrue(all(z["improved"]+z["unchanged"]+z["harmed"]==z["n"] for z in out["joint"]))
        self.assertEqual(len(out["flips"]), 2*3*360)
        self.assertTrue(all(z["V_binary"] == -1 for z in out["flips"]))
        self.assertEqual(find(out["strata"], model="ad", support="R1", component="F",
                              axis="selected", level="0")["n"], 84)

    def test_masks_and_input(self):
        for i in (0, 12, 188, 290, 355):
            for a in ("a", "A1", "J0+", "F3-"):
                m.check_case(case(i, arm=a))
        for patch in (dict(h31=""), dict(h32="nan"), dict(V_location="0"), dict(D="2"),
                      dict(n_selected="10"), dict(V_type="1"), dict(arm="A1-")):
            with self.assertRaises(ValueError):
                m.check_case(dict(case(0), **patch))
        for i, error in ((1, "coverage"), (2, "duplicate")):
            out = io.StringIO()
            writer = csv.DictWriter(out, case(0).keys())
            writer.writeheader()
            writer.writerows([case(0)]*i)
            out.seek(0)
            with self.assertRaisesRegex(ValueError, error):
                m.load(out, "ad", "R1", {}, {})

    def test_mask_alignment_across_models(self):
        row = case(42)
        out = io.StringIO()
        writer = csv.DictWriter(out, row.keys())
        writer.writeheader()
        writer.writerow(row)
        out.seek(0)
        selected = {("R1", "42"): "1"}
        with self.assertRaisesRegex(ValueError, "cohort drift"):
            m.load(out, "ad", "R1", {}, selected)

    def test_equal_weight_and_gate_refit(self):
        # Duplicate two products, omit two. Cutoffs are computed on explicitly repeated donors.
        g = np.repeat(np.arange(5), 8)
        batch = np.tile(np.repeat([0, 1], 4), 5)
        tiny = np.arange(40)%3 == 0
        w = np.array([[1]*5, [2, 0, 2, 0, 1], [0, 1, 1, 3, 0]])
        rows = [case(i) for i in range(40)]
        n = np.arange(40)//3 + 100*batch
        v = n + 5
        for i, z in enumerate(rows):
            z.update(v=str(v[i]), n=str(n[i]), h32=str(i%2), n_mixed=str(2+i%2))
        _, est = m.measure(rows, g, batch, tiny, w)
        for j, copies in enumerate(w):
            ids = np.repeat(np.arange(40), copies[g])
            self.assertEqual(est["h32"][0][j], .5)
            for target in (10, 5):
                cuts = []
                for i in ids:
                    donors = ids[(batch[ids] == batch[i]) & (g[ids] != g[i])]
                    cuts.append(sorted(n[donors], reverse=True)[len(donors)*target//100])
                for k, scores in (("hit", v), ("fp", n), ("tiny_hit", v)):
                    eligible = tiny[ids] if k.startswith("tiny") else np.ones(len(ids), bool)
                    self.assertEqual(est[k+str(target)][0][j], (scores[ids] > cuts)[eligible].mean())

    def test_signed_effects(self):
        def sample(x):
            return (np.array([x]*4), 360)
        arms = {a: {"D": sample(3)} for a in m.angle.ARMS}
        for a in m.angle.NATURAL:
            arms[a].update({k: sample(0) for k in m.RANK})
        for j in range(4):
            a = "A"+str(j)
            arms[a]["D"] = sample(4+j)
            arms[a+"+"]["D"] = sample(2*j)
            arms[a+"-"]["D"] = sample(8)
        read = {(c, e): x["D"][0][0] for c, e, x in m.effects(arms) if "D" in x}
        self.assertEqual(read["A", "loss"], -1)
        self.assertEqual(read["A", "wrong"], -3)
        self.assertEqual(read["A", "net"], 2)
        self.assertEqual(read["A", "net3"], 3)
        self.assertEqual(read["A", "angle_loss"], 4)
        self.assertEqual(read["A", "angle_net"], 2)
        self.assertEqual(read["A-F", "angle_net"], 2)

    def test_joint_rules(self):
        rows = [dict(model="ad", support=s, component=c, effect=e, metric=k, value=.02, lo=.01, hi=.04)
                for s in m.SUPPORTS for c in (*m.COMPONENTS, "A-F") for e in m.PRIMARY
                for k in ("D", *m.QUALITY, "selected32")]
        def evaluate(**gates):
            return {z["component"]: z for z in m.decision(rows, "ad", dict(R1=True, R2=True) | gates)}
        self.assertEqual(evaluate()["A-F"]["priority"], "A")
        self.assertFalse(any(x["passed"] for x in evaluate(R2=False).values()))
        for x in rows:
            if x["component"] == "J" and x["metric"] in m.QUALITY:
                x["value"] = .02 if (x["support"], x["metric"]) in (("R1", "hit10"), ("R2", "hit5")) else 0.
        self.assertFalse(evaluate()["J"]["passed"])
        find(rows, component="J", effect="loss", support="R1", metric="hit5")["value"] = .02
        self.assertTrue(evaluate()["J"]["passed"])
        self.assertFalse(evaluate()["J"]["passed_without_hit5"])
        find(rows, component="J", effect="net", support="R1", metric="selected32")["lo"] = 0
        self.assertFalse(evaluate()["J"]["auxiliary"])
        find(rows, component="A-F", effect="angle_net", support="R2", metric="D").update(lo=-.04, hi=-.01)
        self.assertFalse(evaluate()["A-F"]["passed"])
        for e in m.PRIMARY:
            before = deepcopy(rows)
            find(rows, component="A", effect=e, support="R2", metric="D")["lo"] = 0
            self.assertFalse(evaluate()["A"]["passed"])
            rows = before


if __name__ == "__main__":
    unittest.main()
