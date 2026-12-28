"""V2 synthetic contrasts, opened cohort locks and V1 compatibility."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import patch

from lt import tune_audit as t


def sample(i, code="HS", loc="ul", state="visible", cat="p"):
    return dict(group_id=str(i), category=cat, camera="C1", visibility=state, code=code, loc=loc,
                questions={f: dict(question_id=f+str(i), option_ids={"A": a, "B": b, "C": t.NONE})
                           for f, a, b in (("vis", "Yes", "No"), ("type", "HS", "PS"), ("loc", "ul", "lr"))})


def arm(rows, pred, tied=False):
    return {q["question_id"]: dict(pred=pred, logits=[1, 1 if tied else 0, 5],
                                   option_order=list(q["option_ids"].values()))
            for r in rows for q in r["questions"].values()}


def select(rows, **conditions):
    item, = [r for r in rows if all(r[k] == v for k, v in conditions.items())]
    return item


class Scores(unittest.TestCase):
    def test_tie_and_abstention(self):
        r = sample(1)
        a = arm([r], "C", tied=True)
        self.assertEqual(t.points(r, a, "type").tolist(), [0, 0, 0.5])
        self.assertEqual(t.points(r, a, "joint").tolist(), [0, 0, 0.25])
        for p in a.values():
            p["option_order"].reverse()
            p["logits"].reverse()
        self.assertEqual(t.points(r, a, "joint").tolist(), [0, 0, 0.25])
        self.assertEqual(t.points(r, arm([r], "C"), "joint").tolist(), [0, 1, 1])

    def test_fixed_masks(self):
        early = [sample(1), sample(2)]
        late = early+[sample(3, "PS", "lr")]
        test = [sample(4), sample(5, "PS", "lr"), sample(6, "HS", "lr"), sample(7, cat="q")]
        a = t.masks(test, early, late, "loc")
        self.assertEqual(a["joint_old"].tolist(), [True, False, False, False])
        self.assertEqual(a["joint_added"].tolist(), [False, True, False, False])
        self.assertEqual(a["joint_never"].tolist(), [False, False, True, True])
        self.assertEqual(a["same_wrong"].tolist(), [False, True, True, False])
        for old in (early[:1], early+[sample(8, loc="lr"), sample(9, loc="lr")]):
            self.assertFalse(t.masks(test, old, old, "loc")["both_wrong"].any())
        with self.assertRaises(ValueError):
            t.masks(test, late, early, "type")

    def test_paired_rates_and_gap(self):
        old = [sample(1), sample(2)]
        test = [sample(3), sample(4, "PS"), sample(5, state="invisible", cat="pcb"),
                sample(6, state="invisible"), sample(7, state="invisible", cat="pcb"),
                sample(8, state="invisible")]
        a, b = arm(test, "C", True), arm(test, "C")
        for i in (5, 7):
            b["vis"+str(i)]["pred"] = "A"
        arms = {(tag, f): pred for tag, pred in (("repeat", a), ("fresh", b)) for f in t.FEATURES}
        data = t.score(test, old, old, arms, 30, 1)
        gap = select(data["heterogeneity"], field="vis", target="gap", feature="map")
        self.assertEqual((gap["difference"], gap["lo"], gap["hi"]), (1, 1, 1))
        def pair(subset):
            return select(data["paired"], field="type", mode="split", feature="map", subset=subset)
        self.assertEqual((pair("all")["up"], pair("all")["down"], pair("all")["delta"]), (1, 1, 0))
        self.assertEqual((pair("joint_added")["n"], pair("joint_added")["delta"]), (0, None))
        self.assertIsNone(pair("joint_old")["lo"])
        with self.assertRaises(ValueError):
            t.score(test+[test[0]], old, old, arms)

    def test_opened_denominators(self):
        for dev, expected in zip(t.ea.DEV, ((9, 36, 39, 22, 46, 15, 35), (7, 29, 34, 23, 34, 23, 39))):
            train, rows, _, _ = t.datasets(Path(os.environ["LT_ROOT"]), dev)
            old, full = (train["warm"]+train[k] for k in ("tune", "tune_plus_1536"))
            positive = [r for r in rows if r["visibility"] == "visible"]
            result = [t.masks(rows, old, full, "vis")["gap"].sum()]
            for f in ("type", "loc", "joint"):
                masks = t.masks(positive, old, full, f)
                result.append(masks["both_wrong"].sum())
            result.extend(masks[k].sum() for k in ("joint_old", "joint_added", "joint_never"))
            self.assertEqual(tuple(result), expected)

    def test_repeat_stream(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/"runs"/"synthetic"
            run.mkdir(parents=True)
            rows = [dict(view_id=str(i), support_view_ids=["s"], questions=sample(i)["questions"])
                    for i in range(384)]
            stream = [dict(i=i, epoch=epoch, route="quad", k=64, view_id=str(i), supports=["s"],
                           qids=[f+str(i) for f in ("vis", "type", "loc")])
                      for epoch in range(4) for i in range(384)]
            cfg = dict(label="V2-repeat-map", panels=["tune"], lr=0.001, objects_per_step=8,
                       fields=list(t.FIELDS[:3]), init_sha256=t.A1, epochs=4)
            ckpt = run/"step-00192.pt"
            ckpt.write_bytes(b"mock")
            (run/"config.json").write_text(t.json.dumps(cfg))
            (run/"stdout.log").write_text(t.json.dumps(dict(saved=ckpt.name, sha256=t.ea.digest(ckpt), model="m")))
            def validate():
                path = run/"stream.json"
                path.write_text(t.json.dumps(stream))
                result = dict(step=192, total_steps=192, stream=t.ea.digest(path), model_hash="m",
                              arch="m512+map", training_routes={"quad":1536})
                with patch.object(t, "common", return_value=(cfg, result)):
                    return t.training(root, ckpt, "repeat", "map", {"tune": rows}, "m")
            self.assertEqual(validate()["unique"], 384)
            stream[-1]["epoch"] = 0
            with self.assertRaisesRegex(ValueError, "epoch"):
                validate()

    def test_driver_with_synthetic_arms(self):
        def fake(root, path, dev, train, rows, qs, v1):
            tag, f = path.name.split("-", 1)
            p = {qid: dict(pred=q["answer"], logits=[0]*len(q["letters"]),
                           option_order=list(q["option_ids"].values())) for qid, (_, _, q) in qs.items()}
            return (tag, f), p, dict(feature=f, layout="fake", extra="fake", greedy_conflicts=0)
        with TemporaryDirectory() as tmp, patch.object(t, "load_arm", fake):
            args = ["--dev", "dev1", "--bootstrap", "5", "--out", tmp+"/out", "--runs"]
            runs = [tag+"-"+f for tag in ("repeat", "fresh") for f in t.FEATURES]
            t.main(args+runs)
            out = Path(tmp)/"out"
            report = t.ea.read(out/"summary.json")
            self.assertEqual(len(report["arms"]), 8)
            for k,v in report["outputs"].items():
                self.assertEqual(t.ea.digest(out/k), v)
            with self.assertRaisesRegex(ValueError, "duplicate arm"):
                t.main(args+runs[:4]*2)


if __name__ == "__main__":
    unittest.main()
