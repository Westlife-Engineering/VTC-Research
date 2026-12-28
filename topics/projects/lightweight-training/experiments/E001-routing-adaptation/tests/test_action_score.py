"""CPU counterfactual replay, independent layout construction, and leakage tests."""
import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import action_score as sc
from lt.evidence import add_evidence
from lt.host import make_slots, slot_info
from lt.routes import Routes
from lt.routes_action import _candidate_plan
from lt.score_io import NAMES


def plans(n):
    rng = np.random.default_rng(71)
    return [_candidate_plan(rng.uniform(size=256), rng.uniform(size=64), i) for i in range(n)]


class TestActionScore(unittest.TestCase):
    def test_ridge_and_controls(self):
        data = plans(50)
        x = np.linspace(-1, 1, len(data))
        for p, v in zip(data, x):
            p["features"]["first"] = float(3+v)
        losses = {name: np.full((len(x), 3), 2.) for name in sc.TRIO}
        losses[sc.SECOND] -= np.column_stack([x, -x, x])
        with self.assertRaisesRegex(ValueError, "training split"):
            sc.fit(data, losses, panel="dev1", manifest_sha256=sc.LOCK["dev1"])
        model = sc.fit(data, losses, panel="route", manifest_sha256=sc.LOCK["route"])
        gain, selected = sc.predict(json.loads(json.dumps(model)), data)
        self.assertGreater(np.mean((gain[:, 0] > 0) == (x > 0)), .94)
        np.testing.assert_allclose(gain[:, 1], -gain[:, 0])
        for i, p in enumerate(data):
            self.assertEqual(sc.choose_one(model, p), selected["image"][i, 0])
            self.assertEqual(sc.choose_one(model, p, "unknown"), selected["image"][i, 0])
            for j, field in enumerate(sc.FIELDS):
                self.assertEqual(sc.choose_one(model, p, field), selected["image_field"][i, j])
        self.assertTrue((selected["image"] == selected["image"][:, :1]).all())
        aux = sc.controls(selected)
        for label in ("ratio", "image", "image_field"):
            np.testing.assert_array_equal(np.sort(aux[label+"_shuffle"], 0), np.sort(selected[label], 0))
            np.testing.assert_array_equal(aux[label+"_repeat"], np.char.add(selected[label], "_repeat"))

    def test_oracles_and_costs(self):
        losses = {a: np.full((2, 3), 4.) for a in sc.ARMS}
        losses[sc.NEAR][0] = [1, 0, 1]
        losses[sc.SECOND][0] = [0, 1, 0]
        losses[sc.STOP][1] = [0, 0, 0]
        hits = {a: v == 0 for a, v in losses.items()}
        oracle = sc.oracles(losses, hits)
        for metric in ("ce", "first"):
            image = oracle["oracle_pair_image_"+metric]
            query = oracle["oracle_pair_question_"+metric]
            self.assertEqual(image[0].tolist(), [sc.SECOND]*3)
            self.assertEqual(query[0].tolist(), [sc.SECOND, sc.NEAR, sc.SECOND])
            cap = oracle["oracle_upto70_image_"+metric]
            self.assertEqual(cap[1].tolist(), [sc.STOP]*3)
            result = sc._summary("dev", "oracle", cap, losses, hits)
            self.assertEqual(result["kq_mean"], 68.5)
            self.assertAlmostEqual(result["first"], 5/6)
        losses[sc.STOP][0] = [0, 0, 1]
        self.assertEqual(sc.oracles(losses, hits)["oracle_upto70_image_ce"][0, 0], sc.STOP)

    def test_missing_candidate(self):
        data = plans(1)
        data[0]["available"]["near"] = False
        with self.assertRaisesRegex(ValueError, "missing"):
            sc._features(data)


def sample(panel, i):
    key = f"{panel}-{i}"
    visible = i%2 == 0
    questions = {}
    for f in sc.FIELDS:
        names = NAMES[f]
        letters = list("ABCDEFGHI"[:len(names)])
        target = 0 if visible else len(letters)-1
        options = dict(zip(letters, names.values()))
        ids = dict(zip(letters, names))
        answer = letters[target]
        prompt = "\n".join([f, *(f"{letter}. {options[letter]}" for letter in letters), "Choose"])
        questions[f] = dict(question_id=key+f, letters=letters, options=options, option_ids=ids,
                            answer=answer, target=target, semantic_answer=ids[answer], prompt=prompt)
    return dict(group_id=key, object_id=key, view_id=key, category="widget", camera="C2",
                role="train" if panel == "route" else "design", visibility="visible" if visible else "normal",
                mask_pixels=int(visible), seed=42, scope="per-camera", image=key,
                support_view_ids=["support"], supports=["support"], support_group_ids=["ref"],
                questions=questions)


def fake():
    return dict(z=torch.randn(256, 12).bfloat16(), h16=torch.randn(256, 4, 8).bfloat16(), hw=(16, 16))


def arm_log(routes, arm, view, index):
    slots = make_slots(routes, arm, sc.K[arm], [16])
    add_evidence(routes, slots[-1], "map")
    meta = slot_info(slots)
    coords = json.dumps(meta[-1]["idx"])
    return dict(id=index, view_id=view, route=arm, slots=meta, positions=[coords]*3)


def predictions(d, row, arm, idx):
    for f, q in row["questions"].items():
        v = list(range(len(q["letters"])))
        if arm == sc.NEAR:
            v.reverse()
        yield dict(run_id=d.name, group_id=row["group_id"], object_id=row["object_id"],
                   view_id=row["view_id"], support_view_ids=["support"], question_id=q["question_id"],
                   field=f, adapter="e1_map", route=arm, pred=q["letters"][np.argmax(v)],
                   logits=v, kq=sc.K[arm], kr=[16], kextra=0, length=sc.K[arm]+60, target=q["target"],
                   layout_id=idx, option_order=list(q["option_ids"].values()),
                   prompt_sha256=hashlib.sha256(q["prompt"].encode()).hexdigest())


def fake_workers(root, sizes, sort_keys=False):
    torch.manual_seed(7)
    (root/"manifests").mkdir()
    panels, lock, routes = {}, {}, {}
    r = fake()
    for name, n in sizes.items():
        panels[name] = [sample(name, i) for i in range(n)]
        path = root/"manifests"/(name+".jsonl")
        path.write_text("".join(json.dumps(row)+"\n" for row in panels[name]))
        lock[name] = sc._sha(path)
        for row in panels[name]:
            routes[row["view_id"]] = Routes(fake(), [r])
    runs = []
    for j, batch in enumerate(sc.BATCHES):
        d = root/str(j)
        d.mkdir()
        runs.append(d)
        config = dict(action="eval", k=70, route_k={a:sc.K[a] for a in batch}, panels=list(lock),
                      routes=list(batch), fields=list(sc.FIELDS),
                      manifests={str(root/"manifests"/(n+".jsonl")): h for n, h in lock.items()},
                      side=448, taps=[16], slots=[0], ref_k=[16], start=0, stop=None, stride=1,
                      adapter="e1_map", feature="map", arch="m512", init_sha256="hash", model_revision="base",
                      dataset_revision="data", precision="bf16", attention="sdpa", source_hash="source",
                      env_hash="env", seed=42)
        if sort_keys:
            config=json.loads(json.dumps(config,sort_keys=True))
        sc._write(d/"config.json", config)
        n = sum(sizes.values())
        sc._write(d/"result.json", dict(complete=True, processed=n, predictions=12*n, layouts=4*n, weights="model"))
        sc._write(d/"exit.json", dict(status="passed"))
        idx = 0
        with gzip.open(d/"layouts.jsonl.gz", "wt") as file:
            for path in config["manifests"]:
                panel=Path(path).stem
                rows=panels[panel]
                with (d/f"panel-{panel}.jsonl").open("x") as out:
                    for row in rows:
                        vid = row["view_id"]
                        for arm in batch:
                            file.write(json.dumps(arm_log(routes[vid], arm, vid, idx))+"\n")
                            for p in predictions(d, row, arm, idx):
                                out.write(json.dumps(p)+"\n")
                            idx += 1
    return runs, lock


class TestActionReplay(unittest.TestCase):
    def test_layout_tampering(self):
        r = Routes(fake(), [fake()])
        group = {arm: arm_log(r, arm, "x", i) for i, arm in enumerate(sc.ARMS)}
        sc._plan(group, "e1_map")
        repeat = group[sc.NEAR+"_repeat"]["slots"][-1]
        repeat["extra_sha256"] = "tampered"
        with self.assertRaisesRegex(ValueError, "unmatched repeat"):
            sc._plan(group, "e1_map")
        repeat["sources"][0] = [256]
        with self.assertRaisesRegex(ValueError, "layout"):
            sc._plan(group, "e1_map")

    def test_serialized_panel_order(self):
        sizes={"route":8, "dev1":4, "dev2":4}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            runs,lock=fake_workers(root,sizes,sort_keys=True)
            with patch.object(sc,"LOCK",lock),patch.object(sc,"SIZES",sizes):
                keyed,ident=sc._runs(runs,root,[])
                order=ident["layout_order"]
                self.assertEqual(order,["dev1","dev2","route"])
                plans=sc._plans(keyed,"e1_map",root,[],order)
                self.assertEqual(list(plans),list(sizes))
                self.assertEqual(plans["route"][2],8)
                with self.assertRaisesRegex(ValueError,"layout identity"):
                    sc._plans(keyed,"e1_map",root,[],list(sizes))

    def test_integration_locked_decisions(self):
        sizes = {"route": 8, "dev1": 4, "dev2": 4}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs, lock = fake_workers(root, sizes)
            with patch.object(sc, "LOCK", lock), patch.object(sc, "SIZES", sizes), \
                 patch("lt.locks.ROOT", root), contextlib.redirect_stdout(io.StringIO()):
                sc.run(runs, root/"a")
                changed = runs[1]/"panel-dev1.jsonl"
                rows = [json.loads(line) for line in changed.read_text().splitlines()]
                rows[0].update(pred="B", logits=[0., 1.])
                changed.write_text("".join(json.dumps(p)+"\n" for p in rows))
                sc.run(runs[::-1], root/"b")
                for name in ("model.json", "dev1.decisions.json", "dev2.decisions.json", "dev2.arm.csv"):
                    self.assertEqual(sc._sha(root/"a"/name), sc._sha(root/"b"/name))
                self.assertNotEqual(sc._sha(root/"a/policy.csv"), sc._sha(root/"b/policy.csv"))
                summary = json.loads((root/"a/summary.json").read_bytes())
                self.assertEqual(summary["panel"]["groups"], 16)
                self.assertTrue(all(a["greedy_conflicts"] == 0 for a in summary["arms"]))
                for name, sha in summary["outputs"].items():
                    self.assertEqual(sha, sc._sha(root/"a"/name))
                rows[0]["pred"] = "A"
                changed.write_text("".join(json.dumps(p)+"\n" for p in rows))
                with self.assertRaisesRegex(ValueError, "greedy conflicts"):
                    sc.run(runs, root/"corrupt")
                result = runs[0]/"result.json"
                result.write_text(json.dumps(dict(json.loads(result.read_bytes()), weights="other")))
                with self.assertRaisesRegex(ValueError, "mixed runs"):
                    sc.run(runs, root/"mixed")
