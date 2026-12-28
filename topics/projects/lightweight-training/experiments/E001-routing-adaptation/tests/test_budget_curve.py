"""CPU only. Synthetic paired inputs exercise the complete budget replay and its boundaries."""
import contextlib
import hashlib
import io
import itertools
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import budget_curve as bc
from lt.score_io import NAMES


class TestBudget(unittest.TestCase):
    def test_dp_matches_exhaustive(self):
        rng = np.random.default_rng(42)
        for n in range(1, 8):
            x = rng.normal(size=(n, 3))
            x[0] = (5, -30, 7)  # non-concave action profile
            feasible = [p for p in itertools.product(range(3), repeat=n) if sum(p) == n]
            optimum = max(x[np.arange(n), list(p)].sum() for p in feasible)
            k = bc.exact_budget(x)
            self.assertEqual(k.sum(), 64*n)
            self.assertAlmostEqual(x[np.arange(n), np.searchsorted(bc.K, k)].sum(), optimum)
            np.testing.assert_array_equal(bc.exact_budget(np.zeros_like(x)), np.full(n, 64))

    def test_actual_spend_bounds(self):
        x = np.random.default_rng(4).normal(size=(4, 3))
        for steps in range(9):
            total = 4*16 + 48*steps
            feasible = [p for p in itertools.product(range(3), repeat=4) if sum(p) == steps]
            best = max(x[np.arange(4), list(p)].sum() for p in feasible)
            k = bc.exact_budget(x, total)
            self.assertEqual(k.sum(), total)
            self.assertAlmostEqual(x[np.arange(4), np.searchsorted(bc.K, k)].sum(), best)
        with self.assertRaisesRegex(ValueError, "infeasible total"):
            bc.exact_budget(x, 300)

    def test_online_is_single_image_argmax(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(81, 3))
        for eta in (0., .002, .03, 1.):
            idx = (x - eta*np.array(bc.K)).argmax(1)
            np.testing.assert_array_equal(bc.online_budget(x, eta), np.array(bc.K)[idx])
        eta = bc.calibrate(x)
        self.assertLessEqual(bc.online_budget(x, eta).mean(), 64)
        if eta:
            self.assertGreater(bc.online_budget(x, np.nextafter(eta, 0.)).mean(), 64)
        self.assertEqual(bc.online_budget([[0, 48, 96]], 1.)[0], 16)
        self.assertEqual(bc.online_budget([[0, -5, 96]], .9)[0], 112)
        # A tied jump may leave the online mean strictly below 64.
        self.assertEqual(bc.online_budget([[0, -5, 96]], bc.calibrate([[0, -5, 96]]))[0], 16)

    def test_label_free_controls_and_fit(self):
        rng = np.random.default_rng(105)
        x = rng.uniform(size=(31, len(bc.FEATURES)))
        x[:, 1] = 0
        ce = np.zeros((31, 3, 3))
        ce[:, 0] = 2
        ce[:, 1] = 2 - x[:, :1]
        ce[:, 2] = 2 - x[:, 2:3]
        with self.assertRaisesRegex(ValueError, "training split"):
            bc.fit(x, ce, panel="dev1", manifest_sha256=bc.LOCK["dev1"])
        m = bc.fit(x, ce, panel="route", manifest_sha256=bc.LOCK["route"])
        pred, choices = bc.policies(json.loads(json.dumps(m)), x)
        self.assertLess(np.mean(abs(pred[:, 1:] - x[:, [0, 2]])), .06)
        self.assertEqual(m["scale"][1], 1.)
        for name, selected in choices.items():
            self.assertEqual(selected.shape, (len(x), 3))
            if name != "field_only":
                np.testing.assert_array_equal(selected, np.repeat(selected[:, :1], 3, axis=1))
            if name in ("random_ends", "offline", "peak_prior", "offline_shuffle", "field_only"):
                self.assertEqual(selected.mean(), 64)
        self.assertEqual(choices["online"].sum(), choices["online_adjacent"].sum())
        self.assertLessEqual(np.ptp(choices["online_adjacent"]), 48)
        for name in ("online", "offline"):
            np.testing.assert_array_equal(np.sort(choices[name], 0), np.sort(choices[name+"_shuffle"], 0))
        individual = [bc.online_budget(bc.predict(m, [row]), m["eta"])[0] for row in x]
        np.testing.assert_array_equal(individual, choices["online"][:, 0])
        self.assertTrue(np.all(pred[:, 0] == 0))

    def test_features(self):
        def routes(values, z):
            return SimpleNamespace(wide=values, hw=(16, 16), z=z, refs=[{}])
        z = torch.ones(256, 8)
        f = bc.image_features(routes(np.ones(256), z))
        self.assertEqual(len(f), len(bc.FEATURES))
        self.assertAlmostEqual(f[bc.FEATURES.index("entropy")], 1.)
        np.testing.assert_array_equal(f[-4:], 0)
        z[::2] *= -1
        d = np.zeros(256)
        d[[0, -1]] = 1.
        f = bc.image_features(routes(d, z))
        self.assertAlmostEqual(f[bc.FEATURES.index("spread")], .5)
        self.assertEqual(f[bc.FEATURES.index("top2")], 1.)
        np.testing.assert_array_equal(f[-4:], 1.)

    def test_per_question_target_and_oracle(self):
        rng = np.random.default_rng(4242)
        loss = rng.random((6, 3, 3))
        hits = loss < .4
        oracle = bc.oracles(loss, hits)
        plans = [np.repeat(np.array(p)[:, None], 3, 1) for p in itertools.product(bc.K, repeat=6)
                 if sum(p) == 6*64]
        self.assertAlmostEqual(bc._take(loss, oracle["oracle_ce"]).sum(),
                               min(bc._take(loss, p).sum() for p in plans))
        self.assertEqual(bc._take(hits, oracle["oracle_accuracy"]).sum(),
                         max(bc._take(hits, p).sum() for p in plans))
        by_field = np.tile(bc.K, (6, 1))
        np.testing.assert_array_equal(bc._take(loss, by_field), loss.diagonal(axis1=1, axis2=2))


def fake_row(panel, i):
    key = f"{panel}-{i}"
    visible = i % 2 == 0
    qs = {}
    for f in bc.FIELDS:
        names = NAMES[f]
        letters = list("ABCDEFGHI"[:len(names)])
        target = 0 if visible else len(letters)-1
        options = dict(zip(letters, names.values()))
        ids = dict(zip(letters, names))
        answer = letters[target]
        prompt = "\n".join([f, *(f"{letter}. {options[letter]}" for letter in letters), "Choose"])
        qs[f] = dict(question_id=key+f, letters=letters, options=options, option_ids=ids,
                     answer=answer, target=target, semantic_answer=ids[answer], prompt=prompt)
    return dict(group_id=key, object_id=key, view_id=key, category="widget", camera="C2",
                role="train" if panel == "route" else "design", visibility="visible" if visible else "normal",
                mask_pixels=int(visible), seed=42, scope="per-camera", image=key, image_sha256=key,
                support_view_ids=["support"], supports=["support"], support_group_ids=["ref"],
                support_sha256s=["support"], questions=qs)


def fake_prediction(run, row, k, reverse=False):
    for f, q in row["questions"].items():
        v = list(range(len(q["letters"])))
        if (k == 64) ^ reverse:
            v.reverse()
        yield dict(run_id=run.name, group_id=row["group_id"], object_id=row["object_id"],
                   view_id=row["view_id"], support_view_ids=["support"], question_id=q["question_id"],
                   field=f, adapter="m512", route="wide", pred=q["letters"][np.argmax(v)],
                   logits=v, kq=k, kr=[16], kextra=0, length=k+60, target=q["target"],
                   option_order=list(q["option_ids"].values()),
                   prompt_sha256=hashlib.sha256(q["prompt"].encode()).hexdigest())


def fake_cache(vid, sha):
    g = torch.Generator().manual_seed(sum(map(ord, vid)))
    return dict(z=torch.rand(256, 4, generator=g), h16=torch.rand(256, 4, 5, generator=g),
                hw=(16, 16)), vid, sha


class TestReplay(unittest.TestCase):
    def test_locked_scoring(self):
        sizes = {"route": 8, "dev1": 4, "dev2": 4}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"manifests").mkdir()
            panels = {}
            lock = {}
            for name, n in sizes.items():
                panels[name] = [fake_row(name, i) for i in range(n)]
                path = root/"manifests"/(name+".jsonl")
                path.write_text("".join(json.dumps(r)+"\n" for r in panels[name]))
                lock[name] = bc._sha(path)
            runs = []
            for k in bc.K:
                d = root/str(k)
                d.mkdir()
                runs.append(d)
                config = dict(action="eval", k=k, panels=list(lock), routes=["wide"], fields=list(bc.FIELDS),
                              manifests={str(root/"manifests"/(n+".jsonl")): h for n, h in lock.items()},
                              side=448, taps=[16], slots=[0], ref_k=[16], start=0, stop=None, stride=1,
                              adapter="m512", arch="m512", init_sha256="hash", model_revision="base",
                              dataset_revision="data", precision="bf16", attention="sdpa", source_hash="source",
                              env_hash="env", seed=42)
                bc._write(d/"config.json", config)
                bc._write(d/"result.json", dict(complete=True, processed=16, predictions=48, weights="model"))
                bc._write(d/"exit.json", dict(status="passed"))
            with patch.object(bc, "LOCK", lock), patch.object(bc, "SIZES", sizes), \
                 patch("lt.locks.ROOT", root), patch("lt.routes_map_extract.load", fake_cache), \
                 contextlib.redirect_stdout(io.StringIO()):
                for reverse, output in ((False, "a"), (True, "b")):
                    for k, run in zip(bc.K, runs):
                        for panel, rows in panels.items():
                            predictions = [p for row in rows for p in fake_prediction(
                                run, row, k, reverse and panel != "route")]
                            (run/f"panel-{panel}.jsonl").write_text(
                                "".join(json.dumps(r)+"\n" for r in predictions))
                    bc.run(runs[::-1], root/output)
                for name in ("model.json", "dev1.decisions.json", "dev2.decisions.json"):
                    self.assertEqual(bc._sha(root/"a"/name), bc._sha(root/"b"/name))
                self.assertNotEqual(bc._sha(root/"a/policy.csv"), bc._sha(root/"b/policy.csv"))
                meta = json.loads((root/"a/summary.json").read_bytes())
                self.assertTrue(all(v["greedy_conflicts"] == 0 for v in meta["arms"]))
                self.assertEqual(meta["panel"]["groups"], 16)
                for name, digest in meta["outputs"].items():
                    self.assertEqual(digest, bc._sha(root/"a"/name))
                record = json.loads((root/"a/route.curve.jsonl").read_text().splitlines()[0])
                self.assertAlmostEqual(record["ce"], np.log1p(np.exp(1.)))
                pred_path = runs[-1]/"panel-dev1.jsonl"
                altered = pred_path.read_text().splitlines()
                altered[0] = json.dumps(dict(json.loads(altered[0]), pred="B"))
                pred_path.write_text("\n".join(altered)+"\n")
                with self.assertRaisesRegex(ValueError, "greedy conflicts"):
                    bc.run(runs, root/"bad")
                result = runs[-1]/"result.json"
                result.write_text(json.dumps(dict(json.loads(result.read_bytes()), weights="other")))
                with self.assertRaisesRegex(ValueError, "mixed runs"):
                    bc.run(runs, root/"mixed")
