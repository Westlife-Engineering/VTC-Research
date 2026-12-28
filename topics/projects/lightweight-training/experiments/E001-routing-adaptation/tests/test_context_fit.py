"""K8b CPU controls. The optional structural test reads only tune and accepted K8 files."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from lt import context_fit as fit


@unittest.skipUnless(os.environ.get("K8_TUNE") == "1", "requires gpu41 tune and K8 weights")
class Frozen(unittest.TestCase):
    def test_real_first(self):
        from test_hidden_reference import Tiny
        from lt.data import load_rows
        from lt.routes import Routes
        from lt.routes_map_extract import load
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        path = fit.ROOT/"manifests/tune.jsonl"
        self.assertEqual(fit.digest(path), fit.ref.TUNE)
        rows = load_rows(path)
        row = rows[0]
        spec = json.loads((Path(os.environ["LT_EXP"])/"configs/k8b.json").read_bytes())
        audit = json.loads(fit.AUDIT.read_bytes())
        for job in spec["jobs"]:
            parent = fit.ROOT/"runs"/audit["training"][job["fit_mode"]]["run"]
            c = json.loads((parent/"config.json").read_bytes())
            for k in ("delta_version", "hidden_delta", "lr", "objects_per_step", "save_steps"):
                del c[k]
            c.update(spec["common"])
            c.update(job, init_sha256=fit.digest(job["init"]))
            train, deploy, weights = fit.validate(c)
            if job["fit_mode"] == "delta":
                sample = train, deploy, weights
        for bad in (dict(action="eval"), dict(init_sha256=""), dict(core_control="off"),
                    dict(panels=["dev1"]), dict(fit_mode="task")):
            with self.assertRaises(ValueError):
                fit.validate(dict(c, **bad))
        train, deploy, weights = sample
        bank, metas, _ = fit.delta.reference(train, rows, fit.stream(rows, train))
        self.assertEqual(bank.shape, (384, 3, 3, 16, 3584))
        self.assertEqual(sum(fit.layout(m)[1] for m in metas), 88)
        q = load(row["view_id"], row["image_sha256"])[0]
        s = load(row["support_view_ids"][0], row["support_sha256s"][0])[0]
        host = Tiny(Routes(q, [s]))
        model = fit.endpoint(host, deploy, weights)
        # Recreate the tiny short reference using the same CPU text and block substitutes.
        depth = fit.ref.DepthMode
        with patch.object(fit.ref, "DepthMode", lambda arm, bank: depth(arm, bank, heads=1, width=8)):
            meta, teacher = fit.ref.example(host, model.base, row)
        meta = json.loads(json.dumps(meta))
        self.assertEqual(meta["short"][-1]["idx"], metas[0]["short"][-1]["idx"])
        self.assertEqual(fit.layout(meta), fit.layout(metas[0]))
        record, states = fit.example(host, row, deploy, model, meta, teacher, True)
        self.assertEqual([s["gain"] for s in record["traces"]], [0., 1., .5])
        self.assertEqual(len({s["embedded"][0] for s in record["traces"]}), 3)
        self.assertTrue(torch.equal(states, fit.example(host, row, deploy, model, meta, teacher, False)[1]))
        self.assertEqual(fit.model_hash(model), weights)
        source = fit.ROOT/"runs"/audit["training"]["delta"]["run"]/"inputs.jsonl.gz"
        with fit.gzip.open(source, "rt") as f:
            previous = json.loads(f.readline())
        stats = fit.verify_trace(record, states, teacher, meta, previous, True)
        self.assertGreater(stats["total"]["u2"], 0)
        with self.assertRaises(ValueError):
            fit.verify_trace(record, states.flip(0), teacher, meta, previous, True)
        meta["logits"]["short"] = "wrong"
        with self.assertRaises(ValueError):
            fit.example(host, row, deploy, model, meta, teacher, True)
        self.assertTrue(all(not m._forward_hooks for m in host.lm.layers.modules()))


class Geometry(unittest.TestCase):
    def test_decomposition_and_negative_controls(self):
        d = torch.arange(48, dtype=torch.float64).reshape(16, 3)
        d[:2] = 0
        parts = fit.moments(d, 2*d, d, 2)
        full = parts["total"]
        self.assertAlmostEqual(full["u2"], 4*full["d2"])
        self.assertAlmostEqual(full["dot"], 2*full["d2"])
        self.assertEqual(full["nonlinear"], 0)
        self.assertLess(full["perm_dot"], full["dot"])
        self.assertLess(full["shift_dot"], full["dot"])
        self.assertEqual(parts["common"]["dot"], parts["common"]["perm_dot"])
        for k in full:
            self.assertAlmostEqual(full[k], parts["common"][k]+parts["spatial"][k])
        with self.assertRaises(ValueError):
            fit.moments(d, 2*d, d, 3)
        d[-1] = float("nan")
        with self.assertRaises(ValueError):
            fit.moments(d, 2*d, d, 2)

    @staticmethod
    def records(factors):
        d = torch.arange(16, dtype=torch.float64).reshape(16,1)
        return [dict(product=k, part=part, **stats) for k, a in factors
                for part, stats in fit.moments(d, a*d, .5*a*d, 0).items()]

    def test_folds(self):
        data = self.records([("A", 6), ("A", 7), ("B", 2), ("C", 2)])
        folds, totals = fit.crossfit(data)
        self.assertEqual(len(folds), 9)
        self.assertEqual(len(totals), 3)
        for item in data:
            if item["product"] == "A":
                self.assertEqual(item["alpha"], .5)
                self.assertEqual(item["shared"], .5)
            else:
                self.assertAlmostEqual(item["alpha"], 15/89)
        with self.assertRaises(ValueError):
            fit.crossfit(self.records([("A",1)]))

    def test_reversal_and_zero(self):
        for a in (-2, 0, 2):
            _, totals = fit.crossfit(self.records([("A",a), ("B",a)]))
            for t in totals:
                self.assertEqual(t["cv"], int(a<=0))
                self.assertEqual(t["cv_signed"], int(a==0))
                self.assertEqual(t["raw"], (a-1)**2)
                self.assertEqual(t["half_actual"], t["half_linear"])
                self.assertEqual(t["cosine"], None if not a else a/2)

    def test_real_intervention_deviation(self):
        d = torch.arange(16, dtype=torch.float64).reshape(16,1)
        t = fit.moments(d, 2*d, 1.25*d, 0)["total"]
        result = fit.aggregate([dict(alpha=.5, shared=.5, **t)])
        self.assertEqual(result["half_linear"], 0)
        self.assertEqual(result["half_actual"], .0625)
        self.assertEqual(result["relative_nonlinear"], .0625)
