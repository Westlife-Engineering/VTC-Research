"""CPU synthetic verification of both original gates, masks, dual tracks and provenance."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import gate_replay as g
import paired


def normal():
    return np.random.default_rng(42).random((12, 4, 576), dtype=np.float32)


def digest(path):
    return paired.digest(path)["sha256"]


def fixture(root, sample, maps):
    import torch
    from safetensors.torch import save_file
    sid = sample["id"]
    key = hashlib.sha256(sid.encode()).hexdigest()
    path = root/"cache/prompts"/key[:2]/(key+".safetensors")
    path.parent.mkdir(parents=True, exist_ok=True)
    pos = np.arange(3*613, dtype=np.int64).reshape(3,1,613)
    ids = np.zeros((1,613), np.int64)
    qpos = np.arange(10,586)
    ids[0,qpos] = 151655
    mask = np.ones_like(ids)
    query = torch.zeros((576,3584), dtype=torch.bfloat16)
    tensors = dict(inputs=ids, mask=mask, pos=pos, qpos=qpos, **dict(zip(g.MAP_KEYS, maps)))
    save_file(dict(query=query, **{k: torch.from_numpy(x) for k,x in tensors.items()}), str(path),
              metadata=dict(id=sid, model=g.MODEL, bank="bank"))
    signature = dict(grid=[24,24], n=576, text_rows=37, ids_hash=g.sha_array(ids),
                     mask_hash=g.sha_array(mask), position_hash_full=g.sha_array(pos),
                     visual_hash=g.sha_array(query.view(torch.uint8).numpy()))
    index = dict(id=sid, image=sample["sha256"], signature=signature, file=digest(path))
    rows = {}
    for i, a in enumerate(g.ACTIONS):
        selected = list(range(i, 192+i))
        keep = [j for j in range(613) if not 10 <= j < 586 or j-10 in selected]
        ph = g.sha_array(np.take(pos, keep, axis=-1))
        rows[a] = dict(id=sid, role=sample["role"], sha256=sample["sha256"], **signature,
                       arm=a, branch="single", action=a, score=i, yes=i, no=0., selected=selected,
                       order=selected, k=192, hit=None, defect=None, coverage=None, position_hash=ph,
                       readout_arm=a)
    for arm, n in ((g.P61, 4), (g.MERGER, 1)):
        b, a, signals = g.old.policy(maps[:n], g.old.fit(normal()[:, :n]), 192)
        action = g.old.UP_RANK if a is None else a
        rows[arm] = dict(rows[action], arm=arm, branch=b, signals=signals, maps_sha=g.sha_array(maps[:n]),
                         x=1 if b == "U" else None, steps=370 if b == "U" else 192)
    return rows, index, (maps, pos, qpos, signature)


class PolicyTests(unittest.TestCase):
    def test_equivalence_and_zero_fill(self):
        values = normal()
        fitted = g.prepare(values)
        concentrated = np.zeros((4,576), np.float32)
        concentrated[:, 0:8] = 2
        flat = np.ones_like(concentrated)*1.5
        gates = set()
        for x in [*values, flat, concentrated, np.zeros_like(flat)]:
            for size, key in ((4, "all"), (1, "m")):
                expected = g.old.policy(x[:size], g.old.fit(values[:, :size]), 192)
                self.assertEqual(g.classify(x, fitted[key], range(size), False), expected)
                gates.add(expected[0])
            for name, keep in g.LAYERS.items():
                filled = x.astype(float)
                for j in set(range(4))-set(keep):
                    filled[j] = fitted["all"]["layers"][0][0,j,0]
                expected = g.old.policy(filled, fitted["all"], 192)
                self.assertEqual(g.classify(x, fitted["all"], keep, True), expected)
                if name == "m" and expected[0] != "L":
                    self.assertEqual(expected[2]["CP31"], 0)
        self.assertEqual(gates, {"L", "U", "B"})

    def test_reduced_risk_and_concentration(self):
        fit = g.prepare(normal())
        for keep_name in ("no8", "16"):
            keep = g.LAYERS[keep_name]
            maps = np.full((4,576), 1.5, np.float32)
            maps[keep[-1], :48] += 2
            maps[0, 30] += 100
            _, _, signals = g.classify(maps, fit[keep_name], keep, False)
            z = g.old.standardize(maps[list(keep)][None], fit[keep_name]["layers"])[0]
            focus = sorted(np.maximum(z[1:].mean(0), 0), reverse=True)
            self.assertAlmostEqual(signals["CP31"], sum(focus[:48])/sum(focus[:192]))

    def test_prefix_and_overrides(self):
        u, l, b = ("U", None, {}), ("L", g.old.LOW_LINEAR, {}), ("B", g.old.SIDE, {})
        for x in (3,4):
            order = {g.old.UP_RANK: {"order": list(range(192))},
                     g.old.UP_BASE: {"order": list(range(x, x+192))}}
            self.assertEqual(g.disagreement(order), x)
            self.assertEqual(g.resolve(u,x)[1], g.old.UP_RANK if x==3 else g.old.UP_BASE)
            self.assertEqual(g.resolve(b,x,"bu"), g.resolve(u,x))
            self.assertEqual(g.resolve(u,x,"ub"), ("U", g.old.UP_BASE, None))
            self.assertEqual(g.resolve(l,x,"lf"), ("L", g.old.LOW_FIXED, None))
            self.assertEqual(g.resolve(b,x,"bb"), ("B", g.old.UP_BASE, None))
            self.assertEqual(g.resolve(l,x,"ur"), g.resolve(l,x))


class EntryTests(unittest.TestCase):
    def test_mixed_groups_and_switches(self):
        # Two tiny images change action inside L without changing coarse branch.
        # Another member changes both, and a normal member is unaffected.
        group = {("sim", "A", "p", "mixed"): {("test", g.P61): [
            ("t2", "tiny", "L", "lr", "L", "lf", True, False),
            ("o", "other", "U", "fr", "B", "side", True, True),
            ("t1", "tiny", "L", "lr", "L", "lf", True, True),
            ("n", "normal", "B", "side", "B", "side", False, False)]},
            ("sim", "A", "p", "one"): {("test", g.P61): [
            ("t3", "tiny", "L", "lf", "L", "lf", False, False)]}}
        gf, af = io.StringIO(), io.StringIO()
        summary, = g.summarize(group, gf, af)
        self.assertEqual((summary["images"], summary["groups"]), (5, 2))
        self.assertEqual((summary["action_changes"], summary["action_changed_groups"]), (3, 1))
        self.assertEqual(summary["branch_changed_groups"], 1)
        endpoints = summary["endpoints"]
        self.assertEqual(endpoints["tiny_recall"]["branch_changed_groups"], 0)
        self.assertEqual(endpoints["tiny_recall"]["action_changed_groups"], 1)
        self.assertEqual(endpoints["tiny_recall"]["score_changes"], 1)
        self.assertEqual(endpoints["recall"]["groups"], 2)
        self.assertEqual(endpoints["fpr"]["action_changed_groups"], 0)
        by_group = [json.loads(r) for r in gf.getvalue().splitlines()]
        self.assertEqual([r["id"] for r in by_group[0]["members"]], ["n", "o", "t1", "t2"])
        by_action = [json.loads(r) for r in af.getvalue().splitlines()]
        self.assertEqual(sum(r["images"] for r in by_action), 5)
        switch, = [r for r in by_action if r["parent_action"] == "lr"]
        self.assertEqual((switch["action_changes"], switch["action_changed_groups"]), (2, 1))

    def test_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root/"run"
            parent.mkdir()
            folder = root/"bank/ds/prod"
            folder.mkdir(parents=True)
            np.save(folder/"normal.npy", normal())
            paired.write(folder/"verified.json", dict(product="ds/prod", revision=g.MODEL,
                         files={"bank.safetensors": {"sha": "bank"}}))
            cert = root/"bank/certified.json"
            paired.write(cert, dict(products={"ds/prod": digest(folder/"normal.npy")}))
            predictions, cache, samples = [], {}, {}
            for role in ("A", "calibration"):
                sample = dict(id=role, role=role, group_id=role, label=0, tiny=False, dataset="ds",
                              product="prod", sha256=role, image=role)
                paired.write(root/role, sample)
                samples[role] = digest(root/role)
                rows, entry, tensors = fixture(root, sample, normal()[0])
                predictions.extend(rows.values())
                cache[role] = entry
            index = parent/"cache_index.json"
            paired.write(index, cache)
            paired.write(parent/"review.json", dict(details=dict(cache_index=digest(index))))
            path = parent/"predictions.jsonl"
            path.write_text("".join(json.dumps(x)+"\n" for x in predictions))
            cfg = dict(model=g.MODEL, k=192, write_cache=True, size=672, cache_run=None, backend="sdpa",
                       dtype="BF16", tf32=False, readout="all; FP32 log_softmax Yes 9454 - No 2753",
                       arms=list(rows))
            frozen = dict(config=cfg, samples=samples, assets={str(cert): digest(cert)})
            fake = SimpleNamespace(info=lambda key: (parent, frozen, dict(receipt="ok"), [str(path)]),
                get=lambda path: json.loads(Path(path).read_text()), R=root,
                manifest=lambda name: root/name, sha=digest)
            study = root/"study.json"
            paired.write(study, dict(config=dict(pred=["R01"],samples=list(samples)), samples=samples,
                                     parents=[parent.name], receipts=dict(R01="ok")))
            with patch.dict(sys.modules, study=fake):
                g.main(study)
            summary = fake.get(root/"out/summary.json")
            self.assertEqual(summary["parent_matches"], {g.P61:2, g.MERGER:2})
            self.assertEqual(len(summary["changes"]), 2*len(g.ARMS))
            ids = paired.manifests(root/"A", root/"calibration")
            paired.predictions(ids, {"arms":g.ARMS}, [root/"out/predictions.jsonl"], False)
            audit = fake.get(root/"out/audit.json")
            self.assertEqual(len(audit["outputs"]), 4)
            for name in ("groups.jsonl", "actions.jsonl"):
                self.assertEqual(len((root/"out"/name).read_text().splitlines()), 2*len(g.ARMS))
            cal, = [v for v in summary["changes"] if v["role"] == "calibration" and v["arm"] == "r_8"]
            self.assertEqual(cal["endpoints"]["normal_calibration"]["groups"], 1)
            for edit in ({"position_hash":"bad"}, {"readout_arm":g.old.SIDE}, {"score":999}):
                wrong = copy.deepcopy(rows)
                wrong[g.old.LOW_FIXED].update(edit)
                with self.assertRaises(ValueError):
                    g.verify_image(sample, wrong, *tensors[1:])
            rows[g.P61]["signals"]["PKB0131"] += 1e-6
            with self.assertRaises(ValueError):
                g.verify_parents(rows, tensors[0], g.prepare(normal()))


if __name__ == "__main__":
    unittest.main()

