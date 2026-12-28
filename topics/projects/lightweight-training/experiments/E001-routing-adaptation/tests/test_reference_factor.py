"""CPU tests for X4, with opt-in read-only replay of the two X2 endpoint ledgers."""
from collections import Counter
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt import pixel_mirror as pm
from lt.host import slot_info, tensor_hash
from lt.learn import inputs
from lt.reference_factor import FactorRoutes, POLICIES, ROLES, ReferenceFactorHost, validate
from lt.routes import Routes


def config(plan):
    return dict(reference_factor=plan, action="eval", side=448, taps=[16], slots=[0], ref_k=[16],
                k=64, routes=["wide"], feature="map", require_cache=True, panels=["dev1", "dev2"],
                fields=["vis", "type", "loc", "binding"], micro_eval=4)


def host(root):
    return SimpleNamespace(cache_dir=root, side=448, n=256, taps=[16], device="cpu", hits=0, writes=0)


def row(query, ref):
    return dict(role="design", support_role="bank", image="query#"+query["sha256"],
                view_id=query["view_id"], image_sha256=query["sha256"], supports=["support#"+ref["sha256"]],
                support_view_ids=[ref["view_id"]], support_sha256s=[ref["sha256"]])


def image(seed):
    rng = torch.Generator().manual_seed(seed)
    return dict(hw=(16, 16), z=torch.randn(256, 3584, generator=rng).bfloat16(),
                h16=torch.randn(256, 4, 1280, generator=rng).bfloat16())


def expected_map(values, idx):
    # Independent lower order statistics for the even number of dense locations.
    d = torch.tensor(values, dtype=torch.float32)
    med = d.sort().values[127]
    scale = (d-med).abs().sort().values[127].clamp_min(1e-4)*1.4826
    top = d.sort().values[-2:].mean()
    v = d[idx]
    rel = ((v-med)/scale).clamp(-4, 12)
    c = torch.ones_like(v)
    return torch.stack((v, rel/4, rel.relu()/4, (rel-2).relu()/4, (rel-4).relu()/4,
                        c*top, c*med, c*scale), 1)


class FactorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = [image(i) for i in (1, 2, 3)]
        cls.item = row(dict(view_id="q", sha256="a"*64), dict(view_id="r", sha256="b"*64))

    def test_eight_input_combinations(self):
        query, a, b = self.data
        native, flip = [Routes(query, [r]) for r in (a, b)]
        sources = native, flip
        base = [inputs(source, "wide", 64, config("000")) for source in sources]
        self.assertNotEqual(base[0][1]["idx"].tolist(), base[1][1]["idx"].tolist())
        self.assertFalse(torch.equal(base[0][1]["extra"][0, -3:], base[1][1]["extra"][0, -3:]))
        observed = set()
        for plan in POLICIES:
            cfg = config(plan)
            validate(cfg)
            lm, sel, ev = map(int, plan)
            pair = FactorRoutes(query, a, b, plan)
            self.assertIs(pair.refs[0], (a, b)[lm])
            self.assertEqual(pair.wide, sources[ev].wide)
            self.assertEqual(pair.selection_wide, sources[sel].wide)
            self.assertNotIn("selected_wide", pair.route("wide", 64)["meta"])
            ref, q = inputs(pair, "wide", 64, cfg)
            self.assertEqual(slot_info([ref]), slot_info([base[lm][0]]))
            self.assertTrue(torch.equal(q["idx"], base[sel][1]["idx"]))
            self.assertTrue(torch.equal(q["z"], query["z"][q["idx"]]))
            self.assertEqual(q["sources"], base[sel][1]["sources"])
            expected = expected_map(sources[ev].wide, q["idx"])
            self.assertTrue(torch.equal(q["extra"], expected))
            self.assertEqual(q["meta"]["selected_wide"], expected[:, 0].tolist())
            observed.add((tensor_hash(ref["z"]), tensor_hash(q["z"]), tensor_hash(q["extra"])))
            if plan in ("000", "111"):
                self.assertEqual(slot_info([ref, q]), slot_info(base[lm]))
        self.assertEqual(len(observed), 8)

    def test_readonly_keys_and_trace(self):
        fake = host(Path("/x4/mock"))
        store = {}
        for data, (vid, sha, axis) in zip(self.data, (("q", "a"*64, "identity"),
                                                    ("r", "b"*64, "identity"), ("r", "b"*64, "v"))):
            key = pm.cache_key(vid, sha, axis)
            ident = pm._ident(key)
            folder = fake.cache_dir if axis == "identity" else fake.cache_dir/pm.VERSION
            store[folder/(ident+".pt")] = dict(key=key, id=ident, data=data,
                                               native_rgb_sha256="c"*64, rgb_sha256="d"*64)
        with patch.object(Path, "exists", lambda p: p in store), patch.object(
                torch, "load", side_effect=lambda path, **kw: store[path]), patch.object(
                pm, "_publish", side_effect=AssertionError("unexpected cache write")):
            for plan in POLICIES:
                h = ReferenceFactorHost(fake, plan)
                trace = h.trace(self.item)
                self.assertEqual(trace["query"], h.native.trace(self.item)["query"])
                self.assertEqual(trace["ref_v"], h.vertical.trace(self.item)["reference"])
                self.assertEqual(trace["roles"], {r: trace[("native", "ref_v")[int(b)]]["key"]
                                                 for r, b in zip(ROLES, plan)})
                p = h.images(self.item, [0], must_hit=True)
                self.assertEqual(p.plan, plan)
                self.assertTrue(torch.equal(p.q["z"], self.data[0]["z"]))
                self.assertTrue(torch.equal(p.refs[0]["z"], self.data[1+int(plan[0])]["z"]))
                if plan in ("000", "111"):
                    x2 = (h.native if plan == "000" else h.vertical).images(self.item, must_hit=True)
                    self.assertEqual(slot_info(inputs(p, "wide", 64, config(plan))),
                                     slot_info(inputs(x2, "wide", 64, config(plan))))
            self.assertEqual((fake.hits, fake.writes), (8*3+2*2, 0))
            file = next(f for f in store if f.parent.name == pm.VERSION)
            store[file]["id"] = "bad"
            with self.assertRaisesRegex(ValueError, "mismatch"):
                h.images(self.item)
            del store[file]
            with self.assertRaises(FileNotFoundError):
                h.images(self.item)

    def test_eval_only(self):
        for key, value in (("reference_factor", 1), ("action", "train"), ("fields", ["vis"]),
                           ("k", 16), ("feature", "map_local"), ("control", "shift"), ("slots", [1]),
                           ("require_cache", False), ("pixel_mirror", "identity"), ("panels", ["route"])):
            with self.assertRaises(ValueError):
                validate({**config("000"), key: value})
        fake = host(Path("/x4/mock"))
        for bad in (0, "identity", "00", "0010", "01v"):
            with self.assertRaises(ValueError):
                ReferenceFactorHost(fake, bad)
        h = ReferenceFactorHost(fake, "010")
        for kw in (dict(slots=[1]), dict(cache=False), dict(must_hit=False)):
            with self.assertRaises(ValueError):
                h.images(self.item, **kw)
        for bad in (dict(role="train"), dict(support_role="train"), dict(image="different")):
            with self.assertRaises(ValueError):
                h.images(dict(self.item, **bad))
        for name, k in (("wide", 16), ("global", 64)):
            with self.assertRaises(ValueError):
                FactorRoutes(*self.data, "110").route(name, k)
        self.assertEqual((fake.hits, fake.writes), (0, 0))


@unittest.skipUnless(os.environ.get("LT_X4_REPLAY") == "1", "optional X2 cache replay")
class EndpointReplay(unittest.TestCase):
    @torch.no_grad()
    def test_x2_inputs(self):
        from lt.locks import ROOT, digest
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertLessEqual(len(os.sched_getaffinity(0)), 4)
        source = [
            ("000", "20261228T010817Z-gpu41-be3dcc36c98946e3aba8596230d5b717",
             "cdc6f3de79c73adb8cbe07bd9bc104442fd88a8f7c265d6900acb353803f0d22",
             "7560b52a006f18810ec46d32983f1f936c5529953cb26a5f51edf4629d3d1f0d"),
            ("111", "20261228T010818Z-gpu41-adec7da4a6d341aab7474b7098288882",
             "87a0c90d8458d4efd6657f81245b5ad37d9c611e9036efa5f42e0ed249b3be40",
             "e3166f6642c63509c62ed00799ffbb104f460f1d387e7ceff974d4c02bec63ea")]
        for plan, run, pre_sha, layout_sha in source:
            folder = ROOT/"runs"/run
            self.assertEqual(digest(folder/"preprocess.json"), pre_sha)
            self.assertEqual(digest(folder/"layouts.jsonl.gz"), layout_sha)
            trace = json.loads((folder/"preprocess.json").read_bytes())
            self.assertEqual(len(trace), 384)
            fake = host(ROOT/"cache/vision-448")
            wrapper = ReferenceFactorHost(fake, plan)
            agg, counts, maxerr = sha256(), Counter(), 0.
            with gzip.open(folder/"layouts.jsonl.gz") as stream:
                for i, (item, line) in enumerate(zip(trace, stream, strict=True)):
                    r = row(item["query"], item["reference"])
                    t = json.loads(line)
                    self.assertEqual((t["id"], t["view_id"], t["route"]), (i, r["view_id"], "wide"))
                    x2 = wrapper.native if plan == "000" else wrapper.vertical
                    self.assertEqual(x2.trace(r), item)
                    pair = wrapper.images(r, [0], must_hit=True)
                    slots = inputs(pair, "wide", 64, config(plan))
                    current = slot_info(slots)
                    # Ordinary X2 comparison over the very same cached inputs.
                    expected = inputs(Routes(pair.q, pair.refs), "wide", 64, config(plan))
                    self.assertEqual(current, slot_info(expected))
                    self.assertTrue(torch.equal(slots[1]["extra"], expected_map(pair.wide, slots[1]["idx"])))
                    agg.update(json.dumps(current, sort_keys=True).encode())
                    support, query = t["slots"]
                    self.assertEqual(current[0], support)
                    idx = query["idx"]
                    self.assertEqual(tensor_hash(pair.z[idx]), query["feature_sha256"])
                    scores = torch.tensor(pair.wide)
                    outside = sorted(set(range(256))-set(idx))
                    self.assertGreaterEqual(float(scores[idx].min()-scores[outside].max()), -1e-5)
                    maxerr = max(maxerr, float((scores[idx]-torch.tensor(query["meta"]["selected_wide"])).abs().max()))
                    counts[len(set(idx) & set(current[1]["idx"]))] += 1
            self.assertLessEqual(maxerr, 5e-6)
            self.assertEqual((fake.hits, fake.writes), (1152, 0))
            print(json.dumps(dict(plan=plan, x2_cpu=384, x2_gpu_overlap=dict(counts),
                                  max_abs=maxerr, seq_sha256=agg.hexdigest())), flush=True)


if __name__ == "__main__":
    unittest.main()
