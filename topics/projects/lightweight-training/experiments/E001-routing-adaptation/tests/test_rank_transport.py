import gzip
from hashlib import sha256
import json
import os
from types import SimpleNamespace
import unittest

import torch

from lt.host import slot_info, tensor_hash
from lt.learn import inputs
from lt.map_factor import add_map as add_x5
from lt.rank_transport import POLICIES, RankTransportHost, add_map, validate
from lt.reference_factor import FactorRoutes


def cfg(plan):
    return dict(rank_transport=plan, action="eval", side=448, taps=[16], slots=[0], ref_k=[16],
                k=64, routes=["wide"], feature="map", require_cache=True, panels=["dev1", "dev2"],
                fields=["vis", "type", "loc", "binding"], micro_eval=4)


def example(plan):
    g = torch.Generator().manual_seed(692)
    def image():
        return dict(hw=(16, 16), z=torch.randn(256, 32, generator=g).bfloat16(),
                    h16=torch.randn(256, 4, 16, generator=g).bfloat16())
    pair = FactorRoutes(image(), image(), image(), "001")
    pair.rank_plan, pair.map_plan = plan, "0"+plan[1]+"0"
    return pair


class RankTest(unittest.TestCase):
    def test_factorial_transport(self):
        observed = {}
        for plan in POLICIES:
            pair = example(plan)
            validate(cfg(plan))
            got = inputs(pair, "wide", 64, cfg(plan))
            slot = got[-1]
            extra = slot["extra"]
            observed[plan] = extra
            source = add_x5(pair, pair.route("wide", 64), pair.map_plan)
            info = slot["meta"].pop("rank_transport")
            self.assertEqual(info["channels"], extra.tolist())
            self.assertEqual(info["fields"], [pair.selection_wide, pair.wide])
            self.assertEqual(slot["meta"]["selected_wide"], extra[:, 0].tolist())
            self.assertEqual(slot["sources"], source["sources"])
            self.assertTrue(torch.equal(slot["z"], source["z"]))
            self.assertTrue(torch.equal(extra[:, [0, 5, 6, 7]], observed["000"][:, [0, 5, 6, 7]]))
            if plan in ("000", "111"):
                source["meta"].pop("map_factor")
                self.assertEqual(slot_info([slot]), slot_info([source]))
            idx = slot["idx"].tolist()
            self.assertEqual(sorted(info["donors"]), idx)
            if plan[0] == plan[1]:
                self.assertEqual(info["donors"], idx)
            rank, value, norm = [torch.tensor(info["fields"][int(bit)]) for bit in plan]
            order = sorted(range(64), key=lambda j: (-float(rank[idx[j]]), idx[j]))
            v = value[idx].sort(descending=True).values
            med = norm.median()
            mad = (norm-med).abs().median().clamp_min(1.e-4)
            rel = ((v-med)/(mad*1.4826)).clamp(-4, 12)
            self.assertTrue(torch.equal(rel, extra[order, 1]*4))
        self.assertEqual(len({tensor_hash(v) for v in observed.values()}), 8)
        for suffix in ("00", "01", "10", "11"):
            a, b = (observed[r+suffix] for r in "01")
            self.assertTrue(torch.equal(a[:, 1:5].sort(0).values, b[:, 1:5].sort(0).values))

    def test_clipping_and_ties(self):
        pair = example("100")
        pair._selection.wide = [i/256 for i in range(256)]
        pair._map.wide = [0.]*192+[1., 1., 2., 2.]+[0.]*60
        slot = add_map(pair, pair.route("wide", 64), "100")
        # Equal clipped scores retain order of the unclipped raw values,
        # then ascending original coordinates on an exact raw tie.
        self.assertEqual(slot["meta"]["rank_transport"]["donors"][:4], [253, 252, 255, 254])
        pair.rank_plan = "001"
        scaled = add_map(pair, pair.route("wide", 64), "001")
        self.assertTrue(torch.all(scaled["extra"][:, 1] == 3))
        self.assertTrue(torch.all(scaled["extra"][:, 4] == 2))
        pair.rank_plan = pair.map_plan = "000"
        baseline = add_map(pair, pair.route("wide", 64), "000")
        self.assertTrue(torch.equal(baseline["extra"][:, 5:], scaled["extra"][:, 5:]))

    def test_reject(self):
        for k, v in (("action", "train"), ("require_cache", False), ("map_factor", "000"),
                     ("reference_factor", "000"), ("k", 16), ("control", "within"),
                     ("rank_transport", "0"), ("rank_transport", 100)):
            with self.assertRaises(ValueError, msg=k):
                validate({**cfg("000"), k: v})
        pair = example("011")
        s = pair.route("wide", 64)
        with self.assertRaises(ValueError):
            add_map(pair, s, "111")
        add_map(pair, s, "011")
        with self.assertRaises(ValueError):
            add_map(pair, s, "011")


@unittest.skipUnless(os.environ.get("LT_X6_REPLAY") == "1", "optional X5 endpoint cache checks")
class EndpointReplay(unittest.TestCase):
    @torch.no_grad()
    def test_endpoint_inputs(self):
        from lt.locks import ROOT, digest
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertLessEqual(len(os.sched_getaffinity(0)), 4)
        for plan, suffix, pre_sha, layout_sha in [
                ("000", "4203accbf9284b9486a79d5549665570",
                 "b37f806c56775abf4772041a1c55ba5228016d1a5d5f39491ca0321859405353",
                 "64d1fe173a0efe96ef66ff5c1c5c5dcb21e5312a2a69be651a0ec0da09fe484b"),
                ("111", "ee8fe51864174582ba73e787930551da",
                 "a00794793c230bcdfa38e6a00be60f01e3085a0b2c0b9851c0125f3dbd064303",
                 "9c6509407fa60031ac2db69c0839c5ccd5f9509f663bd71e06f7c789da78b195")]:
            d = ROOT/"runs"/("20261228T015049Z-gpu41-"+suffix)
            self.assertEqual(digest(d/"preprocess.json"), pre_sha)
            self.assertEqual(digest(d/"layouts.jsonl.gz"), layout_sha)
            pre = json.loads((d/"preprocess.json").read_bytes())
            self.assertEqual(len(pre), 384)
            h = SimpleNamespace(cache_dir=ROOT/"cache/vision-448", side=448, n=256, taps=[16],
                                device="cpu", hits=0, writes=0)
            host = RankTransportHost(h, plan)
            aggregate, max_field, max_channel = sha256(), 0., 0.
            with gzip.open(d/"layouts.jsonl.gz") as stream:
                for i, (info, line) in enumerate(zip(pre, stream, strict=True)):
                    q, ref = info["query"], info["native"]
                    row = dict(role="design", support_role="bank", image="q#"+q["sha256"],
                               view_id=q["view_id"], image_sha256=q["sha256"],
                               supports=["ref#"+ref["sha256"]], support_view_ids=[ref["view_id"]],
                               support_sha256s=[ref["sha256"]])
                    pair = host.images(row, [0], must_hit=True)
                    got = inputs(pair, "wide", 64, cfg(plan))
                    old = inputs(pair, "wide", 64, dict(action="eval", feature="map", ref_k=[16],
                                                       map_factor=pair.map_plan))
                    payload = got[-1]["meta"].pop("rank_transport")
                    old[-1]["meta"].pop("map_factor")
                    current = slot_info(got)
                    self.assertEqual(current, slot_info(old))
                    aggregate.update(json.dumps(current, sort_keys=True).encode())
                    t = json.loads(line)
                    self.assertEqual((t["id"], t["view_id"], t["route"]), (i, row["view_id"], "wide"))
                    self.assertEqual(current[0], t["slots"][0])
                    for key in ("idx", "sources", "feature_sha256"):
                        self.assertEqual(current[1][key], t["slots"][1][key])
                    recorded = t["slots"][1]["meta"]["map_factor"]
                    def error(key):
                        return float(abs(torch.tensor(recorded[key])-torch.tensor(payload[key])).max())
                    max_field, max_channel = max(max_field, error("fields")), max(max_channel, error("channels"))
            self.assertLessEqual(max_field, 5.e-6)
            self.assertEqual((h.hits, h.writes), (1152, 0))
            print(json.dumps(dict(plan=plan, groups=384, max_field=max_field, max_channel=max_channel,
                                  seq_sha256=aggregate.hexdigest())), flush=True)


if __name__ == "__main__":
    unittest.main()
