import gzip
from hashlib import sha256
import json
import os
from types import SimpleNamespace
import unittest

import torch

from lt.host import slot_info, tensor_hash
from lt.learn import inputs
from lt.map_factor import POLICIES, MapFactorHost, add_map, validate
from lt.reference_factor import FactorRoutes, ReferenceFactorHost


def config(plan):
    return dict(map_factor=plan, action="eval", side=448, taps=[16], slots=[0], ref_k=[16], k=64,
                routes=["wide"], feature="map", require_cache=True, panels=["dev1", "dev2"],
                fields=["vis", "type", "loc", "binding"], micro_eval=4)


def fixture(plan):
    g = torch.Generator().manual_seed(44)
    def img():
        return dict(hw=(16, 16), z=torch.randn(256, 32, generator=g).bfloat16(),
                    h16=torch.randn(256, 4, 24, generator=g).bfloat16())
    pair = FactorRoutes(img(), img(), img(), "001")
    pair.map_plan = plan
    return pair


def ordinary(pair, bit):
    result = FactorRoutes(pair.q, pair.refs[0], pair._map.refs[0], "00"+bit)
    return inputs(result, "wide", 64, dict(feature="map", ref_k=[16]))


class MapTest(unittest.TestCase):
    def test_eight_crosses_and_endpoints(self):
        outputs = set()
        for plan in POLICIES:
            cfg = config(plan)
            validate(cfg)
            pair = fixture(plan)
            src = [ordinary(pair, bit) for bit in "01"]
            got = inputs(pair, "wide", 64, cfg)
            a = got[1]
            self.assertEqual(slot_info(got[:1]), slot_info(src[0][:1]))
            self.assertTrue(torch.equal(a["z"], src[0][1]["z"]))
            self.assertTrue(torch.equal(a["idx"], src[0][1]["idx"]))
            self.assertEqual(a["sources"], src[0][1]["sources"])
            for channel, bit in enumerate(plan[0]+4*plan[1]+3*plan[2]):
                self.assertTrue(torch.equal(a["extra"][:, channel], src[int(bit)][1]["extra"][:, channel]))
            self.assertEqual(a["meta"]["selected_wide"], a["extra"][:, 0].tolist())
            meta = a["meta"].pop("map_factor")
            self.assertEqual(meta["fields"], [pair.selection_wide, pair.wide])
            self.assertEqual(a["extra"].tolist(), meta["channels"])
            outputs.add(tensor_hash(a["extra"]))
            if plan in ("000", "111"):
                self.assertEqual(slot_info(got), slot_info(src[int(plan[0])]))
        self.assertEqual(len(outputs), 8)

    def test_sources_never_restandardized_after_mixing(self):
        pair = fixture("101")
        pair._selection.wide = [i/256 for i in range(256)]
        pair._map.wide = [.25]*256
        a = inputs(pair, "wide", 64, config("101"))[1]
        self.assertTrue(torch.equal(a["idx"], torch.arange(192, 256)))
        self.assertTrue(torch.all(a["extra"][:, 0] == .25))
        self.assertTrue(torch.all(a["extra"][:, 1] > 0))
        self.assertTrue(torch.all(a["extra"][:, 5:7] == .25))
        self.assertAlmostEqual(a["extra"][0, 7].item(), 1.4826e-4)
        with self.assertRaises(ValueError):
            add_map(pair, a, "101")

    def test_reject_bad_plans(self):
        for key, value in (("action", "train"), ("reference_factor", "001"), ("k", 16),
                           ("control", "zero"), ("map_factor", 100), ("map_factor", "00")):
            with self.assertRaises(ValueError):
                validate({**config("000"), key: value})
        pair = fixture("001")
        slot = pair.route("wide", 64)
        with self.assertRaises(ValueError):
            add_map(pair, slot, "010")
        slot["idx"] = slot["idx"].flip(0)
        with self.assertRaises(ValueError):
            add_map(pair, slot, "001")


@unittest.skipUnless(os.environ.get("LT_X5_REPLAY") == "1", "optional read-only X4 endpoint replay")
class EndpointReplay(unittest.TestCase):
    @torch.no_grad()
    def test_x4_inputs(self):
        from lt.locks import ROOT, digest
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertLessEqual(len(os.sched_getaffinity(0)), 4)
        ledgers = [
            ("000", "57359880adf849a199246f3a89a8f0f2",
             "7857b0fbe7de34c08a5ff4b49bcf6ea25f8c2e31aa4f8de3d8f90056ca723675",
             "14823e08561006849c3fbf89ffe69ec8ccd321fcf9a8db39d23e97f18313af99"),
            ("111", "bb284886266f478ea3def95f0ef11061",
             "5e3023f1a6ce0f609ebe92aa9009387cb91c0a4f76d5778a0393f790e85a875e",
             "ddc9c413d9f7fc745f97cb287e7baa341db049510939d7fc6a91b284002906a2")]
        for plan, suffix, pre_sha, layout_sha in ledgers:
            folder = ROOT/"runs"/("20261228T013116Z-gpu41-"+suffix)
            self.assertEqual(digest(folder/"preprocess.json"), pre_sha)
            self.assertEqual(digest(folder/"layouts.jsonl.gz"), layout_sha)
            trace = json.loads((folder/"preprocess.json").read_bytes())
            self.assertEqual(len(trace), 384)
            h = SimpleNamespace(cache_dir=ROOT/"cache/vision-448", side=448, n=256, taps=[16],
                                device="cpu", hits=0, writes=0)
            wrapper = MapFactorHost(h, plan)
            parent = ReferenceFactorHost(h, "00"+plan[0])
            agg, maxerr = sha256(), 0.
            with gzip.open(folder/"layouts.jsonl.gz") as stream:
                for i, (item, line) in enumerate(zip(trace, stream, strict=True)):
                    q, ref = item["query"], item["native"]
                    r = dict(role="design", support_role="bank", image="query#"+q["sha256"],
                             view_id=q["view_id"], image_sha256=q["sha256"], supports=["support#"+ref["sha256"]],
                             support_view_ids=[ref["view_id"]], support_sha256s=[ref["sha256"]])
                    self.assertEqual(parent.trace(r), item)
                    pair = wrapper.images(r, [0], must_hit=True)
                    slots = inputs(pair, "wide", 64, config(plan))
                    slots[1]["meta"].pop("map_factor")
                    current = slot_info(slots)
                    self.assertEqual(current, slot_info(ordinary(pair, plan[0])))
                    agg.update(json.dumps(current, sort_keys=True).encode())
                    old = json.loads(line)
                    self.assertEqual((old["id"], old["view_id"], old["route"]), (i, r["view_id"], "wide"))
                    self.assertEqual(current[0], old["slots"][0])
                    for key in ("idx", "sources", "feature_sha256"):
                        self.assertEqual(current[1][key], old["slots"][1][key])
                    recorded = torch.tensor(old["slots"][1]["meta"]["selected_wide"])
                    maxerr = max(maxerr, float(abs(recorded-slots[1]["extra"][:, 0]).max()))
            self.assertLessEqual(maxerr, 5e-6)
            self.assertEqual((h.hits, h.writes), (1152, 0))
            print(json.dumps(dict(plan=plan, x4_cpu=384, x4_gpu_anchors=384, max_abs=maxerr,
                                  seq_sha256=agg.hexdigest())), flush=True)


if __name__ == "__main__":
    unittest.main()
