from collections import defaultdict
from copy import deepcopy
import json
import os
from types import SimpleNamespace
import unittest

import torch

from lt import map_factor_audit as audit
from lt.host import slot_info
from lt.learn import inputs
from lt.map_factor import MapFactorHost
from lt.reference_factor import FactorRoutes


def example():
    return dict(role="design", support_role="bank", image="q#"+"a"*64, view_id="view",
                image_sha256="a"*64, supports=["ref#"+"b"*64], support_view_ids=["support"],
                support_sha256s=["b"*64])


def layouts():
    g = torch.Generator().manual_seed(712)
    def image():
        return dict(hw=(16, 16), z=torch.randn(256, 32, generator=g).bfloat16(),
                    h16=torch.randn(256, 4, 16, generator=g).bfloat16())
    query, native, flip = [image() for _ in range(3)]
    result = {}
    for name in (*audit.ENDS, *audit.POLICIES):
        cfg = dict(action="eval", feature="map", ref_k=[16])
        if name in audit.ENDS:
            pair = FactorRoutes(query, native, flip, name[-3:])
        else:
            pair = FactorRoutes(query, native, flip, "001")
            cfg["map_factor"] = pair.map_plan = name
        slots = inputs(pair, "wide", 64, cfg)
        slots[1]["adapted"] = slots[1]["z"]
        result[name] = dict(id=0, view_id="view", route="wide", slots=slot_info(slots), positions=["a"]*4)
    return json.loads(json.dumps(result))


def answer(bits):
    def make(choices, truth, pred):
        return dict(truth=truth, raw=pred, forced=pred, scores=choices, tied=False)
    loc = audit.x2.QUADS[0]
    scores = {q: 0. for q in audit.x2.QUADS}
    scores.update({loc: 1., audit.x2.NONE: float(2*int(bits[1]))})
    return dict(vis=make({"Yes": 1., "No": 0.}, "Yes", "Yes"),
                type=make({"HS": 1., audit.x2.NONE: 0.}, "HS", "HS"),
                loc=make(scores, loc, max(scores, key=scores.get)),
                binding=make({"HS@"+loc: 1., audit.x2.NONE: 0.}, "HS@"+loc, "HS@"+loc))


class MapAuditTest(unittest.TestCase):
    def test_config_and_traces(self):
        self.assertEqual(audit.digest(audit.EXP/"configs/x5.json"), audit.CONFIG)
        self.assertEqual(audit.digest(audit.EXP/"lt/map_factor.py"), audit.OPERATOR)
        spec = audit.read(audit.EXP/"configs/x5.json")
        self.assertEqual(set(j["map_factor"] for j in spec["jobs"]), set(audit.POLICIES))
        for job in spec["jobs"]:
            cfg = dict(**spec["common"], **job, fields=list(audit.FIELDS), taps=[16], side=448,
                       ref_k=[16], slots=[0])
            audit.validate(cfg)
            plan = cfg["map_factor"]
            host = MapFactorHost(SimpleNamespace(side=448, n=256, taps=[16]), plan)
            self.assertEqual([host.trace(example())], audit.traces([example()], plan))

    def test_endpoints_and_tampering(self):
        records, locks = layouts(), defaultdict(dict)
        for name, t in records.items():
            audit.layout(t, name, example(), locks)
        self.assertEqual(len(locks["block"]), 6)
        self.assertEqual(locks["error"]["view"], 0.)
        for error in ("raw", "relative", "global", "reference", "selection", "field", "positions", "digest",
                      "adapted", "stored"):
            t = deepcopy(records["000"])
            ref, q = t["slots"]
            info = q["meta"]["map_factor"]
            if error in ("raw", "relative", "global"):
                info["channels"][3][{"raw": 0, "relative": 1, "global": 7}[error]] += .01
                q["extra_sha256"] = audit.rs.signature(torch.tensor(info["channels"]))
            elif error == "reference":
                ref["idx"][0] = 99
            elif error == "selection":
                q["feature_sha256"] = "1"*64
            elif error == "positions":
                t["positions"][1] = "bad"
            elif error == "stored":
                q["meta"]["selected_wide"][1] += .1
            elif error == "field":
                info["fields"][0][42] = -123.
            else:
                q["extra_sha256" if error == "digest" else "adapted_sha256"] = "0"*64
            with self.assertRaises(ValueError, msg=error):
                audit.layout(t, "000", example(), locks)

    def test_channel_identity_and_conditional_edges(self):
        rows = [dict(view_id=i, visibility="visible", category=str(i//2)) for i in range(8)]
        values = {name: {i: answer(name) for i in range(8)} for name in audit.POLICIES}
        tab = audit.summarize({"a": rows[:4], "b": rows[4:]}, values, 16, 4)
        for kind in ("main", "shapley"):
            effects = {r["factor"]: r["delta"] for r in tab["effects"] if r["kind"] == kind
                       and r["metric"] == "loc" and r["panel"] == "pooled"}
            self.assertAlmostEqual(effects["raw"], 0.)
            self.assertAlmostEqual(effects["relative"], -1.)
            self.assertAlmostEqual(effects["global"], 0.)
        self.assertTrue(any(r["factor"] == "raw*relative*global" for r in tab["effects"]))
        edge = next(r for r in tab["edges"] if r["a"] == "000" and r["b"] == "010"
                    and r["metric"] == "loc_gap" and r["panel"] == "pooled")
        self.assertEqual((edge["factor"], edge["delta"], edge["up"], edge["down"]), ("relative", -2., 0, 8))


@unittest.skipUnless(os.environ.get("LT_X5_REPLAY") == "1", "optional X4 prediction check")
class ParentCheck(unittest.TestCase):
    def test_parent_loc(self):
        from lt.locks import ROOT
        spec = audit.read(audit.EXP/"configs/x5.json")
        self.assertEqual(audit.digest(audit.EXP/"configs/x5.json"), audit.CONFIG)
        seen = []
        for run, expected in zip(spec["jobs"][0]["parents"], (
                "144590fd3d98dbb5836845ebff51507e67c9980c87dea30f4d18d35865736698",
                "eafafca2c7a42d2b51f6f20b6f11eef6b6586c09001c48e5eca9a798e884c635"), strict=True):
            path = ROOT/"runs"/run/"pred.jsonl"
            self.assertEqual(audit.digest(path), expected)
            data = {}
            with path.open() as stream:
                for p in map(json.loads, stream):
                    menu, t = p["option_order"], p["target"]
                    if p["field"] != "loc" or menu[t] not in audit.x2.QUADS:
                        continue
                    scores = dict(zip(menu, p["logits"], strict=True))
                    empty = scores.pop(audit.x2.NONE)
                    data[p["question_id"]] = (p["pred"] == "ABCDE"[t], max(scores, key=scores.get) == menu[t],
                                              max(scores.values())-empty)
            self.assertEqual(len(data), 192)
            seen.append(data)
        old, new = seen
        self.assertEqual(list(old), list(new))
        self.assertEqual([sum(v[0] for v in d.values()) for d in seen], [53, 46])
        self.assertEqual([sum(v[1] for v in d.values()) for d in seen], [117, 115])
        self.assertAlmostEqual(sum(new[k][2]-old[k][2] for k in old)/192, -.11979166666666667)


if __name__ == "__main__":
    unittest.main()
