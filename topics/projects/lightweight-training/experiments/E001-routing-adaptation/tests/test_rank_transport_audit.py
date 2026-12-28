from collections import defaultdict
from copy import deepcopy
import gzip
import json
import os
from types import SimpleNamespace
import unittest

import torch

from lt import rank_transport_audit as audit
from lt.host import slot_info
from lt.learn import inputs
from lt.rank_transport import RankTransportHost
from lt.reference_factor import FactorRoutes


def row():
    return dict(role="design", support_role="bank", image="q#"+"a"*64, view_id="view",
                image_sha256="a"*64, supports=["ref#"+"b"*64], support_view_ids=["support"],
                support_sha256s=["b"*64], group_id="g", visibility="visible")


def layouts():
    g = torch.Generator().manual_seed(221)
    def image():
        return dict(hw=(16, 16), z=torch.randn(256, 64, generator=g).bfloat16(),
                    h16=torch.randn(256, 4, 16, generator=g).bfloat16())
    data = [image(), image(), image()]
    records = {}
    for name in (*audit.ENDS, *audit.POLICIES):
        pair = FactorRoutes(*data, "001")
        cfg = dict(action="eval", feature="map", ref_k=[16])
        if name in audit.ENDS:
            cfg["map_factor"] = pair.map_plan = name[-3:]
        else:
            cfg["rank_transport"] = pair.rank_plan = name
            pair.map_plan = "0"+name[1]+"0"
        slots = inputs(pair, "wide", 64, cfg)
        slots[-1]["adapted"] = slots[-1]["z"]
        records[name] = dict(id=0, view_id="view", route="wide", slots=slot_info(slots), positions=["a"]*4)
    return json.loads(json.dumps(records))


def answer(bits):
    def q(scores, target):
        return dict(truth=target, raw=max(scores, key=scores.get), forced=target, scores=scores, tied=False)
    target = audit.x2.QUADS[0]
    loc = {k: 0. for k in audit.x2.QUADS}
    loc[target] = 1.
    loc[audit.x2.NONE] = 2. if bits[0] == bits[2] == "1" else 0.
    return dict(vis=q({"Yes": 1., "No": 0.}, "Yes"), type=q({"HS": 1., audit.x2.NONE: 0.}, "HS"),
                loc=q(loc, target), binding=q({"HS@"+target: 1., audit.x2.NONE: 0.}, "HS@"+target))


class AuditTest(unittest.TestCase):
    def test_config(self):
        spec = audit.EXP/"configs/x6.json"
        self.assertEqual(audit.digest(spec), audit.CONFIG)
        self.assertEqual(audit.digest(audit.EXP/"lt/rank_transport.py"), audit.OPERATOR)
        common = audit.read(spec)["common"]
        jobs = audit.read(spec)["jobs"]
        self.assertEqual({j["rank_transport"] for j in jobs}, set(audit.POLICIES))
        for j in jobs:
            cfg = dict(**common, **j, slots=[0], ref_k=[16], taps=[16], side=448, fields=list(audit.FIELDS))
            audit.validate(cfg)
            plan = cfg["rank_transport"]
            host = RankTransportHost(SimpleNamespace(side=448, n=256, taps=[16]), plan)
            self.assertEqual(host.trace(row()), audit.traces([row()], plan)[0])

    def test_matrix_sources_and_mutations(self):
        records, locks = layouts(), defaultdict(dict)
        for p, t in records.items():
            audit.layout(t, p, row(), locks)
        self.assertEqual(len(locks["multiset"]), 4)
        self.assertEqual(len(locks["assignment"]), 4)
        self.assertEqual(locks["error"]["view"], 0.)
        stats = audit.movements({"p": [row()]}, locks)
        self.assertEqual(len(stats), 8)
        self.assertEqual(stats[0]["changed"], 0)
        self.assertGreater(stats[4]["changed"], 0)
        for change in ("rank", "value", "scale", "raw", "global", "ref", "positions", "fields",
                       "adapted", "digest", "selected"):
            plan = "000" if change == "adapted" else "011"
            t = deepcopy(records[plan])
            ref, query = t["slots"]
            m = query["meta"]["rank_transport"]
            if change in ("value", "scale", "raw", "global"):
                col = dict(value=1, scale=3, raw=0, **{"global": 7})[change]
                m["channels"][7][col] += .01
                query["extra_sha256"] = audit.rs.signature(torch.tensor(m["channels"]))
            elif change == "rank":
                m["donors"] = m["donors"][::-1]
            elif change == "adapted":
                query["adapted_sha256"] = "0"*64
            elif change == "ref":
                ref["idx"][0] += 1
            elif change == "positions":
                t["positions"][0] = "drift"
            elif change == "fields":
                m["fields"][1][42] = -10.
            elif change == "selected":
                query["meta"]["selected_wide"][0] = -1.
            else:
                query["extra_sha256"] = "0"*64
            with self.assertRaises(ValueError, msg=change):
                audit.layout(t, plan, row(), locks)

    def test_distinguish_two_way_and_three_way(self):
        records = [dict(view_id=i, visibility="visible", category=str(i//2)) for i in range(8)]
        values = {p: {i: answer(p) for i in range(8)} for p in audit.POLICIES}
        tab = audit.summarize({"dev1": records[:4], "dev2": records[4:]}, values, 25, 43)
        def effects(key, kind):
            return {r["factor"]: r["delta"] for r in tab[key] if r["metric"] == "loc"
                    and r["panel"] == "pooled" and r["kind"] == kind}
        multi = effects("effects", "shapley")
        self.assertAlmostEqual(multi["rank"], -.5)
        self.assertAlmostEqual(multi["normalization"], -.5)
        self.assertAlmostEqual(multi["value"], 0.)
        paired = effects("pairs", "shapley")
        self.assertEqual(paired, {"rank": -.5, "distribution": -.5, "local": -.5, "normalization": -.5})
        interaction = effects("pairs", "interaction")
        self.assertEqual(interaction, {"rank*distribution": -1., "local*normalization": -1.})
        edge, = [r for r in tab["pairs"] if r["a"] == "100" and r["b"] == "111"
                 and r["metric"] == "loc" and r["panel"] == "pooled"]
        self.assertEqual((edge["up"], edge["down"], edge["delta"]), (0, 8, -1.))
        for table in tab.values():
            self.assertTrue(all(r.keys() == table[0].keys() for r in table))


@unittest.skipUnless(os.environ.get("LT_X6_REPLAY") == "1", "optional X5 predictions and channel checks")
class ParentTest(unittest.TestCase):
    def test_old_endpoints(self):
        from lt.locks import ROOT
        runs = audit.read(audit.EXP/"configs/x6.json")["jobs"][0]["parents"]
        parents, locks = [], defaultdict(dict)
        for key, run, pred_sha in zip(audit.ENDS, runs, (
                "7383416c9987952c555b59bc505af52daab5c42862d0e63ae9ddbde583847505",
                "a966a3bcddf0a08e54b6b361ecb21dbff4dc18e8f858793130d7353a66e09528"), strict=True):
            d = ROOT/"runs"/run
            self.assertEqual(audit.read(audit.EXP/"results/runs"/(run+".json"))["status"], "passed")
            self.assertEqual(audit.digest(d/"pred.jsonl"), pred_sha)
            with gzip.open(d/"layouts.jsonl.gz") as fp:
                for line in fp:
                    t = audit.rs.parse(line)
                    vid = t["view_id"]
                    sid = t["slots"][0]["feature_sha256"]
                    audit.layout(t, key, dict(view_id=vid, support_view_ids=[sid]), locks)
                    payload = t["slots"][1]["meta"]["map_factor"]
                    idx = t["slots"][1]["idx"]
                    donors, base, _ = audit.reference(payload["fields"], idx, audit.ENDS[key])
                    self.assertEqual(idx, donors)
                    self.assertLessEqual(float(abs(torch.tensor(payload["channels"])-base).max()), 2.e-6)
            stats = {}
            with (d/"pred.jsonl").open() as fp:
                for p in map(json.loads, fp):
                    menu, j = p["option_order"], p["target"]
                    if p["field"] != "loc" or menu[j] not in audit.x2.QUADS:
                        continue
                    data = dict(zip(menu, p["logits"], strict=True))
                    none = data.pop(audit.x2.NONE)
                    gap = max(data.values())-none
                    correct = max(data, key=data.get) == menu[j]
                    truth = data.pop(menu[j])
                    stats[p["question_id"]] = (p["pred"] == "ABCDE"[j], correct, gap, truth-max(data.values()))
            parents.append(stats)
        a, b = parents
        self.assertEqual(len(locks["fields"]), 384)
        self.assertEqual(list(a), list(b))
        self.assertEqual(len(a), 192)
        self.assertEqual([sum(r[0] for r in s.values()) for s in parents], [53, 46])
        self.assertEqual([sum(r[1] for r in s.values()) for s in parents], [117, 116])
        self.assertAlmostEqual(sum(b[i][2]-a[i][2] for i in a)/192, -.126953125)
        self.assertAlmostEqual(sum(b[i][3]-a[i][3] for i in a)/192, -.051432291666666685)


if __name__ == "__main__":
    unittest.main()
