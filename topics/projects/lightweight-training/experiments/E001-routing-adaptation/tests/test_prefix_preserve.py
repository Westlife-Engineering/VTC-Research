"""K7b. Synthetic edge cases, frozen training routes and registered K4 layouts."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import extra_content as ec, prefix_preserve as pp
from lt.host import make_slots, tensor_hash
from lt.learn import inputs
from lt.locks import ROOT, digest
from lt.routes import Routes

PLAN = Path(__file__).resolve().parents[1]/"configs/k7.json"


def independent(idx, core):
    """Reconstruct each successor by seeking the next in-gap rank on K7's ring."""
    extra = [i for i in idx if i not in core]
    order = np.random.Generator(np.random.PCG64(20261228)).permutation(48)
    ring = [extra[j] for j in order]
    origin = []
    for i in idx:
        if i in core:
            origin.append(i)
            continue
        p = ring.index(i)
        lo = max([-1]+[j for j in core if j < i])
        hi = min([256]+[j for j in core if j > i])
        origin.append(next(j for j in ring[p+1:]+ring[:p+1] if lo < j < hi))
    return origin


class PrefixPreserve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = json.loads(PLAN.read_bytes())
        cls.configs = []
        for job in plan["jobs"]:
            if job["extra_content"] != "permute":
                continue
            w, b = job["content_weight"], job["key_depth"]
            cls.configs.append(dict(plan["common"] | job, side=448, taps=[16], ref_k=[16], slots=[0],
                                    start=0, stop=None, stride=1, fields=["vis","type","loc","binding"],
                                    adapter=f"k7b_{w}_prefix", label=f"K7b-{w}-{b}-prefix",
                                    extra_content="prefix", content_version="prefix-preserve-v1"))

    def test_scope(self):
        self.assertEqual(len(self.configs), 4)
        for c in self.configs:
            self.assertEqual(pp.parent_config(c)["adapter"], "k4_"+c["content_weight"])
            for drift in (dict(stop=8), dict(k=16), dict(routes=c["routes"][::-1]), dict(order="switch"),
                          dict(extra_content="permute"), dict(arch="t320"), dict(content_weight="div"),
                          dict(context_residual=True), dict(panels=["dev1"]), dict(content_version=ec.VERSION)):
                with self.assertRaises(ValueError):
                    pp.parent_config(dict(c, **drift))

    def verify(self, q, out, inner, z):
        idx = q["idx"].tolist()
        origin = independent(idx, inner)
        self.assertTrue(torch.equal(out["idx"], q["idx"]))
        self.assertEqual(out["sources"], [[i] for i in origin])
        self.assertTrue(torch.equal(out["z"], z[origin]))
        self.assertTrue(torch.equal(q["z"], z[idx]))
        self.assertEqual(q["sources"], [[i] for i in idx])
        self.assertNotIn("extra_content", q["meta"])
        self.assertEqual(sorted(origin), idx)
        for i in inner:
            pos = idx.index(i)
            self.assertEqual(origin[pos], i)
            self.assertEqual(sorted(origin[:pos]), idx[:pos])
        self.assertEqual(out["meta"]["extra_content"], dict(mode="prefix", core=inner,
            extra=[i for i in idx if i not in inner], donor_idx=[i for i in origin if i not in inner],
            original=tensor_hash(z[idx]), extra_source="query"))
        groups = Counter(sum(i < j for j in inner) for i in idx if i not in inner)
        moved = [(i,d) for i,d in zip(idx,origin) if i != d]
        self.assertEqual(len(moved), 48-sum(v == 1 for v in groups.values()))
        return moved

    def test_boundaries(self):
        idx = torch.arange(64)*4
        z = torch.arange(256, dtype=torch.bfloat16)[:,None].expand(-1,3584).contiguous()
        q = dict(idx=idx, z=z[idx], sources=[[i] for i in idx.tolist()], meta=dict(name="wide"))
        for inner in (idx[:16], idx[-16:], idx[1:33:2], idx[[2,3,5,8,*range(18,30)]]):
            core = dict(idx=inner, z=z[inner])
            out = pp.replace(q, core)
            moved = self.verify(q, out, inner.tolist(), z)
            if inner[0] == 0:
                self.assertTrue(all(i > inner[-1] for i,d in moved))
        for bad in (dict(core,z=-core["z"]), dict(core,idx=inner.flip(0)), dict(core,idx=inner+1)):
            with self.assertRaises(ValueError):
                pp.replace(q, bad)

    @unittest.skipUnless(os.environ.get("K7B_CACHE") == "1", "training cache")
    def test_real_slots(self):
        from lt.routes_map_extract import load, panel
        before = ec.slots, ec.Row
        with patch.object(ec, "slots", pp.slots), patch.object(ec, "Row", pp.Row):
            for row in panel()[::96]:
                query = load(row["view_id"], row["image_sha256"])[0]
                ref = load(row["support_view_ids"][0], row["support_sha256s"][0])[0]
                routes = Routes(query,[ref])
                for c in self.configs:
                    base = c["key_depth"]
                    r,q = make_slots(routes,base,64,[16])
                    s,out = inputs(routes,base,64,c)
                    self.assertTrue(torch.equal(s["z"],r["z"]) and torch.equal(s["idx"],r["idx"]))
                    self.assertEqual(s["sources"],r["sources"])
                    self.verify(q,out,routes.route(base,16)["idx"].tolist(),query["z"])
        self.assertEqual((ec.slots, ec.Row), before)

    @unittest.skipUnless(os.environ.get("K7B_CACHE") == "1", "K4 layout coverage")
    def test_k4_coverage(self):
        from lt.control_score import load_panels
        from lt.routes_map_extract import load
        from lt.swap_brief import receipt
        self.assertEqual(digest(PLAN), "1828012ecf8350f95d0409e07043962394f6e28e1f01e4070a4d504355c75785")
        panels = load_panels(ROOT/"manifests", ["dev1","dev2"], 1, [])
        rows = panels["dev1"]+panels["dev2"]
        self.assertEqual(len(rows), 384)
        self.assertEqual(len({r["group_id"] for r in rows}), 384)
        layouts = {}
        for c in self.configs:
            base, w = c["key_depth"], c["content_weight"]
            run = ROOT/"runs"/c["parents"][0]
            cfg, evidence, proof = receipt(run,"eval")
            self.assertEqual(cfg["label"], f"K4-{w}-{base}")
            self.assertEqual(cfg["panels"], ["dev1","dev2"])
            self.assertEqual(cfg["init"], c["init"])
            path = run/"layouts.jsonl.gz"
            self.assertEqual(digest(path), evidence[path.name]["sha256"])
            print(json.dumps(dict(proof, layout=digest(path))), flush=True)
            with gzip.open(path) as f:
                selected = [t for t in map(json.loads,f) if t["route"] == base+"__core4"]
            self.assertEqual([t["view_id"] for t in selected], [r["view_id"] for r in rows])
            self.assertEqual(selected, layouts.setdefault(base, selected))

        def quadrant(i):
            return i//128,(i%16)//8

        counts = {b:Counter() for b in ("wide","div")}
        for j,row in enumerate(rows):
            z = load(row["view_id"], row["image_sha256"])[0]["z"]
            for base, count in counts.items():
                slot = layouts[base][j]["slots"][1]
                idx, inner = slot["idx"], slot["meta"]["key_depth"]["core"]
                q = dict(idx=torch.tensor(idx), z=z[idx], sources=slot["sources"], meta=slot["meta"])
                self.assertEqual(tensor_hash(q["z"]), slot["feature_sha256"])
                core = dict(idx=torch.tensor(inner), z=z[inner])
                out = pp.replace(q,core)
                moved = self.verify(q,out,inner,z)
                active = [(i,d) for i,d in moved if i < inner[-1]]
                cross = sum(quadrant(i) != quadrant(d) for i,d in active)
                count.update(views=1, extra=48, moved=len(moved), reachable=idx.index(inner[-1])-15,
                             reachable_moved=len(active), cross=cross, any_cross=int(cross > 0),
                             changed_vectors=sum(not torch.equal(z[i],z[d]) for i,d in moved),
                             prefixes=16, reachable_pairs=sum(idx.index(i)-p for p,i in enumerate(inner)),
                             moved_pairs=sum(i < c for i,d in active for c in inner))
        print(json.dumps(counts, sort_keys=True), flush=True)
