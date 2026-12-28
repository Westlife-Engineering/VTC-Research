"""J3. Synthetic CPU invariants and optional locked J2 train-only replay."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import os
import unittest

import torch
from torch.nn import functional as F

from lt import binding_signal as j
from lt.evidence import Comparison, add_evidence
from lt.host import Adapter, make_slots, slot_info, tensor_hash
from lt.learn import model_hash
from lt.worker import restore


def image(seed):
    g = torch.Generator().manual_seed(seed)
    return dict(hw=(16,16), z=torch.randn(256,3584,generator=g).bfloat16(),
                h16=torch.randn(256,4,1280,generator=g).bfloat16())


def pair(i=1, ref=0):
    return j.Routes(image(i), [image(ref)])


def model(layout):
    torch.manual_seed(42)
    return j.BindingAdapter(Adapter("m512"), layout)


def forward(m, q):
    return m(q["z"], q["extra"])


def check_exchange(case, a, b, component):
    old = slot_info(a), slot_info(b)
    result = j.exchange(a, b, component)
    x, y, mixed = a[1], b[1], result[1]
    A, B, C = [q["meta"]["binding"] for q in (x, y, mixed)]
    case.assertEqual(slot_info(result)[0], old[0][0])
    case.assertTrue(torch.equal(mixed["z"], x["z"]) and torch.equal(mixed["idx"], x["idx"]))
    case.assertEqual(mixed["sources"], x["sources"])
    for key in ("layout", "peaks", "peak_slots", "sites_sha256", "map_sha256"):
        case.assertEqual(C[key], A[key])
    case.assertEqual(C["component"], component)
    expected = x["extra"].clone()
    for name, region, key in (("appearance", j.T, "t_sha256"), ("position", j.P, "p_sha256")):
        changed = component in (name, "both")
        if changed:
            expected[region] = y["extra"][region]
        case.assertEqual(C[key], (B if changed else A)[key])
        case.assertEqual(C["original_"+key], A[key])
    case.assertTrue(torch.equal(expected, mixed["extra"]))
    case.assertEqual((slot_info(a),slot_info(b)), old)
    return result


class BindingTest(unittest.TestCase):
    def test_tie_and_missing(self):
        # All similarities tie exactly. Natural wide picks the first K in raster order.
        r = pair()
        r.q["h16"].fill_(0.)
        r.refs[0]["h16"].fill_(0.)
        r.q["h16"][:, :, 0] = 1.
        r.refs[0]["h16"][:, :, 1] = 1.
        for k in (16,64):
            for mode in j.LAYOUTS:
                ref, q = j.slots(r, k, mode)
                info = q["meta"]["binding"]
                self.assertEqual(info["peaks"], [0,8,128,136])
                ids = list(range(k)) if mode == "native" else [*range(k-2),128,136]
                self.assertEqual(q["idx"].tolist(), ids)
                self.assertEqual(q["sources"], [[v] for v in ids])
                self.assertEqual(len(ref["idx"]), 16)
                self.assertEqual(info["peak_slots"], [0,8,-1,-1] if mode=="native" else [0,8,k-2,k-1])
                self.assertEqual(info["p"], [.25]*4)
                self.assertEqual(q["extra"][j.T].flatten().tolist(), [1.]+[0.]*1279)
        self.assertNotIn("wide", vars(r))

    def test_native_map_and_projections(self):
        r = pair()
        hashes = []
        for mode in j.LAYOUTS:
            m = model(mode)
            hashes.append(model_hash(m))
            self.assertIn(mode, m.name)
            self.assertFalse(any(p.requires_grad for p in m.base.parameters()))
            self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad),
                             619264 if mode in ("peak","spread") else 463488)
            q = j.slots(r, 64, mode)[1]
            self.assertTrue(torch.equal(forward(m,q), m.base(q["z"])))
            torch.manual_seed(42)
            ref = Comparison(Adapter("m512"), "map")
            torch.nn.init.normal_(ref.up.weight)
            m.up.load_state_dict(ref.up.state_dict())
            self.assertTrue(torch.equal(forward(m,q), ref(q["z"],q["extra"][:, :8].contiguous())))
            if mode == "native":
                baseline = make_slots(r, "wide", 64, [16])[-1]
                add_evidence(r, baseline, "map")
                self.assertTrue(torch.equal(q["extra"][:, :8], baseline["extra"]))
                self.assertTrue(torch.equal(q["idx"], baseline["idx"]))
        self.assertEqual(len(set(hashes)), 1)

    def test_writeback_and_gradients(self):
        q = j.slots(pair(), 16, "peak")[1]
        peak, spread, off = [model(m) for m in ("peak","spread","off")]
        first = forward(peak, q)
        first.float().square().mean().backward()
        self.assertGreater(peak.up.weight.grad.norm(), 0)
        self.assertGreater(peak.content_up.weight.grad.norm(), 0)
        self.assertEqual(peak.content_down.weight.grad.norm(), 0)
        self.assertTrue(all(p.grad is None for p in peak.base.parameters()))
        torch.nn.init.normal_(peak.content_up.weight)
        spread.load_state_dict(peak.state_dict())
        off.load_state_dict(peak.state_dict())
        x, y = [m.residual(q["extra"]) for m in (peak, spread)]
        torch.testing.assert_close(x.sum(0), y.sum(0), atol=1e-6, rtol=1e-5)
        at = q["meta"]["binding"]["peak_slots"]
        for z in (x,y):
            self.assertEqual(z.abs().amax(1).nonzero().flatten().tolist(), sorted(at))
        self.assertTrue(torch.equal(y[at], y[at[0]].expand(4,-1)))
        self.assertFalse(torch.equal(x,y))
        forward(peak,q).float().square().mean().backward()
        self.assertGreater(peak.content_down.weight.grad.norm(), 0)
        self.assertTrue(torch.equal(forward(off,q), off.base(q["z"])))
        state = dict(arch=peak.name, weights=peak.state_dict())
        restored = model("peak")
        restore(state,restored)
        self.assertTrue(torch.equal(forward(restored,q), forward(peak,q)))
        with self.assertRaises(AssertionError):
            restore(state,spread)

    def test_independent_exchange(self):
        a,b = [j.slots(pair(i),16,"peak") for i in (1,2)]
        a[1]["adapted"] = torch.randn_like(a[1]["z"])
        old = slot_info(a), slot_info(b)
        for component in j.COMPONENTS:
            out = check_exchange(self,a,b,component)
            self.assertNotIn("adapted",out[1])
            out[0]["z"].zero_()
            out[1]["sources"][0].clear()
            out[1]["meta"]["binding"]["p"].clear()
            out[1]["extra"].zero_()
            self.assertEqual((slot_info(a),slot_info(b)),old)
        with self.assertRaises(ValueError):
            j.exchange(a,j.exchange(a,b,"both"),"position")

    def test_refuse_drift(self):
        a = j.slots(pair(),16,"peak")
        for other in (j.slots(pair(2),64,"peak"), j.slots(pair(2,3),16,"peak"), j.slots(pair(2),16,"off")):
            with self.assertRaises(ValueError):
                j.exchange(a,other,"repeat")
        with self.assertRaises(ValueError):
            j.slots(pair(),32,"peak")
        with self.assertRaises(ValueError):
            j.slots(j.Routes(image(1),[image(2),image(3)]),16,"peak")
        with self.assertRaises(ValueError):
            j.exchange(a,a,"label")
        a[1]["extra"][0,1] += 1.
        with self.assertRaisesRegex(ValueError,"altered"):
            j.exchange(a,a,"position")


@unittest.skipUnless(os.getenv("J3_CACHE_TEST") == "1", "locked training cache")
class J2Replay(unittest.TestCase):
    def test_train_only(self):
        from lt.locks import ROOT, digest
        from lt.data import load_rows
        from lt.routes_map_extract import load
        from lt.matched_train import grouped_pairs, NAME
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertLessEqual(len(os.sched_getaffinity(0)),4)
        path = ROOT/"manifests"/NAME
        self.assertEqual(digest(path), "bd095af6457b287b9d9c438800ef870d078ba6ff3ef3ec21cecd454fb444b8f8")
        pairs = grouped_pairs(load_rows(path))
        support = lru_cache(maxsize=120)(load)
        counts = {k: Counter() for k in (16,64)}
        receipts = sha256()
        for rows in pairs:
            queried = []
            for row in rows:
                self.assertEqual((row["role"],row["support_role"]), ("train","train"))
                q, qid, qsha = load(row["view_id"],row["image_sha256"])
                r, rid, rsha = support(row["support_view_ids"][0],row["support_sha256s"][0])
                pair = j.Routes(q,[r])
                cases = {}
                for k in counts:
                    ref, base = make_slots(pair,"wide",k,[16])
                    add_evidence(pair,base,"map")
                    raw = j.slots(pair,k,"native")
                    cases[k] = trial = j.slots(pair,k,"peak")
                    self.assertTrue(torch.equal(ref["z"],trial[0]["z"]))
                    self.assertTrue(torch.equal(base["idx"],raw[1]["idx"]))
                    self.assertTrue(torch.equal(base["extra"],raw[1]["extra"][:, :8]))
                    v = trial[1]
                    info = v["meta"]["binding"]
                    ids = v["idx"].tolist()
                    self.assertEqual(ids,sorted(set(ids)))
                    self.assertTrue(torch.equal(v["z"],q["z"][ids]))
                    self.assertEqual(info["map_sha256"],tensor_hash(v["extra"][:, :8]))
                    self.assertEqual([ids[p] for p in info["peak_slots"]],info["peaks"])
                    self.assertTrue(torch.equal(v["extra"][j.Q].sum(0),torch.ones(4)))
                    n = len(set(ids)-set(base["idx"].tolist()))
                    self.assertEqual(n,raw[1]["meta"]["binding"]["peak_slots"].count(-1))
                    counts[k]["replace_"+str(n)] += 1
                    self.assertAlmostEqual(v["extra"][j.T].norm().item(), 1., places=5)
                    receipts.update(json.dumps([qid,qsha,rid,rsha,ids,info],sort_keys=True).encode())
                queried.append(cases)
            if rows[0]["pair_kind"] == "VV":
                for k in counts:
                    a,b = [c[k] for c in queried]
                    x,y = [z[1]["extra"] for z in (a,b)]
                    counts[k]["vv"] += 1
                    counts[k]["top_change"] += int(x[j.P].argmax()!=y[j.P].argmax())
                    counts[k]["p_l1"] += float((x[j.P]-y[j.P]).abs().sum())
                    counts[k]["cos"] += float(F.cosine_similarity(x[j.T].flatten(),y[j.T].flatten(),dim=0))
                    for origin,other in ((a,b),(b,a)):
                        for component in j.COMPONENTS:
                            check_exchange(self,origin,other,component)
        for k, totals in counts.items():
            self.assertEqual(totals["vv"],48)
            self.assertEqual(sum(v for key,v in totals.items() if key.startswith("replace_")),384)
            print("J3",k,dict(totals),flush=True)
        print("J3 raw replay",receipts.hexdigest(),support.cache_info(),flush=True)
