"""Z1 CPU tests. No images, caches, checkpoints, tokenizer or GPUs needed."""
import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from e002 import inc_zoom as w, inc_zoom_check as check


def selection(peak):
    scores = [0.]*576
    scores[peak] = 1.
    order = [peak]+[c for c in range(576) if c!=peak][:23]
    return dict(dev=scores,order=order,cells=sorted(order))


def synthetic():
    win = dict(inside=[20,31,57],indices=[2,4,7])
    gen = torch.Generator().manual_seed(54)
    ss = torch.randn(24,64,generator=gen).bfloat16()
    raw = {arm:torch.randn(3,4,64,generator=gen).bfloat16() for arm in w.ZOOMS}
    return win,ss,raw


class Zoom(unittest.TestCase):
    def test_window_clamp_ties_and_assignment(self):
        for peak,top,left in ((0,0,0),(575,12,12),(13*24+7,7,1),(6*24+22,0,12)):
            a = selection(peak)
            win = w.window(a)
            self.assertEqual((win["top"],win["left"]),(top,left))
            self.assertEqual(win["inside"],[a["cells"][i] for i in win["indices"]])
            self.assertIn(peak,win["inside"])
            if peak==575:
                self.assertEqual(win["inside"],[575])
            a["order"].reverse()
            with self.assertRaises(ValueError):
                w.window(a)

    def test_packed_pixels_and_independent_mapping(self):
        xy = torch.arange(672)
        y,x = torch.meshgrid(xy,xy,indexing="ij")
        # Two 8-bit digits and one carry identify every individual pixel.
        i = 672*y+x
        img = torch.stack([i%256,i//256%256,i//65536]).bfloat16()
        px = w.pack(img)
        self.assertTrue(torch.equal(w.unpack(px),img))
        for c,j in ((0,0),(57,1),(408,2),(575,3)):
            y,x = 28*(c//24)+14*(j//2),28*(c%24)+14*(j%2)
            row = px[4*c+j].reshape(3,2,14,14)
            self.assertTrue(torch.equal(row[:,0],img[:,y:y+14,x:x+14]))
            self.assertTrue(torch.equal(row[:,0],row[:,1]))
        win = dict(top=12,left=3)
        routes = w.rearrange(px,win)
        hashes = check.packed_hashes(px,12,3)
        for arm,idx in (("pixel",xy//2),("patch",xy//28*14+xy%14),("tile",xy%336)):
            self.assertEqual(w.tensor_digest(routes[arm]),hashes[arm])
            out = w.unpack(routes[arm])
            self.assertTrue(torch.equal(out,img[:,336+idx[:,None],84+idx[None,:]]))
            self.assertTrue(torch.equal(torch.bincount(idx),torch.full((336,),2)))
        px[0,196] += 1
        with self.assertRaises(ValueError):
            w.unpack(px)

    def test_spatial_groups_all_mergers(self):
        cells = [(i+4)*24+j+7 for i in range(12) for j in range(12)]
        win = dict(inside=cells,cells=cells,top=4,left=7)
        for arm in w.ZOOMS:
            groups = w.groups(win,arm)
            check.check_groups(win,arm,groups)
            self.assertEqual(sorted(sum(groups,[])),list(range(576)))
            self.assertEqual(groups[0],[0,12,288,300] if arm=="tile" else [0,1,24,25])
            self.assertEqual(groups[-1],[275,287,563,575] if arm=="tile" else [550,551,574,575])
            groups[1][0],groups[2][0] = groups[2][0],groups[1][0]
            with self.assertRaises(ValueError):
                check.check_groups(win,arm,groups)

    def test_independent_float64_mean_norm_angle_and_roll(self):
        win,ss,raw = synthetic()
        routes,dose = w.rebuild(ss,win,raw)
        check.validate_dose(win,routes,dose)
        mask = [j for j in range(24) if j not in win["indices"]]
        for z in routes.values():
            self.assertTrue(torch.equal(z[mask],ss[mask]))
        def unit(vec):
            return vec/np.linalg.norm(vec)
        for k,j in enumerate(win["indices"]):
            x = ss[j].double().numpy()
            n,u = np.linalg.norm(x),unit(x)
            for arm in w.ZOOMS:
                avg = sum(row.double().numpy() for row in raw[arm][k])/4
                self.assertTrue(torch.equal(routes[arm][j],torch.from_numpy(unit(avg)*n).bfloat16()))
            d = win["indices"][(k+1)%3]
            src = unit(ss[d].double().numpy())
            dst = unit(routes["pixel"][d].double().numpy())
            direct = dst-src.dot(dst)*src
            t = unit(direct-u.dot(direct)*u)
            theta = math.acos(u.dot(unit(routes["pixel"][j].double().numpy())))
            expected = n*(math.cos(theta)*u+math.sin(theta)*t)
            self.assertTrue(torch.equal(routes["roll"][j],torch.from_numpy(expected).bfloat16()))
            self.assertAlmostEqual(dose["roll"][k]["target_angle"],theta,places=12)
            self.assertEqual(dose["roll"][k]["failed"],0)
        routes["patch"][mask[0],0] += 1
        with self.assertRaises(ValueError):
            check.validate_dose(win,routes,dose)

    def test_singleton_degenerate_and_bad_outputs(self):
        win,ss,raw = synthetic()
        single = dict(inside=win["inside"][:1],indices=win["indices"][:1])
        routes,dose = w.rebuild(ss,single,{k:v[:1] for k,v in raw.items()})
        self.assertTrue(torch.equal(routes["roll"],routes["pixel"]))
        self.assertEqual(dose["roll"][0]["failed"],1)
        check.validate_dose(single,routes,dose)
        raw["pixel"][1] = ss[4].expand(4,-1)
        routes,dose = w.rebuild(ss,win,raw)
        self.assertEqual(dose["roll"][0]["failed"],1)
        self.assertTrue(torch.equal(routes["roll"][2],routes["pixel"][2]))
        raw["tile"][0] = 0
        with self.assertRaises(ValueError):
            w.rebuild(ss,win,raw)

    def test_resume_raw_integrity(self):
        win,ss,raw = synthetic()
        routes,dose = w.rebuild(ss,win,raw)
        with tempfile.TemporaryDirectory() as tmp:
            args = Path(tmp),"q","fp",win,raw,{},routes,dose
            saved = w.save_rows(*args)
            self.assertEqual(saved,w.save_rows(*args))
            raw["tile"][0,0,0] += 1
            with self.assertRaises(ValueError):
                w.save_rows(*args)

    def test_replay_reuse_and_singleton_alias(self):
        sel = {"row_hashes":["r","i","q","j"]}
        prev = dict(key=["SS","base","q"],selection=sel,scores={"A":1.},margin=1.,
                    input={"rows_ref":64},answer={"decode_ok":True,"steps":1,"ids":[32]})
        def record(arm,first,alias=None):
            return w.record(None,None,{},(arm,"base","q"),sel,prev,{},first,alias,Mock())
        with patch.object(w,"answer_record",return_value=copy.deepcopy(prev)) as answer:
            self.assertTrue(record("SS",True)["replay"])
            self.assertEqual(record("SS",False)["reused_from"],prev["key"])
            alias = dict(prev,key=["pixel","base","q"])
            self.assertEqual(record("roll",True,alias)["reused_from"],alias["key"])
            self.assertEqual(answer.call_count,1)
            with self.assertRaises(ValueError):
                record("roll",False,dict(alias,selection={}))
            answer.return_value["margin"] = 0.
            with self.assertRaises(ValueError):
                record("SS",True)


if __name__=="__main__":
    unittest.main()
