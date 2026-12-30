"""S4 tests. No datasets, weights or CUDA required."""
import copy
import unittest

import torch

from e002 import inc_field as w, inc_field_check as check


def layout(ad=False):
    order = torch.arange(576).reshape(6,4,6,4).permute(0,2,1,3).reshape(-1)
    if ad:
        order = torch.cat((order,order+576))
    n = 4*len(order)
    return torch.arange(0,n+1,2304),torch.arange(0,n+1,64),None,order


class ToyTower:
    """Add a global or local sample mean to every subcell, never across images."""
    def __init__(self):
        self.fullatt_block_indexes = [7,15,23,31]
        self.blocks = [self.full if k in self.fullatt_block_indexes else self.local for k in range(32)]
        self.compares = 0

    def full(self, x, cu_seqlens, position_embeddings):
        self.last_ref = x[:2304].clone()
        y = x.reshape(-1,2304,x.size(-1))
        assert cu_seqlens.tolist()==list(range(0,len(x)+1,2304))
        return (y+.25*y.mean(1,keepdim=True)).reshape_as(x)

    def local(self, x, cu_seqlens, position_embeddings):
        assert cu_seqlens.tolist()==list(range(0,len(x)+1,64))
        return x

    def merger(self, x):
        return x.reshape(-1,4,x.size(-1)).mean(1)

    def compare_visual_encoder(self, parts):
        self.compares += 1
        assert len(parts)==2 and parts[0].shape==parts[1].shape
        return torch.zeros((2,100,3584),dtype=torch.bfloat16)


def trajectory(vi,geometry,level):
    cu,local,pos,order = geometry
    h = torch.arange(4*len(order)*4).reshape(-1,4).remainder(13).bfloat16().add_(1)
    h[-2304:] += level
    clean = {}
    for k in range(32):
        if k in w.TAPS:
            clean[k] = h
        h = w.vision.blocks(vi,h,k,k+1,cu,local,pos)
    merged = w.vision.merge(vi,h,order)
    return dict(clean=clean,z=merged[-576:],proof=dict(raster=["",w.tensor_digest(merged[-576:])])),merged[:576]


def trial(ad):
    tower = ToyTower()
    geo = layout(ad)
    own,ref = trajectory(tower,geo,2)
    other = {name:trajectory(tower,geo,k)[0] for name,k in (("next",14),("prev",25))}
    cells = [i*25 for i in range(24)]
    ledger = w.Ledger("toy",run=check.EXP)
    out = w.replay(tower,geo,own,other,cells,"own",ref,ad,ledger)
    trace = {k:t for k,(_,t) in out.items()}
    plan = dict(route="own",windows=6,mask=w.tensor_digest(w.exterior(cells,geo[-1],"cpu")))
    return trace,plan,own["proof"],tower,ledger


class FieldTests(unittest.TestCase):
    def test_geometry(self):
        cells = [i*25 for i in range(24)]
        self.assertEqual(w.windows(cells),list(range(0,36,7)))
        for ad in (False,True):
            order = layout(ad)[-1]
            ext = w.exterior(cells,order,"cpu").reshape(36,64)
            self.assertTrue(torch.all(ext==ext[:,:1]))
            self.assertEqual(torch.nonzero(~ext[:,0]).flatten().tolist(),w.windows(cells))
            with self.assertRaises(ValueError):
                w.exterior(cells,order.roll(1),"cpu")
        with self.assertRaises(ValueError):
            w.windows([1]*24)

    def test_geometry_matches_independent_cpu_mask(self):
        cells = [i*25 for i in range(24)]
        dev = [float(j in cells) for j in range(576)]
        a = dict(cells=cells,order=cells,dev=dev,donor="R1")
        coords = {"V::binary":dict(qid="V::binary",choices=dict(a=a))}
        p = dict(pair_id="pair",visible=dict(view_id="V"),product="prod",batch="b",camera="C1",support={"R1":"R1"})
        # Nonzero off-diagonal cell belongs to the same window as the diagonal.
        v = dict(coverage=[.4,.3]+[0.]*574,defect_code="QS",area_bin="small")
        design = check.design(p,"normal","matched",coords,v)
        self.assertEqual((design["coverage_full"],design["window_full"],design["windows"]),(0,1,6))
        self.assertEqual(design["mask"],w.tensor_digest(w.exterior(cells,layout(True)[-1],"cpu")))

    def test_reset_live_exterior_and_protect_reference(self):
        clean = torch.ones(4608,5,dtype=torch.bfloat16)
        live = clean.clone()
        live[2304:] += 1
        other = clean.clone()
        other[2304:] += 2
        mask = torch.arange(2304)<768
        result,d = w.clamp(live,clean,clean,mask,31,"1")
        self.assertEqual((d["changed"],d["vs_clean"],d["inner_changed"]),(768,0,1536))
        self.assertTrue(torch.equal(result[:2304],clean[:2304]))
        self.assertTrue(torch.equal(result[2304:][~mask],live[2304:][~mask]))
        self.assertTrue(torch.equal(result[2304:][mask],clean[2304:][mask]))
        self.assertTrue((live[2304:]==2).all())
        other[1,0] = 0
        with self.assertRaises(ValueError):
            w.clamp(live,clean,other,mask,31,"0")

    def test_global_replay_and_counterfactuals(self):
        for ad in (False,True):
            grid,plan,own,tower,ledger = trial(ad)
            check.audit_traces(grid,plan,own)
            self.assertEqual(ledger.counts["replay_blocks"],3*24+7)
            self.assertEqual(tower.compares,7*ad)
            self.assertEqual(grid["next","01"]["taps"][-1]["vs_clean"],0)
            self.assertGreater(grid["next","01"]["taps"][-1]["changed"],0)
            self.assertEqual(len({t["output"] for t in grid.values()}),7)

    def test_reject_past_leak_and_wrong_late_source(self):
        grid,plan,own,_,_ = trial(False)
        for i,key,val in ((1,"inner_sha","a"*64),(3,"exterior_sha","a"*64),
                          (3,"rows",64),(3,"vs_clean",999999),(2,"layer",31)):
            altered = dict(grid)
            record = copy.deepcopy(grid["next","01"])
            record["taps"][i][key] = val
            altered["next","01"] = record
            with self.assertRaises(ValueError):
                check.audit_traces(altered,plan,own)

    def test_keys(self):
        p = {role:dict(view_id=role) for role in ("visible","normal")}
        keys = set(w.keys(p))
        self.assertEqual(len(keys),40)
        matched = [k for k in keys if k[0]=="matched"]
        self.assertEqual(len(matched),8)
        self.assertTrue(all(k[1]=="next" and k[-1]=="normal::type" for k in matched))
