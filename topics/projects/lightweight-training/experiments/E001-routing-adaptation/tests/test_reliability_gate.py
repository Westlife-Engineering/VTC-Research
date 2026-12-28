import os
import unittest
import torch
from lt import reliability_gate as gate
from lt.learn import inputs, stream
from lt.quadrant_signal import config
from lt.routes import Routes


def spec(k,mode,action="eval"):
    return dict(feature=gate.FEATURE,readout=config(gate.FEATURE),w2=gate.config(mode),
                action=action,side=448,k=k,ref_k=[16],slots=[0],routes=["wide"],require_cache=True,
                objects_per_step=8,fields=["vis","type","loc"],panels=["tune"])


class ReliabilityGate(unittest.TestCase):
    def test_donors(self):
        allj=[]
        for step in range(48):
            p=gate.donors(step,8)
            self.assertEqual(p,gate.donors(step,8))
            self.assertEqual(sorted(p),list(range(8)))
            self.assertTrue(all(i!=j for i,j in enumerate(p)))
            allj.append(p[0])
        self.assertEqual(len(set(allj)),7)
        with self.assertRaises(ValueError):
            gate.donors(0,7)

    def test_swap(self):
        for mode in gate.MODES:
            x=torch.randn(8,16,13)
            z=x.clone()
            slots=[dict(meta={"w2":{"own":i/8}},extra=v) for i,v in enumerate(z)]
            gate.assign(slots,list(range(16,24)),45,mode)
            self.assertTrue(torch.equal(x[:,:,:8],z[:,:,:8]))
            self.assertTrue(torch.equal(x[:,:,9:],z[:,:,9:]))
            self.assertEqual(sorted(z[:,0,8].tolist()),[i/8 for i in range(8)])
            for i,v in enumerate(slots):
                s=v['meta']['w2']
                self.assertEqual(s['donor']==16+i,mode!="permuted_gap")
                self.assertTrue((z[i,:,8]==(s['donor']-16)/8).all())

    def test_locks(self):
        c=spec(64,"gap","train")
        gate.validate(c,"wide",64)
        for bad in (dict(action="none"),dict(quadrant_flip="off"),dict(contrast="x"),dict(k=16),
                    dict(feature="w1_mass_local"),dict(w2=dict(c["w2"],seed=0)),dict(panels=["dev1"])):
            with self.assertRaises(ValueError):
                gate.validate({**c,**bad},"wide",64)
        row=dict(view_id="v",support_view_ids=["x"],questions={})
        self.assertEqual(stream([row],c)[0]["w2"],c["w2"])

    @unittest.skipUnless(os.environ.get("W2_CACHE_TEST")=="1","local training cache")
    def test_replay(self):
        from lt.spatial_readout import _panel
        from lt.routes_map_extract import load
        from lt.spatial_reliability import coefficient
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"],"")
        rows=_panel(["tune"])[:8]
        class Host:
            @staticmethod
            def images(r,slots,must_hit):
                assert slots==[0] and must_hit
                q=load(r["view_id"],r["image_sha256"])[0]
                a=load(r["support_view_ids"][0],r["support_sha256s"][0])[0]
                return Routes(q,[a])
        host=Host()
        for k in (16,64):
            c=spec(k,"permuted_gap","train")
            batch=stream(rows,c)
            built=gate.prepare(host,rows,batch,c,None,0)
            for i,(routes,slots) in built.items():
                v=slots[-1]
                old=inputs(routes,"wide",k,dict(feature=c["feature"],readout=c["readout"],ref_k=[16]))[-1]
                unit=inputs(routes,"wide",k,spec(k,"unit"))[-1]
                self.assertTrue(torch.equal(unit["extra"],old["extra"]))
                self.assertEqual(v["idx"].tolist(),old["idx"].tolist())
                self.assertTrue(torch.equal(v["extra"][:,:8],old["extra"][:,:8]))
                self.assertTrue(torch.equal(v["extra"][:,9:],old["extra"][:,9:]))
                s=v["meta"]["w2"]
                self.assertNotEqual(s["donor"],i)
                donor=built[s["donor"]][1][-1]["meta"]["w2"]
                self.assertEqual(s["applied"],donor["gap"])
                for rule in ("gap","angle","permuted_gap"):
                    evalslot=inputs(routes,"wide",k,spec(k,rule))[-1]
                    name="gap" if rule=="permuted_gap" else rule
                    self.assertAlmostEqual(coefficient(routes,v,name),s[name],places=7)
                    self.assertAlmostEqual(float(evalslot["extra"][0,8]),s[name],places=6)

