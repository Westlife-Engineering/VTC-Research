"""R105 CPU protocol checks, including a miniature HF decoder and a fresh suffix cache."""
import copy
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

import directed_evidence as de
import directed_model as dm
import directed_verify as dv
from directed_worker import annotation,encode
from stage_directed import contrasts
from test_directed_evidence import miniature


class Directed(unittest.TestCase):
    @staticmethod
    def example():
        q = torch.arange(576,dtype=torch.float32)
        g = ((q%23)-11)*.05
        m = (q%19)*.0002
        return dict(signed=g,mass=m)

    def test_methods(self):
        fields = self.example()
        expected = dv.expected({k:encode(x) for k,x in fields.items()})
        s = torch.arange(576)+9
        p = NS(qpos=s,query=s)
        early = dm.Prefix(None,fields,{})
        for m in dv.MODES:
            chosen,initial = dm.action(p,early,m)
            self.assertEqual(expected[m],chosen.tolist())
            self.assertEqual(initial,m.startswith(("pre","rewind_")))
        self.assertEqual(expected["rewind_pos"],expected["pos"])
        self.assertEqual(expected["pre48"],expected["uniform"])
        self.assertEqual(expected["pre_lattice"],expected["lattice"])
        self.assertEqual({i//24 for i in expected["uniform"]},{6,18})
        balanced=np.array(expected["lattice"])
        self.assertTrue(np.array_equal(balanced,575-balanced[::-1]))
        for cells in (balanced//24,balanced%24):
            self.assertEqual(np.bincount(cells).tolist(),[2]*24)
        selected = dm.rank(dict(signed=torch.ones(576)),"pos")
        self.assertEqual(selected.tolist(),list(range(48)))
        with self.assertRaises(AssertionError):
            dm.rank(fields,"magnitude")

    def test_shapes(self):
        design = contrasts()
        self.assertEqual(len(dv.ARMS),13)
        self.assertEqual(len(design["arms"]),20)
        self.assertEqual(len(design["pairs"]),112)
        import directed_effects as stats
        for key in ("arms","pairs","budgets","factorials"):
            self.assertEqual(design[key],stats.config()[key])
        spec = dv.spec()
        self.assertEqual(spec["m105_none"]["lm_layer_rows"],3340)
        self.assertEqual(spec["m105_pre124"]["lm_dense_pairs"],725788)
        self.assertEqual(spec["m105_pos"]["lm_dense_pairs"],1676476)
        self.assertEqual(spec["m105_pos"]["visual_layer_rows"],3456)
        self.assertEqual(spec["m105_rewind_pos"]["lm_layer_rows"],4*613+28*85)
        self.assertTrue(all(len(dv.grid(k))==k for k in (48,123,124)))
        self.assertIn(["m105_none","m105_uniform"],design["pairs"])
        self.assertIn(["m105_rewind_pos","m105_rewind_mass"],design["pairs"])

    def test_locations(self):
        p = NS(qpos=torch.arange(576)+13,ref_n=0,mask=torch.ones(1,613),
               pos=torch.arange(3*613).view(3,1,613))
        state = torch.arange(6*613).view(1,613,6)
        for ids in ([],[0],[1,9,575],dv.grid(123),list(range(576))):
            x,pos,mask = dm.inputs(p,state,torch.tensor(ids,dtype=torch.long),True)
            keys = list(range(13))+[j+13 for j in ids]+list(range(589,613))
            self.assertTrue(torch.equal(x,state[:,keys]))
            self.assertTrue(torch.equal(pos,p.pos[:,:,keys]))
            self.assertTrue(torch.equal(mask,p.mask[:,keys]))
            self.assertEqual(dv.sha_tensor(pos),dv.location(p.pos.numpy(),p.qpos.numpy(),ids))
        with self.assertRaises(AssertionError):
            dm.inputs(p,state,torch.tensor([0,0]),True)

    def test_evidence(self):
        cases = self.example()
        x = dict(probe={k:encode(a) for k,a in cases.items()},
                 stats=dict(layer=4,heads=28,kv_heads=4,visual=576,tokens=613,captured=True,audited=False),
                 full=None,ref_hash="a"*64,pre_hash="b"*64)
        self.assertEqual(dv.proof(x,False)["none"],[])
        with self.assertRaises(AssertionError):
            dv.proof(x,True)
        x["probe"]["mass"]=encode(cases["mass"]*1000)
        with self.assertRaises(AssertionError):
            dv.proof(x,False)
        with self.assertRaises(AssertionError):
            encode(torch.ones(576))
        s = dict(label=1,target=[[1,5],[2.,3.]])
        self.assertEqual(annotation(s,[]),dict(area=0.,contact=0,defect=2))
        self.assertEqual(annotation(s,[1,6]),dict(area=.4,contact=1,defect=2))

    @torch.inference_mode()
    def test_two_stage(self):
        from transformers.cache_utils import DynamicCache
        host,x,pos,qpos,_ = miniature()
        def causal(lm,z,mask):
            n = z.shape[1]
            return torch.triu(z.new_full((1,1,n,n),torch.finfo(z.dtype).min),1)
        host.q = NS(_new_dynamic_cache=lambda _:DynamicCache(),_make_mask=causal,
                    _layer_attention_mask=lambda lm,m,i:m)
        base = host.lm.layers[3]
        host.lm.config = base.self_attn.config
        host.lm.layers = [copy.deepcopy(base) for _ in range(6)]
        for i,layer in enumerate(host.lm.layers):
            layer.self_attn.layer_idx=i
        p = NS(hidden=x,pos=pos,qpos=qpos,mask=torch.ones(1,613),ref_n=0)
        all_layers = dm.segment(host,x,pos,p.mask,0,6)
        q = dm.prefix(host,p,de.prepare(host))
        z = dm.segment(host,q.state,pos,p.mask,4,6)
        self.assertTrue(torch.equal(z,all_layers))
        for ids in (qpos.new_empty(0),dm.rank(q.evidence,"pos")):
            h,where,mask = dm.inputs(p,q.state,ids,True)
            state = dm.segment(host,h,where,mask,4,6)
            self.assertEqual(state.shape,(1,37+len(ids),32))
            self.assertTrue(torch.isfinite(state).all())
