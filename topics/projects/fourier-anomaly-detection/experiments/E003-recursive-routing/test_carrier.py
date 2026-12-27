"""Synthetic falsification of donor, original and reuse provenance. No support data."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from carrier_source import bound,R,M,F
import carrier_worker as w
import carrier_verify as v
from frontend import Prompt, prompt_signature
from runio import sha_tensor
from stage_carrier import comparisons
from worker import mask_evidence


def fake_score(host,p,ids,audit=False):
    live=torch.ones(613,dtype=torch.bool)
    if ids is not None:
        live[p.qpos]=False
        live[p.qpos[ids]]=True
    cut=p.hidden[0,p.qpos if ids is None else p.qpos[ids]]
    yes=-float(cut.float().mean().item())
    no=-1.0
    return yes-no,yes,no,p.pos[:,:,live]


def inputs():
    x=torch.arange(576,dtype=torch.float32).remainder(17).view(-1,1)
    q=x.expand(576,3584).to(torch.bfloat16).contiguous()
    where=torch.arange(576)+15
    h=torch.zeros(1,613,3584,dtype=q.dtype)
    h[0,where]=q
    p=Prompt(torch.arange(613)[None,:],torch.ones(1,613,dtype=torch.long),
             torch.arange(613)[None,None,:].expand(3,1,613).clone(),h,q,(24,24),where,0,{},None,[[1,48,48]],"")
    donors=[q+1,q+2]
    proof=[dict(templates={"L":list(range(192)),"H":list(range(383,191,-1))},visual_sha=sha_tensor(y))
           for y in donors]
    return p,donors,proof


def observe(p,flag):
    return v.Reads(flag,p.pos.numpy(),p.qpos.numpy())


class Carrier(unittest.TestCase):
    def test_dense_witness_and_ties(self):
        # Nine exact hits before the 2048 boundary. Slot ten must be
        # the earlier of two identical matches in the final block.
        q=torch.tensor([[1,0]],dtype=torch.bfloat16).repeat(576,1)
        b=torch.tensor([[0,1]],dtype=torch.bfloat16).repeat(2050,1)
        b[:9]=q[:9]
        b[2048:]=q[:2]
        nn=torch.tensor([*range(9),2048]).repeat(576,1)
        f=SimpleNamespace(query=q.float(),normal=b.float(),a=torch.zeros(576),indices=nn,
                          gram=np.ones((576,576),np.float32),residual=np.ones((576,576),np.float32))
        layouts={"L":list(range(192)),"H":list(range(192,384))}
        def select(action,grid,k,gram,a,residual):
            key={"X_RO_2_FO":"L","X_OO_8_FO":"H"}[action]
            self.assertEqual(key=="H",residual is None)
            return np.asarray(layouts[key]),dict(action=action)
        with patch("frontend.native.select",side_effect=select):
            self.assertEqual(w.template_witness(q,b,f,layouts)["fallback"],576)
            with self.assertRaises(AssertionError):
                w.template_witness(q,b,f,dict(layouts,L=layouts["H"]))
            f.indices[0,-1]=2049
            with self.assertRaises(AssertionError):
                w.template_witness(q,b,f,layouts)

    def test_certified_loo_and_fp64_probes(self):
        y=torch.tensor([[1,0]],dtype=torch.bfloat16).repeat(576,1)
        other=torch.tensor([[0,1]],dtype=torch.bfloat16).repeat(11*576,1)
        other[:11]=y[:11]
        dist=v.probe_distances(y,other)
        np.testing.assert_array_equal(dist[:,:11],np.zeros((8,11)))
        np.testing.assert_array_equal(dist[:,11:],np.ones((8,len(other)-11)))
        # Different nearest ID and rank-10 ID are allowed within the
        # engineering tolerance in this FP64 diagnostic only.
        dist[:,0]=v.DIST_ATOL/2
        cert=np.zeros(576,np.float32)
        cert[1]=v.DIST_ATOL
        ids=torch.arange(10).repeat(576,1)
        a=torch.zeros(576)
        def proof(i):
            return dict(index=i,nn_sha=sha_tensor(ids),distance_sha=sha_tensor(a),
                        gram_sha="0"*64,residual_sha="1"*64,
                        witness=dict(a=a.tolist(),nn=ids.tolist(),gram_sha="0"*64,
                                     residual_sha="1"*64,fallback=0))
        for i in (0,11):
            result=v.check_neighbors(proof(i),12,cert,dist)
            self.assertEqual(result["loo_changed"],1)
            self.assertEqual(result["probe_first_changes"],8)
            self.assertEqual(result["probe_rank_max"],v.DIST_ATOL/2)
            self.assertEqual(result["original_nn_sha"],sha_tensor(ids+(576 if i==0 else 0)))
        for k in ("nn_sha","distance_sha","gram_sha","residual_sha"):
            with self.assertRaises(AssertionError):
                v.check_neighbors(dict(proof(0),**{k:"7"*64}),12,cert,dist)
        with self.assertRaises(AssertionError):
            v.check_neighbors(proof(0),12,cert*2,dist)
        for bad in (0,-1,len(other),11):
            ids[v.PROBES[-1],9]=bad
            with self.assertRaises(AssertionError):
                v.check_neighbors(proof(0),12,cert,dist)

    def test_contract(self):
        pairs,facts,arms=comparisons()
        self.assertEqual(len(arms),len(set(arms)))
        self.assertEqual(len(pairs),len(set(pairs)))
        self.assertTrue(set(v.ARMS)<=set(arms))
        self.assertEqual(facts["D1"],["c110_D1M","c110_D1R",M,R])
        self.assertEqual(v.sample_names("R111","complete"),["A"])
        self.assertEqual(v.sample_names("R110","complete"),["A","calibration"])

    def test_upper_bound(self):
        sample={"label":1,"target":[[1,2],[1,1]]}
        query={R:{"selected":[0,1,2,3],"score":1.},M:{"selected":[0,1,3,4],"score":0.}}
        value=bound(sample,query,{R:1,M:0,F:1})
        self.assertEqual((value["R_only"],value["R_only_any"],value["R_only_matchable"]),(1,1,0))
        self.assertEqual(value["R_only_shared_hit"],1)
        value=bound(sample,{R:query[M],M:query[M]},{R:1,M:0,F:1})
        self.assertEqual((value["R_only_same"],value["R_only_any"]),(1,0))

    def test_replacement_does_not_modify_original(self):
        p,y,proof=inputs()
        base=p.hidden.clone()
        a=w.intervene(p,y[0],[0,29])
        b=w.intervene(p,y[1],[29,100])
        self.assertTrue(torch.equal(p.hidden,base))
        self.assertTrue(torch.equal(b.query[0],p.query[0]))
        self.assertTrue(torch.equal(a.query[0],y[0][0]))
        self.assertTrue(torch.equal(b.query[29],y[1][29]))
        self.assertTrue(torch.equal(b.pos,p.pos))
        self.assertEqual(prompt_signature(w.switch(p,y[1]))["visual_hash"],proof[1]["visual_sha"])

    @patch.object(w,"score",fake_score)
    def test_transfer(self):
        p,y,proof=inputs()
        rec=dict(signature=prompt_signature(p))
        g={"R":list(range(192)),"M":list(range(192)),"branch":"H"}
        sample={"label":0}
        a=w.Reader(None,False)
        records=[dict(**r,check=None,**mask_evidence(sample,r["selected"])) for r in w.transfer(a,p,y,proof,g)]
        self.assertEqual(a.calls,4)
        reading=observe(p,False)
        v.check_transfer(records,sample,g,rec,p.query,y,proof,None,reading)
        self.assertEqual(reading.calls,a.calls)
        self.assertEqual(records[4]["readout_arm"],records[3]["arm"])
        records[4]["selected"]=g["R"]
        with self.assertRaises(AssertionError):
            v.check_transfer(records,sample,g,rec,p.query,y,proof,None,observe(p,False))

    @patch.object(w,"score",fake_score)
    def test_offline_proof(self):
        p,y,_=inputs()
        rec=dict(signature=prompt_signature(p))
        g={"R":list(range(192)),"M":list(range(12,204)),"branch":"L"}
        s={"label":1,"role":"A","target":[[1,70,200],[1,1,1]]}
        a=w.Reader(None,False)
        r=dict(branch="L",**w.diagnose(a,p,y,g,s["target"][0]),**rec["signature"],primary=a.calls)
        replay={arm:r["base"][key] for arm,key in ((R,"R"),(M,"M"),(F,"F"))}
        reading=observe(p,False)
        v.check_swap(r,s,g,rec,p.query,y,replay,reading)
        self.assertEqual(reading.checked,23)
        self.assertEqual(a.calls,reading.calls)
        self.assertEqual(r["swap"][3]["treated"],[1])
        r["swap"][3]["treated"]=[70]
        with self.assertRaises(AssertionError):
            v.check_swap(r,s,g,rec,p.query,y,replay,observe(p,False))


if __name__=="__main__":
    unittest.main()
