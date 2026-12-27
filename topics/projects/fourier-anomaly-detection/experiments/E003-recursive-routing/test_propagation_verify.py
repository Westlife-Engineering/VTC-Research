"""Synthetic checks only; no samples, model loads, GPU, or worker launches."""
import base64
import unittest

import numpy as np
import torch

import propagation_input as op
import propagation_verify as pv
from directed_verify import location
from runio import sha_tensor


class Audit(unittest.TestCase):
    def test_pair(self):
        r,m=list(range(192)),list(range(96,288))
        v=op.choose_cost(np.arange(576,dtype=np.float64),r,m,[14,114,210,315])
        self.assertTrue(pv.accepted_pair(v,r,m,{14,114,210,315}))
        v["pairs"][1][1]=v["pairs"][0][1]
        with self.assertRaises(AssertionError):
            pv.accepted_pair(v,r,m,{14,114,210,315})
        target=set(range(51))
        v=op.choose_cost(np.arange(576,dtype=np.float64),r,m,sorted(target))
        self.assertFalse(pv.accepted_pair(v,r,m,target))

    def test_repeat(self):
        first=dict(id="test",primary=3,swaps=[1,2],base={"R":2.5})
        whole=dict(id="test",primary=1,swaps=[],base={"R":2.5})
        pv.repeat(whole,first,"complete",{"tiny":False})
        with self.assertRaises(AssertionError):
            pv.repeat(whole,first,"complete",{"tiny":True})
        with self.assertRaises(AssertionError):
            pv.repeat(dict(whole,base={"R":2.0}),first,"complete",{"tiny":False})

    def test_signed_changes(self):
        q=torch.zeros((576,4),dtype=torch.bfloat16)
        z=q[[5]].clone()
        z[:,0]=-0.
        t=dict(local_sha=sha_tensor(z),local_b64=base64.b64encode(z.view(torch.uint8).numpy()).decode(),
               changed=[0,5])
        self.assertEqual(sha_tensor(pv.local_tensor(t,[5],q)[[5]]),t["local_sha"])
        with self.assertRaises(AssertionError):
            pv.local_tensor(dict(t,changed=[]),[5],q)

    def test_inputs_and_outputs(self):
        g={"R":list(range(192)),"M":list(range(96,288))}
        q=torch.zeros((576,8),dtype=torch.bfloat16)
        pos=np.arange(3*613,dtype=np.int64).reshape(3,1,613)
        qpos=np.arange(20,596)
        x=torch.zeros((576,4,1),dtype=torch.bfloat16)
        y=x+1
        t={0,305}
        v=np.full(576,4.,np.float64)
        w=dict(donor=0,cost_sq=v.tolist(),**op.choose_cost(v,g["R"],g["M"],sorted(t)))
        def output(z,a,arm,keep=None):
            sel=(g[a] if a!="F" else pv.ALL) if keep is None else keep
            return dict(yes=-1.,no=-2.,score=1.,active_sha=sha_tensor(z[sel]),
                        readout_arm=arm,position_hash=location(pos,qpos,sel))
        base={a:output(q,a,a) for a in pv.ORDER}
        keep={a:sorted(set(g[a] if a!="F" else pv.ALL)-set(w["treated"])-set(w["control"])) for a in pv.ORDER}
        w["drop"]={a:dict(k=len(ids),base=output(q,a,f"0/drop/{a}/base",ids)) for a,ids in keep.items()}
        for side in pv.SIDES:
            c=w[side]
            z=q.clone()
            z[c]=1
            union=w["treated"]+w["control"]
            z[w["control" if side=="treated" else "treated"]]=3
            z[95]=2
            i=x.clone()
            i[c]=y[c]
            w[side+"_tower"]=dict(physical=pv.COUNTS,pixels_sha=sha_tensor(i),visual_sha=sha_tensor(z),
                changed=sorted(set(union)|{95}),local_sha=sha_tensor(z[c]),
                local_b64=base64.b64encode(z[c].view(torch.uint8).numpy()).decode())
            loc=q.clone()
            loc[c]=z[c]
            far=z.clone()
            far[c]=0
            common=z.clone()
            common[union]=0
            ans={}
            for a in pv.ORDER:
                ans[a]={k:output(vals,a,f"0/{side}/{a}/{k}")
                        for k,vals in zip(pv.MODES,(loc,far,z,common),strict=True)}
                w["drop"][a][side]=output(z,a,f"0/drop/{a}/{side}",keep[a])
            w[side+"_scores"]=ans
        def validate():
            read=pv.Reads(True,pos,qpos)
            return pv.verify_swap(w,0,g,t,x,y,q,read,base)
        self.assertTrue(validate())
        w["drop"]["R"]["k"]+=1
        with self.assertRaises(AssertionError):
            validate()
        w["drop"]["R"]["k"]-=1
        actual=w["control_scores"]["R"]
        original=actual["common"]["active_sha"]
        actual["common"]["active_sha"]=actual["far"]["active_sha"]
        with self.assertRaises(AssertionError):
            validate()
        actual["common"]["active_sha"]=original
        self.assertTrue(validate())
        w["cost_sq"][3]+=.001
        with self.assertRaises(AssertionError):
            validate()
        w["cost_sq"][3]=4.
        w["treated_scores"]["F"]["far"]["active_sha"]=sha_tensor(q)
        with self.assertRaises(AssertionError):
            validate()


if __name__=="__main__":
    unittest.main()
