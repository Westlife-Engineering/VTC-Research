"""Synthetic evidence transport and field invariants of Q09. CPU, no caches or images."""
import io
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import hashlib
from PIL import Image
import numpy as np
import torch

import audit_gpu as gpu
import map_store as m
import patch_minima as pm
import patch_signals as sig
from runio import sha_tensor


def fixture():
    rows=[]
    for i in range(27):
        for j in range(12 if i==0 else 32):
            rows.append(dict(id=f"ref.{i}.{j}",dataset="set",product=str(i),label=0,role="support"))
    def query(i,role):
        return dict(id=f"{role}.{i}",dataset="set",product=str(i%27),role=role)
    questions=[query(i,"A") for i in range(2381)]
    pool={"support":rows,"smoke":questions[:2]+questions[27:29]+questions[54:56],
          "regression":questions[:72],"A":questions,
          "calibration":[query(i,"calibration") for i in range(9840)]}
    def read(keys):
        return [z for k in keys for z in pool[k]]
    return read


class MapTests(unittest.TestCase):
    @patch("map_store.rows",new_callable=fixture)
    def test_selection(self,read):
        old=set()
        for name,count in zip(("small","validation","full"),(8,126,13065)):
            cfg=dict(stage="audit",focus="references",samples=["support",*m.STAGES[name]],
                     map_pool=name,auxiliary=list(m.FEATURES))
            data=m.choose(cfg)
            self.assertEqual(len(data),count)
            new=set(r["id"] for r in data)
            self.assertTrue(old<new)
            old=new
            for n in (1,3,6,8):
                parts=[m.part(data,i,n) for i in range(n)]
                self.assertTrue(all(parts))
                self.assertEqual(sum(map(len,parts)),count)
                self.assertEqual({r["id"] for p in parts for r in p},new)
            for field in ({"samples":["B"]},{"stage":"latency"},{"auxiliary":[]},
                          {"focus":"free"},{"samples":["support",*m.STAGES[name],"B"]}):
                with self.assertRaises(AssertionError):
                    m.choose(dict(cfg,**field))

    def test_blocks(self):
        x=np.linspace(0.,1.,num=m.WIDTH*12,dtype=np.float32).reshape(12,m.WIDTH)
        f=io.BytesIO()
        a=m.save_block(f,x)
        b=m.save_block(f,1-x)
        self.assertEqual(a["offset"]+a["length"],b["offset"])
        self.assertTrue(np.array_equal(m.unpack(f,b,x.shape),1-x))
        self.assertTrue(np.array_equal(m.unpack(f,a,x.shape),x))
        self.assertFalse(m.unpack(f,a,x.shape).flags.writeable)
        for bad in (dict(a,offset=-4),dict(a,offset=1),dict(a,length=4),dict(a,sha256=b["sha256"])):
            with self.assertRaises(AssertionError):
                m.unpack(f,bad,x.shape)
        f.seek(a["offset"]);f.write(b"XXXX")
        with self.assertRaises(AssertionError):
            m.unpack(f,a,x.shape)
        with self.assertRaises(AssertionError):
            m.unpack(io.BytesIO(),a,x.shape)
        for bad in (x.T,x.astype("double"),np.full_like(x,np.nan)):
            with self.assertRaises(AssertionError):
                m.save_block(f,bad)

    def test_axis(self):
        # Two references excel on different patches in a single cell.
        x=np.zeros((2,m.WIDTH),np.float32)
        x[1,:576]=.5
        x[0,576:580]=[1.000001,.9,.1,0]
        x[1,576:580]=[0,0,.8,.98]
        self.assertAlmostEqual(m.expand(x)[1,0],.2,places=6)
        self.assertEqual(m.expand(x,[0])[0,0],1.)
        self.assertEqual(m.middle_only(x,[0])[0,0],.5)
        self.assertEqual(m.middle_only(x,[0])[1,0],1.)
        for bad in ([1,1],[-1],[2],[0.5],[],[True]):
            with self.assertRaises(AssertionError):
                m.middle_only(x,bad)

    def test_projection(self):
        g=torch.Generator().manual_seed(42)
        for n in (12,32):
            x=torch.empty((n,m.WIDTH)).uniform_(-1.002,1.002,generator=g)
            pieces=x.split(m.DIMS,dim=1)
            self.assertEqual(hashlib.sha256(np.clip(x.numpy()[0,2880:5184].reshape(576,4).max(1),-1.,1.).tobytes()).hexdigest(),
                             sha_tensor(pm.template(pieces[2])))
            for ids in (None,list(range(n))[::-1],list(range(2,n,2)),[0]):
                self.assertEqual(sha_tensor(torch.stack([pm.pool(p,ids) for p in pieces])),
                    hashlib.sha256(m.expand(x.numpy(),ids).tobytes()).hexdigest())

    def test_subset_physical(self):
        g=torch.Generator().manual_seed(33)
        for rows,width in ((576,3584),(2304,1280)):
            q=torch.randn(rows,width,generator=g).bfloat16()
            ref=torch.randn(3*rows,width,generator=g).bfloat16()
            sim=(pm.merger if rows==576 else pm.patches)(q,ref)
            a=gpu.physically_shrink(sim,q,ref,[0,2])
            self.assertTrue(torch.equal(a,pm.pool(sim,[0,2])))
            with self.assertRaises(ValueError):
                gpu.physically_shrink(torch.ones_like(sim),q,ref,[2])

    def test_gradient(self):
        a=np.zeros((672,672,3),np.uint8)
        a[:,28:,:]=255
        self.assertTrue((sig.gradient(Image.fromarray(a))==0).all())
        a[:28,1:28:2,:]=255
        y=sig.gradient(Image.fromarray(a))
        self.assertEqual(float(y[0]),127.5)
        self.assertTrue((y[1:]==0).all())

    def test_merger_witness(self):
        a=np.full(576,.5,dtype="f")
        b=a.copy();b[66]=np.nextafter(a[66],np.float32(1))
        sig=hashlib.sha256(a.tobytes()).hexdigest()
        self.assertEqual(m.merger_difference(a.tolist(),sig,a),(0,0.))
        self.assertEqual(m.merger_difference(a.tolist(),sig,b),(1,float(b[66]-a[66])))
        with self.assertRaises(AssertionError):
            m.merger_difference(b.tolist(),sig,a)
        with self.assertRaises(AssertionError):
            m.merger_difference(a.tolist()[:-1],sig,a)

    def test_neighbors(self):
        x=torch.zeros(576,3584,dtype=torch.bfloat16)
        x[:,0]=1
        x[23,0]=-1
        a=sig.adjacent(x)
        self.assertEqual(torch.where(a>0)[0].tolist(),[22,23,47])
        self.assertEqual(float(a[23]),2.)
        self.assertEqual(float(a[24]),0.)
        y=torch.zeros(2304,1280,dtype=torch.bfloat16)
        y[:,0]=1
        y[4:8,0]=-1
        b=sig.self_patch(y)
        self.assertEqual(torch.where(b>0)[0].tolist(),[1])
        self.assertEqual(float(b[1]),2.)
        y[3,0]=-1
        self.assertTrue((sig.self_patch(y)==0).all())

    def test_order(self):
        self.assertEqual(m.FEATURES,sig.KEYS)
        fields={k:torch.full((576,),float(i)) for i,k in enumerate(m.FEATURES)}
        y=sig.stack(dict(reversed(list(fields.items()))))
        self.assertTrue(torch.equal(y[:,0],torch.arange(m.FIELDS)))
        self.assertEqual(y.shape,(23,576))
        fields["gradient"][5]=-1.
        with self.assertRaises(AssertionError):
            sig.stack(fields)

    def test_decoys(self):
        for n in (12,32):
            for blocked in [None,*range(n)]:
                images=[i for i in range(n) if i!=blocked]
                nn=torch.tensor([images[j%len(images)]*576+j//3 for j in range(576)])
                shifts=sig.decoys(nn,n,blocked)
                self.assertEqual(set(shifts),{"grid_shift","image_shift","both_shift"})
                for mode,ids in shifts.items():
                    seen={}
                    for old,new in zip(nn.tolist(),ids.tolist(),strict=True):
                        i,a=divmod(old,576)
                        j,b=divmod(new,576)
                        self.assertIn(j,images)
                        self.assertEqual(i==j,mode=="grid_shift")
                        self.assertEqual(b,a if mode=="image_shift" else (a+288)%576)
                        self.assertEqual(j,seen.setdefault(i,j))
                    self.assertEqual(set(seen.values()),set(images))


if __name__=="__main__":
    unittest.main()
