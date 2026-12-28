"""N2 controls. Real-cache replay is opt-in and strictly route only."""
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import visibility_readout as vr
from lt.routes import Routes


class VisibilityReadout(unittest.TestCase):
    def test_matching(self):
        g=torch.Generator().manual_seed(123)
        def image():
            return dict(h16=torch.randn(256,4,10,generator=g),z=torch.randn(256,12,generator=g),hw=(16,16))
        q,r=image(),image()
        pair=Routes(q,[r])
        x,mis=vr.features(pair,control=True)
        np.testing.assert_array_equal(x[:10],vr.features(pair,"shape"))
        np.testing.assert_array_equal(x[:11],mis[:11])
        self.assertNotEqual(x[11],mis[11])
        # Independently recover the worst child, its repeated matches and within-image rarity.
        def unit(x):
            a=x.numpy().astype(float).reshape(-1,x.shape[-1])
            return a/np.linalg.norm(a,axis=1,keepdims=True)
        a,b=unit(q["h16"]),unit(r["h16"])
        sim=a@b.T
        d=1-sim.max(1)
        ids=np.arange(256)*4+d.reshape(256,4).argmax(1)
        target=sim.argmax(1)
        own=a[ids]@a.T
        for i in range(256):
            own[i,4*i:4*i+4]=-np.inf
        w=np.exp(32*d[ids])
        w/=w.sum()
        z=1-(unit(q["z"])@unit(r["z"]).T).max(1)
        self.assertAlmostEqual(x[11],w@z,places=5)
        self.assertAlmostEqual(x[13],w@(1-own.max(1)),places=5)
        self.assertAlmostEqual(x[16],w@np.log(np.bincount(target)[target[ids]]),places=5)
        self.assertAlmostEqual(x[17],w@(sim.argmax(0)[target[ids]]==ids),places=5)
        with self.assertRaises(ValueError):
            vr.features(Routes(q,[r,r]))

    def test_orientation(self):
        d=np.random.default_rng(34).normal(.3,.07,(16,16))
        expected=vr.shape(d.ravel())[0]
        for view in (d.T,d[::-1],d[:,::-1]):
            np.testing.assert_allclose(vr.shape(view.ravel())[0],expected,atol=1.e-12)
        self.assertTrue(np.isfinite(vr.shape(np.ones(256))[0]).all())
        with self.assertRaises(ValueError):
            vr.shape(np.ones(16))

    def test_no_held_out_fit(self):
        rng=np.random.default_rng(24)
        products=np.repeat([f"c{i}" for i in range(24)],32)
        y=np.tile(np.arange(32)%2,24)
        x=rng.normal(size=(len(y),18))
        x[:,0]=1+y+.03*x[:,0]
        owner,_,heads=vr.crossfit(x,x,y,products,vr.SEED)
        self.assertEqual(set(np.bincount(owner)),{128})
        test=owner==2
        self.assertEqual(len(set(products[test])),4)
        y[test]=1-y[test]
        x[test,1:]=1.e4
        changed=vr.crossfit(x,x,y,products,vr.SEED)[2]
        self.assertEqual(heads[2],changed[2])
        self.assertNotEqual(heads[1],changed[1])

    def test_head_contract(self):
        x=np.arange(24.)[:,None]
        head=vr.fit(x,x[:,0]>11,"peak")
        raw=json.dumps(dict(version=vr.VERSION,heads=dict(peak=head),taps=[16],shot=1)).encode()
        sha=hashlib.sha256(raw).hexdigest()
        with patch.object(Path,"read_bytes",return_value=raw):
            h=vr.load_head("dummy",sha,"peak")
            self.assertEqual(h,head)
            self.assertGreater(vr.logits([21],h),vr.logits([0],h))
            with self.assertRaises(ValueError):
                vr.load_head("dummy","0"*64,"peak")

    def test_same_cell_weighting_and_ties(self):
        x=np.array([[2],[1],[2],[3]],float)
        pos=np.array([True,False,True,False])
        products=np.array([0,0,1,1])
        weights=np.array([[1,1],[2,1],[0,1]])
        score,meta=vr.paired_auc(x,pos,~pos,products,products,products,"cell",weights)
        self.assertEqual(meta["pairs"],2)
        np.testing.assert_allclose(score[:,0],[.5,2/3,0])
        x[3]=2.
        score,_=vr.paired_auc(x,pos,~pos,products,products,products,"cell",weights)
        np.testing.assert_allclose(score[:,0],[.75,5/6,.5])

    @unittest.skipUnless(os.getenv("N2_REPLAY")=="1","optional training feature replay")
    def test_route_replay(self):
        from lt.routes_map_extract import panel,load
        from lt.locks import digest
        folder=Path(os.environ["N2"])
        path=folder/"heads.json"
        heads={n:vr.load_head(path,digest(path),n) for n in vr.HEADS}
        x=np.load(folder/"features.npy")[:,0]
        visited=set()
        for i,row in enumerate(panel()):
            if row["category"] in visited:
                continue
            visited.add(row["category"])
            q=load(row["view_id"],row["image_sha256"])[0]
            r=load(row["support_view_ids"][0],row["support_sha256s"][0])[0]
            pair=Routes(q,[r])
            before=pair.wide.copy()
            for name,h in heads.items():
                score,p=vr.readout(pair,h)
                v=(x[i,:len(h["beta"])]-h["mean"])/h["scale"]
                expected=sum(a*b for a,b in zip(np.clip(v,-6,6),h["beta"]))+h["intercept"]
                self.assertAlmostEqual(score,expected,places=12)
                self.assertAlmostEqual(p,1/(1+np.exp(-expected)),places=12)
            self.assertEqual(before,pair.wide)
        self.assertEqual(len(visited),24)


if __name__=="__main__":
    unittest.main()
