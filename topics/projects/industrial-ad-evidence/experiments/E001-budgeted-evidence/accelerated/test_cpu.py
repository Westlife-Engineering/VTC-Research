"""Low-cost CPU checks separate from registered model and quality runs."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from accelerated.front import Layout,unpack
from accelerated.stripes import Stripes
from accelerated.fusion import A,B,C,D,E,F,BAND,ALWAYS,CROSS,DUAL,TRIPLE,Online
from accelerated.equivalence import patch_reference
from accelerated.static import lookup
from synth.blocked import BlockBank


class Checks(unittest.TestCase):
    def test_lookup(self):
        g=torch.Generator().manual_seed(124)
        refs=torch.randn((8,16,4,64),generator=g)
        x=torch.randn(16,4,64,generator=g)
        for tile in (2,4):
            b=BlockBank(refs,tile)
            raw,cell=lookup(b,x)
            self.assertTrue(torch.equal(cell,b(x)))
            self.assertTrue(torch.equal(raw,patch_reference(b,x)))

    def test_table(self):
        from transformers import Qwen2VLImageProcessor
        processor=Qwen2VLImageProcessor()
        for side in (392,672):
            chip=np.tile((np.arange(side,dtype=np.int64)%256).astype(np.uint8)[None,:,None],(side,1,3))
            def pixels(arr):
                return processor(images=[Image.fromarray(arr)],return_tensors="pt")["pixel_values"].half()
            sample=unpack(pixels(chip),side)
            x=Layout.__new__(Layout)
            x.side=side
            x.table=sample[0,:256,:,0].T.contiguous().reshape(-1)
            x.bias=torch.arange(3)*256
            arr=np.random.default_rng(7).integers(0,256,(side,side,3),dtype=np.uint8)
            x.rgb=torch.from_numpy(arr)
            self.assertTrue(torch.equal(x.pixels(),pixels(arr)))

    def test_palette(self):
        im=Image.fromarray(np.random.default_rng(9).integers(0,256,(1024,1024,3),dtype=np.uint8))
        for n in (2,4):
            f=Stripes(n)
            try:
                for s in (392,672):
                    self.assertEqual(f(im,s).tobytes(),im.resize((s,s),Image.Resampling.BICUBIC).tobytes())
                with self.assertRaises(ValueError):
                    f(im,560)
            finally:
                f.close()

    def test_online(self):
        values={A:2.,B:4.,C:6.,D:8.,E:0.,F:1.}
        obj=Online(SimpleNamespace(norm={k:(0.,1.) for k in values},cut={A:1.,E:2.}),None)
        calls=[]
        def submit(image,key,striped,prior=None,x=None):
            self.assertEqual(prior,x)
            calls.append(key)
            return SimpleNamespace(top=torch.tensor(values[key],dtype=torch.double),hidden=key)
        obj.submit=submit
        for key,score,stages in ((B,4.,[B]),(BAND,4.,[A,C]),(ALWAYS,4.,[A,C]),(DUAL,3.,[A,B]),
                                 (TRIPLE,14./3,[D,A,B]),(CROSS,0.,[E])):
            for mode in (("cached","sync") if key in (ALWAYS,DUAL,TRIPLE) else ("cached",)):
                calls.clear()
                self.assertEqual(obj.run(None,key,mode),(score,len(stages)>1))
                self.assertEqual(calls,stages)
        values[A]=2.01
        calls.clear()
        self.assertEqual(obj.run(None,BAND,"parallel"),(2.01,False))
        self.assertEqual(calls,[A])
        values[E]=1.
        calls.clear()
        self.assertEqual(obj.run(None,CROSS,"parallel"),(1.,True))
        self.assertEqual(calls,[E,F])


    def test_wide(self):
        from accelerated.wide import Detector,DEPTHS,policies
        from accelerated.wide_run import design
        from accelerated.sequence_plan import replay
        self.assertEqual(sum(map(len,design("b").values())),48)
        self.assertEqual(sum(map(len,design("c").values())),55)
        class Fixture:
            def start(self,im,w):
                return []
            def advance(self,state,depth):
                self.st=state
                state.append(depth)
            def read_map(self,state):
                return torch.full((196,),float(self.val[state[-1]]),dtype=torch.double)
        service=Fixture()
        plans=policies()
        parameters=dict(cut={k:0. for k in plans},mu={d:0. for d in DEPTHS},sd={d:1. for d in DEPTHS})
        detector=Detector(service,"full",parameters)
        rng=np.random.default_rng(0)
        for _ in range(10):
            service.val={k:float(rng.integers(-3,4)) for k in DEPTHS}
            for name,a in plans.items():
                values=tuple(service.val[j] for j in a.levels)
                for stop in (a.levels if a.kind=="shuffle" else (None,)):
                    alert,d,z,raw=detector.score(None,a,stop)
                    end=stop if stop else a.depth(values,0.) if a.kind=="need" else a.levels[-1]
                    self.assertEqual(d,end)
                    self.assertEqual(service.st,list(a.levels[:a.levels.index(end)+1]))
                    self.assertEqual(z,raw)
                    self.assertEqual(alert,replay(a,z if stop else values)>0.)

    def test_tiled(self):
        from retrieval.tiles import Tile
        from accelerated.tiled import POLICIES,score_cuts
        g=torch.Generator().manual_seed(704)
        x=torch.randn((196,4,1280),generator=g)
        refs=torch.randn((8,196,4,1280),generator=g)
        refs=torch.nn.functional.normalize(refs,dim=-1)
        left=BlockBank(refs,7)
        right=Tile(refs,2,7)
        from accelerated.retile import retile,unpack_references
        self.assertTrue(torch.equal(unpack_references(left),refs))
        packed=retile(left)
        self.assertTrue(torch.equal(right.keys,packed.keys))
        self.assertTrue(torch.equal(left(x),right(x)))
        self.assertGreater(right.size_bytes,left.size_bytes)
        z={"7B.392.b"+str(d):[float(d),float(-d)] for d in (8,12,14,16,20,23)}
        self.assertEqual(score_cuts(z)["b8_12_14"],34./3)
        self.assertEqual(len(POLICIES),11)

    def test_sequence(self):
        from itertools import product
        from accelerated.sequence import ARMS,shuffle
        from accelerated.sequence_plan import replay
        for arm in ARMS.values():
            if arm.kind!="need":
                continue
            for z in product((-3.,-1.,0.,1.,3.),repeat=len(arm.levels)):
                full=arm.combine(z)
                for j in range(1,len(z)+1):
                    prefix=z[:j]
                    self.assertEqual(arm.combine(prefix),replay(arm,prefix))
                tset={0.,full}
                for i,(_,r) in enumerate(arm.guards):
                    tset.update((z[i]+r,z[i]-r))
                for t in tset:
                    stop=arm.depth(z,t)
                    seen=z[:arm.levels.index(stop)+1]
                    self.assertEqual(arm.score(seen,t),full>t)
        depths=[8,8,8,12,12,16,23]
        self.assertEqual(sorted(shuffle("example",depths)),depths)
        self.assertEqual(shuffle("example",depths[::-1]),shuffle("example",depths))

    def test_binary(self):
        from accelerated.binary import ARMS,random_mask
        for radius in (50,100):
            arm=ARMS[f"16_23.clip{radius}.need"]
            t=2.
            self.assertFalse(arm.route(t-arm.r,t,0,None))
            self.assertTrue(arm.route(t+arm.r,t,0,None))
            for x in (0.,t-arm.r,t,t+arm.r,4.):
                for y in (-1.e10,0.,2.,4.,1.e10):
                    z=(x,y) if arm.route(x,t,0,None) else (x,)
                    self.assertEqual(arm.decision(z,t),arm.bounded(x,y)>t)
        for k in (0,1,12,43):
            q=random_mask("sample",43,k)
            self.assertEqual(sum(q),k)
            self.assertEqual(q,random_mask("sample",43,k,397))

    def test_reweight(self):
        from accelerated.mixture import quantile,weights
        rows=[dict(product=p,label=q) for p,q in (("x",0),("x",1),("y",0),("y",0),("y",1))]
        ps=("x","y")
        ms=np.repeat(np.array([2.,6.,7.,5.,9.])[:,None],2,axis=1)
        np.testing.assert_allclose(weights(rows,ps,None),[.2]*5)
        np.testing.assert_allclose(weights(rows,ps,.1),[.36,.04,.27,.27,.06])
        self.assertEqual(quantile(ms,weights(rows,ps,.01)),7.)
        self.assertEqual(quantile(ms,weights(rows,("x",),.05)),2.)
        self.assertEqual(quantile(ms,weights(rows,("x",),.06)),6.)

    def test_detector_rebuild(self):
        from accelerated.deploy import bank,fit,POLICIES
        g=torch.Generator().manual_seed(123)
        maps=torch.randn((24,24,49,4,16),generator=g)
        class FakeLayout:
            side=392
            def resize(self,image):
                return image
            def send(self,image):
                self.image=image
            def state(self):
                return self.begin(self.image)
            def begin(self,image):
                return SimpleNamespace(x=image)
            def resume(self,x,depth):
                return self.begin(x)
            def advance(self,state,depth):
                state.raster=lambda:maps[state.x,depth]
                return state
        layout=FakeLayout()
        for key,arm in POLICIES.items():
            refs=bank(layout,arm,range(8))
            model,settings=fit(layout,arm,refs,range(8,24))
            for j in range(16):
                pred=model.score(8+j)
                self.assertEqual(pred["score"],settings["scores"][j])
                self.assertEqual(pred["called"],settings["called"][j])
                self.assertFalse(pred["alert"])


if __name__=="__main__":
    unittest.main()
