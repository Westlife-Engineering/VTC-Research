"""Z6 preflight checks on CPU."""
import unittest
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from lt.context_transfer import ContextHost, edit, MODES, NAMES, VERSION, validate
from lt.host import slot_info
from lt.learn import inputs
from lt.routes import Routes


def spec(m=False):
    return dict(action="eval",side=448,taps=[16],k=64,ref_k=[16],slots=[0],
                require_cache=True,arch="m512",start=0,stop=None,stride=1,panels=["dev1","dev2"],
                routes=list(NAMES),context_transfer=VERSION,
                adapter="z6_"+("e1_map" if m else "m512"),feature="map" if m else None,
                micro_eval=4,fields=["vis","type","loc","binding"])


def data():
    rng=torch.Generator().manual_seed(77)
    def image():
        return dict(hw=(16,16),z=torch.randn(256,96,generator=rng).bfloat16(),
                    h16=torch.randn(256,4,32,generator=rng).bfloat16())
    r=Routes(image(),[image()])
    r.auxiliary=image()["z"]
    return r


class Transfer(unittest.TestCase):
    def test_dose_and_orientation(self):
        r=data()
        q,a,b=r.z,r.refs[0]["z"],r.auxiliary
        self.assertIs(edit(q,a,b,"identity"),q)
        u,x,y=[F.normalize(t.double(),dim=1) for t in (q,a,b)]
        d=x-y
        goal=F.normalize(u+d,dim=1)
        cos=(goal*u).sum(1)
        for mode in MODES[1:]:
            out=edit(q,a,b,mode).double()
            self.assertLess(float((out.norm(dim=1)/q.double().norm(dim=1)-1).abs().max()),.002)
            z=F.normalize(out,dim=1)
            self.assertLess(float(((u*z).sum(1)-cos).abs().max()),.002)
            if mode=="random":
                self.assertTrue(torch.equal(out,edit(q,a,b,mode).double()))
                continue
            grid=d.reshape(16,16,-1)
            idx=torch.tensor([4,5,6,7,0,1,2,3,12,13,14,15,8,9,10,11])
            v=dict(aligned=d,reverse=-d,quadrant=grid.roll((8,8),(0,1)).flatten(0,1),
                   within=grid[idx][:,idx].flatten(0,1),mean=d.mean(0),spatial=d-d.mean(0))[mode]
            tangent=lambda h:F.normalize(h-(u*h).sum(1,keepdim=True)*u,dim=1)
            self.assertGreater(float((tangent(z)*tangent(v)).sum(1).min()),.9999)

    def test_exact_direction_for_same_source(self):
        r=data()
        q,a=r.z,r.refs[0]["z"]
        z=edit(q,a,q,"aligned")
        self.assertGreater(float(F.cosine_similarity(z.float(),a.float()).min()),.99999)
        for mode in MODES:
            self.assertTrue(torch.equal(q,edit(q,a,a,mode)))

    def test_slots(self):
        q=data()
        for m in (False,True):
            c=spec(m)
            ref=inputs(q,"wide",64,dict(ref_k=[16],feature=c["feature"]))
            for name,mode in zip(NAMES,MODES,strict=True):
                s=inputs(q,name,64,c)
                self.assertEqual(slot_info(s[:1]),slot_info(ref[:1]))
                self.assertTrue(torch.equal(s[1]["idx"],ref[1]["idx"]))
                self.assertTrue(torch.equal(s[1]["z"],edit(q.z,q.refs[0]["z"],q.auxiliary,mode)[ref[1]["idx"]]))
                if m:
                    self.assertTrue(torch.equal(s[1]["extra"],ref[1]["extra"]))
                else:
                    self.assertNotIn("extra",s[1])

    def test_no_whole_query(self):
        h=ContextHost(SimpleNamespace(side=448,n=256,taps=(16,)))
        s="0"*64
        row=dict(supports=["normal#"+s],support_view_ids=["n"],support_sha256s=[s],
                 image="query#"+s,view_id="q",image_sha256=s)
        calls=[]
        def record(uri,vid,sha,mode,must_hit):
            self.assertTrue(must_hit)
            calls.append((vid,mode))
            return data().q
        h._features=record
        h.images(row)
        self.assertEqual(calls,[("q","tile"),("n","whole"),("n","tile")])
        self.assertEqual(h.trace(row)["query"]["mode"],"tile")

    def test_locks(self):
        validate(spec())
        for delta in [dict(tile_views="TW"),dict(k=16),dict(slots=[1]),dict(routes=["wide"]),
                      dict(action="train"),dict(require_cache=False),dict(panels=["dev1"])]:
            with self.assertRaises(ValueError):
                validate(dict(spec(),**delta))
