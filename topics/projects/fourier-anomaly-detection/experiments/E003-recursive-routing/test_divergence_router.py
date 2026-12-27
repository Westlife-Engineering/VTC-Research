"""R83 end-to-end synthetic LF/J, two previously used searches and independent CPU replay."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import patch
import unittest

import numpy as np
import torch

from frontend import P61,fit
import divergence_router as r
import divergence_verify as v
from test_vote_router import material
from test_direction_router import output


class TestExchange(unittest.TestCase):
    @patch.object(r.vr,"WIDTH",17)
    def test_witness(self):
        raw,ids,prior,old,_,book=material(12)
        methods=r.vr.validate(ids,"test",r.sha_tensor(raw),prior,old,book)
        rng=np.random.default_rng(68)
        normal=rng.random((12,4,576),dtype=np.float32)
        q=torch.nn.functional.normalize(torch.randn((576,17),generator=torch.Generator().manual_seed(83)))
        support=r.dr.lp.unit_rows(raw)
        original=r.dr.lp.neighbors(q,support,verify=True)
        residual=r.dr.lp._residual_gram(q,support,original).numpy()
        stamp=r.sha_tensor(raw)
        product=NS(name="fixture",normal=normal,n=12,ids=ids,stats={P61:fit(normal)},raw={"merger":raw},
                   _r74_plan=(methods,{}),receipt={"fields":{"merger":{"sha":stamp}}})
        mixed=r.dr.lp.unit_rows(raw.float()+.01*torch.randn(raw.shape,generator=torch.Generator().manual_seed(84)))
        meta=dict(packed_sha="a"*64,decoded_sha="b"*64,bytes=raw.numel())
        product._r79_bank=product.name,raw,q.device,{"mixed8":meta},{"mixed8":mixed}
        product._r83_bank=raw,product.name,mixed,meta
        with self.assertRaises(KeyError):r.needs("other")
        for low in (False,True):
            maps=rng.random((4,576),dtype=np.float32)*.1
            if not low:maps[:,:4]+=1.2
            f=NS(p=NS(query=q),bank=product,query=q,maps=maps,gram=(q@q.T).numpy(),
                 normal=support,residual=residual,indices=original,saved={})
            s=r.dr.lp.original(f,192)
            refs={r.PARENT:output(r.PARENT,s["order"],s["common"])}
            for m,tag in r.REFERENCES.items():
                ref=r.vr if m=="vote" else r.cr
                refs[tag]=output(tag,*ref.pick(f,tag))
            group={a:output(a,*r.pick(f,a)) for a in r.ALL}
            checks=v.check(group,refs)
            self.assertEqual(len(checks),4 if low else 0)
            del f._r83
            f.saved["nn"]=original
            again={a:output(a,*r.pick(f,a)) for a in r.ARMS}
            self.assertEqual(again,{a:group[a] for a in r.ARMS})
            self.assertEqual(v.check(again,refs),checks)
            if not low:continue
            self.assertTrue(any(x["diverged"] for x in checks))
            for key,pollute in (("other_sha","x"),("alt_once_final_diff",888),
                                ("first",193),("alt_outside",193),("positions_sha","x")):
                bad=deepcopy(again)
                for a in r.ARMS[:2]:bad[a]["intervention"][key]=pollute
                with self.subTest(key=key),self.assertRaises(AssertionError):v.check(bad,refs)
            for x in checks:
                self.assertEqual(x["extra_lost"]+x["common_lost"],x["single"])
                self.assertEqual(x["further_lost"]+x["common_lost"],x["continuous"])

    def test_rejoin(self):
        a=list(range(192))
        b=[1,0,*a[2:]]
        def example(order):
            return dict(id="x",arm="synthetic",order=order,selected=sorted(order),
                        hit=0,coverage=0.,score=0.,yes=0.,no=0.,position_hash="common")
        parent=example(a)
        alt=example(b)
        stats=dict(alt_once_rank=2,alt_once_gap=0.,alt_once_rejoin=2,alt_once_max_diff=1,
                   alt_once_final_diff=0,full_changes=1,full_outside=0)
        result=v.consequences(parent,alt,alt,stats,"vote","alt_once",1)
        self.assertEqual((result["rejoined"],result["delay"],result["single"]),(1,1,0))
        with self.assertRaises(AssertionError):
            v.consequences(parent,alt,example([1,0,3,2,*a[4:]]),stats,"vote","alt_once",1)


if __name__=="__main__":unittest.main()
