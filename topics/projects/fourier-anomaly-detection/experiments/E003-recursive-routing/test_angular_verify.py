"""Fixed-layout, content, score and provenance tests. No external data or checkpoint."""
from copy import deepcopy
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

import angular_effects as effects
import angular_stats as stats
import angular_verify as verification
import angular_worker as worker
import paired
from frontend import prompt_signature
from runio import sha_tensor
from stage_angular import comparisons
from test_angular_stats import series
from test_carrier import fake_score, inputs, observe
from worker import mask_evidence


def run(audit, *, collinear=False):
    p,_,_=inputs()
    # Preserve a nonnegative synthetic readout for fake_score and use
    # non-collinear neighbors to distinguish all four transformations.
    generator=torch.Generator().manual_seed(17)
    q=(1+torch.rand(p.query.shape,generator=generator)).to(p.query.dtype)
    p.query.copy_(q)
    p.hidden[0,p.qpos]=q
    bank=q.clone() if collinear else (2*torch.rand(q.shape,generator=generator)).to(q.dtype)
    nn=(torch.arange(576)[:,None]+torch.arange(10)[None,:])%576
    field=SimpleNamespace(p=p,bank=SimpleNamespace(raw={"merger":bank}),indices=nn,
                          a=torch.arange(576,dtype=torch.float32))
    sample=dict(id="fake",sha256="0"*64,role="A",label=1,target=([0,200,444],[1,2,3]))
    with patch("carrier_worker.score",side_effect=fake_score):
        raw,meta,calls=worker.evaluate(None,p,field,audit,audit)
    assert meta["info"]["reference_sha"]==sha_tensor(bank)
    assert meta["nn_sha"]==sha_tensor(torch.arange(576))
    rows=[dict(r,**{k:sample[k] for k in ("id","sha256","role")},
               **mask_evidence(sample,r["selected"])) for r in raw]
    meta["primary"]=calls
    return p,sample,rows,meta


def compare(result,bases=None):
    p,s,rows,meta=result
    rec=dict(signature=prompt_signature(p))
    audit=bool(meta["baseline"])
    ids=list(range(384,576))
    if audit:
        bases={a:dict(s,**z,selected=rows[4*j]["selected"]) for j,(a,z) in enumerate(meta["baseline"].items())}
    verification.compare_rows(rows,bases,meta,observe(p,audit),p.query,rec,s,ids)
    return bases


class AngularChecks(unittest.TestCase):
    def test_design_and_budget(self):
        pairs,interactions,arms=comparisons()
        self.assertEqual(list(verification.ARMS),stats.ARMS)
        self.assertEqual(verification.LAYOUTS,stats.LAYOUTS)
        self.assertEqual(set(arms),set(stats.ALL)|{"r69_mad","ag","merger-only","AP192","P61-160510","Full"})
        self.assertEqual(len(pairs),len(set(pairs)))
        self.assertTrue(set(stats.PAIRS)<=set(pairs))
        self.assertEqual(set(interactions),set(verification.MODES))
        for name,seq in interactions.items():
            self.assertEqual(seq,["uniform","a115_U_"+name,"A192","a115_A_"+name])
        cfg=effects.config("D115j","S115","R115")
        self.assertEqual(cfg["parents"],["R01","R115","S115"])
        self.assertEqual(cfg["samples"],["A","calibration"])

    def test_identity_and_corruption(self):
        result=run(True)
        base=compare(result)
        self.assertEqual(result[-1]["primary"],10)
        self.assertEqual(result[-1]["audit"]["checked"],576)
        again=run(False)
        compare(again,base)
        self.assertEqual(result[2],again[2])
        for change in [dict(selected=list(range(192))),dict(k=72),dict(hit=99),
                       dict(position_hash="1"*64),dict(transformed_sha="2"*64),
                       dict(score=91),dict(mode="double"),dict(sha256="3"*64),
                       dict(readout_arm="a115_A_double"),dict(text_rows=35)]:
            rows=deepcopy(again[2])
            rows[0].update(change)
            with self.assertRaises(AssertionError):
                compare((*again[:2],rows,again[3]),base)

    def test_degenerate_reuse(self):
        independent=run(True,collinear=True)
        fast=run(False,collinear=True)
        compare(fast,compare(independent))
        self.assertEqual(fast[-1]["primary"],2)
        self.assertEqual(independent[-1]["info"]["fallback"],576)
        self.assertEqual(verification.comparable(fast[2]),verification.comparable(independent[2]))
        fast[2][2]["readout_arm"]=fast[2][2]["arm"]
        with self.assertRaises(AssertionError):
            compare(fast,compare(independent))

    def test_cross_checks(self):
        data=series("D","p",3)+series("E","q",2)
        t=stats.analyze(data)
        design=dict(arms=stats.ALL,pairs=[list(x) for x in stats.PAIRS])
        pred={a:{r["id"]:(r["scores"][a] if r["role"]=="calibration" else
                         (r["scores"][a],"single",None,None,None)) for r in data} for a in stats.ALL}
        summary,detail=paired.quality({r["id"]:r for r in data},pred,design,StringIO())
        summary.update(seed=42,resamples=2000,split="A")
        self.assertEqual(effects.cross(t,summary,detail),dict(raw=84,thresholds=20,paired_endpoints=84))
        for key,field in [("alarms","fixed_lo"),("alarms","valid"),("alarms","lost"),
                          ("cuts","cut"),("raw","normal_change")]:
            other=deepcopy(t)
            other[key][0][field]+=1
            with self.assertRaises(AssertionError):
                effects.cross(other,summary,detail)


if __name__=="__main__":
    unittest.main()
