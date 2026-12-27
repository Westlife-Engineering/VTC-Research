"""Artificial pairs only. Rejection cases do not access real records."""
import copy
import unittest
import numpy as np
from blind.guard import digest
from sealstage.rules import ASSET,DEV,SIZES,check_panel
from sealstage.accept import alignment,cross,rulecheck,validate
from sealstage.score import release
from sealstage.supervisor import cycle


def example():
    i=iter(range(1000))
    def ids(n):
        return [f"{next(i):032x}" for _ in range(n)]
    return [dict(batch=ids(1)[0],ref=ids(8),train=ids(16),donors=ids(n),dev=ids(m))
            for n,m in zip(SIZES,DEV,strict=True)]


def rule(m=30):
    a=np.arange(16,dtype=float)/100
    v=(np.arange(m,dtype=float)/100).tolist()
    return dict(train=a.tolist(),donors=v,mean=float(a.mean()),sd=float(a.std()),
                chosen="c"*64,cut=v[-2],strict=v[-1])


def event(score=.28):
    hit=score>.28
    return dict(phase="forward",arm="compressed",ticket="0"*32,alert=hit,strict=score>.29,dense=False,
            score=score,work=64+hit*18,rounds=1,selection="c"*64,ix=[0,2],
            center=[7*840+7,7*840+37] if hit else None,shape="axis" if hit else None,
            pixels="1"*64 if hit else None,tap="2"*64 if hit else None,neighborhood="3"*64 if hit else None,
            latency=dict(ms=1.,cpu_ms=1.,peak_mib=2.,reserved_mib=4.))


class Invariants(unittest.TestCase):
    def test_panel_and_schedule(self):
        p=example()
        self.assertEqual(len(check_panel(p)),833)
        for i,b in enumerate(p):
            for mode in ("live","dense"):
                a=list(cycle(i,b["dev"],mode))
                self.assertEqual(a,list(alignment(i,b["dev"],mode)))
                self.assertEqual(len(a),(20+4*len(b["dev"])) if mode=="live" else 2*len(b["dev"]))
        for bad in ("dup","missing","wrong","order","label"):
            v=copy.deepcopy(p)
            if bad=="dup":
                v[1]["train"][0]=p[0]["ref"][1]
            if bad=="missing":
                v[0]["dev"].pop()
            if bad=="wrong":
                v[0]["batch"]="usb_adaptor"
            if bad=="order":
                v[1]["dev"],v[4]["dev"]=v[4]["dev"],v[1]["dev"]
            if bad=="label":
                v[4]["truth"]=1
            with self.assertRaises(ValueError):
                check_panel(v)

    def test_cut_off(self):
        for n in SIZES:
            cfg=rule(n)
            rulecheck(cfg,n)
            for key,value in (("strict",cfg["cut"]),("cut",cfg["strict"]),("sd",0.),("chosen","0"),
                              ("mean",.25),("donors",cfg["donors"][1:]),("train",[np.nan]*16)):
                with self.assertRaises(ValueError):
                    rulecheck(dict(cfg,**{key:value}),n)

    def test_order_size_and_rank(self):
        key=("forward","compressed","0"*32)
        for s in (.28,np.nextafter(.28,1.).item(),.29,.30):
            validate(event(s),key,rule())
        for k,z in (("dense",True),("arm","native"),("ticket","1"*32),("ix",[1,2]),("work",64),("score",float("nan")),
                    ("center",[1,1]),("shape","circle"),("selection",digest(b"")),("truth",True),("pixels",None)):
            with self.assertRaises(ValueError,msg=k):
                validate(dict(event(.31),**{k:z}),key,rule())
        with self.assertRaises(ValueError):
            validate(dict(event(),pixels="1"*64),key,rule())
        with self.assertRaises(ValueError):
            validate(dict(event(),alert=True),key,rule())

    def test_mismatches(self):
        v=event(.30)
        cross({"k":v},{"k":v})
        for key in ("score","ix","tap","center","neighborhood","selection","pixels","alert","strict"):
            with self.assertRaises(ValueError,msg=key):
                cross({"k":v},{"k":dict(v,**{key:None})})
        gate=dict(source="a",head="b",live="c",dense="d",asset=ASSET,accepted=True,labels_read=False,
                  checks=[dict(agreements=2*n) for n in DEV])
        release(gate,"a","b","c","d")
        for key,value in (("source","e"),("asset","f"),("live","d"),("accepted",False),
                          ("labels_read",True),("checks",gate["checks"][:-1])):
            with self.assertRaises(ValueError):
                release(dict(gate,**{key:value}),"a","b","c","d")


if __name__=="__main__":
    unittest.main()
