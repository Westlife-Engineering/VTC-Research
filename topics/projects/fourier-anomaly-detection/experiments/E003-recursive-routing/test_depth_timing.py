"""TA12. Synthetic eligibility, ordering, segment lengths and evidence checks."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import numpy as np

import depth_timing as t
import depth_plan as d
from depth_clock import DepthOnline


def decisions():
    return [dict(candidate=d.arm(l,"stop"+str(n)),reference=d.LAYOUTS[l],dataset=ds,
                 tiny_recall={"point":-2},recall={"point":-2},fpr={"point":1})
            for l,n in t.CHOICES for ds in ("VisA","MVTec")]


def group(n=14):
    rows={}
    for a in t.roster(n):
        r=dict(arm=a,id="u",steps=0 if a=="Full" else 192,position_hash="1"*64,
               k=576 if a=="Full" else 192,selected=[] if a=="Full" else list(range(192)),
               bank_bytes=0 if a=="Full" else 42,score=0.,yes=-1.,no=-1.)
        if a in t.MODE:
            l,m,_=t.parse(a)
            desc=d.schedule(l,m)
            rank=list(range(191,-1,-1))
            k=desc["visual"]
            r.update(schedule=desc,priority=rank,k=k,selected=sorted(rank[:k]))
        rows["u",a]=r
    return rows


class TimingDepth(TestCase):
    def test_guard(self):
        q=decisions()
        for j,key in enumerate(t.CHOICES):
            self.assertEqual(t.choice(q[::-1]),key)
            q[2*j+j%2][("recall","tiny_recall","fpr")[j%3]]["point"]=1.0001 if j==2 else -2.0001
        self.assertIsNone(t.choice(q))
        with self.assertRaises(AssertionError):
            t.choice([*q,q[0]])
        with self.assertRaises(KeyError):
            t.choice(q[:-1])
        q[-1]["recall"]["point"]=float("nan")
        with self.assertRaises(AssertionError):
            t.choice(q)

    def test_scope(self):
        for n in (14,21):
            a=t.roster(n)
            self.assertEqual([t.base(k) for k in a],["Full","r94_11","ag_random_16",
                             "r94_11","ag_random_16","r94_11","ag_random_16"])
            self.assertEqual(len(t.pairs(n)),10)
            self.assertEqual(len(set(a)),7)
            for v in a:
                if v in t.MODE:
                    l,m,k=t.parse(v)
                    self.assertEqual(n,k)
                    self.assertEqual(d.schedule(l,m)["visual_layer_rows"],192*n)
        for n in (7,28,14.0,True):
            with self.assertRaises(AssertionError):
                t.roster(n)
        for bad in ("z139_F_stop14","z139_R_stop7","z139_R_thin17","P61-160510"):
            with self.assertRaises(AssertionError):
                t.parse(bad)

    def test_group(self):
        for n in (14,21):
            a=t.roster(n)
            rows=group(n)
            t.check_same(rows,a)
            for j,field,v in ((1,"position_hash","2"*64),(2,"priority",list(range(192))),
                              (3,"selected",[]),(5,"bank_bytes",0),(4,"steps",96)):
                x=deepcopy(rows)
                x["u",a[j]][field]=v
                with self.assertRaises(AssertionError):
                    t.check_same(x,a)

    def test_parent_span_outside_clock(self):
        fake_prompt=object()
        with patch("depth_clock.Online") as raw, patch("depth_clock._check") as audit:
            clock=DepthOnline(t.roster(21),["x"],192,t.p.EXT)
            for a,l in [("Full","F"),("r94_11","R"),("ag_random_16","A")]:
                ids=[] if l=="F" else list(range(192))
                raw.return_value.describe.return_value=dict(selected=ids)
                self.assertEqual(clock.describe((fake_prompt,),"x",a), dict(selected=ids))
                audit.assert_called_once_with(fake_prompt,l,ids,evidence=False)
                audit.reset_mock()

    def test_actual_order(self):
        a=t.roster(14)[2]
        q=group()["u",a]
        with patch("timing_verify.check_row") as f:
            t.check_row(q,{},0,a,192)
            self.assertEqual(f.call_args.args[-1],96)
            for field,v in (("selected",list(range(96))),
                            ("priority",[1]*192),("schedule",{})):
                with self.assertRaises(AssertionError):
                    t.check_row(dict(q,**{field:v}),{},0,a,192)
        t.match_path(q,dict(q,ms=200),repeat=True)
        with self.assertRaises(AssertionError):
            t.match_path(q,dict(q,priority=q["priority"][::-1]),repeat=True)

    def test_fresh_route_and_readout(self):
        host,rgb,prompt=object(),object(),object()
        for n in (14,21):
            arms=t.roster(n)
            with patch("depth_clock.Online") as fake, patch("depth_clock.prepare",return_value=prompt), \
                 patch("depth_clock._individual") as score, patch("depth_clock._check") as audit, patch("depth_clock.prompt_signature",return_value={}), \
                 patch("depth_clock.sha_tensor",return_value="a"*64):
                raw=fake.return_value
                run=DepthOnline(arms,["x"],192,t.p.EXT)
                for a in arms:
                    if a not in t.MODE:
                        self.assertIs(run.request(host,rgb,"x",a),raw.request.return_value)
                        continue
                    l,m,_=t.parse(a)
                    spec=d.schedule(l,m)
                    rank=np.arange(191,-1,-1,dtype=np.int64)
                    h=raw.source["x",t.base(a)]
                    h.pick.return_value=rank,dict(bank_bytes=42)
                    h.route.return_value=prompt,rank,dict(bank_bytes=42)
                    score.return_value=0.,-1.,-1.,SimpleNamespace(shape=(3,1,spec["projected"]))
                    request=run.request(host,rgb,"x",a)
                    audit.assert_not_called()
                    s=run.describe(request,"x",a)
                    audit.assert_called_once_with(prompt,l,rank.tolist(),evidence=False)
                    audit.reset_mock()
                    score.assert_called_with(host,prompt,l,rank.tolist(),m)
                    self.assertEqual(s["schedule"],spec)
                    self.assertEqual(s["selected"],sorted(rank.tolist()[:spec["visual"]]))
                    self.assertEqual(s["priority"],rank.tolist())
                self.assertEqual(score.call_count,4)
                self.assertEqual(raw.request.call_count,3)
                self.assertEqual(h.pick.call_count,2)
                self.assertEqual(h.route.call_count,2)
