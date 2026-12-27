"""Synthetic verification of partial LOO, early exits and control stacking."""
import unittest
from collections import Counter,defaultdict
from types import SimpleNamespace
import numpy as np

import reference_gate as r
import map_store as m
import stage_refs as designs
from binary_gate import KEEP
from paired import design
from gate_replay import old,sha_array


def support(n=12):
    rng=np.random.default_rng(42)
    d=rng.random((3,n,n,2304),dtype=np.float32)
    d[:,np.arange(n),np.arange(n)]=np.inf
    normal=rng.random((n,4,576),dtype=np.float32)
    normal[:,1:,:]=d.min(2).reshape(3,n,576,4).max(3).transpose(1,0,2)
    return d,normal


def make_orders(n):
    return dict(n=n,methods={"cover":dict(order=list(range(n))),"random":dict(order=list(range(n))[::-1])})


class TestReference(unittest.TestCase):
    def test_all_control_paths(self):
        n=12
        d,norm=support(n)
        g=np.random.default_rng(42)
        orders=make_orders(n)
        normal=g.random((n,m.FIELDS,576),dtype="f")
        sim=g.random((n,m.WIDTH),dtype="f")
        query=m.expand(sim)
        anchors={b:r.estimate(norm[:,idx]) for b,idx in KEEP.items()}
        gates={}
        for b,idx in KEEP.items():
            a=query[list(idx)]
            branch,action,signals=r.route(a,anchors[b])
            gates[b]=dict(branch=branch,action=action,signals=signals,maps_sha=sha_array(a))
        entries={"one":dict(key="d/p",visual="v",maps=sha_array(query),roll_changed=568)}
        rec=dict(id="one",role="A",dataset="d",product="p",label=1,tiny=True)
        group={}
        for arm in (r.inputs.LOW,r.inputs.HIGH):
            item=dict.fromkeys(r.inputs.SOURCE,"x")
            item.update(action=arm,arm=arm,visual_hash="v",steps=192,id="one",role="A")
            group[arm]=item
        features=dict(maxima=sim,aux=g.random((m.FIELDS,576),dtype="f"))
        for tag,specs in r.ARMS.items():
            params={}
            for name,parts in specs.items():
                if tag=="G10":
                    x=r.join(norm[:,0,:],normal,parts[1])
                else:
                    method,cap,v=parts
                    idx=sorted(orders["methods"][method]["order"][:cap])
                    x,_,_=r.partial_fit(norm,d,idx,v)
                params[name]=r.estimate(x)
            counts=defaultdict(Counter)
            y=list(r.derive(rec,group,gates,entries,features,{"d/p":(anchors,params,orders)},tag,counts))
            self.assertEqual([row["arm"] for row in y],list(specs))
            self.assertTrue(all(row["action"]==(r.inputs.LOW if row["branch"]=="L" else r.inputs.HIGH) for row in y))
            self.assertEqual(len(counts),6 if tag=="G09" else 1)
            if tag=="G09":
                self.assertTrue(all(row["signals"]==gates["p"]["signals"] for row in y if "16_" in row["arm"]))

    def test_source_removal(self):
        d,norm=support()
        ids=[1,3,4,10]
        for variant in ("out","loo"):
            maps,src,held=r.partial_fit(norm,d,ids,variant)
            self.assertEqual(held,variant=="out")
            self.assertEqual(src,sorted(set(range(12))-set(ids)) if held else ids)
            self.assertTrue(np.array_equal(maps[:,0],norm[src,0]))
            for p,i in enumerate(src):
                use=[q for q in ids if q!=i]
                for j in range(3):
                    expected=np.min(d[j,i,use],axis=0).reshape(576,4).max(1)
                    self.assertTrue(np.array_equal(maps[p,j+1],expected))
        for variant in ("out","loo"):
            x,src,held=r.partial_fit(norm,d,list(range(12)),variant)
            self.assertTrue(np.array_equal(x,norm))
            self.assertFalse(held)
        d[0,0,0,0]=0.
        with self.assertRaises(AssertionError):
            r.partial_fit(norm,d,ids,"loo")

    def test_prefixes(self):
        rng=np.random.default_rng(7)
        for n in (12,32):
            orders=make_orders(n)
            for shift in (0.,.5,1.):
                sim=np.clip(rng.random((n,m.WIDTH),dtype=np.float32)*.5+shift,0.,1.)
                y=m.expand(sim)
                fit=r.estimate(rng.random((n,4,576),dtype=np.float32)*.5)
                risk=r.route(y,fit)[2]["PKB0131"]
                items=list(r.prefix_fields(sim,orders,y,fit,risk))
                self.assertEqual(len(items),6)
                for (method,cap),small,q in items:
                    self.assertTrue(np.array_equal(small[0],y[0]))
                    self.assertTrue(np.all(small[1:]>=y[1:]))
                    if cap>=n:
                        self.assertTrue(q["complete"] and not q["eligible"])
                    if shift==1. and cap<n:
                        self.assertTrue(q["eligible"])
                    if shift==0.:
                        self.assertTrue(q["high"] and not q["eligible"])
                    self.assertEqual(q["saved"]+q["loaded"],n)

    def test_original(self):
        _,normal=support()
        full=normal[0]
        prior={b:r.estimate(normal[:,k]) for b,k in KEEP.items()}
        for b in ("p","m"):
            x=normal[:,KEEP[b]]
            truth=old.fit(x)
            for key in ("layers","PKB0131"):
                for a,c in zip(prior[b][key],truth[key],strict=True):
                    self.assertTrue(np.array_equal(a,c))
        gates={}
        for b,k in KEEP.items():
            branch,action,signals=r.route(full[list(k)],prior[b])
            gates[b]=dict(branch=branch,action=action,signals=signals,maps_sha=sha_array(full[list(k)]))
        r.check_anchors(full,prior,gates)
        gates["s"]["branch"]="bad"
        with self.assertRaises(AssertionError):
            r.check_anchors(full,prior,gates)

    def test_order(self):
        data=np.zeros((12,m.FIELDS,576),dtype=np.float32)
        for i in range(m.FIELDS):
            data[:,i]=i
        merger=np.full((12,576),2.,np.float32)
        for name,(b,idx) in r.LAYER_SPECS.items():
            joined=r.join(merger,data,idx)
            self.assertEqual(joined.shape,(12,len(KEEP[b]),576))
            self.assertTrue(np.array_equal(joined[:,0],merger))
            self.assertTrue(np.array_equal(joined[0],r.join(merger[0],data[0],idx)))
            self.assertEqual(tuple(joined[0,1:,0]),idx)
            if b=="s" and name.startswith("r10_s_"):
                self.assertTrue(m.FEATURES[idx[0]].endswith("_16"))

    def test_design(self):
        for choices,fn in [(r.SUBSETS,designs.reduced),(r.LAYER_SPECS,designs.controls)]:
            pairs,facts=fn()
            aa=set(choices)|{"b6_p_bin","b6_s_bin","b6_m_bin","P61-160510","merger-only"}
            design(dict(arms=sorted(aa),pairs=[list(p) for p in dict.fromkeys(pairs)],factorials=facts))
            for a in choices:
                for b in ("b6_p_bin","b6_m_bin","P61-160510","merger-only"):
                    self.assertIn((a,b),pairs)


if __name__=="__main__":
    unittest.main()
