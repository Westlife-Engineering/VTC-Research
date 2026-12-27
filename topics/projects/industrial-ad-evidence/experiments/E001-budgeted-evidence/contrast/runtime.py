"""M05. Single-card paired timing of visual-only policies, B1 host to host."""
import json
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

from common import OUT, expired, save, sha
from contrast.score import P, NAMES, load
from contrast.standalone import VisualOnly
from kernels import packed
from roles.data import load_rgb
from scorecard import parents, read
from synth.blocked import BlockBank
from timing import observe, stat
from vision.analyze import reduce
from evidence.verify import groups


def small(size,depth):
    return f"{size}.392.b{depth}"


def plans():
    for size,taps in [("3B",(12,20)),("7B",(12,16,18,20,23))]:
        for k in taps:
            yield small(size,k),None,"fixed"
    high="3B.672.b23"
    yield high,None,"fixed"
    for size,a,b in [("3B",12,20),("7B",12,20),("7B",16,23)]:
        for rule in ("band","always"):
            yield small(size,a),small(size,b),rule
    yield small("7B",20),high,"band"


def name(slot):
    a,b,rule=slot
    return a if b is None else a+"+"+b+"/"+rule


def spec(key):
    size,side,depth=key.split(".")
    return size,int(side),int(depth[1:])


def start(engines,image,key):
    model,side,_=spec(key)
    return packed.start(engines[model],image,side)


def advance(engines,state,key):
    model,side,depth=spec(key)
    assert state.side==side
    return packed.advance(engines[model],state,depth,tile=0 if side==392 else None).raster()


class Paths:
    """Only the current RGB, a fit-only table and reference banks enter run()."""
    def __init__(self,engines,p,source,verify):
        self.engines=engines
        self.norm={}
        self.banks={}
        self.cut={}
        self.oracle={}
        self.calls={}
        self.taps=[a for a,b,_ in plans() if b is None]
        rows,h,g,refs=groups(p)
        self.rows=sorted(rows[16:],key=lambda r:sha(("M05/856/"+r["id"]).encode()))
        order=rows+h
        assert [r["id"] for r in order]==verify["ids"]
        images=[load_rgb(r) for r in refs]
        for model,side in [("3B",392),("7B",392),("3B",672)]:
            src=source[p][str(side)][model]
            prod,s,size,rs,hs,_,maps,_=load(src)
            assert (prod,s,size)==(p,side,model) and (rows,h)==(rs,hs)
            keys=[a for a in self.taps if spec(a)[:2]==(model,side)]
            banks={a:[] for a in keys}
            for im in images:
                st=start(engines,im,keys[0])
                for a in keys:
                    z=advance(engines,st,a)
                    banks[a].append(F.normalize(z.float(),dim=-1))
            for a in keys:
                self.banks[a]=BlockBank(torch.stack(banks[a]),7 if side==392 else 4)
                depth=spec(a)[2]
                raw=reduce(maps[:,NAMES.index("b"+str(depth))],2 if side==392 else 6)
                mu,sd=raw[:16].mean(),raw[:16].std()
                self.norm[a]=float(mu),float(sd)
                check=(raw-mu)/sd
                assert np.array_equal(check,verify["z"][a])
                self.cut[a]=max(check[:16])
            del maps,banks
        for slot in plans():
            a,b,rule=slot
            arm=name(slot)
            x=np.asarray(verify["z"][a])
            if b is None:
                go=np.zeros(len(order),bool)
                val=x
            else:
                expected=verify["plans"][a+"+"+b]["actions"]
                go=np.abs(x-self.cut[a])<=1 if rule=="band" else np.ones(len(x),bool)
                if rule=="band":
                    assert np.flatnonzero(go).tolist()==expected
                val=np.where(go,(x+verify["z"][b])*.5,x)
            self.cut[arm]=max(val[:16])
            for j,r in enumerate(order):
                self.oracle[arm,r["id"]]=float(val[j])
                self.calls[arm,r["id"]]=bool(go[j])

    def read_stage(self,state,key):
        z=advance(self.engines,state,key)
        values=self.banks[key](z)
        top=values.topk(2 if state.side==392 else 6).values.double().mean()
        mu,sd=self.norm[key]
        return (float(top)-mu)/sd

    def run(self,image,slot):
        a,b,rule=slot
        cur=start(self.engines,image,a)
        first=self.read_stage(cur,a)
        if rule=="fixed" or (rule=="band" and abs(first-self.cut[a])>1):
            return first,False
        if spec(a)[:2]!=spec(b)[:2]:
            cur=start(self.engines,image,b)
        last=self.read_stage(cur,b)
        return (first+last)*.5,True

    def verify(self,row,slot,value,call):
        arm=name(slot)
        index=arm,row["id"]
        error=abs(value-self.oracle[index])
        assert error<1.e-11 and self.calls[index]==call,(arm,index,error,call)
        assert (value>self.cut[arm])==(self.oracle[index]>self.cut[arm])
        return error


def profile(r):
    from torch.profiler import profile,ProfilerActivity
    checks=[]
    for slot in plans():
        key=name(slot)
        need=[False] if slot[1] is None else ([True] if slot[2]=="always" else [True,False])
        for v in need:
            row=next(q for q in r.rows if r.calls[key,q["id"]]==v)
            im=load_rgb(row)
            with profile(activities=[ProfilerActivity.CPU]) as p:
                pred,called=r.run(im,slot)
            error=r.verify(row,slot,pred,called)
            ops={e.key:e.count for e in p.key_averages() if "scaled_dot_product" in e.key}
            expected=spec(slot[0])[2]
            if called:
                expected=(expected if spec(slot[0])[:2]!=spec(slot[1])[:2] else 0)+spec(slot[1])[2]
            assert ops.get("aten::scaled_dot_product_attention")==expected,(ops,expected)
            checks.append(dict(arm=key,id=row["id"],called=called,ops=ops,error=error,depth=expected))
    return checks


def measure(r,rows,arms,stages,out,all_obs):
    images=[load_rgb(t) for t in rows]
    for stage in stages:
        for slot in (arms[::-1] if stage=="reverse" else arms):
            arm=name(slot)
            expired()
            order=list(range(len(rows)))
            if stage=="warm":
                order=order[:10]
                assert len(order)==10
            if stage=="reverse":
                order.reverse()
            torch.cuda.reset_peak_memory_stats()
            for j in order:
                row,im=rows[j],images[j]
                torch.cuda.synchronize()
                begin=time.perf_counter_ns()
                z,call=r.run(im,slot)
                torch.cuda.synchronize()
                elapsed_ms=(time.perf_counter_ns()-begin)*1e-6
                error=r.verify(row,slot,z,call)
                obs=dict(id=row["id"],product=row["product"],arm=arm,stage=stage,ms=elapsed_ms,
                         second=call,k=0,score=z,error=error,alert=bool(z>r.cut[arm]),
                         peak_mib=torch.cuda.max_memory_allocated()/2**20)
                print(json.dumps(obs,allow_nan=False),file=out)
                if stage!="warm":
                    all_obs[arm].append(obs)
            out.flush()
        print(rows[0]["product"],stage,len(order),flush=True)


@torch.inference_mode()
def main():
    mode=sys.argv[1]
    assert mode in ("probe","measure","profile")
    root,ctrl=parents()[:2]
    idx=read(read(root)["sources"][0])["index"]
    raw=read(ctrl)["source"]
    arms=list(plans())
    stages=["warm","forward","reverse"] if mode=="measure" else ["warm","forward"]
    save("protocol.json",dict(root=root,ctrl=ctrl,arms=arms,mode=mode,stages=stages,
                              boundary="in-memory RGB to synchronized host float, B1 K=0, FP16 tower FP32 lookup",
                              warm=10,raw=raw,setup="both standalone towers and all candidate banks resident",
                              sdpa="dense mask 392, independent equal-sized windows 672",offline="fit and bank build"))
    engines={k:VisualOnly(raw,k) for k in ("3B","7B")}
    samples={name(k):[] for k in arms}
    setup={}
    with observe(),(OUT/"latency.jsonl").open("x") as f:
        for p in (P if mode=="measure" else P[:1]):
            t=time.perf_counter()
            r=Paths(engines,p,idx,read(root,p+".json"))
            setup[p]=dict(seconds=time.perf_counter()-t,bank_bytes={k:v.size_bytes for k,v in r.banks.items()})
            print("setup",p,setup[p])
            if mode=="profile":
                checks=profile(r)
                save("summary.json",dict(ops=checks,setup=setup))
                return
            rows=r.rows if mode=="measure" else r.rows[:10]
            measure(r,rows,arms,stages,f,samples)
            del r
    stats={}
    for key,events in samples.items():
        values=[r["ms"] for r in events]
        stats[key]=dict(**stat(values),peak_mib=max(r["peak_mib"] for r in events),
                        max_error=max(r["error"] for r in events),second=sum(r["second"] for r in events))
        print(key,round(np.mean(values),2),round(np.percentile(values,95),2))
        assert len(events)==(1012 if mode=="measure" else 10)
    save("summary.json",dict(arms=stats,mode=mode,setup=setup))


if __name__=="__main__":
    main()
