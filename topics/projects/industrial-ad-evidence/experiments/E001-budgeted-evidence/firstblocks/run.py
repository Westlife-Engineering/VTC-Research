"""I04. Change one prefix at the first global block or before it."""
import json
import sys
from dataclasses import replace
import torch
import torch.nn.functional as F
import numpy as np
from accelerated.front import Layout
from accelerated.static import Capture
from common import OUT,expired,save,sha
from contrast.score import P,NAMES,load
from contrast.standalone import VisualOnly
from evidence.verify import groups
from interpolate.splice_score import inputs
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank

SIDE=392
DEPTHS=(16,20,23)
MODELS=("3B","7B")
SEAMS=(0,4,7,8)
ARMS=("3","7")+tuple(f"{a}.{k}" for k in SEAMS for a in "37")


class Engine:
    arms=ARMS

    def __init__(self,source):
        self.towers={t[0]:Layout(VisualOnly(source,t),SIDE) for t in MODELS}
        x,y=self.towers.values()
        assert torch.equal(x.table,y.table) and torch.equal(x.order,y.order)
        assert all(torch.equal(a,b) for a,b in zip((*x.meta[0],*x.meta[1:]),(*y.meta[0],*y.meta[1:]),strict=True))
        for lo in [x,y]:
            assert tuple(lo.e.vi.fullatt_block_indexes)==(7,15,23,31)
        y.rgb=x.rgb
        self.layout=x
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        self.graph=Capture(self.forward,stream)

    def forward(self):
        output={}
        for first,last in ("37","73"):
            lo,hi=self.towers[first],self.towers[last]
            a=lo.state()
            for k in SEAMS:
                s=replace(lo.advance(a,k))
                for depth in DEPTHS:
                    output[f"{first}.{k}",depth]=hi.advance(s,depth).raster()
            for depth in DEPTHS:
                output[first,depth]=lo.advance(a,depth).raster()
        return torch.stack([output[k,d] for k in self.arms for d in DEPTHS])

    def image(self,r):
        self.layout.send(self.layout.resize(load_rgb(r)))
        return self.graph()


def controls(i03,p,rows,h):
    cfg=read(i03,"design.json")
    pairs={}
    for t in MODELS:
        m=load(cfg["endpoints"]["392"][t])
        assert m[:5]==(p,SIDE,t,rows,h)
        for d in DEPTHS:
            pairs[t[0],d]=m[6][:,NAMES.index(f"b{d}")]
    for product,a,b,_,point,d,z,_ in inputs(i03,SIDE):
        assert product==p and a==rows and b==h
        if point==8 and d in DEPTHS:
            for u,v in ("37","73"):
                pairs[f"{u}.8",d]=z[u+v]
    assert len(pairs)==10
    return pairs


def baselines(i03):
    cfg=read(i03,"design.json")
    return read(read(cfg["mid"],"design.json")["i01"])["source"]


def evaluate(engine,p,target,rows,h,ref):
    nkeys=len(engine.arms)*len(DEPTHS)
    refs=torch.stack([engine.image(q).clone() for q in ref])
    banks=[BlockBank(F.normalize(t.float(),dim=-1),7) for t in refs.unbind(1)]
    del refs
    assert len(banks)==nkeys
    records=[];maps=[]
    for i,r in enumerate(rows+h):
        expired()
        z=engine.image(r)
        y=torch.stack([b(v) for b,v in zip(banks,z.unbind(),strict=True)])
        y=y.view(len(engine.arms),len(DEPTHS),196).cpu().numpy()
        assert np.isfinite(y).all()
        for (k,d),prior in target.items():
            t=y[engine.arms.index(k),DEPTHS.index(d)]
            assert np.array_equal(t,prior[i]),(p,i,k,d,np.max(abs(t-prior[i])))
        maps.append(y)
        records.append(dict(id=r["id"],product=p,role=r["role"],sha=sha(y.tobytes())))
        if i%40==0:
            print(p,i,len(rows+h),torch.cuda.max_memory_allocated()/2**20)
    np.save(OUT/f"{p}.npy",np.stack(maps),allow_pickle=False)
    with (OUT/f"{p}.jsonl").open("x") as f:
        for v in records:
            f.write(json.dumps(v)+"\n")
    return dict(ref=[v["id"] for v in ref],n=len(records),checked=len(records)*len(target))


@torch.inference_mode()
def main():
    products=sys.argv[1:]
    assert len(set(products))==len(products) and set(products)<=set(P)
    s,*runs=parents()
    idx=read(s)["index"]
    assert [idx[p] for p in products]==runs
    source=baselines(runs[0])
    engine=Engine(source)
    details={}
    for p,run in zip(products,runs,strict=True):
        expired()
        rows,h,g,ref=groups(p)
        assert baselines(run)==source
        controls_=controls(run,p,rows,h)
        details[p]=evaluate(engine,p,controls_,rows,h,ref)
    save("summary.json",dict(i03=s,source=source,arms=engine.arms,side=SIDE,depths=DEPTHS,
                             products=products,details=details,n=sum(v["n"] for v in details.values()),
                             max_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
