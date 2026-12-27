"""T4p. Paired full-service timing of original and exact rectangular tiled retrieval."""
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

from common import OUT,expired,product_rows,save
from contrast.runtime import spec
from contrast.standalone import VisualOnly
from retrieval.tiles import Tile
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
from timing import observe

from accelerated.bench import stamp,timed
from accelerated.binary import key
from accelerated.front import Layout
from accelerated.sequence import ARMS,Policy,Staged
from accelerated.static import Runtime,Output
from accelerated.stripes import Stripes
from accelerated.verify import PRODUCT_ORDER,dev

DEPTHS=(8,12,14,16,20,23)
MATCH=("tri12.need","clip12_100.need","full12_20","four_wide.need","quad.need","b14","b12_14","b16","b12_16")
POLICIES={k:ARMS[k] for k in MATCH}
POLICIES.update(b8_14=Policy("b8_14",(8,14)),b8_12_14=Policy("b8_12_14",(8,12,14)))
MODES=("block","tile")


def schedule(p):
    order=MODES if PRODUCT_ORDER.index(p)%2==0 else MODES[::-1]
    return [(k,mode) for k in POLICIES for mode in order]


class Tiled(Runtime):
    def compute(self,k,base=None,x=None):
        model,side,depth=spec(k)
        layout=self.layouts[model,side]
        state=layout.state() if base is None else layout.resume(x,spec(base)[2])
        layout.advance(state,depth)
        cells=self.banks[k](state.raster())
        return Output(state.x,None,cells,cells.topk(2).values.double().mean())


def score_cuts(z):
    return {a.label:max(a.combine(v) for v in zip(*(z[key(d)] for d in a.levels),strict=True))
            for a in POLICIES.values()}


def fit(layout,refs,train):
    assert len(refs)==8 and len(train)==16
    features={key(d):[] for d in DEPTHS}
    for rgb in refs:
        st=layout.begin(rgb)
        for d in DEPTHS:
            x=layout.advance(st,d).raster()
            features[key(d)].append(F.normalize(x.float(),dim=-1))
    features={k:torch.stack(v) for k,v in features.items()}
    banks={"block":{k:BlockBank(v,7) for k,v in features.items()},
           "tile":{k:Tile(v,2,7) for k,v in features.items()}}
    del features
    raw={k:[] for k in banks["block"]}
    for rgb in train:
        st=layout.begin(rgb)
        for d in DEPTHS:
            k=key(d)
            x=layout.advance(st,d).raster()
            left,right=(banks[m][k](x) for m in MODES)
            assert torch.equal(left,right)
            raw[k].append(float(left.topk(2).values.double().mean()))
    norm={}; z={}
    for k,v in raw.items():
        a=np.asarray(v)
        mu,sd=float(a.mean()),float(a.std())
        assert sd>1.e-8
        norm[k]=mu,sd
        z[k]=[(x-mu)/sd for x in v]
    cut=score_cuts(z)
    size={m:{k:q.size_bytes for k,q in bank.items()} for m,bank in banks.items()}
    engines={m:Tiled({("7B",392):layout},banks[m],norm,cut) for m in MODES}
    return engines,dict(raw=raw,norm=norm,z=z,cut=cut,bank_bytes=size)


def run(p,layout,pool,out):
    rows=dev(p)
    ref=product_rows(p,"extra",roles=("extra",))["extra"]
    tr=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    assert len({r["group"] for r in ref+tr+rows})==24+len(rows)
    assert all(r["official_pool"]=="train" and not r["label"] for r in ref+tr)
    images=[load_rgb(r) for r in ref+tr]
    (banks,settings),build=timed(lambda:fit(layout,images[:8],images[8:]))
    online={k:Staged(model,pool) for k,model in banks.items()}
    images=[load_rgb(r) for r in rows]
    plan=schedule(p)
    save(p+".json",dict(ref=[r["id"] for r in ref],train=[r["id"] for r in tr],ids=[r["id"] for r in rows],
                        setup=build,fit=settings,plan=plan))
    seen={}
    count=0
    for phase in ("warm","forward","reverse"):
        pos=list(range(len(rows)))
        if phase=="warm":
            pos=pos[:10]
        if phase=="reverse":
            plan.reverse()
            pos.reverse()
        for name,method in plan:
            score=online[method].score
            arm=POLICIES[name]
            expired()
            for j in pos:
                img=images[j]
                torch.cuda.reset_peak_memory_stats()
                t=stamp()
                c=time.process_time_ns()
                result=score(img,arm)
                ms=(stamp()-t)*1.e-6
                cpu=(time.process_time_ns()-c)*1.e-6
                alert,depth,z,raw=result
                assert result==seen.setdefault((name,j),result),(name,p,j,method)
                record=dict(phase=phase,product=p,id=rows[j]["id"],index=j,label=name,mode=method,alert=alert,
                            depth=depth,z=z,raw=raw,ms=ms,cpu_ms=cpu,threshold=settings["cut"][name],
                            peak_mib=torch.cuda.max_memory_allocated()/2**20,
                            reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                print(json.dumps(record,allow_nan=False),file=out)
                count+=1
            out.flush()
        print(p,phase,len(pos),len(plan),flush=True)
    assert len(seen)==len(rows)*len(POLICIES)
    return count


@torch.inference_mode()
def main():
    ctrl,p24,*prior=parents()
    with observe(),(OUT/"latency.jsonl").open("x") as out:
        e,model=timed(lambda:VisualOnly(read(ctrl)["source"],"7B"))
        layout,meta=timed(lambda:Layout(e,392))
        pool=Stripes(4)
        try:
            pool(load_rgb(product_rows(PRODUCT_ORDER[0],"extra",roles=("extra",))["extra"][0]),392)
            total=sum(run(p,layout,pool,out) for p in PRODUCT_ORDER)
        finally:
            pool.close()
    assert total==1072*22
    save("summary.json",dict(ctrl=ctrl,p24=p24,layout=meta,model=model,products=PRODUCT_ORDER,total=total,
                             workers=4,batch=1,arms=list(POLICIES),warm=10))


if __name__=="__main__":
    main()
