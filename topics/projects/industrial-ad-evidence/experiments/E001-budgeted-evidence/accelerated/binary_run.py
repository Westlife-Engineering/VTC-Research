"""T4i. A single 7B tower, multiple real policies, all binary at the same interface."""
import csv
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.bench import stamp,timed
from accelerated.binary import ARMS,DEPTHS,OnlineBinary,SEED,key,random_mask
from accelerated.front import Layout
from accelerated.static import Runtime,lookup
from accelerated.stripes import Stripes
from accelerated.verify import PRODUCT_ORDER,dev
from common import OUT,expired,parent_file,product_rows,save
from contrast.standalone import VisualOnly
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
from timing import observe


def fit(layout,pool,train,depths=DEPTHS):
    assert len(pool)==8 and len(train)==16
    refs={key(d):[] for d in depths}
    for image in pool:
        state=layout.begin(image)
        for d in depths:
            z=layout.advance(state,d).raster()
            refs[key(d)].append(F.normalize(z.float(),dim=-1))
    banks={k:BlockBank(torch.stack(zz),7) for k,zz in refs.items()}
    del refs
    raw={k:[] for k in banks}
    for image in train:
        state=layout.begin(image)
        for d in depths:
            h=layout.advance(state,d).raster()
            _,cells=lookup(banks[key(d)],h)
            raw[key(d)].append(float(cells.topk(2).values.double().mean()))
    norm={}; z={}; cut={}
    for k,v in raw.items():
        a=np.asarray(v,dtype=np.float64)
        mu,sd=float(a.mean()),float(a.std())
        assert sd>1.e-8
        z[k]=[(x-mu)/sd for x in v]
        norm[k]=mu,sd
        cut[k]=max(z[k])
    for name,arm in ARMS.items():
        values=[arm.value(vals,cut[key(arm.levels[0])]) for vals in
                zip(*(z[key(d)] for d in arm.levels),strict=True)]
        cut[name]=max(values)
    return Runtime({("7B",392):layout},banks,norm,cut),dict(norm=norm,z=z,cut=cut,raw=raw)


def allocation(source,p,n):
    with parent_file(source,"product.csv").open() as stream:
        count={(r["plan"],r["arm"]):int(r["calls"]) for r in csv.DictReader(stream) if r["product"]==p}
    preset={}
    for label,arm in ARMS.items():
        if arm.kind=="shuffle":
            plan="+".join(key(d) for d in arm.levels)
            preset[label]=random_mask(p,n,count[plan,label.split(".")[1]])
    return preset


def run(p,layout,pool,u21,out):
    rows=dev(p)
    ref=product_rows(p,"extra",roles=("extra",))["extra"]
    train=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    assert len({q["group"] for q in ref+train+rows})==24+len(rows)
    assert all(not q["label"] and q["official_pool"]=="train" for q in ref+train)
    inputs=[load_rgb(r) for r in ref+train]
    (detector,params),build=timed(lambda:fit(layout,inputs[:8],inputs[8:]))
    online=OnlineBinary(detector,pool)
    images=[load_rgb(r) for r in rows]
    # Retrospective control only. Fixed positions are looked up identically in both passes.
    masks=allocation(u21,p,len(rows))
    save(p+".json",dict(ref=[r["id"] for r in ref],train=[r["id"] for r in train],
                        ids=[r["id"] for r in rows],masks=masks,setup=build,fit=params))
    schedule=list(ARMS)
    observed={}
    total=0
    for phase in ("warm","forward","reverse"):
        pos=list(range(len(rows)))
        if phase=="warm":
            pos=pos[:10]
        if phase=="reverse":
            schedule.reverse()
            pos.reverse()
        for name in schedule:
            arm=ARMS[name]
            expired()
            for j in pos:
                img=images[j]
                forced=masks[name][j] if arm.kind=="shuffle" else None
                torch.cuda.reset_peak_memory_stats()
                started=stamp()
                cpu=time.process_time_ns()
                result=online.score(img,arm,forced)
                wall=(stamp()-started)*1.e-6
                cpu_ms=(time.process_time_ns()-cpu)*1.e-6
                decision,second,z=result
                assert observed.setdefault((name,j),result)==result
                if arm.kind=="need":
                    assert observed[name.replace(".need",".all"),j][0]==decision
                t=detector.cut[name]
                record=dict(phase=phase,product=p,id=rows[j]["id"],index=j,label=name,alert=decision,second=second,
                            z=z,threshold=t,ms=wall,cpu_ms=cpu_ms,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                            reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                if arm.r:
                    record.update(lower=z[0]-arm.r,upper=z[0]+arm.r)
                print(json.dumps(record,allow_nan=False),file=out)
                total+=1
            out.flush()
        print(p,phase,len(pos),len(schedule),flush=True)
    assert len(observed)==len(rows)*len(schedule)
    return total


@torch.inference_mode()
def main():
    ctrl,u21,*prior=parents()
    assert len(ARMS)==22
    total=0
    with observe(),(OUT/"latency.jsonl").open("x") as out:
        e,model=timed(lambda:VisualOnly(read(ctrl)["source"],"7B"))
        layout,meta=timed(lambda:Layout(e,392))
        pool=Stripes(4)
        try:
            pool(load_rgb(product_rows(PRODUCT_ORDER[0],"extra",roles=("extra",))["extra"][0]),392)
            for p in PRODUCT_ORDER:
                total+=run(p,layout,pool,u21,out)
        finally:
            pool.close()
    assert total==1072*len(ARMS)
    save("summary.json",dict(ctrl=ctrl,u21=u21,layout=meta,model=model,products=PRODUCT_ORDER,
                             total=total,workers=4,seed=SEED,batch=1,schedule=list(ARMS),warm=10))


if __name__=="__main__":
    main()
