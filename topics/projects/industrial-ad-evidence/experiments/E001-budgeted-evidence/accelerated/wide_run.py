"""T5b/c. Measure a single request with the selected spatial budget and binary rule."""
import argparse
import csv
import json
import time
import torch

from common import OUT,expired,parent_file,product_rows,save
from contrast.standalone import VisualOnly
from roles.data import load_rgb
from scorecard import parents,read
from timing import observe
from accelerated.bench import timed,stamp
from accelerated.binary import SEED
from accelerated.retile import StripedLayout
from accelerated.sequence import shuffle
from accelerated.stripes import Stripes
from accelerated.verify import PRODUCT_ORDER,dev
from accelerated.wide import policies,install,calibrate,Detector,WIDTHS


def design(cohort):
    spec=policies()
    if cohort=="b":
        return {w:spec for w in WIDTHS}
    assert cohort=="c"
    extra=policies(controls=())
    names=("b14","b16","b23","b12_20","tri12.need","clip12_100.need","four_wide.need")
    return {**{w:spec for w in ("fixed512","mean512","mean256")},"full":{k:extra[k] for k in names}}


def schedule(p,models):
    keys=list(models)
    shift=PRODUCT_ORDER.index(p)%len(keys)
    order=keys[shift:]+keys[:shift]
    return [(w,k) for k in dict.fromkeys(k for x in models.values() for k in x) for w in order if k in models[w]]


def allocation(source,p,n,models):
    with parent_file(source,"product.csv").open() as stream:
        lookup={(r["policy"],r["arm"]):r for r in csv.DictReader(stream) if r["product"]==p}
    preset={w:{} for w in models}
    for w,items in models.items():
        for name,arm in items.items():
            if arm.kind!="shuffle":
                continue
            rec=lookup[w,name.split(".")[0]]
            hist=[d for d in arm.levels for _ in range(int(rec[f"stop{d}"]))]
            assert len(hist)==n
            preset[w][name]=shuffle(p,hist)
    return preset


def run(p,layout,u30,models,out):
    rows=dev(p)
    ref=product_rows(p,"extra",roles=("extra",))["extra"]
    fit=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    assert len({r["group"] for r in ref+fit+rows})==24+len(rows)
    assert all(r["official_pool"]=="train" and not r["label"] for r in ref+fit)
    normals=[load_rgb(q) for q in ref+fit]
    service,build=timed(lambda:install(layout,normals[:8]))
    settings={}
    setup={}
    online={}
    for w,items in models.items():
        cfg,setup[w]=timed(lambda:calibrate(service,w,normals[8:],items))
        settings[w]=cfg
        online[w]=Detector(service,w,cfg)
    plan=schedule(p,models)
    masks=allocation(u30,p,len(rows),models)
    images=[load_rgb(q) for q in rows]
    save(p+".json",dict(ref=[r["id"] for r in ref],train=[r["id"] for r in fit],ids=[r["id"] for r in rows],
                        build=build,setup=setup,fit=settings,plan=plan,forced=masks,kv_bytes=service.kv_bytes,
                        bank_bytes={d:b.size_bytes for d,b in service.model.banks.items()}))
    count=0
    seen={}
    for phase in ("warm","forward","reverse"):
        pos=list(range(len(rows)))
        if phase=="warm":
            pos=pos[:10]
        if phase=="reverse":
            plan.reverse()
            pos.reverse()
        for w,name in plan:
            score=online[w].score
            arm=models[w][name]
            expired()
            for j in pos:
                img=images[j]
                forced=masks[w][name][j] if arm.kind=="shuffle" else None
                torch.cuda.reset_peak_memory_stats()
                t=stamp()
                c=time.process_time_ns()
                result=score(img,arm,forced)
                ms=(stamp()-t)*1.e-6
                cpu=(time.process_time_ns()-c)*1.e-6
                alert,depth,z,raw=result
                assert seen.setdefault((w,name,j),result)==result
                if forced is not None:
                    assert depth==forced
                partner=name.replace(".need",".all")
                if arm.kind=="need" and partner in models[w]:
                    assert seen[w,partner,j][0]==alert
                record=dict(phase=phase,product=p,id=rows[j]["id"],index=j,label=name,width=w,alert=alert,
                            depth=depth,z=z,raw=raw,ms=ms,cpu_ms=cpu,threshold=settings[w]["cut"][name],
                            peak_mib=torch.cuda.max_memory_allocated()/2**20,
                            reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                print(json.dumps(record,allow_nan=False),file=out)
                count+=1
            out.flush()
        print(p,phase,len(pos),len(plan),flush=True)
    assert len(seen)==len(rows)*len(plan)
    return count


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("cohort",choices=("b","c"))
    ap.add_argument("products",nargs="+",choices=PRODUCT_ORDER)
    args=ap.parse_args()
    ctrl,u30,*prior=parents()
    models=design(args.cohort)
    assert len(set(args.products))==len(args.products)==3
    with observe(),(OUT/"latency.jsonl").open("x") as out:
        e,model=timed(lambda:VisualOnly(read(ctrl)["source"],"7B"))
        pool=Stripes(4)
        try:
            layout,meta=timed(lambda:StripedLayout(e,pool))
            pool(load_rgb(product_rows(PRODUCT_ORDER[0],"extra",roles=("extra",))["extra"][0]),392)
            total=sum(run(p,layout,u30,models,out) for p in args.products)
        finally:
            pool.close()
    assert total==(30+2*sum(len(dev(p)) for p in args.products))*sum(map(len,models.values()))
    save("summary.json",dict(ctrl=ctrl,u30=u30,layout=meta,model=model,products=args.products,total=total,
                             cohort=args.cohort,arms={w:list(v) for w,v in models.items()},workers=4,batch=1,
                             seed=SEED,warm=10))


if __name__=="__main__":
    main()
