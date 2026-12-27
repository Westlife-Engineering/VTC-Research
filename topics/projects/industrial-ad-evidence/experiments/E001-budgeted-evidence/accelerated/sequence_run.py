"""T4k timed staged binary policies. Prior scores are unavailable on the live path."""
import csv
import json
import time
import torch
from common import OUT,expired,parent_file,product_rows,save
from contrast.standalone import VisualOnly
from roles.data import load_rgb
from scorecard import parents,read
from timing import observe
from accelerated.bench import stamp,timed
from accelerated.binary import SEED
from accelerated.binary_run import fit
from accelerated.front import Layout
from accelerated.sequence import ARMS,DEPTHS,CONTROL,Staged,cuts,shuffle
from accelerated.stripes import Stripes
from accelerated.verify import PRODUCT_ORDER,dev


def allocation(source,p,n):
    with parent_file(source,"product.csv").open() as stream:
        hist={r["arm"]:r for r in csv.DictReader(stream) if r["model"]=="7B" and r["product"]==p}
    preset={}
    for k in CONTROL:
        arm=ARMS[k+".shuffle"]
        depths=[d for d in arm.levels for _ in range(int(hist[k][f"exit{d}"]))]
        assert len(depths)==n
        preset[arm.label]=shuffle(p,depths)
    return preset


def run(p,layout,pool,u22,out):
    rows=dev(p)
    ref=product_rows(p,"extra",roles=("extra",))["extra"]
    train=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    assert len({q["group"] for q in ref+train+rows})==24+len(rows)
    assert all(not q["label"] and q["official_pool"]=="train" for q in ref+train)
    normals=[load_rgb(r) for r in ref+train]
    (runtime,settings),build=timed(lambda:fit(layout,normals[:8],normals[8:],DEPTHS))
    runtime.cut=settings["cut"]=cuts(settings["z"])
    online=Staged(runtime,pool)
    images=[load_rgb(q) for q in rows]
    forced=allocation(u22,p,len(rows))
    save(p+".json",dict(ref=[r["id"] for r in ref],train=[r["id"] for r in train],ids=[r["id"] for r in rows],
                        forced=forced,setup=build,fit=settings))
    seen={}
    total=0
    for phase in ("warm","forward","reverse"):
        pos=list(range(len(rows)))
        schedule=list(ARMS)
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
                stop=forced[name][j] if name in forced else None
                torch.cuda.reset_peak_memory_stats()
                start=stamp()
                cpu=time.process_time_ns()
                result=online.score(img,arm,stop)
                wall=(stamp()-start)*1.e-6
                cpu_ms=(time.process_time_ns()-cpu)*1.e-6
                alert,depth,z,raw=result
                assert seen.setdefault((name,j),result)==result
                if arm.kind=="need":
                    assert seen[name.replace(".need",".all"),j][0]==alert
                if stop is not None:
                    assert stop==depth
                record=dict(phase=phase,product=p,id=rows[j]["id"],index=j,label=name,alert=alert,depth=depth,raw=raw,
                            z=z,threshold=runtime.cut[name],ms=wall,cpu_ms=cpu_ms,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                            reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                print(json.dumps(record,allow_nan=False),file=out)
                total+=1
            out.flush()
        print(p,phase,len(pos),len(schedule),flush=True)
    assert len(seen)==len(rows)*len(ARMS)
    return total


@torch.inference_mode()
def main():
    ctrl,u22,*prior=parents()
    assert len(ARMS)==28
    with observe(),(OUT/"latency.jsonl").open("x") as out:
        e,model=timed(lambda:VisualOnly(read(ctrl)["source"],"7B"))
        layout,meta=timed(lambda:Layout(e,392))
        pool=Stripes(4)
        try:
            pool(load_rgb(product_rows(PRODUCT_ORDER[0],"extra",roles=("extra",))["extra"][0]),392)
            total=sum(run(p,layout,pool,u22,out) for p in PRODUCT_ORDER)
        finally:
            pool.close()
    assert total==1072*len(ARMS)
    save("summary.json",dict(ctrl=ctrl,u22=u22,layout=meta,model=model,products=PRODUCT_ORDER,total=total,
                             workers=4,seed=SEED,batch=1,schedule=list(ARMS),warm=10))


if __name__=="__main__":
    main()
