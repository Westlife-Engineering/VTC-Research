"""R28 light diagnostics conditional on high routing. The complete A decision stays in S28."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import sys
import numpy as np
from control import get,put
from study import path_for,select_paths,check_stop
from map_store import Evidence,expand
from paired import label
from runio import rows,product
from tables import output
from verify_run import readlines
from disputed import STATIC,PARENT,ARMS,distance

ARMS_ALL=[STATIC,PARENT,*ARMS]
NN,NF,FN,FF,TOP,BLIND=ARMS
PAIRS=[(NN,FF),(NF,FN),(NN,FN),(NF,FF),(NN,NF),(FN,FF),(NN,TOP),(NN,BLIND),(FF,TOP),(FF,BLIND)]


def intervene(x,y,truth,cut,base,mask):
    xs,ys=set(x["selected"]),set(y["selected"])
    good=x["score"]>cut
    fixed=x["score"]>base
    prev=y["score"]>base
    return dict(images=1,changed=int(xs!=ys),replaced=len(xs-ys),hit_changed=int(bool((xs^ys)&mask)),
                rescued=int(prev!=good and good==truth),lost=int(prev!=good and prev==truth),
                fixed_rescued=int(prev!=fixed and fixed==truth),fixed_lost=int(prev!=fixed and prev==truth),
                same_hit_rescued=int(not (xs^ys)&mask and prev!=good and good==truth),
                same_hit_lost=int(not (xs^ys)&mask and prev!=good and prev==truth))


def main(file):
    state=get(file);cfg=state["config"]
    assert cfg["pred"]==["R28","G18"] and cfg["samples"]==["A","calibration"]
    data={r["id"]:r for r in rows(cfg["samples"])}
    obs=defaultdict(dict)
    for path in select_paths(cfg["pred"]):
        for x in readlines(path):
            a=x["arm"]
            if a in ARMS_ALL and x["branch"]=="H":
                assert a not in obs[x["id"]]
                obs[x["id"]][a]=x
    assert len(obs)==get(path_for("D28p","out/summary.json"))["high"]
    details=get(path_for("S28","out/details.json"))
    cuts={(product(r),a):r["thresholds"][a]["point"] for r in details["products"] for a in ARMS_ALL}
    total=defaultdict(Counter);local=defaultdict(Counter);geom=defaultdict(list)
    with Evidence("Q09") as evidence:
        for i,(sid,block) in enumerate(obs.items()):
            if i%100==0:check_stop()
            assert set(block)==set(ARMS_ALL)
            q=data[sid]
            ds=q["dataset"];key=product(q)
            size=label(q) if q["role"]=="A" else "calibration"
            truth=bool(q["label"]);mask=set(q["target"][0]) if truth else set()
            seed=block[STATIC]["order"][0]
            origin=("hit" if seed in mask else "miss") if truth else "normal"
            score=expand(evidence.read(q,full=True)["maxima"])[0]
            d=distance(seed)
            fixed=set(block[STATIC]["selected"])&set(block[PARENT]["selected"])
            varied=192-len(fixed)
            for arm,row in block.items():
                kept=set(row["selected"])
                assert fixed<=kept and seed in fixed
                ids=sorted(kept-fixed)
                if ids:
                    geom[ds,size,arm].append((varied,float(d[ids].mean()),
                        float(score[ids].mean(dtype=np.float64)),*np.quantile(score[ids],[.1,.5,.9]),
                        len(set(ids)&mask)))
            for a,b in PAIRS:
                counts=intervene(block[a],block[b],truth,cuts[key,a],cuts[key,b],mask)
                total[ds,size,a,b,origin].update(counts)
                local[ds,q["product"],size,a,b,origin].update(counts)
    audit=0
    with path_for("D28h","out/branches.csv").open() as stream:
        for r in csv.DictReader(stream):
            a,b=r["candidate"],r["reference"]
            if r["branch"]!="H" or (a,b) not in PAIRS:continue
            c=Counter()
            for origin in ("normal","hit","miss"):
                c.update(total.get((r["dataset"],r["size"],a,b,origin),{}))
            for k in ("images","rescued","lost","fixed_rescued","fixed_lost"):
                assert c[k]==int(r[k])
            assert c["changed"]==int(r["set_change"]) and c["hit_changed"]==int(r["mask_change"])
            audit+=1
    assert audit==len(PAIRS)*2*4
    folder=file.parent/"out";folder.mkdir()
    keys=("mean_m","mean_squared_distance","mean_A","mean_q10","mean_q50","mean_q90","mean_hit")
    output(folder,"geometry",(dict(dataset=d,size=s,arm=a,images=len(v),**dict(zip(keys,np.mean(v,axis=0),strict=True)))
                               for (d,s,a),v in sorted(geom.items())))
    output(folder,"peak",(dict(dataset=d,size=s,arm=a,reference=b,seed=c,**r)
                          for (d,s,a,b,c),r in sorted(total.items())))
    output(folder,"products",(dict(dataset=d,product=p,size=s,arm=a,reference=b,seed=c,**r)
                              for (d,p,s,a,b,c),r in sorted(local.items())))
    put(folder/"summary.json",dict(high=len(obs),checks=audit,pairs=PAIRS,receipts=state["receipts"]))


if __name__=="__main__":main(Path(sys.argv[1]))
