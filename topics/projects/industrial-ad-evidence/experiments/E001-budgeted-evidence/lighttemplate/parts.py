"""D60f1. Oracle ceiling for a fixed, complete-block output geometry."""
import csv
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save,sha
from crossdata.records import LOCK,V03,samples
from lighttemplate.axes import P,H,W
from lighttemplate.shape_score import K
from scorecard import parents,read,table,metric,dump_metrics
from shiftlight.score import load
from vten.maskaudit import masks

def layouts():
    for x in (66,33,11,6,3):
        yield "square",x,x
    for h,w in ((33,132),(9,121),(1,121),(3,12),(1,9),(3,44),(11,88)):
        yield "wide",h,w
        yield "tall",w,h

def optimum(gt,h,w,dy,dx):
    n=K//(h*w)
    assert n*h*w==K
    rows=(H-dy)//h
    cols=(W-dx)//w
    assert n<=rows*cols
    y,x=np.divmod(gt,W)
    yy=(y-dy)//h
    xx=(x-dx)//w
    valid=(yy>=0)&(xx>=0)&(yy<rows)&(xx<cols)
    ids=yy[valid]*cols+xx[valid]
    keys,counts=np.unique(ids,return_counts=True)
    assert counts.sum()==valid.sum()
    cap=counts[np.argsort(-counts,kind="stable")[:n]].sum()
    assert cap==np.partition(np.pad(counts,(0,n)), -n)[-n:].sum() and cap<=min(K,len(gt))
    selected=keys[np.argsort(-counts,kind="stable")[:n]]
    # Empty blocks can fill unused quota. Count selected pixels independently.
    assert np.isin(ids,selected).sum()==cap
    return int(cap),int(valid.sum())

def group(rr,agg,mean_phase):
    by=defaultdict(lambda:defaultdict(list))
    for r in rr:
        key=tuple(r[x] for x in agg)
        by[key][r["scene"]].append(r)
    ans=[]
    for key,rows in by.items():
        assert len(rows)==8
        result=dict(zip(agg,key,strict=True),n=8)
        for field in ("cover","accessible","joint_cover","possible","alarm","possible_alarm",
                      "excluded_possible","excluded_alarm","excluded_joint","possible_miss"):
            m=sum(np.mean([v[field] for v in scene]) for scene in rows.values())
            result[field]=m/8 if field in ("cover","accessible","joint_cover") else m
        if mean_phase:
            result["phase_count"]=len(set((z["dy"],z["dx"]) for z in next(iter(rows.values()))))
        ans.append(result)
    return ans

def main():
    v03,geo,src=parents()[:3]
    assert v03==V03 and read(src)["scope"]=="sheet" and read(src)["manifest"]==read(geo)["manifest"]==LOCK
    d=load(geo,P);_,rows=samples(P)
    assert int(d["k"])==K and (int(d["height"]),int(d["width"]))==(H,W)
    with parent_file(src,"witness.csv").open() as f:
        truth=defaultdict(dict)
        for r in csv.DictReader(f):
            truth[int(r["scene"]),r["light"]][r["grid"],r["arm"]]=r
    records=[];events=[];cache={}
    for j,take in enumerate(d["take"]):
        if not d["tiny"][take[0]]:
            continue
        for i in take:
            expired()
            gt=masks(rows[16+i])
            digest=sha(gt.astype("<i8").tobytes())
            current=d["lights"][i]
            condition="regular" if current=="regular" else "shifted"
            anchors=truth[j,current]
            assert len(anchors)==8 and all(r["mask"]==digest for r in anchors.values())
            meta=dict(scene=j,condition=condition,light=current,size=len(gt))
            for (grid,arm),r in anchors.items():
                assert int(r["classification"]) in (0,1)
                events.append(dict(**meta,grid=grid,arm=arm,alarm=int(r["alarm"]),excluded=1-int(r["classification"])))
            for style,h,w in layouts():
                for dy in sorted({0,h//2}):
                    for dx in sorted({0,w//2}):
                        ident=(digest,h,w,dy,dx)
                        if ident not in cache:
                            cache[ident]=optimum(gt,h,w,dy,dx)
                        count,retained=cache[ident]
                        if style=="square" and dy==dx==0:
                            assert retained==len(gt)
                        if h*w in (132,968) and dy==dx==0:
                            assert retained==len(gt)
                        possible=int(count*2>=len(gt))
                        for (grid,arm),r in anchors.items():
                            u=1-int(r["classification"])
                            a=int(r["alarm"])
                            records.append(dict(**meta,style=style,h=h,w=w,b=K//(h*w),dy=dy,dx=dx,
                                 grid=grid,arm=arm,cover=count/len(gt),accessible=retained/len(gt),
                                 joint_cover=a*count/len(gt),possible=possible,alarm=a,possible_alarm=a*possible,
                                 excluded_possible=u*possible,excluded_alarm=u*a,excluded_joint=u*a*possible,
                                 possible_miss=possible*(1-a)))
    keys=("condition","grid","arm","style","h","w","b")
    phase=group(records,keys+("dy","dx"),False)
    fixed=[r for r in phase if r["dy"]==r["dx"]==0]
    mixed=group(records,keys,True)
    primary=[r for r in fixed if r["style"]=="square" and (r["grid"],r["arm"]) in
              (("square","b11"),("native","live98"),("native","live392"))]
    for name,z in dict(blocks=fixed,phase_mean=mixed,offsets=phase,block_frames=records,
                       alarms=events,primary=primary).items():
        table(name+".csv",z)
    dump_metrics([metric("DINO60f","AD2-dev",r["grid"]+"."+r["arm"]+"."+str(r["b"])+"."+r["condition"],
        "possible_excluded_joint",r["excluded_joint"],"count","primary.csv") for r in primary])
    save("summary.json",dict(source=src,manifest=LOCK,geo=geo,scenes=8,frames=48,geometry=len(cache),
         n=len(records),k=K,scope="Fixed complete blocks, no wrapping, exact oracle for each partition."))
if __name__=="__main__":
    main()
