"""D60f2b. Read fixed predictions, apply all original alarm sets without retuning."""
import csv
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save,sha
from crossdata.records import LOCK,V03,samples
from lighttemplate.axes import P,H,W
from lighttemplate.choose import LAY,N,grid
from lighttemplate.shape_score import K
from scorecard import parents,read,table,metric,dump_metrics
from shiftlight.score import load
from vten.maskaudit import masks

def positions(key,indices):
    def pixels(h,w,idx):
        assert np.all((idx>=0)&(idx<(H//h)*(W//w)))
        y,x=np.divmod(idx,W//w)
        offsets=np.arange(h)[:,None]*W+np.arange(w)
        return ((y*h*W+x*w)[:,None]+offsets.reshape(1,-1)).ravel()
    if key=="both":
        assert (indices<N).sum()==(indices>=N).sum()==33
        pos=np.r_[pixels(44,3,indices[indices<N]),pixels(3,44,indices[indices>=N]-N)]
    else:
        pos=pixels(*LAY[grid(key)],indices)
    assert pos.size==np.unique(pos).size==K
    return pos

def main():
    v03,f2a,f1,e1,geo=parents()[:5]
    assert v03==V03 and read(f2a)["f1"]==f1 and read(f1)["source"]==e1 and read(f2a)["geo"]==geo
    assert all(read(q)["manifest"]==LOCK for q in (f2a,f1,e1,geo))
    d=load(geo,P)
    rows=samples(P)[1][16:]
    assert [r["id"] for r in rows]==read(f2a)["ids"]
    with parent_file(e1,"witness.csv").open() as f:
        refs=defaultdict(dict)
        for r in csv.DictReader(f):
            refs[int(r["scene"]),r["light"]][r["grid"],r["arm"]]=r
    caps={}
    with parent_file(f1,"block_frames.csv").open() as f:
        for r in csv.DictReader(f):
            if r["dy"]==r["dx"]=="0" and r["grid"]=="native" and r["arm"]=="live98":
                caps[int(r["scene"]),r["light"],int(r["h"]),int(r["w"])]=float(r["cover"])
    with np.load(parent_file(f2a,"choices.npz")) as z:
        data={k:z[k] for k in z.files}
    assert len(data)==read(f2a)["choices"]
    mask=np.zeros(H*W,bool)
    frames=[]
    channels=defaultdict(list)
    for j,take in enumerate(d["take"]):
        if not d["tiny"][take[0]]:
            continue
        for i in take:
            expired()
            light=d["lights"][i]
            anchors=refs[j,light]
            gt=masks(rows[i])
            assert len(anchors)==8 and all(q["mask"]==sha(gt.astype("<i8").tobytes()) for q in anchors.values())
            mask[gt]=True
            totals={}
            for key,z in data.items():
                mode,layout=key.split(".")[:2]
                pos=positions(layout,z[i])
                m=int(mask[pos].sum())
                if layout!="both":
                    assert m/len(gt)<=caps[(j,light,*LAY[grid(layout)])]+1e-12
                totals[key]=m
            mask[gt]=False
            for (view,arm),ref in anchors.items():
                alarm=int(ref["alarm"])
                candidates={k:v for k,v in totals.items() if len(k.split("."))==2}
                for k,v in totals.items():
                    if k.endswith("."+view+"."+arm):
                        candidates[".".join(k.split(".")[:2])]=v
                candidates["vh"]=int(ref["vh"])
                assert len(candidates)==23
                cond="regular" if light=="regular" else "shifted"
                for method,num in candidates.items():
                    v=num/len(gt)
                    ok=int(v>=.5)
                    base=int(ref["vh"])/len(gt)
                    change=dict(cover=v,joint=v*alarm,alarm=alarm,hits=int(v>0),half=ok,
                         alert_hit=alarm*int(v>0),alert_half=alarm*ok,
                         gain=alarm*int(v>=.5 and base<.5),loss=alarm*int(v<.5 and base>=.5),
                         delta=alarm*(v-base),random=K/(H*W),random_joint=alarm*K/(H*W))
                    frames.append(dict(scene=j,grid=view,arm=arm,condition=cond,light=light,method=method,**change))
                    channels[j,view,arm,cond,method].append(change)
    mean=[];by=defaultdict(list)
    for (j,view,arm,cond,method),vals in channels.items():
        assert len(vals)==(1 if cond=="regular" else 5)
        avg={k:np.mean([x[k] for x in vals]) for k in vals[0]}
        mean.append(dict(scene=j,grid=view,arm=arm,condition=cond,method=method,**avg))
        by[view,arm,cond,method].append(avg)
    records=[]
    for (view,arm,cond,method),values in by.items():
        assert len(values)==8
        row=dict(grid=view,arm=arm,condition=cond,method=method,n=8)
        for k in values[0]:
            f=np.mean if k in ("cover","joint","delta","random","random_joint") else np.sum
            row[k]=f([z[k] for z in values])
        records.append(row)
    primary=[r for r in records if r["grid"]=="native" and r["arm"]=="live98"]
    assert len(primary)==46
    for key,val in dict(placement=records,placement98=primary,placement_scene=mean,placement_frame=frames).items():
        table(key+".csv",val)
    dump_metrics([metric("DINO60f2","AD2-sheet-metal-98",r["method"]+"."+r["condition"],
        "joint_half",r["alert_half"],"count","placement98.csv") for r in primary])
    save("summary.json",dict(manifest=LOCK,f2a=f2a,source=e1,f1=f1,geo=geo,n=8,frames=48,
        measured=len(frames),k=K,random="Expected coverage, not a half-coverage rate, for any complete partition."))
if __name__=="__main__":
    main()
