"""D60d2. Separate within-image selection, between-image allocation and aspect."""
import csv
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save
from crossdata.records import LOCK,V03,samples
from lighttemplate.axes import P,SHAPES,H,W
from lighttemplate.shape_score import disks,K,SUB
from scorecard import parents,read,table,metric,dump_metrics
from shiftlight.plan import PLAN
from shiftlight.score import load,gates,lighting
from vten.maskaudit import masks

STATIC=("b12","live98","live392","locked98","locked392")
POLICY=("gate","regGate","hold_gate","hold_regGate","sameReverse","regBudget","cross")
FIELDS=("micro","fp","tp","hit","pure","half","alert_hit","cover","joint","reference_cover","center","center_half")

def quality(grid,rec,metric,d,truth):
    h,w=SHAPES[grid]
    tiny,y=d["tiny"],d["y"]
    out={};params=[]
    cache={};mask=np.zeros(H*W,bool)
    for arm in STATIC:
        key=arm+"."+metric+"."
        score=rec[key+"score"]
        fit=score[:16]
        flag=score[16:]>fit.max()
        params.append(dict(grid=grid,metric=metric,arm=arm,t=fit.max(),sd=fit.std(),mean=fit.mean(),
                           max_id=fit.argmax()))
        pix=np.zeros((len(y),3),int)
        for head in ("point","center"):
            for i,gt in truth.items():
                expired()
                pos=rec[key+head][i+16]
                tag=i,*pos
                if tag not in cache:
                    idx=disks(pos,h*SUB,w*SUB)
                    pair=[]
                    for m in (gt,truth[d["reg"][i]]):
                        mask[m]=True
                        pair.append(mask[idx].sum())
                        mask[m]=False
                    cache[tag]=pair
                if head=="point":
                    pix[i,:2]=cache[tag]
                else:
                    pix[i,2]=cache[tag][0]
        if metric==grid=="square":
            np.testing.assert_array_equal(pix[:,:2],d[arm+".pixels"][:,0])
            np.testing.assert_array_equal(score,d[arm+".score"])
        mass=np.maximum(d["size"],1)
        cover,reference=(pix[:,:2]/mass*tiny[:,None]).T
        center=pix[:,2]/mass[:,0]*tiny
        out[arm]=dict(micro=flag&tiny,fp=flag&~y,tp=flag&y,hit=cover>0,pure=cover>=.5,
             half=flag&(cover>=.5),alert_hit=flag&(cover>0),cover=cover,joint=flag*cover,
             reference_cover=reference,center=center,center_half=flag&(center>=.5))
    return out,params

def score(d,grid,metric,raw,plans):
    tiny,y=d["tiny"],d["y"]
    reg=d["reg"];rows=[];detail=[]
    decisions={}
    for arm in (*STATIC,*POLICY):
        if arm in STATIC:
            z=np.full(len(tiny),arm.endswith("392"))
            a=b=raw[arm]
            cost=np.full(len(tiny),PLAN[arm].depth_cost)
        else:
            locked=arm.startswith("hold_")
            z=plans[arm[5:] if locked else arm]
            kind="locked" if locked else "live"
            a,b=(raw[kind+str(k)] for k in (98,392))
            cost=np.where(z,PLAN["live392"].depth_cost,PLAN["live98"].depth_cost)
        v={q:np.where(z,b[q],a[q]) for q in FIELDS}
        decisions[arm]=v
        for name,ix in lighting(d):
            k=z[ix].sum()
            row=dict(grid=grid,metric=metric,arm=arm,light=name,selected=k,
                     selected_neg=(z[ix]&~y[ix]).sum(),selected_tiny=(z[ix]&tiny[ix]).sum(),
                     moved_up=(z[ix]&~z[reg[ix]]).sum(),moved_down=(~z[ix]&z[reg[ix]]).sum(),
                     tokens=cost[ix].sum())
            for q in FIELDS:
                delta=b[q][ix].astype(float)-a[q][ix]
                low=a[q][ix].sum()
                row[q]=v[q][ix].sum()
                row["random_"+q]=low+k*delta.mean()
                row["best_"+q]=low+np.sort(delta)[::-1][:k].sum()
                row["gain_"+q]=delta[z[ix]].clip(0,None).sum()
                row["loss_"+q]=-delta[z[ix]].clip(None,0).sum()
                assert np.isclose(row[q],low+delta[z[ix]].sum())
            rows.append(row)
    for j,take in enumerate(d["take"]):
        for cond,ix in (("regular",take[:1]),("shifted",take[1:])):
            item=dict(grid=grid,metric=metric,scene=j,condition=cond,tiny=int(tiny[ix[0]]),
                      label=int(y[ix[0]]),upgrade=plans["gate"][ix].mean(),cross=plans["cross"][ix].mean())
            for name,v in decisions.items():
                if name in ("live98","live392","gate","hold_gate","regGate","hold_regGate","b12"):
                    for q in ("micro","cover","half","joint","fp","hit"):
                        item[name+"_"+q]=v[q][ix].mean()
            detail.append(item)
    return rows,detail

def reduce(records,anchor):
    by=defaultdict(list)
    for r in records:
        by[r["grid"],r["metric"],r["arm"],"regular" if r["light"]=="regular" else "shifted"].append(r)
    out=[];checked=0
    for (grid,key,arm,cond),rr in by.items():
        assert len(rr)==(1 if cond=="regular" else 5)
        z=dict(grid=grid,metric=key,arm=arm,condition=cond)
        for k in rr[0]:
            if k in ("grid","metric","arm","light"):
                continue
            x=np.mean([q[k] for q in rr])
            if grid==key=="square" and arm!="cross" and k in anchor[arm,cond]:
                np.testing.assert_allclose(x,float(anchor[arm,cond][k]),atol=1e-10,rtol=0)
                checked+=1
            if k.endswith(("cover","joint","center")):
                x/=8
            elif k=="tokens":
                x/=19
            z[k]=x
        out.append(z)
    assert checked>300
    return out,checked


def main():
    v03,d1,geo,old=parents()[:4]
    assert v03==V03 and read(d1)["manifest"]==read(geo)["manifest"]==read(old)["manifest"]==LOCK
    assert read(d1)["geo"]==read(old)["source"]==geo
    refs,rows=samples(P)
    assert [r["id"] for r in refs]==read(d1)["refs"] and [r["id"] for r in rows]==read(d1)["ids"]
    d=load(geo,P)
    truth={i:masks(rows[16+i]) for i in np.flatnonzero(d["y"])}
    data={};plans={};controls=[]
    for grid in ("square","native"):
        with np.load(parent_file(d1,grid+".npz")) as f:
            data[grid]={k:f[k] for k in f.files if k=="b3" or k.endswith((".score",".point",".center"))}
        plans[grid],cfg=gates(dict(d,b3=data[grid]["b3"]))
        controls.append(dict(grid=grid,**cfg))
    records=[];details=[];thresholds=[]
    for grid,other in (("square","native"),("native","square")):
        plans[grid]["cross"]=plans[other]["gate"]
        for k in ("square","sensor"):
            raw,cfg=quality(grid,data[grid],k,d,truth)
            thresholds.extend(cfg)
            rr,dd=score(d,grid,k,raw,plans[grid])
            records.extend(rr);details.extend(dd)
    with parent_file(old,"by.csv").open() as f:
        anchors={(r["arm"],r["condition"]):r for r in csv.DictReader(f)
                 if r["product"]==P and r["shape"]=="circle"}
    brief,checked=reduce(records,anchors)
    selected=[r for r in brief if r["arm"]=="gate"]
    for k,v in dict(actions=brief,replay_lights=records,replay_scene=details,cutoff=thresholds,
                    allocation=controls).items():
        table(k+".csv",v)
    dump_metrics([metric("DINO60d2","AD2-sheet-metal",r["grid"]+"."+r["metric"]+"."+r["condition"],
        "joint_half",r["half"],"count","actions.csv") for r in selected])
    save("summary.json",dict(manifest=LOCK,source=d1,geo=geo,old=old,checked=checked,
        budgets=K,n=19,normal=4,tiny=8,grid="H x W, equal 3136 locations",
        aggregates="Per scene coverage/tokens, totals otherwise. Five alternate lights averaged."))

if __name__=="__main__":
    main()
