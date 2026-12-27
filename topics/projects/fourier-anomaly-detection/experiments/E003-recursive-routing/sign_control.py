"""N16. Shuffle paired score signs among gate/tie-compatible whole groups. Diagnostic only."""
from pathlib import Path
import csv,sys
from collections import defaultdict
import numpy as np
import paired as p
import match_gate as m
from study import get,info,path_for,manifest,sha,check_stop

SPEC=(
    ("S06","b6_p_bin","b6_p_swap","X_RO_2_FO","X_OO_8_FO"),
    ("S15","m15_p_d_j","m15_p_j_d","j12_diverse","j12_joint"),
)
INPUTS=["R01","G06","R12","G15"]
PARENTS=INPUTS+["S06","S15"]
CELLS=("both","A","calibration")
METRICS=("tiny_recall","recall","fpr")
N=2000


def randomize(rows,branch,low,high,rng,n=N):
    """Row zero is observed. No use of class, mask or score magnitude for the pools."""
    assert len(rows)==len(low)==len(high)==len(branch)>0 and branch.dtype==bool
    assert np.isfinite(low).all() and np.isfinite(high).all()
    assert len({(*p.product(x),x["role"]) for x in rows})==1
    tie=high==low
    pos=high>low
    def slot(j):return bool(branch[j]),bool(tie[j])
    groups=p.bucket(range(len(rows)),lambda j:rows[j]["group_id"])
    strata=defaultdict(list)
    for g in sorted(groups):
        idx=sorted(groups[g],key=lambda j:(*slot(j),rows[j]["id"]))
        strata[tuple(map(slot,idx))].append(idx)
    signs=np.tile(pos,(n+1,1))
    mobile=0;flexible=0;same=0;mutable_rows=0
    for profile in sorted(strata):
        idx=np.asarray(strata[profile])
        orig=pos[idx]
        if len(idx)==1:
            same+=1
        else:
            mobile+=len(idx)
        variable=np.any(orig!=orig[0],axis=0)
        if not variable.any():
            continue
        flexible+=len(idx)
        mutable_rows+=int(variable.sum())*len(idx)
        draw=rng.permuted(np.broadcast_to(np.arange(len(idx)),(n,len(idx))),axis=1)
        assert np.all(np.sort(draw,axis=1)==np.arange(len(idx)))
        signs[1:,idx]=orig[draw]
    assert not signs[:,tie].any()
    for high_side in (False,True):
        ix=branch==high_side
        assert (signs[:,ix].sum(1)==pos[ix].sum()).all()
    moved=(signs[1:]!=pos).sum(1)
    assert (moved<=mutable_rows).all() and not (moved%2).any()
    keep=signs==branch
    bottom=np.minimum(low,high);top=np.maximum(low,high)
    both=(np.where(keep,top,bottom),np.where(keep,bottom,top))
    assert np.array_equal(both[0][0],np.where(branch,high,low))
    assert np.array_equal(both[1][0],np.where(branch,low,high))
    return both,dict(images=len(rows),groups=len(groups),strata=len(strata),tied=int(tie.sum()),
                     same_group_only=same,mobile=mobile,flexible=flexible,mutable_rows=mutable_rows,
                     positive_high=int(pos[branch].sum()),high=int(branch.sum()),
                     positive_low=int(pos[~branch].sum()),low=int((~branch).sum()),
                     changed_min=int(moved.min()),changed_mean=float(moved.mean()),changed_max=int(moved.max()))


def result(rows,ev,cal):
    n=len(cal[0])
    idx=n-n//20-1
    cut=np.partition(cal,idx,axis=1)[:,idx]
    assert np.array_equal(cut[0],np.sort(cal[0])[idx])
    masks=np.array([(r["tiny"] and r["label"],r["label"],1-r["label"]) for r in rows],dtype=bool)
    truth=ev[0]>cut[0]
    original=masks[truth].sum(0)
    counts=[]
    for values,limits in ((ev[1:],cut[1:]),(ev[1:],cut[:1]),(ev[:1],cut[1:])):
        called=values>limits[:,None]
        delta=[]
        for subset in masks.T:
            more=called[:,subset&~truth].sum(1)
            less=(~called[:,subset&truth]).sum(1)
            delta.append(np.stack([more,less],axis=1))
        counts.append(np.stack(delta,axis=1))
    return masks.sum(0),original,np.stack(counts,axis=1)


def quantiles(s,prefix):
    left,mid,right=np.quantile(s,[.025,.5,.975])
    return {prefix+"_"+k:float(x) for k,x in zip(("lo","median","hi"),(left,mid,right))}


def conditions(ds,name,part,outputs):
    events=[];margins=[]
    for endpoint,key in enumerate(METRICS):
        denom=int(part[0][0][endpoint])
        if not denom: continue
        ref=[int(r[1][endpoint]) for r in part]
        assert all(int(z[0][endpoint])==denom for z in part)
        diff=100./denom
        base=dict(dataset=ds,product=name,design=outputs[0],endpoint=key,n=denom)
        for j,cell in enumerate(CELLS):
            null=[]
            for index,output in enumerate(outputs):
                added,lost=part[index][2][:,j,endpoint,:].T
                observed=ref[index]
                simulated=observed+added-lost
                assert simulated.min()>=0 and simulated.max()<=denom
                gap=(observed-simulated)*diff
                events.append(dict(**base,arm=output,shuffled=cell,real=observed,real_rate=observed*diff,
                          **quantiles(simulated*diff,"permuted"),**quantiles(gap,"observed_minus_permuted"),
                          more=float(np.median(added)),fewer=float(np.median(lost))))
                null.append(simulated)
            margins.append(dict(**base,shuffled=cell,observed_forward_minus_reverse=(ref[0]-ref[1])*diff,
                                **quantiles((null[0]-null[1])*diff,"permuted_forward_minus_reverse")))
    return events,margins


def run(ids,data,reps=N,stop=lambda:None):
    grouped=p.bucket(sorted(ids.values(),key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    strata=[];main=[];effects=[];products=[];raw={}
    seeds=np.random.SeedSequence(42).spawn(len(SPEC)*2)
    for i,(_,gate,reverse,low,high) in enumerate(SPEC):
        rng=[np.random.default_rng(s) for s in seeds[i*2:i*2+2]]
        for ds in sorted({k[0] for k in grouped}):
            pooled=[]
            for d,prod,role in sorted(grouped):
                if ds!=d or role!="A":continue
                stop()
                matrices=[]
                test=grouped[ds,prod,"A"]
                for c,role in enumerate(("A","calibration")):
                    entries=grouped[ds,prod,role];labels=[r["id"] for r in entries]
                    branch=np.array([data[gate][sid].branch=="H" for sid in labels])
                    for sid in labels:
                        assert data[gate][sid].branch==data["b6_p_bin"][sid].branch
                        assert data[gate][sid].branch in ("L","H")
                        assert data[reverse][sid].branch==data[gate][sid].branch
                    a,b=[np.array([data[arm][sid].score for sid in labels]) for arm in (low,high)]
                    pair,counts=randomize(entries,branch,a,b,rng[c],reps)
                    for q,arm in enumerate((gate,reverse)):
                        assert np.array_equal(pair[q][0],[data[arm][sid].score for sid in labels])
                    strata.append(dict(dataset=d,product=prod,gate=gate,role=role,**counts))
                    matrices.append(pair)
                part=[result(test,ev,cal) for ev,cal in zip(*matrices,strict=True)]
                events,_=conditions(ds,prod,part,(gate,reverse));products.extend(events)
                pooled.append(part)
            summed=[tuple(sum(p[j][k] for p in pooled) for k in range(3)) for j in range(2)]
            events,margins=conditions(ds,"ALL",summed,(gate,reverse))
            main.extend(events);effects.extend(margins)
            for j,arm in enumerate((gate,reverse)):
                raw[ds+"_"+arm]=summed[j][2]
    return main,effects,strata,products,raw


def main(file):
    state=get(file);cfg=state["config"]
    assert cfg["parents"]==PARENTS and cfg["pred"]==INPUTS and cfg["kind"]=="analysis"
    assert cfg["samples"]==["A","calibration"] and cfg["seed"]==42 and cfg["draws"]==N
    assert cfg["cases"]==[list(x) for x in SPEC]
    ids=p.manifests(manifest("A"),manifest("calibration"))
    sources={}
    for tag in PARENTS:
        root,frozen,st,files=info(tag)
        assert root.name in state["parents"] and st["receipt"]==state["receipts"][tag]
        if tag in INPUTS:
            assert files and frozen["samples"]==state["samples"]
            sources[tag]=files
    comparisons=[]
    for tag,gate,reverse,lo,hi in SPEC:
        for arm,l,h in [(gate,lo,hi),(reverse,hi,lo)]:
            comparisons.append(dict(gate=arm,low=l,high=h,ref=lo,branch_high=["H"]))
    data,audit=m.load_values(ids,sources,comparisons)
    assert audit["owners"]=={**{a:"R01" for a in SPEC[0][3:]},**{a:"R12" for a in SPEC[1][3:]},
                             **{a:"G06" for a in SPEC[0][1:3]},**{a:"G15" for a in SPEC[1][1:3]}}
    main,effects,strata,products,raw=run(ids,data,stop=check_stop)
    checks=0
    for tag,gate,reverse,lo,hi in SPEC:
        quality=get(path_for(tag,"out/summary.json"))["quality"]
        for v in main:
            if v["arm"] not in (gate,reverse) or v["shuffled"]!="both":continue
            src,=[q for q in quality if (q["dataset"],q["arm"])==(v["dataset"],v["arm"])]
            key=v["endpoint"]
            assert (src["numerator"][key],src["denominator"][key])==(v["real"],v["n"])
            checks+=1
    assert checks==24 and len(strata)==108 and len(main)==72
    out=file.parent/"out";out.mkdir()
    for name,events in (("effects",effects),("strata",strata),("cells",main),("products",products)):
        with (out/(name+".csv")).open("x",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(events[0]),lineterminator="\n")
            w.writeheader();w.writerows(events)
    np.savez_compressed(out/"changes.npz",**raw)
    write={k.name:sha(k) for k in out.iterdir()}
    p.write(out/"summary.json",dict(cells=len(main),checks=checks,seeds=42,draws=N,
                    design=SPEC,role="diagnostic",audit=audit,receipts=state["receipts"],files=write))


if __name__=="__main__":
    main(Path(sys.argv[1]))
