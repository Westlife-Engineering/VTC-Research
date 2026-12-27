"""D102. Learn no rejection rule on A. Recalibrate both axes inside every normal resample."""
from __future__ import annotations

import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

import action_matrix as am
import detector_score as ds
import rank_exit as rx
from handoff_band import shuffled
import study as st
import paired as p
from tables import output

XY=[(a,b) for a in ("d16","d8d16") for b in ("AP192","uniform","ag",am.FULL,am.P,am.M)]+[("d8","d16")]
BASIC=tuple(dict.fromkeys(k for t in XY for k in t))
ALLBENCH=(*BASIC,"PKB_p")
OPTIONS=("and","or")
OUT=("quality","pairs","cutpoints","cost","quota","omitted","full_auc","products","flips")
METHODS=[f"{x}_{b}_{op}" for x,b in XY for op in OPTIONS]
PAIRS=[]
for x,y in XY:
    main=x+"_"+y
    for op in OPTIONS:
        PAIRS.extend((main+"_"+op,v) for v in dict.fromkeys([x,y,am.P,am.M]))
    PAIRS.append((main+"_and",main+"_or"))
assert len(set(PAIRS))==len(PAIRS)


def config(name="D102"):
    return dict(name=name,program="joint_review.py",kind="analysis",parents=["D95","D96"],
              samples=["A","calibration","latency_A"],pred=[],decision="records/R102.md",
              code=["rank_exit.py","test_rank_exit.py","action_matrix.py","detector_score.py",
                  "test_detector_score.py","handoff_band.py","paired.py","tables.py","test_joint_review.py"],
              reserve_bytes=250_000_000,outputs=[n+".csv" for n in OUT]+["summary.json","alarms.npz"],
              comparisons=[list(t) for t in PAIRS],axes=[list(t) for t in XY],
              seed=p.SEED,resamples=p.REPS,methods=METHODS,
              **({"failed_parent":"D102"} if name!="D102" else {}))


def reference(fields,rows,data):
    for name in BASIC:
        if name in am.INDEX:
            z=data["scores"][:,am.INDEX[name]]
            if name in fields:
                assert np.array_equal(z,fields[name])
            fields[name]=z
    assert set(ALLBENCH)==set(fields)
    assert all(ds.array(z,len(rows)).dtype==np.float64 for z in fields.values())
    return fields


def aggregate_keys(rows,keys):
    sums=[]
    for key,parts in p.bucket(rows,lambda r:tuple(r[k] for k in keys)).items():
        out=dict(zip(keys,key,strict=True),product="*")
        for k in parts[0]:
            if k not in out:
                out[k]=sum(v[k] for v in parts)
        sums.append(out)
    return sums


def boundary(x,y,t,tx,ty,rawx,rawy,calx,caly,rule,group,weights):
    both=rule=="and"
    view,n,tied=rx.verify_calibration(x,y,t,weights,both)
    loo=rx.deletion_alarms(view.alarm,group,p.BASE)
    c=int(t[0])
    dx=float(np.sort(calx)[c])
    dy=float(np.sort(caly)[c])
    assert np.array_equal(view.alarm[0],(np.logical_and if both else np.logical_or)(calx>dx,caly>dy))
    first=x.test[:p.BASE]
    second=y.test[:p.BASE]
    obs=rx.expose(first,second,t[:p.BASE],both)
    assert np.array_equal(obs.exposed[0],rx.lazy(first[0],lambda j:second[0,j],c,both))
    assert np.array_equal(obs.alarm[0],(np.logical_and if both else np.logical_or)(rawx>dx,rawy>dy))
    assert np.array_equal(obs.call[0],rawx>dx if both else rawx<=dx)
    m=len(calx)//20
    if both:
        # Same-rank strict interpolation is in the raw strictly monotone rectangle class as well.
        assert c+1<=len(calx)-m
        assert (n[0]<=m<((calx>=dx)&(caly>=dy)).sum())
        assert dx<=tx and dy<=ty
    audit=dict(n_cal=len(calx),nominal=m,q=c,common_index=c+1,first_cut=dx,second_cut=dy,
             first_above=int((calx>dx).sum()),second_above=int((caly>dy).sum()),
             first_ties=int((calx==dx).sum()),second_ties=int((caly==dy).sum()),
             over_cal=int(n[0]),cal_ties=int(tied[0]),loo_fp=int(loo.sum()),loo_groups=len(group),
             marginal_first=float(tx),marginal_second=float(ty))
    return obs,audit


def allocation(obs,prior,origin,query,timed):
    y=np.array([r["label"] for r in query],bool)
    tiny=np.array([r["tiny"] for r in query],bool)
    groups=np.array([r["group_id"] for r in query])
    alarm,call,reverse=obs.alarm[0],obs.call[0],obs.reversed_call[0]
    assert np.array_equal(origin[~call],alarm[~call])
    q=[shuffled(t,call,groups) for t in (alarm,prior)]
    z=np.where(y,q[0],1-q[0])
    b=np.where(y,q[1],1-q[1])
    masks={"normal":~y,"tiny":tiny,"other":y&~tiny,"all":np.ones(len(y),bool),"timed":timed}
    for size,mask in masks.items():
        active=mask&call
        ok=int((mask&(y==alarm)).sum())
        correct=int((active&(y==alarm)).sum())
        orig=int((active&(y==prior)).sum())
        delta=correct-float(z[active].sum())
        baseline=orig-float(b[active].sum())
        yield dict(size=size,n=int(mask.sum()),calls=int(active.sum()),reverse_calls=int((mask&reverse).sum()),
                   early_error=int((mask&~call&(alarm!=y)).sum()),late_error=int((active&(alarm!=y)).sum()),
                   alarms=int(alarm[mask].sum()),correct=ok,late_alarms=int(alarm[active].sum()),
                   early_only_alarms_in_late=int(prior[active].sum()),
                   matched=delta,early_matched=baseline,change=delta-baseline)


def product(dsname,prod,rows,fields,ai,ci,latency,rng):
    query=[rows[j] for j in ai]
    cal=[rows[j] for j in ci]
    assert all(r["role"]=="calibration" and not r["label"] for r in cal)
    y=np.array([r["label"] for r in query],bool)
    tiny=np.array([r["tiny"] for r in query],bool)
    w=p.weights(query,rng[0])[0][:p.BASE]
    wc,groups,_=p.weights(cal,rng[1])
    masks=(tiny,y,~y)
    den=np.column_stack([w[:,m].sum(1) for m in masks])
    valid=((w[:,y].sum(1)>0)&(w[:,~y].sum(1)>0))
    tables=defaultdict(list)
    responses={}
    ranks={}
    result={}
    growth={}
    common=dict(dataset=dsname,product=prod)

    def attach(a,flag,auc):
        num=np.column_stack([(flag[:,m]*w[:,m]).sum(1) for m in masks])
        assert np.array_equal(valid,np.isfinite(auc))
        result[a]=(np.column_stack((num,np.nan_to_num(auc))),np.column_stack((den,valid)))
        responses[a]=flag[0].copy()
        tables["products"].append(dict(**common,arm=a,**dict(zip(ds.STATS,num[0].tolist(),strict=True)),
             **dict(zip(ds.DEN,den[0].tolist(),strict=True)),auc=float(auc[0]) if valid[0] else None))
    for name,field in fields.items():
        v,c=field[ai],field[ci]
        z=rx.ranks(c,v,wc)
        ranks[name]=z
        q=p.thresholds(c,wc)
        assert q[0]==am.cut(c)
        flag=v>q[:p.BASE,None]
        assert np.array_equal(flag,z.test[:p.BASE]>=(z.total-z.total//20)[:p.BASE,None])
        auc,ok=p.auc(v,y,w)
        assert np.array_equal(ok,valid)
        attach(name,flag,auc)
        loo=rx.deletion_alarms(c>q[:,None],groups,p.BASE)
        tables["cutpoints"].append(dict(**common,arm=name,n_cal=len(ci),nominal=len(ci)//20,
                first_cut=float(q[0]),first_ties=int((c==q[0]).sum()),over_cal=int((c>q[0]).sum()),
                loo_fp=int(loo.sum()),loo_groups=len(groups)))
    for x,z in XY:
        a,b=ranks[x],ranks[z]
        for op in OPTIONS:
            name=x+"_"+z+"_"+op
            both=op=="and"
            t=rx.fit(a,b,wc,both)
            obs,calinfo=boundary(a,b,t,am.cut(fields[x][ci]),am.cut(fields[z][ci]),
                         fields[x][ai],fields[z][ai],fields[x][ci],fields[z][ci],op,groups,wc)
            tables["cutpoints"].append(dict(**common,arm=name,**calinfo))
            attach(name,obs.alarm,rx.rank_auc(obs.exposed,y,w))
            full=rx.rank_auc(obs.exhaustive,y,w)
            assert np.array_equal(valid,np.isfinite(full))
            growth[name]=np.nan_to_num(full)
            simple=(responses[x]&responses[z]) if both else (responses[x]|responses[z])
            if both:
                assert (simple<=obs.alarm[0]).all()
            flagx=a.test[0]>t[0]
            for alloc in allocation(obs,responses[x],flagx,query,latency[ai]):
                tables["cost"].append(dict(**common,arm=name,first=x,second=z,rule=op,**alloc))
            for m,mask in (("tiny",tiny),("other",y&~tiny),("normal",~y)):
                flips=ds.outcome(mask,y,obs.alarm[0],simple)
                tables["flips"].append(dict(**common,arm=name,size=m,ref_alarms=int(simple[mask].sum()),
                        final=int(obs.alarm[0,mask].sum()),**flips))
            for r in ds.quota_rows(dsname,prod,calinfo["over_cal"],(x,z),fields,ai,ci,y,tiny):
                tables["quota"].append(dict(composite=name,**r))
    return tables,result,responses,growth

def counts(values):
    assert values.shape==(p.BASE,4)
    # Last column is an AUC sum over classes, not a fourth alarm count.
    return tuple(map(int,values[0,:3]))


def combine_parts(parts,ranks,tables,seen,rows):
    cache=defaultdict(dict)
    for d in am.DS:
        names=[*ALLBENCH,*METHODS]
        totals=ds.amounts(parts[d],names)
        idx=np.flatnonzero([r["role"]=="A" and r["dataset"]==d for r in rows])
        y=np.array([rows[i]["label"] for i in idx],bool)
        tiny=np.array([rows[i]["tiny"] for i in idx],bool)
        for a in names:
            num,den,v=totals[a]
            assert np.array_equal(den[0,[2,1,0]],am.COUNTS[d])
            assert am.count(seen[a][idx]==1,y,tiny)==tuple(num[0,[2,1,0]].astype(int))
            for j,m in enumerate(ds.END):
                tables["quality"].append(dict(dataset=d,arm=a,metric=m,numerator=float(num[0,j]),
                                              denominator=int(den[0,j]),**p.interval(v[:,j])))
            if a in METHODS:
                full=100*p.divide(sum(h[a] for h in ranks[d].values()),den[:,3])
                stats=dict(dataset=d,arm=a)
                for name,values in (("exposed",v[:,3]),("both",full),("delta",v[:,3]-full)):
                    stats.update({name+"_"+k:v0 for k,v0 in p.interval(values).items()})
                tables["full_auc"].append(stats)
                cache[d][a]=counts(num)
        for a,b in PAIRS:
            difference=totals[a][2]-totals[b][2]
            for j,m in enumerate(ds.END):
                row=dict(dataset=d,candidate=a,reference=b,metric=m,**p.interval(difference[:,j]))
                if j<3:
                    flip=ds.outcome((tiny,y,~y)[j],y,seen[a][idx]==1,seen[b][idx]==1)
                    gap=int(totals[a][0][0,j]-totals[b][0][0,j])
                    assert (flip["rescued"]-flip["lost"])*(1 if j!=2 else -1)==gap
                    row.update(flip)
                tables["pairs"].append(row)
        tables["omitted"].extend(ds.omit_rows(parts[d],names,d))
    for tab,keys in (("cost",("dataset","arm","first","second","rule","size")),("flips",("dataset","arm","size"))):
        tables[tab].extend(aggregate_keys(tables[tab],keys))
    for rows_ in p.bucket(tables["quota"],lambda r:r["composite"]).values():
        for row in ds.rollup_quotas(rows_):
            tables["quota"].append(dict(composite=rows_[0]["composite"],**row))
    for r in tables["cost"]:
        assert r["early_error"]+r["late_error"]==r["n"]-r["correct"]
        if r["product"]=="*" and r["size"]=="all":
            _,ptrue,fpos=cache[r["dataset"]][r["arm"]]
            assert r["alarms"]==ptrue+fpos
        r["fraction"]=r["calls"]/r["n"] if r["n"] else None
    assert set(tables)==set(OUT)


def main(path):
    state=st.get(path)
    assert state["config"]==config(state["name"])
    assert state["samples"]=={k:st.sha(st.manifest(k)) for k in config()["samples"]}
    for tag in ("D95","D96"):
        f=st.info(tag)[1]
        for k in ("paired.py","action_matrix.py"):
            assert state["code"][k]==f["code"][k]
    assert st.info("D96")[1]["receipts"]["D95"]==state["receipts"]["D95"]
    rows,data=am.reload()
    fields=reference(ds.early(data,("d8","d16","d8d16","PKB_p")),rows,data)
    latency={r["id"]:r for r in p.records([st.manifest("latency_A")])}
    mask=np.array([r["id"] in latency for r in rows])
    assert len(latency)==int(mask.sum())==200
    assert all(rows[j]["role"]=="A" and latency[rows[j]["id"]]["sha256"]==rows[j]["sha256"] for j in np.flatnonzero(mask))
    rng=[np.random.default_rng(v) for v in np.random.SeedSequence(p.SEED).spawn(2)]
    seen={a:np.zeros(len(rows),np.int8) for a in (*ALLBENCH,*METHODS)}
    tables=defaultdict(list)
    parts=defaultdict(dict)
    ranks=defaultdict(dict)
    for d,z,ai,ci in am.grouped(rows):
        st.check_stop()
        ux,result,current,growth=product(d,z,rows,fields,ai,ci,mask,rng)
        parts[d][z]=result
        ranks[d][z]=growth
        for tab,entries in ux.items():
            tables[tab].extend(entries)
        assert set(current)==set(seen)
        for a,f in current.items():
            seen[a][ai]=2*f.astype(np.int8)-1
        print(d,z,len(ai),len(ci),flush=True)
    combine_parts(parts,ranks,tables,seen,rows)
    matched=ds.verify_previous(tables,seen,data["ids"])
    assert matched==56
    # D95, exact per-image check on the individual benchmark arms, independently calibrated.
    for _,_,ai,ci in am.grouped(rows):
        for a in set(ALLBENCH)&am.INDEX.keys():
            src=data["scores"][:,am.INDEX[a]]
            assert np.array_equal(seen[a][ai]==1,src[ai]>am.cut(src[ci]))
    folder=path.parent/"out"
    folder.mkdir()
    for tab in OUT:
        output(folder,tab,tables[tab])
    np.savez(folder/"alarms.npz",ids=data["ids"],methods=np.array(list(seen)),
            alarms=np.column_stack(list(seen.values())))
    p.write(folder/"summary.json",dict(methods=list(seen),comparisons=PAIRS,matched=matched,
            axes=XY,rows={k:len(v) for k,v in tables.items()},seed=p.SEED,resamples=p.REPS))
    print("matched",matched,len(seen),"arms")


if __name__=="__main__":
    main(Path(sys.argv[1]))
