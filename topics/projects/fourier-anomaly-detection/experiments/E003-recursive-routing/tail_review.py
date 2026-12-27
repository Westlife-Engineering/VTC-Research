"""D112. Preserve every in-sample alarm and boundary tie. Estimate out-of-sample loss and work."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
import sys

import numpy as np

import action_matrix as am
import detector_score as ds
import paired as p
import study as st
from tables import output
import tail_exit as ex

R="r69_mad"
X="pool69"
AXES={"r69":(X,R),"p16":("d16",am.P),"p8":("d8",am.P),"p32":("PKB_p",am.P),"ap16":("d16","AP192")}
MODES=("low","high","both")
SPECS={"e112_"+name+"_"+mode:(a,b,mode) for name,(a,b) in AXES.items() for mode in MODES}
SINGLE=(am.FULL,am.P,am.M,"AP192",am.CUT,"d8","d16","PKB_p")
COMPARE=[(a,t) for a,(_,b,_) in SPECS.items() for t in dict.fromkeys([b,am.P,am.M])]
for name in AXES:
    key="e112_"+name+"_"
    COMPARE.extend([(key+"both",key+"low"),(key+"both",key+"high"),(key+"high",key+"low")])
OUT=("summary.json","alarms.npz","quality.csv","pairs.csv","omitted.csv","products.csv",
     "cost.csv","cuts.csv","admission.csv")


def config(name="D112"):
    return dict(name=name,program="tail_review.py",kind="analysis",parents=["D95","D96","R69","G66","S66"],
                samples=["A","calibration","latency_A"],pred=["R69"],decision="records/D112.md",
                code=["tail_exit.py","test_tail_exit.py","test_tail_review.py","TAIL_EXIT.md",
                    "action_matrix.py","detector_score.py","test_detector_score.py","paired.py",
                    "simple_medoid.py","tables.py","STATS.md"],
                reserve_bytes=250_000_000,outputs=list(OUT),seed=p.SEED,resamples=p.REPS,
                rules={a:list(spec) for a,spec in SPECS.items()},pairs=[list(pair) for pair in COMPARE])


def inputs(state):
    rows,data=am.reload()
    assert state["samples"]=={k:st.sha(st.manifest(k)) for k in state["config"]["samples"]}
    assert st.info("D96")[1]["receipts"]["D95"]==state["receipts"]["D95"]
    assert st.info("R69")[1]["code"]["simple_medoid.py"]==state["code"]["simple_medoid.py"]
    for phase in ("D95","D96"):
        f=st.info(phase)[1]
        assert all(f["code"][k]==state["code"][k] for k in ("paired.py","action_matrix.py"))
    fields=ds.early(data,("d8","d16","PKB_p"))
    for a in SINGLE:
        if a in am.INDEX:
            z=data["scores"][:,am.INDEX[a]]
            assert np.array_equal(z,fields.setdefault(a,z))
    assert set(SINGLE)==set(fields)
    fields[X]=np.full(len(rows),np.nan)
    fields[R]=fields[am.CUT]
    fits=st.get(st.path_for("G66","out/fits.json"))
    ids={r["id"]:i for i,r in enumerate(rows)}
    for r in p.records(st.select_paths(["R69"])):
        if r["arm"]!=R:
            continue
        i=ids.pop(r["id"])
        s=rows[i]
        assert r["role"]==s["role"] and r["sha256"]==s["sha256"]
        assert r["score"]==fields[R][i] and r["yes"]-r["no"]==r["score"]
        assert am.INDEX[r["action"]]==data["actions"][i,am.INDEX[am.CUT]]
        z=r["signals"]
        product="/".join(p.product(s))
        assert z["cut"]==fits[product]["typical"]["rules"]["uen"]["mad"]["cut"]
        assert (z["pool"]>=z["cut"])==(r["branch"]=="H")==(r["action"]==am.UB)
        assert np.isfinite(z["pool"]) and np.isfinite(z["cut"])
        fields[X][i]=z["pool"]
    assert not ids and all(ds.array(v,len(rows)).dtype==np.float64 for v in fields.values())
    timed={r["id"]:r for r in p.records([st.manifest("latency_A")])}
    included=np.array([r["id"] in timed for r in rows])
    assert len(timed)==int(included.sum())==200
    for i in np.flatnonzero(included):
        assert rows[i]["role"]=="A" and timed[rows[i]["id"]]["sha256"]==rows[i]["sha256"]
    return rows,fields,included,data["ids"]


def expected(query,actual,late,labels):
    """Assign entire stop patterns among equal-size groups, then permute positions."""
    blocks=p.bucket(range(len(query)),lambda i:query[i]["group_id"])
    chances=np.empty((len(query),3),float)
    movable=np.zeros(len(query),bool)
    for groups in p.bucket(list(blocks.values()),len).values():
        slots=sum(groups,[])
        chances[slots]=np.bincount(actual[slots],minlength=3)/len(slots)
        movable[slots]=np.count_nonzero(chances[slots[0]])>1
    assert np.allclose(chances.sum(1),1) and np.allclose(chances.sum(0),np.bincount(actual,minlength=3))
    return chances[:,0]*(~labels)+chances[:,1]*(late==labels)+chances[:,2]*labels,movable


def per_cost(query,flag,stage,late,y,tiny,timed):
    shuffled,movable=expected(query,stage,late,y)
    masks={"normal":~y,"tiny":tiny,"other":y&~tiny,"all":np.ones(len(y),bool),"timed":timed}
    for size,m in masks.items():
        low=(stage==0)&m
        high=(stage==2)&m
        active=(stage==1)&m
        assert np.array_equal(flag[active],late[active]) and not flag[low].any() and flag[high].all()
        wins=int((flag[m]==y[m]).sum())
        expected_correct=math.fsum(shuffled[m])
        changes=ds.outcome(m,y,flag,late)
        assert wins==changes["rescued"]+changes["both_correct"]
        assert changes["rescued"]+changes["lost"]==int((flag[m]!=late[m]).sum())<=low.sum()+high.sum()
        yield dict(size=size,low=int(low.sum()),high=int(high.sum()),calls=int(active.sum()),
                   low_fn=int(y[low].sum()),high_fp=int((~y[high]).sum()),
                   continued_error=int((flag[active]!=y[active]).sum()),
                   correct=wins,wrong=int(m.sum())-wins,**changes,
                   shuffled=expected_correct,net_correct=wins-expected_correct,
                   movable=int(movable[m].sum()))


def normal_check(a,b,wc,groups,t,l,h,mode):
    # Check calibration identity on original and arbitrary weighted point fits in chunks.
    stats=None
    for start in range(0,len(wc),128):
        sl=slice(start,start+128)
        alert,step=ex.apply(a,b,t[sl],l[sl],h[sl],mode)
        valid=wc[sl]>0
        assert np.all(~valid|(alert==(b>t[sl,None])))
        assert np.all(~valid|(b!=t[sl,None])|(step==1))
        if not start:
            stats=dict(cal_n=len(a),cal_fp=int(alert[0].sum()),cal_ties=int((b==t[0]).sum()),
                       cal_low=int((step[0]==0).sum()),cal_high=int((step[0]==2).sum()))
    assert stats["cal_fp"]==int((b>am.cut(b)).sum()) and t[0]==am.cut(b)
    # Only indices omitted from each group-specific calibration are evaluated here.
    j=np.empty(len(a),int)
    for i,k in enumerate(sorted(groups)):
        j[groups[k]]=p.BASE+i
    pos=np.arange(len(a))
    assert not wc[j,pos].any()
    self_eval=(b>t[j])
    low=(a<l[j])&(mode!="high")
    high=(a>h[j])&(mode!="low")
    pred=np.where(low,False,np.where(high,True,self_eval))
    return dict(**stats,cut=float(t[0]),lower=float(l[0]),upper=float(h[0]),groups=len(groups),
                loo_low=int(low.sum()),loo_high=int(high.sum()),loo_fp=int(pred.sum()),
                loo_parent=int(self_eval.sum()),loo_added=int((pred&~self_eval).sum()),
                loo_removed=int((~pred&self_eval).sum()))


def product(d,name,rows,ai,ci,fields,timed,rng):
    query=[rows[j] for j in ai]
    cal=[rows[j] for j in ci]
    assert all(not r["label"] and r["role"]=="calibration" for r in cal)
    w=p.weights(query,rng[0])[0][:p.BASE]
    wc,groups,_=p.weights(cal,rng[1])
    y=np.array([r["label"] for r in query],bool)
    tiny=np.array([r["tiny"] for r in query],bool)
    masks=(tiny,y,~y)
    den=np.column_stack([w[:,m].sum(1) for m in masks])
    valid=(den[:,1]>0)&(den[:,2]>0)
    tables=defaultdict(list)
    result={}
    alarms={}
    common=dict(dataset=d,product=name)
    def add(a,flag,auc):
        assert flag.dtype==np.bool_ and flag.shape==w.shape and a not in result
        num=np.column_stack([(w[:,m]*flag[:,m]).sum(1) for m in masks])
        assert np.array_equal(np.isfinite(auc),valid)
        alarms[a]=flag[0].copy()
        result[a]=(np.column_stack((num,np.nan_to_num(auc))),np.column_stack((den,valid)))
        tables["products"].append(dict(**common,arm=a,**dict(zip(ds.STATS,num[0].tolist(),strict=True)),
            **dict(zip(ds.DEN,den[0].tolist(),strict=True)),auc=float(auc[0]) if valid[0] else None))
    for a in SINGLE:
        x=fields[a]
        q=p.thresholds(x[ci],wc)
        flag=x[ai]>q[:p.BASE,None]
        add(a,flag,p.auc(x[ai],y,w)[0])
    for axis,(early,teacher) in AXES.items():
        x,b=fields[early],fields[teacher]
        cut,lo,hi=ex.bounds(x[ci],b[ci],wc)
        assert np.array_equal(cut,p.thresholds(b[ci],wc))
        late=b[ai]>cut[:p.BASE,None]
        assert np.array_equal(late[0],alarms[am.CUT if teacher==R else teacher])
        common_axis=dict(**common,first=early,second=teacher)
        trace=[]
        for mode in MODES:
            key="e112_"+axis+"_"+mode
            ident=dict(**common_axis,arm=key,rule=mode)
            stats=normal_check(x[ci],b[ci],wc,groups,cut,lo,hi,mode)
            tables["cuts"].append(dict(**ident,**stats))
            flag,stage=ex.apply(x[ai],b[ai],cut[:p.BASE],lo[:p.BASE],hi[:p.BASE],mode)
            for j,i in enumerate(ai):
                get=lambda:b[i]
                ok,s,order=ex.decide(x[i],cut[0],lo[0],hi[0],mode,get)
                assert ok==flag[0,j] and s==stage[0,j] and ok==(order>(1,cut[0]))
            add(key,flag,ex.auc(x[ai],b[ai],stage,y,weights=w))
            for a in per_cost(query,flag[0],stage[0],late[0],y,tiny,timed[ai]):
                tables["cost"].append(dict(**ident,**a))
            trace.append((stage,flag))
        (l,lf),(h,hf),(s,f)=trace
        assert np.array_equal(s,l+h-1) and np.array_equal(f,lf|(hf&~late))
        assert not (lf&~late).any() and not (late&~hf).any()
    return result,alarms,tables


def aggregate(parts,rows,tables,seen):
    methods=[*SINGLE,*SPECS]
    for d in am.DS:
        totals=ds.amounts(parts[d],methods)
        take=np.array([i for i,r in enumerate(rows) if r["role"]=="A" and r["dataset"]==d])
        y=np.array([rows[i]["label"] for i in take],bool)
        tiny=np.array([rows[i]["tiny"] for i in take],bool)
        for a in methods:
            num,den,values=totals[a]
            assert tuple(den[0,[2,1,0]])==am.COUNTS[d]
            assert am.count(seen[a][take]==1,y,tiny)==tuple(num[0,[2,1,0]])
            for j,m in enumerate(ds.END):
                tables["quality"].append(dict(dataset=d,arm=a,metric=m,numerator=float(num[0,j]),
                                              denominator=int(den[0,j]),**p.interval(values[:,j])))
        for a,teacher in COMPARE:
            b=am.CUT if teacher==R else teacher
            change=totals[a][2]-totals[b][2]
            for j,m in enumerate(ds.END):
                out=dict(dataset=d,candidate=a,reference=teacher,metric=m,**p.interval(change[:,j]))
                if j<3:
                    diff=ds.outcome((tiny,y,~y)[j],y,seen[a][take]==1,seen[b][take]==1)
                    assert (diff["rescued"]-diff["lost"])*(1 if j!=2 else -1)==int(
                        totals[a][0][0,j]-totals[b][0][0,j])
                    out.update(diff)
                tables["pairs"].append(out)
        tables["omitted"].extend(ds.omit_rows(parts[d],methods,d))
    axes=("dataset","first","second","arm","rule","size")
    for key,batch in p.bucket(tables["cost"],lambda r:tuple(r[k] for k in axes)).items():
        r=dict(zip(axes,key,strict=True),product="*")
        r.update({k:sum(z[k] for z in batch) for k in batch[0] if k not in r})
        assert r["calls"]+r["high"]+r["low"]==r["n"]
        assert r["low_fn"]+r["high_fp"]+r["continued_error"]==r["wrong"]
        tables["cost"].append(r)
    points={(x["dataset"],x["candidate"],x["reference"],x["metric"]):x for x in tables["pairs"]}
    costs={(x["dataset"],x["arm"],x["size"]):x for x in tables["cost"] if x["product"]=="*"}
    for a,(x,b,m) in SPECS.items():
        for d in am.DS:
            def guard(ref,robust=False):
                for k,limit in p.LIMIT.items():
                    metric=points[d,a,ref,k]
                    k0=("hi" if limit>0 else "lo") if robust else "point"
                    value=metric[k0]
                    if value is None or (value>limit+1e-10 if limit>0 else value<limit-1e-10):
                        return False
                return True
            timed=costs[d,a,"timed"]
            full=costs[d,a,"all"]
            good=guard(b) and guard(am.P)
            quarter=4*(timed["n"]-timed["calls"])>=timed["n"]
            advantage=full["net_correct"]>1e-9
            tables["admission"].append(dict(dataset=d,arm=a,teacher=b,mode=m,
                parent_ok=guard(b),p61_ok=guard(am.P),ci_ok=guard(b,True) and guard(am.P,True),
                skipped=full["n"]-full["calls"],n=full["n"],timed_n=timed["n"],
                timed_skip=timed["n"]-timed["calls"],net_correct=full["net_correct"],quarter=quarter,
                majority=2*timed["calls"]<timed["n"],potential=good and quarter and advantage))


def main(path):
    state=st.get(path)
    assert state["config"]==config(state["name"])
    rows,fields,timed,ids=inputs(state)
    rng=[np.random.default_rng(v) for v in np.random.SeedSequence(p.SEED).spawn(2)]
    seen={a:np.zeros(len(rows),np.int8) for a in (*SINGLE,*SPECS)}
    tables=defaultdict(list)
    parts=defaultdict(dict)
    for d,b,ai,ci in am.grouped(rows):
        st.check_stop()
        result,flags,block=product(d,b,rows,ai,ci,fields,timed,rng)
        assert set(result)==set(flags)==set(seen) and b not in parts[d]
        parts[d][b]=result
        for a,f in flags.items():
            seen[a][ai]=2*f.astype(np.int8)-1
        for k,v in block.items():
            tables[k].extend(v)
        print(d,b,len(ai),len(ci),flush=True)
    aggregate(parts,rows,tables,seen)
    matches=ds.verify_previous(tables,seen,ids)
    assert matches>=40
    for _,_,ai,ci in am.grouped(rows):
        for a in SINGLE:
            assert np.array_equal(seen[a][ai]==1,fields[a][ai]>am.cut(fields[a][ci]))
    out=path.parent/"out"
    out.mkdir()
    assert set(tables)=={f[:-4] for f in OUT if f.endswith(".csv")}
    for name,t in tables.items():
        output(out,name,t)
    np.savez(out/"alarms.npz",ids=ids,methods=np.array(list(seen)),alarms=np.column_stack(list(seen.values())))
    p.write(out/"summary.json",dict(rows={k:len(v) for k,v in tables.items()},
            controls=matches,readouts=12221,seed=p.SEED,resamples=p.REPS,methods=list(seen)))


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    expt=Export(tag)
    expt.source(tag,"summary.json")
    for name in ("quality","pairs","cuts","admission"):
        subset(expt,tag,name)
    subset(expt,tag,"cost",lambda r:r["product"]=="*")
    subset(expt,tag,"omitted",lambda r:r["arm"] in (am.P,am.CUT,"AP192") or r["arm"] in SPECS)
    expt.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        with st.lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
