"""D113. A-only derived binary decisions. Never infer language scores on skipped paths."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

import action_matrix as am
import detector_score as ds
import handoff_band as hb
import paired as p
import study as st
import tail_exit as ex
import tail_review as prior
from tables import output, render


R=am.CUT
X=prior.X
U=am.UB
C="e113_both"
NO="e113_low"
HI="e113_high"
ALT=("e113_uniform","e113_lf")
# early feature, observation for middle segment, skip L, exit at right
RULES={
    HI:(X,R,False,True), NO:(X,U,True,False), C:(X,U,True,True),
    ALT[0]:(X,"uniform",True,True), ALT[1]:(X,am.LF,True,True),
    **{"e113_"+k:(prior.AXES[k][0],am.P,False,True) for k in ("p8","p16","p32")}}
UPPER={HI:"r69",**{"e113_"+s:s for s in ("p8","p16","p32")}}
OLD={key:"e112_"+v+"_high" for key,v in UPPER.items()}
SINGLE=(*prior.SINGLE,X,U,am.LF,"uniform")
ARMS=(*SINGLE,*RULES,*OLD.values())
COMPARE=[(a,b) for a in RULES for b in (R,am.P,am.M,X,RULES[a][0],RULES[a][1])]
COMPARE=list(dict.fromkeys(COMPARE+[(C,b) for b in (NO,HI,*ALT)]+list(OLD.items())))
TABLES=("quality","pairs","cost","admission","cuts","products","omitted","reflow","uplift","interaction","extremes")


def config(name="D113"):
    old=prior.config()
    return dict(name=name,retry_of="D113" if name!="D113" else None,program="one_branch.py",kind="analysis",parents=[*old["parents"],"D112"],
                samples=old["samples"],pred=old["pred"],decision="records/D113.md",
                code=[*old["code"],"handoff_band.py","tail_review.py","test_one_branch.py"],
                reserve_bytes=250_000_000,outputs=["summary.json","alarms.npz",*[t+".csv" for t in TABLES]],
                seed=p.SEED,resamples=p.REPS,rules={a:list(v) for a,v in RULES.items()},pairs=[list(t) for t in COMPARE])


def fit(x,z,g,low,high,w):
    """Max x is fitted per draw. No positive-weight calibration item exceeds it."""
    x,z=hb.vector(x),hb.vector(z)
    assert x.shape==z.shape and np.isfinite(g)
    code=(x>=g).astype(np.int8) if low else np.ones(len(x),np.int8)
    side,t=hb.fit((code,np.where(code==1,z,x)),w)
    top=np.max(np.broadcast_to(x,w.shape),axis=1,where=w>0,initial=-np.inf)
    assert np.isfinite(top).all() and ((side==0)|(side==1)).all()
    if not low:
        assert (side==1).all() and np.array_equal(t,p.thresholds(z,w))
    else:
        assert (t[side==0]<g).all()
    if not high:
        top[:]=np.inf
    return side,t,top


def replay(x,z,g,low,fitted):
    """Rows reaching stage 1 alone require z. On a collapsed product x decides and ranks."""
    x=hb.vector(x)
    side,t,top=fitted
    assert not np.isnan(top).any() and side.shape==t.shape==top.shape
    stage=np.ones((len(t),len(x)),np.int8)
    if low:
        stage[:,x<g]=0
    stage[x>top[:,None]]=2
    if (side==0).any():
        assert low
        stage[side==0]=2*(x>t[side==0,None])
    use=stage==1
    seen=ex._late(z,stage)
    hit=stage==2
    np.greater(seen,t[:,None],out=hit,where=use)
    return hit,stage


def call(x,g,low,high,side,t,top,read):
    """Single image, no second read on a terminal route."""
    if side==0:
        assert low and t<g
        return bool(x>t),int(2*(x>t)),(0,x)
    if high and x>top:
        return True,2,(2,x)
    if low and x<g:
        return False,0,(0,x)
    y=read()
    assert np.isfinite(y)
    return bool(y>t),1,(1,y)


def masks(y,tiny,timed):
    return dict(normal=~y,tiny=tiny,other=y&~tiny,all=np.ones(len(y),bool),timed=timed)


def uplift(query,y,stage,flag,raw,tiny,timed):
    """Holding the continuation slots fixed, compare both scores to their own permutations."""
    groups=[s["group_id"] for s in query]
    active=stage==1
    def gain(dec):
        v=hb.shuffled(dec,active,groups)
        expect=np.where(y,v,1.-v)
        return (dec==y).astype(float)-expect
    a,b=gain(flag),gain(raw)
    assert not np.any(a[~active]) and not np.any(b[~active])
    for key,m in masks(y,tiny,timed).items():
        q=m&active
        yield dict(size=key,population=int(m.sum()),calls=int(q.sum()),y_matched=float(a[q].sum()),
                   x_matched=float(b[q].sum()),difference=float((a[q]-b[q]).sum()),
                   **ds.outcome(q,y,flag,raw))


def product(d,name,rows,ai,ci,scores,gate,timed,rng):
    query=[rows[i] for i in ai]
    cal=[rows[i] for i in ci]
    assert all(r["role"]=="calibration" and not r["label"] for r in cal)
    assert all(r["role"]=="A" for r in query)
    w=p.weights(query,rng[0])[0][:p.BASE]
    wc=p.weights(cal,rng[1])[0][:p.BASE]
    y=np.array([s["label"] for s in query],bool)
    tiny=np.array([s["tiny"] for s in query],bool)
    m=(tiny,y,~y)
    den=np.column_stack([w[:,m0].sum(1) for m0 in m])
    valid=(den[:,1]>0)&(den[:,2]>0)
    totals,point,flags={},{},{}
    out=defaultdict(list)
    prefix=dict(dataset=d,product=name)
    def add(a,hit,auc):
        assert hit.shape==w.shape and hit.dtype==bool and a not in totals
        assert np.array_equal(np.isfinite(auc),valid)
        n=np.column_stack([(w[:,j]*hit[:,j]).sum(1) for j in m])
        totals[a]=(np.column_stack((n,np.nan_to_num(auc))),np.column_stack((den,valid)))
        point[a]=hit[0].copy()
        flags[a]=hit
        out["products"].append(dict(**prefix,arm=a,**dict(zip(ds.STATS,n[0].tolist(),strict=True)),
            **dict(zip(ds.DEN,den[0].tolist(),strict=True)),auc=float(auc[0]) if valid[0] else None))
    for a in SINGLE:
        arr=scores[a]
        hit=arr[ai]>p.thresholds(arr[ci],wc)[:,None]
        add(a,hit,p.auc(arr[ai],y,w)[0])
    h=scores[X][ai]>=gate
    assert np.array_equal(scores[R][ai],np.where(h,scores[U][ai],scores[am.LF][ai]))
    for a,(early,late,low,high) in RULES.items():
        x,z=scores[early],scores[late]
        side,t,top=fit(x[ci],z[ci],gate,low,high,wc)
        alarm,stage=replay(x[ai],z[ai],gate,low,(side,t,top))
        if low:
            assert not np.any((stage==1)&~h)
        if a==C:
            constant=fit(x[ci],x[ci],gate,True,True,wc)
            identity,order=replay(x[ai],x[ai],gate,True,constant)
            assert np.array_equal(identity,flags[X])
            assert np.array_equal(ex.auc(x[ai],x[ai],order,y,w),p.auc(x[ai],y,w)[0],equal_nan=True)
        for j,i in enumerate(ai):
            used=[]
            def read():
                used.append(i)
                return z[i]
            hit,route,key=call(x[i],gate,low,high,side[0],t[0],top[0],read)
            assert hit==alarm[0,j] and route==stage[0,j] and used==([i] if route==1 else [])
            assert hit==(key>(side[0],t[0]))
        add(a,alarm,ex.auc(x[ai],z[ai],stage,y,w))
        # Point calibration identity and strict equality audit, using actual zero-exit samples.
        hc,sc=replay(x[ci],z[ci],gate,low,(side[:1],t[:1],top[:1]))
        calkeys=[(0,u) if low and u<gate else (1,v) for u,v in zip(x[ci],z[ci],strict=True)]
        cut=sorted(calkeys)[len(ci)-len(ci)//20-1]
        assert (side[0],t[0])==cut and np.array_equal(hc[0],[q>cut for q in calkeys])
        row=dict(**prefix,arm=a)
        out["cuts"].append(dict(**row,early=early,late=late,gate=gate if low else None,
                               stage=int(side[0]),t=float(t[0]),top=float(top[0]) if high else None,
                               cal_n=len(ci),cal_calls=int((sc==1).sum()),cal_fp=int(hc.sum()),
                               ties=sum(q==cut for q in calkeys),collapsed_draws=int((side[1:]==0).sum())))
        # The counterfactual "continue" uses this rule's own second-stage threshold.
        cont=z[ai]>t[0] if side[0]==1 else alarm[0]
        for q in prior.per_cost(query,alarm[0],stage[0],cont,y,tiny,timed[ai]):
            out["cost"].append(dict(**row,**q))
        for q in uplift(query,y,stage[0],alarm[0],point[early],tiny,timed[ai]):
            out["uplift"].append(dict(**row,**q))
        if a in (NO,C):
            fixed=(h&point[R])|(x[ai]>top[0])
            for key,mask in masks(y,tiny,timed[ai]).items():
                for group,b in (("L",~h),("H",h)):
                    q=mask&b
                    before=point[R]
                    mid=fixed
                    after=point[a]
                    count=lambda v:int(np.count_nonzero(v&q))
                    out["reflow"].append(dict(**row,size=key,branch=group,n=int(q.sum()),
                        parent=count(before),fixed=count(mid),actual=count(after),
                        direct_up=count(mid&~before),direct_down=count(~mid&before),
                        refit_up=count(after&~mid),refit_down=count(~after&mid),
                        cancelled=count((before==after)&(before!=mid)),
                        changed=count(before!=after),same_score_new_alarm=count(h&(before!=after)&(x[ai]<=top[0]))))
        if a in OLD:
            teacher=am.P if a!=HI else R
            assert teacher==late
            t0,l,r=ex.bounds(x[ci],z[ci],wc)
            old,used=ex.apply(x[ai],z[ai],t0,l,r,"high")
            assert np.array_equal(t,t0) and (r<=top).all()
            assert np.all(flags[teacher]<=alarm) and np.all(alarm<=old)
            assert np.all((stage==2)<=(used==2))
            add(OLD[a],old,ex.auc(x[ai],z[ai],used,y,w))
            for key,mask in masks(y,tiny,timed[ai]).items():
                n=lambda v:int(np.count_nonzero(v&mask))
                out["extremes"].append(dict(**row,size=key,n=int(mask.sum()),teacher=n(point[teacher]),
                    blind_added=n(alarm[0]&~point[teacher]),conditioned_added=n(old[0]&~point[teacher]),
                    only_conditioned=n(old[0]&~alarm[0]),only_blind=n(alarm[0]&~old[0]),
                    blind_exit=n(stage[0]==2),conditioned_exit=n(used[0]==2)))
    return totals,point,out


def pool(tables):
    for name,extra in (("cost",()),("reflow",("branch",)),("uplift",()),("extremes",())):
        axes=("dataset","arm","size",*extra)
        for k,batch in p.bucket(tables[name],lambda r:tuple(r[s] for s in axes)).items():
            r=dict(zip(axes,k,strict=True),product="*")
            r.update({c:sum(j[c] for j in batch) for c in batch[0] if c not in r})
            tables[name].append(r)


def aggregate(parts,rows,tables,seen):
    for d in am.DS:
        totals=ds.amounts(parts[d],ARMS)
        idx=np.array([i for i,r in enumerate(rows) if r["role"]=="A" and r["dataset"]==d])
        y=np.array([rows[i]["label"] for i in idx],bool)
        tiny=np.array([rows[i]["tiny"] for i in idx],bool)
        for a in ARMS:
            num,den,v=totals[a]
            assert tuple(den[0,[2,1,0]])==am.COUNTS[d]
            assert am.count(seen[a][idx]==1,y,tiny)==tuple(num[0,[2,1,0]])
            for j,m in enumerate(ds.END):
                tables["quality"].append(dict(dataset=d,arm=a,metric=m,numerator=float(num[0,j]),
                                              denominator=int(den[0,j]),**p.interval(v[:,j])))
        for a,b in COMPARE:
            for j,m in enumerate(ds.END):
                change=totals[a][2][:,j]-totals[b][2][:,j]
                r=dict(dataset=d,candidate=a,reference=b,metric=m,**p.interval(change))
                if j<3:
                    r.update(ds.outcome((tiny,y,~y)[j],y,seen[a][idx]==1,seen[b][idx]==1))
                    assert abs((r["rescued"]-r["lost"])*(1 if j!=2 else -1)*100/r["n"]-change[0])<1.e-10
                tables["pairs"].append(r)
        tables["omitted"].extend(ds.omit_rows(parts[d],ARMS,d))
        for j,m in enumerate(ds.END):
            b,l,h,c=[totals[k][2][:,j] for k in (R,NO,HI,C)]
            for key,effect in (("skip_l",.5*(l-b+c-h)),("above_max",.5*(h-b+c-l)),("interaction",c-l-h+b)):
                tables["interaction"].append(dict(dataset=d,metric=m,effect=key,**p.interval(effect)))
    pool(tables)
    pairs={(r["dataset"],r["candidate"],r["reference"],r["metric"]):r for r in tables["pairs"]}
    cost={(r["dataset"],r["arm"],r["size"]):r for r in tables["cost"] if r["product"]=="*"}
    for a in RULES:
        for d in am.DS:
            def check(b,conservative=False):
                for m,limit in p.LIMIT.items():
                    v=pairs[d,a,b,m]["point" if not conservative else ("hi" if limit>0 else "lo")]
                    if v is None or (v>limit+1.e-10 if limit>0 else v<limit-1.e-10):
                        return False
                return True
            batch=cost[d,a,"all"]
            timed=cost[d,a,"timed"]
            quarter=4*timed["calls"]<=3*timed["n"]
            ok=check(R) and check(am.P)
            tables["admission"].append(dict(dataset=d,arm=a,r69_ok=check(R),p61_ok=check(am.P),
                ci_ok=check(R,True) and check(am.P,True),skipped=batch["n"]-batch["calls"],n=batch["n"],
                timed_skip=timed["n"]-timed["calls"],timed_n=timed["n"],quarter=quarter,
                majority=timed["calls"]*2<timed["n"],net_correct=batch["net_correct"],
                potential=quarter and ok and batch["net_correct"]>1.e-9))


def main(path):
    state=st.get(path)
    assert state["config"]==config(state["name"])
    rows,fields,timed,ids=prior.inputs(state)
    assert st.info("D112")[1]["receipts"]["R69"]==state["receipts"]["R69"]
    assert st.info("D112")[1]["code"]["tail_review.py"]==state["code"]["tail_review.py"]
    _,data=am.reload()
    assert np.array_equal(data["ids"],ids)
    fields.update({a:data["scores"][:,am.INDEX[a]] for a in (U,am.LF,"uniform")})
    fits=st.get(st.path_for("G66","out/fits.json"))
    rng=[np.random.default_rng(q) for q in np.random.SeedSequence(p.SEED).spawn(2)]
    seen={a:np.zeros(len(rows),np.int8) for a in ARMS}
    tables=defaultdict(list)
    parts=defaultdict(dict)
    for d,name,ai,ci in am.grouped(rows):
        st.check_stop()
        g=fits[d+"/"+name]["typical"]["rules"]["uen"]["mad"]["cut"]
        part,flags,block=product(d,name,rows,ai,ci,fields,g,timed,rng)
        assert set(part)==set(flags)==set(seen)
        parts[d][name]=part
        for a,v in flags.items():
            seen[a][ai]=2*v.astype(np.int8)-1
        for k,v in block.items():
            tables[k].extend(v)
    aggregate(parts,rows,tables,seen)
    count=ds.verify_previous(tables,seen,ids)
    with np.load(st.path_for("D112","out/alarms.npz"),allow_pickle=False) as z:
        assert np.array_equal(z["ids"],ids)
        old=list(z["methods"])
        for a in (*prior.SINGLE,*OLD.values()):
            assert np.array_equal(seen[a],z["alarms"][:,old.index(a)]),a
    actual={(r["dataset"],r["arm"],r["metric"]):r for r in tables["quality"]}
    matches=0
    with st.path_for("D112","out/quality.csv").open() as f:
        for r in csv.DictReader(f):
            k=r["dataset"],r["arm"],r["metric"]
            if k in actual:
                assert all(str(render(actual[k][c]))==r[c] for c in ("numerator","denominator","point","lo","hi","valid")),k
                matches+=1
    assert matches==8*(len(prior.SINGLE)+len(OLD)) and set(tables)==set(TABLES)
    out=path.parent/"out"
    out.mkdir()
    for name,t in tables.items():
        output(out,name,t)
    np.savez(out/"alarms.npz",ids=ids,methods=np.array(list(seen)),alarms=np.column_stack(list(seen.values())))
    p.write(out/"summary.json",dict(rows={k:len(v) for k,v in tables.items()},controls_D96=count,
            controls_D112=matches,images=len(rows),seed=p.SEED,resamples=p.REPS,arms=list(seen)))


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    e=Export(tag)
    e.source(tag,"summary.json")
    for key in TABLES:
        if key=="products":
            continue
        if key in ("cost","reflow","uplift","extremes"):
            subset(e,tag,key,lambda r:r["product"]=="*")
        else:
            subset(e,tag,key)
    e.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        with st.lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
