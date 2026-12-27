"""D120. Sensitivity to the family of simple comparators in a retrospective development set."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

import action_matrix as am
from carrier_source import stream
import detector_score as ds
import paired as p
import study as st
from tables import output

R="r69_mad"
ANCHORS=("A192","AP192","ag","uniform")
START=(*ANCHORS,"mean","ff","af","fg")
SUB=tuple(f"ag_{method}_{n}" for n in (4,8,16) for method in ("random","cover"))
REPEAT=("ag_random_8_s314159","ag_random_16_s314159")
SIMPLE=(*START,*SUB,*REPEAT)
ARMS=(*SIMPLE,am.M,am.P,R)
POOLS={"anchors":len(ANCHORS),"extended":len(SIMPLE)}
TARGET=ARMS.index(R)
NAMES=(*am.DS,"equal")
METRICS=tuple(p.LIMIT)
BIND=[("R01","S01",(*START,am.M,am.P)),("R03","S03",SUB),
      ("R13","S13",REPEAT),("R69","S66",(R,))]
TABLES=("quality","pairs","sensitivity","wins","omitted","envelope")
assert tuple(a for _,_,arms in BIND for a in arms if a in SIMPLE)==SIMPLE
assert METRICS==("tiny_recall","recall","fpr")


def config(name="D120"):
    return dict(name=name,kind="analysis",program="baseline_stress.py",decision="records/D120.md",
        parents=[k for a,b,_ in BIND for k in (a,b)],pred=[a for a,b,_ in BIND],
        samples=["A","calibration"],seed=p.SEED,resamples=p.REPS,arms=list(ARMS),pools=POOLS,
        reserve_bytes=200_000_000,code=["test_baseline_stress.py","carrier_source.py","paired.py",
          "detector_score.py","action_matrix.py","tables.py","STATS.md","reference_tables.py","review_tables.py"],
        outputs=["summary.json",*(k+".csv" for k in TABLES)])


def inputs(state):
    assert all(st.sha(st.manifest(k))==v for k,v in state["samples"].items())
    _,rows=am.manifest()
    ids={r["id"]:i for i,r in enumerate(rows)}
    assert len(ids)==len(rows)==12221
    data=np.full((len(rows),len(ARMS)),np.nan)
    original={}
    endpoints={}
    for pred,phase,arms in BIND:
        st.check_stop()
        for r in stream(pred,arms):
            i,j=ids[r["id"]],ARMS.index(r["arm"])
            assert r["role"]==rows[i]["role"] and r["sha256"]==rows[i]["sha256"]
            assert np.isnan(data[i,j]) and np.isfinite(r["score"]) and r["score"]==r["yes"]-r["no"]
            assert len(set(r["selected"]))==len(r["selected"])==192
            data[i,j]=r["score"]
        official=st.get(st.path_for(phase,"out/summary.json"))
        assert official["split"]=="A" and official["resamples"]==p.REPS and official["seed"]==p.SEED
        def alias(arm):
            return R if arm==am.CUT else arm
        for r in official["quality"]:
            a=alias(r["arm"])
            if a in arms:
                key=r["dataset"],a
                assert key not in endpoints
                endpoints[key]=r
        detail=st.get(st.path_for(phase,"out/details.json"))
        for prod in detail["products"]:
            q={alias(r["arm"]):r for r in prod["quality"]}
            for a in arms:
                key=(*p.product(prod),a)
                assert key not in original
                original[key]=(prod["thresholds"][am.CUT if a==R else a]["point"],
                               [q[a]["numerator"][m] for m in METRICS])
        del detail
    assert np.isfinite(data).all() and len(original)==27*len(ARMS) and len(endpoints)==2*len(ARMS)
    return rows,data,original,endpoints


def measure(rows,data,original):
    rng=[np.random.default_rng(x) for x in np.random.SeedSequence(p.SEED).spawn(2)]
    parts={}
    calls=np.zeros_like(data,dtype=bool)
    for d,k,ai,ci in am.grouped(rows):
        st.check_stop()
        query=[rows[j] for j in ai]
        w=p.weights(query,rng[0])[0][:p.BASE]
        wc=p.weights([rows[j] for j in ci],rng[1])[0][:p.BASE]
        y=np.array([r["label"] for r in query],bool)
        tiny=np.array([r["tiny"] for r in query],bool)
        masks=(tiny,y,~y)
        num=np.empty((p.BASE,len(ARMS),3),np.int64)
        for j,a in enumerate(ARMS):
            t=p.thresholds(data[ci,j],wc)
            hit=data[ai,j]>t[:,None]
            calls[ai,j]=hit[0]
            for m,mask in enumerate(masks):
                num[:,j,m]=np.sum(w[:,mask]*hit[:,mask],axis=1)
            cutoff,counts=original.pop((d,k,a))
            assert t[0]==cutoff and np.array_equal(num[0,j],counts),(d,k,a)
        den=np.column_stack([w[:,m].sum(1) for m in masks])
        assert (num<=den[:,None,:]).all()
        parts[d,k]=(num,den,ai)
    assert not original
    return parts,calls


def totals(parts):
    return tuple(np.stack([sum(z[i] for (db,_),z in parts.items() if d==db) for d in am.DS])
                 for i in (0,1))


def percent(num,den):
    """Rows indexed by dataset, paired draw, method, endpoint."""
    assert (den>0).all()
    v=100*p.divide(num,den[:,:,None,:])
    return np.concatenate([v,v.mean(axis=0,keepdims=True)],axis=0)


def choose(num,den,n):
    """Order the equal-dataset rates by exact, common-denominator integer numerators."""
    assert num.shape[0]==den.shape[0]==2 and (den>0).all()
    assert num.dtype.kind in "iu" and den.dtype.kind in "iu"
    assert num.shape[2]>=n>0 and (num>=0).all() and (num<=den[:,:,None,:]).all()
    assert den.max() < 10**8
    x=(num[:,:,:n].astype(np.int64)*den[::-1,:,None,:]).sum(0)
    idx=np.broadcast_to(np.arange(n),x.shape[:2])
    return np.lexsort((idx,-x[:,:,1],x[:,:,2],-x[:,:,0]),axis=1)[:,0]


def rivals(parts,num,den,n):
    winners=choose(num,den,n)
    ref=np.empty((2,num.shape[1],3,3),np.int64)
    ref[:,:,0]=num[:,:,winners[0]]
    ref[:,:,1]=num[:,np.arange(len(winners)),winners]
    ref[:,:,2]=0
    omissions={}
    for key,(a,b,_) in parts.items():
        j=am.DS.index(key[0])
        tn,td=num.copy(),den.copy()
        tn[j]-=a
        td[j]-=b
        selected=choose(tn,td,n)
        ref[j,:,2]+=a[np.arange(len(winners)),selected]
        omissions[key]=selected
    return ref,winners,omissions


def moves(rows,calls,opponent,mask0):
    y=np.array([r["label"] for r in rows],bool)
    tiny=np.array([r["tiny"] for r in rows],bool)
    for j,mask in enumerate((tiny,y,~y)):
        yield ds.outcome(mask0&mask,y,calls[:,TARGET],opponent)


def compare(rows,parts,calls,endpoints):
    num,den=totals(parts)
    v=percent(num,den)
    delta=v[:,:,TARGET:TARGET+1]-v[:,:,:TARGET]
    # One non-studentized simultaneous scale in percentage points. Do not
    # interpret it as correcting the preceding, unobserved search process.
    deviations=np.abs(delta[:,1:,:len(SIMPLE)]-delta[:,:1,:len(SIMPLE)]).max(axis=(0,2,3))
    radius=float(np.percentile(deviations,95))
    out=defaultdict(list)
    out["envelope"].append(dict(draws=len(deviations),arms=len(SIMPLE),cells=9*len(SIMPLE),
        p50=float(np.percentile(deviations,50)),p95=radius,p99=float(np.percentile(deviations,99))))
    idx=[np.array([r["role"]=="A" and r["dataset"]==d for r in rows]) for d in am.DS]
    for i,d in enumerate(NAMES):
        for j,a in enumerate(ARMS):
            counts=list(moves(rows,calls,calls[:,j],idx[i])) if i<2 else []
            for k,m in enumerate(METRICS):
                z=dict(dataset=d,arm=a,metric=m,**p.interval(v[i,:,j,k]))
                if i<2:
                    base=endpoints[d,a]
                    z.update(hit=int(num[i,0,j,k]),den=int(den[i,0,k]))
                    assert (z["hit"],z["den"])==(base["numerator"][m],base["denominator"][m])
                    assert all(z[s]==base[m][s] for s in ("lo","hi","point","valid"))
                out["quality"].append(z)
                if a!=R:
                    r=dict(dataset=d,candidate=R,reference=a,metric=m,**p.interval(delta[i,:,j,k]))
                    if j<len(SIMPLE):
                        r.update(sim_lo=r["point"]-radius,sim_hi=r["point"]+radius)
                    if counts:
                        r.update(counts[k])
                    out["pairs"].append(r)
    for title,n in POOLS.items():
        ref,winner,omitted=rivals(parts,num,den,n)
        q=percent(ref,den)
        observed=calls[:,winner[0]].copy()
        by_leave=observed.copy()
        for (d,k),sel in omitted.items():
            ai=parts[d,k][2]
            by_leave[ai]=calls[ai,sel[0]]
            out["omitted"].append(dict(pool=title,dataset=d,removed=k,winner=ARMS[sel[0]],
                n=len(ai),same_as_full=bool(sel[0]==winner[0]),
                retained_vs_full_point_draws=int(np.sum(sel[1:]==winner[0])),
                same_draw_winner=int(np.sum(sel[1:]==winner[1:])),selected_draws=int(np.sum(sel[1:]==sel[0]))))
        for a,k in enumerate(ARMS[:n]):
            out["wins"].append(dict(pool=title,arm=k,chosen=int(a==winner[0]),
                chosen_draws=int(np.sum(a==winner[1:])),omitted_wins=int(sum(s[0]==a for s in omitted.values()))))
        assert np.array_equal(q[:,0,0],q[:,0,1])
        assert np.all(q[2,:,1,0]>=q[2,:,0,0]-1.e-10)
        for j,method in enumerate(("fixed","reselect","leave_one_product")):
            for i,d in enumerate(NAMES):
                changes=list(moves(rows,calls,by_leave if j==2 else observed,idx[i])) if i<2 else []
                for k,m in enumerate(METRICS):
                    change=v[i,:,TARGET,k]-q[i,:,j,k]
                    z=dict(pool=title,method=method,opponent=ARMS[winner[0]] if j<2 else "by_product",
                           dataset=d,metric=m,ref_pp=float(q[i,0,j,k]),**p.interval(change))
                    if changes:
                        z.update(changes[k],ref_numerator=int(ref[i,0,j,k]),numerator=int(num[i,0,TARGET,k]))
                        sign=-1 if m=="fpr" else 1
                        assert z["rescued"]-z["lost"]==sign*(z["numerator"]-z["ref_numerator"])
                    out["sensitivity"].append(z)
    assert set(out)==set(TABLES)
    return out


def main(path):
    state=st.get(path)
    assert state["config"]==config(state["name"])
    rows,data,original,endpoints=inputs(state)
    parts,calls=measure(rows,data,original)
    st.check_stop()
    tables=compare(rows,parts,calls,endpoints)
    out=path.parent/"out"
    out.mkdir()
    for k,t in tables.items():
        output(out,k,t)
    p.write(out/"summary.json",dict(arms=list(ARMS),rows=len(rows),products=len(parts),checked=len(endpoints),
        seed=p.SEED,draws=p.REPS,tables={k:len(v) for k,v in tables.items()},source=state["receipts"]))


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    e=Export(tag)
    e.source(tag,"summary.json")
    for name in TABLES:
        subset(e,tag,name)
    e.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        with st.lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
