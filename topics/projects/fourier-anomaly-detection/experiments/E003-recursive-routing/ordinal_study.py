"""D143. Test monotone scalar additivity within the recorded grids. No new predictions."""
import csv
import math
from pathlib import Path
import sys

import numpy as np
import scipy

import anchor_dose_study as parent
import anchor_dose_stats as prior
import ordinal_grid as og
import propagation_stats as ps
import swap_effects as group
import study as st
from control import digest, get, lock, put

TABLES = ("rates", "partition", "products")
COUNTS = {"VisA":487,"MVTec":59}
OLD = "D142j"


def config(name):
    prev = parent.config(OLD,"R142a")
    return dict(prev,name=name,program="ordinal_study.py",decision="records/D143.md",
                parents=prev["parents"]+[OLD],code=sorted(set(prev["code"]+[
                prev["decision"],prev["program"],"ordinal_grid.py","test_ordinal_grid.py",
                "test_ordinal_study.py","reference_tables.py","review_tables.py","designs.py"])),
                radii=[str(e) for e in og.EPS],reserve_bytes=100_000_000,
                outputs=["summary.json",*(k+".csv" for k in TABLES)])


def load(state):
    cfg = state["config"]
    assert cfg==config(state["name"]) and (cfg["seed"],cfg["resamples"])==(42,2000)
    root,src,verify,_ = st.info(OLD)
    assert state["parents"]==src["parents"]+[root.name]
    assert state["receipts"]==dict(src["receipts"],D142j=verify["receipt"])
    assert src["config"]==parent.config(OLD,"R142a") and state["samples"]==src["samples"]
    assert all(state["code"][k]==src["code"][k] for k in [
        *src["config"]["code"],src["config"]["program"],src["config"]["decision"]])
    # Rebuild the complete original denominator from signed, accepted sources.
    data = parent.pe.load(cfg)
    mix = parent.baseline.join(data,parent.stream(cfg["mix"]))
    assert mix==dict(images=566,replays=5650,crossed=4520,skipped=2)
    obs = parent.add(data,parent.stream(cfg["dose"]))
    prev = get(st.path_for(OLD,"out/summary.json"))
    assert obs==prev["proof"] and prev["job"]==cfg["dose"]=="R142a"
    assert prev["id_hash"]==digest([r["id"] for r in data])
    with st.path_for(OLD,"out/effects.csv").open() as fp:
        target = {(r["dataset"],int(r["donor"])):r for r in csv.DictReader(fp)
                  if r["group"]=="hit" and r["component"]=="interaction"}
    assert len(target)==4 and len(data)==12221
    return data,target


def collect(data,reps,seed):
    buckets,swaps=ps._index(data)
    rng=np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    assert {ds for ds,_ in buckets}==set(COUNTS)
    for ds in sorted(COUNTS):
        products=[]
        labels=[]
        ids=[]
        grids=[[],[]]
        weights=[]
        for _,key in sorted(k for k in buckets if k[0]==ds):
            products.append(key)
            a=buckets[ds,key]["A"]
            w=group._weights(a,reps,rng)
            use=[]
            for i,row in enumerate(a):
                if not row["tiny"]:
                    continue
                x,y=(swaps[row["id"]][j] for j in (0,1))
                for z in (x,y):
                    prior._validate(row,z)
                assert x["donor"]==0 and y["donor"]==1
                assert x["status"]==y["status"] and x["hits"]["R"]==y["hits"]["R"]
                if x["status"]!="ok" or x["hits"]["R"]==0:
                    continue
                for g,z in zip(grids,(x,y),strict=True):
                    g.append(prior._grid(row,z))
                use.append(i)
                ids.append(row["id"])
                labels.append(key)
            weights.append(w[:,use])
        assert len(set(ids))==len(ids)==COUNTS[ds]
        assert prior.ANCHORS==("Q","T","t","C","c")
        yield ds,products,np.array(labels),np.array(grids,float),np.concatenate(weights,axis=1),digest(ids)


def effects(x):
    delta=x[:,1]-x[:,3]-x[:,2]+x[:,4]
    return dict(score=delta[:,1]-delta[:,2],treated_shift=delta[:,2]-delta[:,0])


def total(weights, values, den):
    return group._interval(group._weighted(weights,np.ascontiguousarray(values,dtype=float)),den,1.)


def decompose(out, meta, array, flags, w, den, truth):
    for metric,tag in (("score","score_only"),("treated_shift","shift_only")):
        values=effects(array)[metric]
        full=total(w,values,den)
        assert full["valid"]==int(truth["valid"]) and len(values)==int(truth["used"])
        for field in ("point","lo","hi"):
            key=metric if field=="point" else metric+"_"+field
            assert math.isclose(full[field],float(truth[key]),abs_tol=1e-10)
        for rule in ("incompatible",tag):
            row=dict(meta,metric=metric,rule=rule,images=len(values),rejected=int(flags[rule].sum()))
            for label,subset in (("all",np.ones(len(values),bool)),("outside",flags[rule]),("inside",~flags[rule])):
                piece=values*subset
                interval=total(w,piece,den)
                row[label]=interval["point"]
                row[label+"_lo"]=interval["lo"]
                row[label+"_hi"]=interval["hi"]
                row[label+"_absolute"]=float(np.abs(piece).mean())
            for key in ("","_absolute"):
                assert math.isclose(row["all"+key],row["outside"+key]+row["inside"+key],abs_tol=1e-12)
            out.append(row)


def rates(out, scope, flags, labels, products, w, den):
    for measure,mask in flags.items():
        assert mask.dtype==bool and mask.shape==(len(labels),)
        rng=group._interval(group._weighted(w,mask.astype(float)),den,100.)
        drops=[]
        for key in products:
            keep=labels!=key
            a,b=int(mask[~keep].sum()),int((~keep).sum())
            k,n=int(mask[keep].sum()),int(keep.sum())
            rate=100*k/n if n else None
            if n:
                drops.append(rate)
            if measure in ("incompatible","score_only","shift_only"):
                out["products"].append(dict(scope,measure=measure,product=key,count=a,used=b,
                    omitted_count=k,omitted_n=n,omitted_pp=rate))
        out["rates"].append(dict(scope,measure=measure,n=len(mask),count=int(mask.sum()),**rng,
                  omit_min=min(drops) if drops else None,omit_max=max(drops) if drops else None,
                  positive_products=sum(bool(mask[labels==k].any()) for k in products)))


def summarize(out, ds, products, labels, grids, w, target, stop, audit):
    n=len(labels)
    den=w.sum(1)
    assert grids.shape==(2,n,5,3) and np.all(w[0]==1) and den[0]==n
    previous={}
    checks=0
    for eps in og.EPS:
        meta=dict(dataset=ds,epsilon=str(eps))
        both=[]
        for j,g in enumerate(grids):
            stop()
            flags=og.evaluate(g,eps)
            if audit:
                # Independent general LP only checks the fixed full-grid decision.
                for k,table in enumerate(g):
                    if k%80==0:
                        stop()
                    assert og.linear_fits(table,eps)!=bool(flags["incompatible"][k])
                    checks+=1
            for key,mask in flags.items():
                if key!="higher_only" and (j,key) in previous:
                    assert not (mask & ~previous[j,key]).any()
                previous[j,key]=mask
            both.append(flags)
            scope=dict(meta,donor=str(j))
            rates(out,scope,flags,labels,products,w,den)
            decompose(out["partition"],scope,g,flags,w,den,target[ds,j])
        for name,op in (("both",np.logical_and),("either",np.logical_or)):
            tests={k:op(both[0][k],both[1][k]) for k in both[0]}
            rates(out,dict(meta,donor=name),tests,labels,products,w,den)
    return checks


def main(path):
    state=get(path)
    data,target=load(state)
    out={k:[] for k in TABLES}
    cfg=state["config"]
    included={}
    checks=0
    for ds,products,labels,grids,w,source in collect(data,cfg["resamples"],cfg["seed"]):
        st.check_stop()
        included[ds]=source
        checks+=summarize(out,ds,products,labels,grids,w,target,st.check_stop,True)
    assert checks==2*len(og.EPS)*sum(COUNTS.values()) and set(included)==set(COUNTS)
    folder=path.parent/"out"
    folder.mkdir()
    for k,table in out.items():
        assert table
        parent.pe.tables_to_csv(folder/(k+".csv"),table)
    put(folder/"summary.json",dict(source=state["receipts"],samples=state["samples"],included=included,
        counts=COUNTS,solver_checks=checks,scipy=scipy.__version__,primary="1/16",
        seed=cfg["seed"],resamples=cfg["resamples"],sizes={k:len(v) for k,v in out.items()}),new=True)


def export(tag):
    from reference_tables import Export
    from review_tables import subset
    out=Export(tag)
    out.source(tag,"summary.json")
    for k in TABLES:
        subset(out,tag,k)
    out.end()


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        from designs import write
        write(sys.argv[2],config(sys.argv[2]))
    elif sys.argv[1]=="export":
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(Path(sys.argv[1]))
