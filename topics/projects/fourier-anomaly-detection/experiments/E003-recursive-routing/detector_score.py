"""Fixed scalar and lexicographic detectors. Evaluate frozen signals, never learn from A."""
from __future__ import annotations

import csv
from collections import defaultdict
import numpy as np

import action_matrix as am
import handoff_band as hb
import paired as p
import study as st

END = ("tiny_recall", "recall", "fpr", "macro_auroc")
STATS = ("tiny_tp","tp","fp")
DEN = ("tiny","positive","normal")


def early(data, fields=("d8","d16","d8d16","PKB_p","PKB_m")):
    with np.load(st.path_for("D96","out/scores.npz"),allow_pickle=False) as z:
        assert np.array_equal(data["ids"],z["ids"])
        names=list(z["scorers"])
        assert len(set(names))==len(names)==z["readings"].shape[1]
        read={a:z["readings"][:,names.index(a)].copy() for a in fields}
    for arm in (am.P,am.M,am.FULL):
        read[arm]=data["scores"][:,am.INDEX[arm]].copy()
    return read


def array(x,n):
    assert isinstance(x,np.ndarray) and x.shape==(n,) and np.all(np.isfinite(x))
    assert x.dtype.kind in "iuf"
    return x.astype(np.float64,copy=False)


def rank_ties(starts, tie):
    """Order of two finite scalars. Ranks have no role in fitting the decision cutoff."""
    b=array(tie,len(starts))
    a=array(starts,len(b))
    return hb.ranks((a,b))


def measure_query(x,cal,wc,second=None,secondary_cal=None):
    """Return calibrated alarms, query-only order for AUC and observed tie information."""
    x=array(x,len(x))
    cal=array(cal,len(cal))
    if second is None:
        assert secondary_cal is None
        t=p.thresholds(cal,wc)
        assert t[0]==am.cut(cal) and np.isfinite(t).all()
        alarms=x>t[:,None]
        order=x
        higher=cal>t[0]
        eq_c=cal==t[0]
        eq_x=x==t[0]
        cut=float(t[0])
        nxt=None
    else:
        b=array(second,len(x))
        v=array(secondary_cal,len(cal))
        t,u=hb.fit((cal,v),wc)
        alarms=hb.alarm((x,b),(t,u))
        order=rank_ties(x,b)
        higher=hb.alarm((cal,v),(t[:1],u[:1]))[0]
        eq_c=(cal==t[0])&(v==u[0])
        eq_x=(x==t[0])&(b==u[0])
        cut,nxt=float(t[0]),float(u[0])
    m=int(higher.sum())
    assert m<=len(cal)//20<m+int(eq_c.sum())
    audit=dict(cut=cut,tie_cut=nxt,over_cal=m,equal_cal=int(eq_c.sum()),n_cal=len(cal),
               slots=len(cal)//20,primary_levels=len(np.unique(cal)),
               top_cal=int((cal==cal.max()).sum()),at_or_above_max=int((x>=cal.max()).sum()))
    return alarms,order,eq_x,audit


def bracket(cal,x,m):
    """Tail quota from calibration only. Keep ties together and bracket unattainable counts."""
    cal=array(cal,len(cal))
    x=array(x,len(x))
    assert 0<=m<len(cal)
    t=np.sort(cal)[len(cal)-m-1]
    below=int((cal>t).sum())
    above=int((cal>=t).sum())
    assert below<=m<above
    # A realizable quota is represented by its strict cutoff on the largest retained normal.
    left=x>t
    if below==m:
        return float(t),m,m,left,left.copy()
    return float(t),below,above,left,x>=t


def quota_rows(ds,prod,quota,arms,fields,ai,ci,y,tiny):
    for arm in arms:
        x=fields[arm]
        t,l,h,a,b=bracket(x[ci],x[ai],quota)
        assert (a<=b).all()
        for side,cnt,chosen in (("strict",l,a),("upper",h,b)):
            fp,tp,hit=am.count(chosen,y,tiny)
            yield dict(dataset=ds,product=prod,arm=arm,side=side,m=quota,cal_alerts=cnt,
                       exact=int(l==h),cut=t,n_cal=len(ci),tiny_tp=hit,tp=tp,fp=fp,
                       tiny=int(tiny.sum()),positive=int(y.sum()),normal=int((~y).sum()))


def rollup_quotas(rows):
    totals=[]
    for (ds,arm,side),block in p.bucket(rows,lambda r:(r["dataset"],r["arm"],r["side"])).items():
        record=dict(dataset=ds,product="*",arm=arm,side=side,products=len(block))
        for k in ("m","cal_alerts","exact","n_cal",*STATS,*DEN):
            record[k]=sum(r[k] for r in block)
        totals.append(record)
    return totals


def outcome(mask,y,alarm,ref):
    ba=alarm[mask]==y[mask]
    bb=ref[mask]==y[mask]
    n=int(mask.sum())
    got=int((ba&~bb).sum())
    lost=int((~ba&bb).sum())
    same=int((ba&bb).sum())
    wrong=int((~ba&~bb).sum())
    assert got+lost+same+wrong==n
    return dict(n=n,rescued=got,lost=lost,both_correct=same,both_wrong=wrong)


def one_product(query,cal,ai,ci,fields,split,rng,ds,prod,compare,quota):
    w=p.weights(query,rng[0])[0][:p.BASE]
    wc=p.weights(cal,rng[1])[0][:p.BASE]
    y=np.asarray([r["label"] for r in query],bool)
    tiny=np.asarray([r["tiny"] for r in query],bool)
    assert not (tiny&~y).any() and not any(r["label"] for r in cal)
    masks=(tiny,y,~y)
    den=np.column_stack([w[:,m].sum(1) for m in masks])
    assert w.shape==(p.BASE,len(ai)) and wc.shape==(p.BASE,len(ci))
    tables=defaultdict(list)
    result,seen,margins={},{},{}
    for arm in (*fields,*split):
        primary,tie=split.get(arm,(arm,None))
        x=fields[primary]
        other=(fields[tie][ai],fields[tie][ci]) if tie else (None,None)
        pred,rank,eq,cut=measure_query(x[ai],x[ci],wc,*other)
        assert pred.dtype==bool and pred.shape==w.shape
        num=np.stack([(w[:,m]*pred[:,m]).sum(1) for m in masks],axis=1)
        auc,valid=p.auc(rank,y,w)
        assert valid[0] or not (y.any() and (~y).any())
        result[arm]=(np.column_stack([num,np.nan_to_num(auc)]),np.column_stack([den,valid]))
        seen[arm]=pred[0].copy()
        margins[arm]=cut["over_cal"]
        meta=dict(dataset=ds,product=prod,arm=arm)
        info=dict(**dict(zip(STATS,num[0].tolist(),strict=True)),**dict(zip(DEN,den[0].tolist(),strict=True)))
        tables["products"].append(dict(**meta,**info,auc=float(auc[0]) if valid[0] else None))
        tables["ties"].append(dict(**meta,**cut,eq_normal=int(eq[~y].sum()),eq_tiny=int(eq[tiny].sum()),
                                   eq_other=int(eq[y&~tiny].sum()),**info))
    for a,b in compare:
        for key,mask in (("tiny",tiny),("normal",~y),("other",y&~tiny)):
            tables["changes"].append(dict(dataset=ds,product=prod,candidate=a,reference=b,
                                         size=key,**outcome(mask,y,seen[a],seen[b])))
    if quota:
        target,arms=quota
        tables["quota"].extend(quota_rows(ds,prod,margins[target],arms,fields,ai,ci,y,tiny))
    return result,seen,tables


def amounts(parts,names,skip=None):
    totals={}
    for a in names:
        tot=sum(block[a][0] for key,block in parts.items() if key!=skip)
        den=sum(block[a][1] for key,block in parts.items() if key!=skip)
        totals[a]=(tot,den,100*p.divide(tot,den))
    return totals


def omit_rows(parts,names,d):
    # Point estimates only, products including those without tiny defects are omitted in turn.
    totals={a:tuple(sum(r[a][j][0] for r in parts.values()) for j in (0,1)) for a in names}
    for prod,block in parts.items():
        for name in names:
            n=totals[name][0]-block[name][0][0]
            den=totals[name][1]-block[name][1][0]
            row=dict(dataset=d,omitted=prod,arm=name)
            row.update(dict(zip(STATS,map(int,n[:3]),strict=True)))
            row.update(dict(zip(DEN,map(int,den[:3]),strict=True)))
            row.update({k:100*float(n[j])/int(den[j]) if den[j]>0 else None for j,k in enumerate(END)})
            yield row


def evaluate(rows,fields,split,compare,quota=None):
    assert all(r["role"] in ("calibration","A") for r in rows)
    fields={a:array(x,len(rows)) for a,x in fields.items()}
    names=tuple(fields)+tuple(split)
    assert len(set(names))==len(names) and len(set(compare))==len(compare)
    rng=[np.random.default_rng(s) for s in np.random.SeedSequence(p.SEED).spawn(2)]
    tables=defaultdict(list)
    totals=defaultdict(dict)
    seen={a:np.zeros(len(rows),np.int8) for a in names}
    for ds,prod,ai,ci in am.grouped(rows):
        st.check_stop()
        result,alarms,profiles=one_product([rows[j] for j in ai],[rows[j] for j in ci],ai,ci,
                                    fields,split,rng,ds,prod,compare,quota)
        assert prod not in totals[ds]
        totals[ds][prod]=result
        for a,flag in alarms.items():
            seen[a][ai]=2*flag.astype(np.int8)-1
        for k,t in profiles.items():
            tables[k].extend(t)
    for d in am.DS:
        result=amounts(totals[d],names)
        take=np.asarray([i for i,r in enumerate(rows) if r["dataset"]==d and r["role"]=="A"],int)
        y=np.asarray([rows[j]["label"] for j in take],bool)
        tiny=np.asarray([rows[j]["tiny"] for j in take],bool)
        for a in names:
            num,den,v=result[a]
            assert tuple(den[0,[2,1,0]].astype(int))==am.COUNTS[d]
            assert am.count(seen[a][take]==1,y,tiny)==tuple(num[0,[2,1,0]].astype(int))
            for j,m in enumerate(END):
                tables["quality"].append(dict(dataset=d,arm=a,metric=m,numerator=float(num[0,j]),
                                              denominator=int(den[0,j]),**p.interval(v[:,j])))
        for a,b in compare:
            delta=result[a][2]-result[b][2]
            for j,m in enumerate(END):
                row=dict(dataset=d,candidate=a,reference=b,metric=m,**p.interval(delta[:,j]))
                if j<3:
                    mask=(tiny,y,~y)[j]
                    v=outcome(mask,y,seen[a][take]==1,seen[b][take]==1)
                    assert (v["rescued"]-v["lost"])*(1 if j!=2 else -1)==int(result[a][0][0,j]-result[b][0][0,j])
                    row.update(v)
                tables["pairs"].append(row)
        tables["omitted"].extend(omit_rows(totals[d],names,d))
    for (ds,a,b,size),group in p.bucket(tables["changes"],lambda r:tuple(r[k] for k in
                                    ("dataset","candidate","reference","size"))).items():
        tables["changes"].append(dict(dataset=ds,product="*",candidate=a,reference=b,size=size,
                  **{k:sum(r[k] for r in group) for k in ("n","rescued","lost","both_correct","both_wrong")}))
    if quota:
        tables["quota"].extend(rollup_quotas(tables["quota"]))
    return tables,seen


def verify_previous(tables,seen,ids):
    from tables import render
    def load(tag,key):
        with st.path_for(tag,"out/"+key+".csv").open(newline="") as f:
            return list(csv.DictReader(f))
    old=load("D96","quality")
    current={(r["dataset"],r["arm"],r["metric"]):r for r in tables["quality"]}
    n=0
    for r in old:
        k=r["dataset"],r["arm"],r["metric"]
        if k in current:
            for col in ("numerator","denominator","point","lo","hi","valid"):
                assert str(render(current[k][col]))==r[col],(k,col)
            n+=1
    with np.load(st.path_for("D96","out/scores.npz"),allow_pickle=False) as z:
        assert np.array_equal(z["ids"],ids)
        matched=0
        for j,a in enumerate(z["methods"]):
            if a in seen:
                assert np.array_equal(seen[a],z["alarms"][:,j])
                matched+=1
    assert n==len(am.DS)*len(END)*matched and matched>=2
    return n
