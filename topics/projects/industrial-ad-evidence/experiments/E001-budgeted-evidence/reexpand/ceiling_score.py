"""DINO58a. Exact admission counts, alarm effects and paired permutation controls."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from reexpand.allocation import labels,margin
from reexpand.ceiling import ceiling,evaluate,shuffled
from reexpand.robust import block,chances,fixed_metrics
from reexpand.sensitivity import FIX,BENCH,joint_delta,avg
from reexpand.split_cross import draw,BOOT
from scorecard import read,parents,table,metric,dump_metrics
from validationcost.law import ranklaw

BASE=BENCH["mean11"]
VALUES=(0,1,2,3,4)
AUX=("calls","normal_calls","tiny_calls","positive_calls","R30c_calls","T_calls","T_neg","T_tiny","T_called_positives",
     "T_half512","R30_half512","R30c_fp","R30c_micro","R30_tp","T_tp","T_fpr","mean_pos","mean_pairs","donor_changed")
TARGETS=("half","micro","fp","tp")
PARTS=("query","donor","both")
PAIR=("half","micro","fp","tp","half_up","half_down","micro_up","micro_down","fp_up","fp_down")
EXTRA=("half","micro","fp","tp","calls","normal_calls","tiny_calls","positive_calls")


def arms(aligned):
    yield "full",None
    for k in (1,2):
        x=margin(ceiling(aligned,k))
        for width in VALUES:
            yield f"top{k}.{width}",x+width


def audit(early,y,dev,pos,tiny,quality):
    n=len(pos)
    vals=np.minimum(early,y)
    q=quality[:,1,1]
    refs=vals[-56:]
    z=y[dev]
    x=early[dev]
    t=y[-56:]
    c=early[-56:]
    calls=chances(x,refs,30,2)
    true=chances(vals[dev],refs,30,2)
    paid=chances(z,t,30,2)
    # First keep the old thresholds and apply the new rule to queries only.
    gate=chances(vals[dev],t,30,2)
    # Then switch donor cutoffs only. Each paired draw has the same 30 donors.
    recal=chances(z,refs,30,2)
    assert np.all(true<=calls+1.e-13)
    for r in (1,2):
        cut,w=ranklaw(refs,30,r)
        runs,hits=evaluate(x,z,cut)
        np.testing.assert_allclose(runs@w,chances(x,refs,30,r))
        np.testing.assert_allclose(hits@w,chances(vals[dev],refs,30,r))
    # T16 does not use surrogate calibration donors.
    online,alarms=evaluate(x,z,np.array([vals[:16].max()]))
    take=online[:,0]
    assert not np.any(alarms[:,0]&~take)
    row=dict(calls=calls.sum(),normal_calls=calls[~pos].sum(),tiny_calls=calls[tiny].sum(),
        positive_calls=calls[pos].sum(),R30c_calls=chances(x,refs,30,1).sum(),T_calls=take.sum(),
        T_neg=take[~pos].sum(),T_tiny=take[tiny].sum(),T_called_positives=take[pos].sum(),
        mean_pos=3*3136+calls.mean()*8*1960,mean_pairs=3*3137**2+calls.mean()*8*1961**2,
        donor_changed=(refs!=t).sum())
    # Permuting only queries preserves per-product number of continuations for every draw.
    rr=shuffled(x,z,c,t)
    row["permuted_calls"]=rr["shuffled_calls"].sum()
    row["R30c_missed_tiny"]=(1.-chances(x,refs,30,1))[tiny].sum()
    assert len(q)==n and np.all(gate<=true+1.e-12) and np.all(gate<=paid+1.e-12)
    assert np.all(recal>=true-1.e-12) and np.all(recal>=paid-1.e-12)
    diff=joint_delta(pos,tiny,(vals[dev],refs,quality[:,1]),(z,t,quality[:,1]))
    for name in PAIR:
        row[name]=diff[name]
    raw=dict(half=q,micro=tiny,fp=~pos,tp=pos)
    for name,mask in raw.items():
        for k,r in rr.items():
            if k!="shuffled_calls":
                row[k+"_"+name]=mask@r
        row["lost_"+name]=mask@(paid-gate)
        row["recovered_"+name]=mask@(true-gate)
        row["donor_only_"+name]=mask@(recal-paid)
        assert abs(row[name]-mask@(true-paid))<1.e-9
    # A positive prediction cannot stop. No paid evidence reused for a rejected item.
    vec=np.column_stack([mask*(true-paid) for mask in raw.values()]+
        [calls-1.,(~pos)*(calls-1.),tiny*(calls-1.),pos*(calls-1.),q*(true-rr["query"])])
    return row,vec


def product(job,p,make=arms,standardize=True):
    m=read(job)
    rows,h,g,meta=block(m["job"],p)
    assert read(job,p+".json")==meta
    dev=slice(16,len(rows))
    pos,tiny=labels(rows[dev])
    rec=[];u=[];states={}
    with np.load(parent_file(job,p+".npz")) as f:
        y=margin(f[BASE+".s"]) if standardize else f[BASE+".s"]
        if not standardize:
            assert np.all(np.abs(y)<3.)
        q=f[BASE+".q"]
        for name,cap in make(f["aligned"]):
            expired()
            # A finite value above every historical score implements the reference arm in this audit only.
            if cap is None:
                cap=np.full_like(y,y.max()+1)
            v=np.minimum(y,cap)
            states[name+".upper"]=cap
            states[name+".s"]=v
            stats=fixed_metrics(rows,h,g,q,v)
            cost,unit=audit(cap,y,dev,pos,tiny,q)
            if name=="full":
                assert cost["T_calls"]==len(pos) and np.allclose(unit,0)
            rec.append(dict(arm=name,product=p,fold=m["fold"],**stats,**cost))
            u.append(unit)
    return rec,np.stack(u,1),rows[dev],states


def main(make=arms,standardize=True,tag="DINO58a",description="min(B11 margin, B3 margin + w)"):
    jobs=parents()[:8]
    assert [read(j)["fold"] for j in jobs]==list(range(8))
    rng=np.random.default_rng(5801)
    parts=[];draws=[];units=[]
    for p in P:
        blocks=[]
        for i,job in enumerate(jobs):
            rec,u,dev,raw=product(job,p,make,standardize)
            if i==0:
                np.savez_compressed(OUT/(p+".npz"),**raw)
                order=[v["id"] for v in dev]
                save(p+".json",dict(ids=order,source=job))
            assert [v["id"] for v in dev]==order
            blocks.append(u)
            parts.extend(rec)
        units.append(np.mean(blocks,axis=0))
        draws.append(draw(rng,dev))
        print(p,len(order),flush=True)
    keys=[k for k in parts[0] if k not in ("arm","fold","product")]
    fields=[k for k in FIX if k!="positions"]+list(AUX)
    aux=[k for k in keys if k in PAIR or k.startswith(("query_","both_","donor_","lost_","recovered_")) or
        k=="permuted_calls" or k=="R30c_missed_tiny"]
    use=list(dict.fromkeys(fields+aux))
    table("products.csv",avg(parts,use,("product","arm")))
    names=list(dict.fromkeys(v["arm"] for v in parts))
    merged=[]
    for fold in range(8):
        for arm in names:
            rows=[v for v in parts if (v["fold"],v["arm"])==(fold,arm)]
            assert [v["product"] for v in rows]==list(P)
            d=dict(arm=arm,fold=fold)
            for k in use:
                if k.startswith(("m14","roc")) or k.endswith(("_ratio","_fpr")):
                    d[k]=np.mean([v[k] for v in rows])
                elif k in ("mean_pos","mean_pairs"):
                    d[k]=sum(v[k]*v["n"] for v in rows)/506
                else:
                    d[k]=sum(v[k] for v in rows)
            d["vs_shuffled"]=d["R30_half2048"]-d["query_half"]
            merged.append(d)
    use+=["vs_shuffled"]
    summary=avg(merged,use,extremes=("half","fp","vs_shuffled"))
    flat=[v for v in summary if v["scope"]=="all"]
    assert [v["arm"] for v in flat]==names
    vals=np.concatenate(units)
    boots=(np.concatenate(draws,1)@vals.reshape(506,-1)).reshape(BOOT,len(names),-1)
    paired=[]
    for i,v in enumerate(flat):
        d=dict(arm=v["arm"])
        for j,k in enumerate((*EXTRA,"vs_shuffled")):
            x=vals[:,i,j]
            expected=v[k]-flat[0][k] if k.endswith("calls") else v[k]
            np.testing.assert_allclose(x.sum(),expected,atol=1.e-10)
            d[k]=x.sum()
            d[k+"_lo"],d[k+"_hi"]=np.quantile(boots[:,i,j],[.025,.975])
        paired.append(d)
    table("macro.csv",summary)
    table("all.csv",flat)
    table("folds.csv",merged)
    table("paired.csv",paired)
    save("summary.json",dict(jobs=jobs,base=BASE,gate=description,seed=5801,draws=BOOT,
        null="Query-only permutation holds continuation counts per product exactly. Both/donor permutation changes the cutoff distribution.",
        note="No measured timing in this audit. The reference uses a finite no-stop sentinel."))
    dump_metrics([metric(tag,"six-dev",v["arm"],"R30_half",v["R30_half2048"],"items","all.csv") for v in flat])


if __name__=="__main__":
    main()
