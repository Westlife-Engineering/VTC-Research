"""DINO76. Independent CPU scoring against D64b and paired workpiece effects."""
from collections import defaultdict
import csv,sys
import numpy as np
from common import OUT,expired,save,parent_file
from allocationtest.design import RULES,ARMS,data,split
from allocationtest.collect import BASE
from contrast.score import P
from evidence.verify import mask_cells
from reexpand.dense import head,centers
from reexpand.panel import pack
from reexpand.rank import cell
from reexpand.robust import fixed_metrics,quality_at
from reexpand.sensitivity import joint_delta
from reexpand.split_cross import draw,BOOT
from reservoir.guard import targets
from reviewpath.cpu import Review
from scale.score import alerts
from scorecard import parents,read,table,dump_metrics,metric

SEED=7602
MEAN=("m14","roc05","m14_common","m14_single","m14_half","m14_cover","roc05_half","gt_mean","gt_other","keep_overlap","ref_overlap")
END=("half","micro","fp","pure","tp","cover","all_half","half512","strict","T_half","strict_fp","strict_micro",
     "T_fp","T_micro","m14_half","win","m14")
PLANS=[(x,"AA") for x in ARMS if x!="AA"]+[(x+x,y) for x in "PCFSD" for y in (x+"A","A"+x)]+[
       ("PP","FF"),("PA","FA"),("PP","CC"),("FF","SS"),("FA","SA")]


def grouped(items,keys,folds=False):
    d=defaultdict(list)
    for r in items:
        d[tuple(r[k] for k in keys)].append(r)
    out=[]
    for key,rows in d.items():
        v=dict(zip(keys,key,strict=True))
        if not folds:
            assert {r["product"] for r in rows}==set(P) and len(rows)==6
        for col in rows[0]:
            if col in keys or col in ("product","fold"):
                continue
            data=[r[col] for r in rows]
            op=np.mean if folds or col in MEAN or col.endswith(("_fpr","_ratio")) else np.sum
            v[col]=op(data)
        out.append(v)
    return out


def rules(d,cut,tiny,pos,q,rows,h,matched):
    from reexpand.robust import chances
    extra=[]
    for rate in (chances(d,cut,30,1),(d>rows.max()).astype(float)):
        extra.extend((rate*~pos,rate*tiny))
    v=np.zeros(len(tiny))
    v[tiny]=alerts(d[tiny,None]>d[None,~pos],14)/tiny.sum()/6
    wins=np.zeros(len(tiny))
    wins[matched]=d[matched]>h
    return np.column_stack((*extra,v*q[:,1,1],wins,v))


def run_one(p,parts,job,fold,old,engine,cache,truth,model):
    main,h,group=parts
    prior=read(job)["jobs"][fold]
    refs,query,meta=split(*parts,fold,prior,p)
    stem=f"{p}.{fold}"
    assert read(job,stem+".json")==meta and len(query)==len(main)+len(h)+56
    dev=main[16:]
    tiny=np.array([r["tiny"] for r in dev],bool)
    pos=np.array([r["label"] for r in dev],bool)
    ids={r["id"]:i for i,r in enumerate(main)}
    match=np.array([ids[r["matched_id"]] for r in h])
    assert pos[match-16].all() and len(set(match))==len(h)
    gt=mask_cells([r for r in dev if r["tiny"]],28)
    wt=gt/gt.sum(1,keepdims=True)
    results=[];effects=[];unit={};details={}
    stop=len(main);limit=stop+len(h)
    masks={};saved={}
    with np.load(parent_file(job,stem+".npz")) as z:
        for key in RULES:
            m=np.unpackbits(z[key+".mask"],axis=1)
            assert m.shape==(8+len(query),784) and np.all(m.sum(1)==392)
            masks[key]=m.astype(bool)
        orig=z["native.ix"][16:stop][tiny]
        for name in ARMS:
            expired()
            s,ix,pt,third,near=[z[name+"."+k] for k in ("s","ix","point","third","near")]
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            assert np.isfinite(s).all() and len(s)==len(query)
            val=(near.astype(float)-s[:16].mean())/s[:16].std()
            np.testing.assert_array_equal(pt,centers(val,ix,third,56,model))
            q,_=quality_at(truth,pt[16:stop],840,tiny,engine,cache)
            u=fixed_metrics(main,h,{"ix":match},q,s)
            if name=="AA":
                for key,value in u.items():
                    np.testing.assert_allclose(value,float(old[key]),rtol=0,atol=1.e-9)
            keep=masks[name[0]][24:8+stop][tiny]
            active=masks["A"][24:8+stop][tiny]
            covered=(wt*keep).sum(1)
            other=(wt*(keep.sum(0)-keep)).sum(1)/(len(keep)-1)
            u.update(gt_mean=covered.mean(),gt_other=other.mean(),gt_half=(covered>=.5).sum(),
                     native_both=np.take_along_axis(keep,cell(orig),1).all(1).sum(),
                     keep_overlap=(active&keep).sum(1).mean()/392,
                     ref_overlap=(masks[name[1]][:8]&masks["A"][:8]).sum(1).mean()/392)
            v=pack(dev,s,q)
            d=s[16:stop]; donors=s[-56:]
            matrix=np.column_stack((v,rules(d,donors,tiny,pos,q,s[:16],s[stop:limit],match-16)))
            assert matrix.shape==(len(dev),len(END))
            for i,k in enumerate(("R30_half2048","R30_micro","R30_fp","pure","R30_tp","R30_cover2048","R30_all_half2048",
                               "R30_half512","R30c_half2048","T_half2048","R30c_fp","R30c_micro","T_fp","T_micro",
                               "m14_half","win","m14")):
                assert abs(matrix[:,i].sum()*(6 if k.startswith("m14") else 1)-u[k])<1.e-9
            unit[name]=matrix
            details[name]=(d,donors,q[:,1])
            results.append(dict(product=p,fold=fold,arm=name,**u))
            saved[name+".s"]=s
            saved[name+".q"]=q
        for arm,ref in PLANS:
            a,b=details[arm],details[ref]
            delta=joint_delta(pos,tiny,a,b)
            vec=unit[arm]-unit[ref]
            for i,k in enumerate(END):
                v=vec[:,i].sum()
                if k.startswith("m14"):
                    v*=6
                assert np.isclose(v,delta.setdefault(k,v))
            for key,c in (("T",None),("m14",14)):
                x,y=[d[0] for d in (a,b)]
                if c:
                    common=alerts((x[tiny,None]>x[None,~pos])&(y[tiny,None]>y[None,~pos]),c)/tiny.sum()
                else:
                    common=(x[tiny]>saved[arm+".s"][:16].max())&(y[tiny]>saved[ref+".s"][:16].max())
                shared=common@(a[2][tiny,1]-b[2][tiny,1])
                delta[key+"_common"]=shared
                delta[key+"_single"]=delta[key+"_half"]-shared
            effects.append(dict(product=p,fold=fold,arm=arm,ref=ref,**delta))
    return results,effects,unit,saved


def combine(detail,effects,items,indices,folds):
    totals=grouped(detail,("arm","fold"))
    macro=grouped(totals,("arm",),True)
    comparisons=grouped(effects,("arm","ref","fold"))
    changes=grouped(comparisons,("arm","ref"),True)
    products=grouped(effects,("arm","ref","product"),True)
    assert len(changes)==len(PLANS)
    matrix={a:np.concatenate([t[a] for t in items]) for a in ARMS}
    weights=np.concatenate(indices,axis=1).astype(float)
    values=np.stack([matrix[a]-matrix[b] for a,b in PLANS],axis=1)
    assert values.shape==(506,len(PLANS),len(END))
    lo,hi=np.percentile((weights@values.reshape(506,-1)).reshape(BOOT,len(PLANS),len(END)),[2.5,97.5],axis=0)
    for i,r in enumerate(changes):
        a,b=PLANS[i]
        assert r["arm"]==a and r["ref"]==b
        rows=[v for v in comparisons if (v["arm"],v["ref"])==(a,b)]
        by=[v for v in products if (v["arm"],v["ref"])==(a,b)]
        assert len(rows)==len(folds) and len(by)==6
        for k,label in enumerate(END):
            assert abs(r[label]-values[:,i,k].sum())<1e-8
            r[label+"_lo"]=lo[i,k]
            r[label+"_hi"]=hi[i,k]
            r[label+"_positive"]=sum(v[label]>1.e-8 for v in by)
            r[label+"_plus"]=sum(v[label]>1.e-8 for v in rows)
            if len(folds)>1:
                r[label+"_others"]=np.mean([v[label] for v in rows if v["fold"]])
    table("by.csv",detail)
    table("products.csv",products)
    table("folds.csv",totals)
    table("all.csv",macro)
    table("changes.csv",changes)
    table("perfold.csv",comparisons)
    table("pairwise.csv",effects)
    report=[{k:r[k] for k in ("arm","ref","half","half_lo","half_hi","half_common","half_only_plus","half_only_minus",
            "half_positive","half_plus","fp","fp_lo","fp_hi","micro","pure","T_half","strict","m14_half","win")} for r in changes]
    table("paired.csv",report)
    dump_metrics([metric("DINO76","six-dev",u["arm"],"R30_half",u["R30_half2048"],"items","all.csv") for u in macro])


def main():
    pool,pre,history=parents()[:3]
    first=parents()[3]
    jobs=read(history)["jobs"][:8]
    assert set(read(first)["products"])==set(P) and read(first)["folds"]==[0]
    full="all" in sys.argv
    folds=list(range(8)) if full else [0]
    extra=parents()[4:10] if full else []
    assert len(extra)==(6 if full else 0)
    for j in [first]+extra:
        cfg=read(j)
        assert cfg["jobs"]==jobs and cfg["pool"]==pool and cfg["pre"]==pre and cfg["arms"]==list(ARMS)
    jobs_by={read(j)["products"][0]:j for j in extra}
    with parent_file(history,"by.csv").open() as f:
        old={(v["product"],int(v["fold"])):v for v in csv.DictReader(f) if v["arm"]==BASE.name}
    engine=Review()
    raw=[];paired=[];units=[];draws=[]
    rng=np.random.default_rng(SEED)
    for p in P:
        parts=data(jobs[0],pool,p)
        model=head(read(first)["fit"],p)
        dev=parts[0][16:]
        truth=targets(dev)
        cache={}
        draws.append(draw(rng,dev))
        results=[]
        store={}
        for i in folds:
            aa,bb,res,saved=run_one(p,parts,first if not i else jobs_by[p],i,old[p,i],engine,cache,truth,model)
            raw.extend(aa);paired.extend(bb);results.append(res)
            store.update({f"f{i}."+k:v for k,v in saved.items()})
        units.append({name:np.mean([z[name] for z in results],axis=0) for name in ARMS})
        print(p,len(cache),len(raw),flush=True)
        np.savez_compressed(OUT/(p+".npz"),**store)
        save(p+".json",dict(ids=[r["id"] for r in parts[0]+parts[1]]))
    combine(raw,paired,units,draws,folds)
    save("summary.json",dict(source=first,extra=jobs_by,jobs=jobs,pool=pool,arms=ARMS,folds=folds,seed=SEED,
         draws=BOOT,engine=engine.meta,design="Condition on each product, support and threshold population. Average by workpiece before resampling."))
if __name__=="__main__":
    main()
