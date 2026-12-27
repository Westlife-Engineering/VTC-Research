"""DINO52e2. Move a fixed amount of detail between matched two-block intervals."""
from itertools import combinations
import numpy as np
from common import parent_file,expired,save
from contrast.score import P
from mapfusion.subpixel import SUB
from reexpand.allocation import labels
from reexpand.dense import centers,head
from reexpand.quarters import menu
from reexpand.robust import quality_at,fixed_metrics,reduce,block,chances
from reexpand.sensitivity import joint_delta,avg,FIX
from reexpand.split_cross import draw,BOOT
from reexpand.timing_split import Shift
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics

SLOTS=("4-5","6-7","8-9","10-11")
FIRST=tuple(c.arm for c in menu()[:-1])
BASE={"two_HL":Shift("mean",294,98),"two_LH":Shift("mean",98,294),
      "two_MM":Shift("mean",196,196),"one_M":Shift("mean",196,196,"single")}
F=FIX+("R30c_fp","R30_half512","T_half512","R30_circle_half","pairs")
BOOTKEY=("half","micro","fp","pure")
FIELDS=("half","micro","fp","tp","half_up","half_down","half_common","half_only_plus","half_only_minus",
        "micro_up","micro_down","fp_up","fp_down","cover","T_half2048","T_fp","T_micro","R30c_half2048",
        "R30_circle_half","R30_half512","R30_all_half2048","pure","m14","m14_half","win","changed_peaks","changed_centers")


def contrasts():
    for i,k in enumerate(SLOTS):
        group=[(x,y) for x in FIRST for y in FIRST if x[i]=="H" and y[i]=="L"
               and sum(a!=b for a,b in zip(x,y,strict=True))==2]
        assert len(group)==6
        yield "high_"+k,group
    for i,j in combinations(range(4),2):
        group=[(x,x[:i]+"L"+x[i+1:j]+"H"+x[j+1:]) for x in FIRST if x[i]=="H" and x[j]=="L"]
        assert len(group)==2 and all(y in FIRST for _,y in group)
        yield "swap_"+SLOTS[i]+"_vs_"+SLOTS[j],group
    for x in FIRST:
        yield x+"_vs_MM",[(x,"MMMM")]
        yield x+"_vs_single",[(x,"one_M")]
    for a,b in (("HHLL","LLHH"),("HLHL","LHLH"),("HLLH","LHHL"),("HHLL","two_HL"),
                ("LLHH","two_LH"),("MMMM","two_MM"),("MMMM","one_M")):
        yield a+"_vs_"+b,[(a,b)]


def compare(pos,tiny,raw,d,stop):
    memo={}
    result=[]
    work=[]
    for k,group in contrasts():
        subset=[]
        for a,b in group:
            if (a,b) not in memo:
                x,i,pt,q,vec=raw[a]
                y,j,rt,v,rep=raw[b]
                m=joint_delta(pos,tiny,(x[16:stop],x[-56:],q),(y[16:stop],y[-56:],v))
                m.update(changed_peaks=(i!=j).any(1).sum(),changed_centers=(pt!=rt).any(1).sum())
                row=np.array([m[f] if f in m else d[a][f]-d[b][f] for f in FIELDS])
                z=vec-rep
                np.testing.assert_allclose(z.sum(0),[row[FIELDS.index(f)] for f in BOOTKEY],atol=1.e-10)
                memo[a,b]=row,z
            subset.append(memo[a,b])
        diff=tuple(np.mean(v,axis=0) for v in zip(*subset,strict=True))
        result.append(diff[0])
        work.append(diff[1])
    checks=np.stack(result)
    np.testing.assert_allclose(checks[:4,:FIELDS.index("changed_peaks")].sum(0)[[FIELDS.index(v) for v in BOOTKEY]],
                               0,rtol=0,atol=1.e-10)
    return checks,np.stack(work,1)


def extract(job,old,p,engine,truth,cache):
    info=read(job)
    fold=info["fold"]
    assert not info["probe"] and info["source"]==read(read(old)["source"][0])["source"]
    rows,h,g,meta=block(info["source"],p)
    assert read(job,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
    stop=len(rows)
    pos,tiny=labels(rows[16:])
    model=head(info["fit"],p)
    raw={};d={}
    def add(name,s,ix,pt,q,circ,plan):
        prob=chances(s[16:stop],s[-56:],30,2)
        row=fixed_metrics(rows,h,g,q,s)
        row.update(R30_circle_half=circ[:,1,1]@prob)
        d[name]=dict(arm=name,fold=fold,product=p,positions=plan.positions,pairs=plan.pairs,**row)
        u=q[:,1]
        vec=np.column_stack((prob*u[:,1],prob*tiny,prob*(~pos),u[:,1]))
        raw[name]=(s,ix[16:stop],pt[16:stop],u,vec)
    with np.load(parent_file(job,p+".npz")) as f:
        shared={}
        for c in menu():
            expired()
            s,ix,pt,t,near,a=[f[c.arm+"."+k] for k in ("s","ix","point","third","near","support")]
            assert a.shape==(8,4*sum(c.sizes))
            offset=0
            for size in c.sizes:
                take=a[:,offset:offset+4*size]
                np.testing.assert_array_equal(shared.setdefault(size,take),take)
                offset+=4*size
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model))
            q,circ=quality_at(truth,pt[16:stop],56*SUB,tiny,engine,cache)
            add(c.arm,s,ix,pt,q,circ,c)
    src=read(old)["source"][0]
    assert read(old,p+".json")==meta and read(src,p+".json")==read(job,p+".json")
    with np.load(parent_file(old,p+".npz")) as f,np.load(parent_file(src,p+".npz")) as z:
        for name,c in BASE.items():
            s,q,circ=[f[c.arm+"."+k] for k in ("s","q","circle")]
            old_s,ix,pt=[z[c.arm+"."+k] for k in ("s","ix","point")]
            np.testing.assert_array_equal(s,old_s)
            add(name,s,ix,pt,q,circ,c)
    result,unit=compare(pos,tiny,raw,d,stop)
    return list(d.values()),result,unit,rows[16:]


def main():
    jobs,olds=parents()[:8],parents()[8:16]
    assert all(read(j)["fold"]==read(k)["fold"]==f for f,(j,k) in enumerate(zip(jobs,olds,strict=True)))
    rng=np.random.default_rng(5205)
    engine=Review()
    by=[[] for _ in jobs]
    allv=[];units=[];boot=[]
    for p in P:
        rows=block(read(jobs[0])["source"],p)[0]
        dev=rows[16:]
        truth=targets(dev)
        cache={}
        stack=[];u=[]
        for i,(j,k) in enumerate(zip(jobs,olds,strict=True)):
            stats,d,w,r=extract(j,k,p,engine,truth,cache)
            assert [v["id"] for v in r]==[v["id"] for v in dev]
            by[i]+=stats
            stack.append(d);u.append(w)
        allv.append(np.stack(stack))
        units.append(np.mean(u,axis=0))
        boot.append(draw(rng,dev))
        print(p,len(cache),flush=True)
    allv=np.stack(allv)
    cubes=allv.sum(0)
    for k in ("m14","m14_half"):
        cubes[:,:,FIELDS.index(k)]/=len(P)
    names=[v[0] for v in contrasts()]
    joined=np.concatenate(units)
    assert joined.shape==(506,len(names),len(BOOTKEY))
    sims=(np.concatenate(boot,axis=1)@joined.reshape(506,-1)).reshape(BOOT,len(names),len(BOOTKEY))
    totals=cubes.mean(0)
    effects=[];products=[];perfold=[]
    for i,name in enumerate(names):
        row=dict(contrast=name,**dict(zip(FIELDS,totals[i],strict=True)))
        for j,k in enumerate(BOOTKEY):
            f=cubes[:,i,FIELDS.index(k)]
            p=allv[:,:,i,FIELDS.index(k)].mean(1)
            assert np.isclose(joined[:,i,j].sum(),row[k])
            row[k+"_lo"],row[k+"_hi"]=np.quantile(sims[:,i,j],[.025,.975])
            row[k+"_positive"]=sum(f>1.e-9)
            row[k+"_products"]=sum(p>1.e-9)
            row[k+"_min"]=f.min()
            row[k+"_other"]=f[1:].mean()
            row[k+"_min_loo"]=p.sum()-p.max()
        effects.append(row)
        for j,p in enumerate(P):
            products.append(dict(contrast=name,product=p,**dict(zip(FIELDS,allv[j,:,i].mean(0),strict=True))))
        for j in range(8):
            perfold.append(dict(contrast=name,fold=j,**dict(zip(FIELDS,cubes[j,i],strict=True))))
    records=[r for b in by for r in reduce(b)]
    folds=[{k:r[k] for k in ("arm","fold",*F)} for r in records]
    macro=avg(folds,F,extremes=("R30_half2048","R30_fp"))
    table("macro.csv",macro)
    table("folds.csv",folds)
    table("effects.csv",effects)
    table("products.csv",products)
    table("perfold.csv",perfold)
    table("contrasts.csv",[dict(contrast=k,arm=x,ref=y,weight=1/len(g)) for k,g in contrasts() for x,y in g])
    save("summary.json",dict(source=jobs,old=olds,engine=engine.meta,seed=5205,draws=BOOT,
        design="Fixed total. H means 294, L 98. One extra H requires losing an H elsewhere. Marginal swaps average remaining positions.",
        inference="Fixed eight support groups. Average within workpiece then resample by product x label only."))
    dump_metrics([metric("DINO52e2","six-dev",v["arm"],"R30_half",v["R30_half2048"],"items","macro.csv")
                  for v in macro if v["scope"]=="all"])


if __name__=="__main__":
    main()
