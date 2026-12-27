"""D59d. Same count and marginal inclusion, alternate mask geometry."""
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,save,parent_file
from contrast.score import P
from lattice.phase import measure,setup,ARMS,MAIN,HEADS,PHASES,keep
from reviewpath.cpu import Review
from scorecard import table,parents,read

TEMPLATES=("axis","stagger","mirror","random")
SUMMARY=MAIN+("old_cut_half","new_alarm","new_points","up","down","common","new_only","old_only",
              "old_cut_fp","first_change","any_change","tiny_first_change","near_new","win","tie")


def templates():
    y,x=np.divmod(np.arange(49),7)
    bank={"axis":(y!=0)&(x!=0)}
    for key,sign in (("stagger",1),("mirror",-1)):
        omit=np.isin((y+sign*2*x)%7,[0,3])&((y+x)>0)
        a=omit.reshape(7,7)
        for i in (0,1):
            assert not (a&np.roll(a,1,i)).any()
            assert np.isin(a.sum(i),[1,2]).all()
        bank[key]=~omit
    out={}
    for k,v in bank.items():
        out[k]=np.tile(v.reshape(1,1,7,7),(8,8,1,1))
    rng=np.random.default_rng(5904)
    out["random"]=(rng.random((8,8,49)).argsort().argsort()>=13).reshape(8,8,7,7)
    library={}
    for k,v in out.items():
        assert (v.sum((2,3))==36).all()
        patterns=np.stack([np.roll(v,phase,(2,3)).transpose(0,2,1,3).reshape(-1) for phase in PHASES])
        assert (patterns.sum(0)==36).all() and (patterns.sum(1)==2304).all()
        library[k]=patterns
    np.testing.assert_array_equal(library["axis"],np.stack([keep(*q) for q in PHASES]))
    return library


def collect(job,p,engine,library):
    rows,h,g,refs,tiny,truth,labels=setup(p)
    ids=[v["id"] for v in rows+h]
    assert read(job,p+".json")["ids"]==ids
    sources=read(job)["sources"]
    cache={};stats=[];per={};archive={}
    with np.load(parent_file(job,p+".npz")) as f:
        per["anchor","all"]=f["anchor.data"]
        for arm,src in zip(("native","compressed"),sources[:2],strict=True):
            meta=read(src,p+".json")
            assert meta["ids"]==ids and meta["refs"]==[v["id"] for v in refs]
            base={k:f[arm+"."+k][0] for k in ("score","ix","median_half","zero_half")}
            original=f[arm+".data"]
            per[arm,"all"]=original[:1]
            with np.load(parent_file(src,p+".npz")) as origin:
                field=origin[ARMS[arm]+".field"]
            for k,patterns in library.items():
                expired()
                output=[];details=[]
                for i,choice in enumerate(patterns):
                    rec,obs=measure(rows,h,g,tiny,labels[56],truth,field,(i,choice),56,engine,cache,base)
                    output.append(np.stack([obs[hd][1] for hd in HEADS]))
                    stats.extend(dict(product=p,arm=arm,template=k,**obs[hd][0]) for hd in HEADS)
                    details.append(rec["ix"])
                per[arm,k]=np.stack(output)
                archive[arm+"."+k+".data"]=per[arm,k]
                archive[arm+"."+k+".positions"]=np.stack(details)
            np.testing.assert_array_equal(per[arm,"axis"],original[1:])
            per[arm,"balanced"]=.5*(per[arm,"stagger"]+per[arm,"mirror"])
    np.savez_compressed(OUT/(p+".npz"),**archive)
    save(p+".json",dict(ids=ids))
    print(p,len(cache),flush=True)
    return stats,per,rows[16:]


def main():
    job=parents()[0]
    library=templates()
    np.savez_compressed(OUT/"masks.npz",**library)
    engine=Review()
    records=[collect(job,p,engine,library) for p in P]
    stats=[v for s,_,_ in records for v in s]
    rows=[r for _,_,z in records for r in z]
    table("by.csv",stats)
    data={k:np.concatenate([d[k] for _,d,_ in records],2) for k in records[0][1]}
    flags=np.array([[r["product"]==p for r in rows] for p in P])
    weights=bootstrap(rows).astype(float)
    out=[];delta=[];by=[]
    for (a,t),v in data.items():
        for i,hd in enumerate(HEADS):
            s=v[:,i]
            mean=s.mean(0)
            row=dict(arm=a,template=t,head=hd,**dict(zip(MAIN,mean.sum(0),strict=True)))
            if t!="all":
                acceptable=("stagger","mirror") if t=="balanced" else (t,)
                grp=[x for x in stats if x["arm"]==a and x["template"] in acceptable and x["head"]==hd]
                assert len(grp)==len(P)*49*len(acceptable)
                for field in SUMMARY:
                    value=sum(x[field] for x in grp)/(49*len(acceptable))
                    if field in row:
                        assert abs(row[field]-value)<1.e-9
                    row[field]=value
            row.update(min_half=s.sum(1)[:,3].min(),max_half=s.sum(1)[:,3].max())
            out.append(row)
            if a=="anchor":
                continue
            for ref,z in (("all",data[a,"all"]),("axis",data[a,"axis"]),("anchor",data["anchor","all"])):
                if t==ref or (t=="all" and ref!="anchor"):
                    continue
                change=mean-z[:,i].mean(0)
                b=weights@change
                obs=dict(arm=a,template=t,head=hd,baseline=ref)
                entry=dict(**obs,**dict(zip(MAIN,change.sum(0),strict=True)))
                for j,k in enumerate(MAIN):
                    lo,hi=np.percentile(b[:,j],[2.5,97.5])
                    entry.update({k+"_lo":lo,k+"_hi":hi})
                delta.append(entry)
                for p,q in zip(P,flags,strict=True):
                    by.append(dict(product=p,**obs,**dict(zip(MAIN,change[q].sum(0),strict=True))))
    table("patterns.csv",out)
    table("pattern_delta.csv",delta)
    table("pattern_by.csv",by)
    save("summary.json",dict(source=job,fields=MAIN,engine=engine.meta,seed=5904,phases=PHASES,
            note="Balanced averages two mirror orientations. Every template retains exactly 36/49 phases at each site."))


if __name__=="__main__":
    main()
