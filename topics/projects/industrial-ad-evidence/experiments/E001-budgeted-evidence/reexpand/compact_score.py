"""DINO44b. Separate score, copied heat map, anchor convention and materialized pixel location."""
from collections import defaultdict
import numpy as np
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups
from reexpand.compact import LOOKUPS,VIEWS,targets as placements
from reexpand.dense import centers,head
from reexpand.robust import quality_at
from reexpand.stage import Route
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.pairs import summarize
from subpatch.online import neighborhoods
from mapfusion.subpixel import SUB


def compute(job,prior,p,r,engine):
    rows,h,g,refs=groups(p)
    stop=len(rows)
    n=len(rows+h)
    dev=slice(16,stop)
    meta=read(job,p+".json")
    assert meta["ids"]==[v["id"] for v in rows+h] and meta["refs"]==[v["id"] for v in refs]
    assert meta==read(prior,p+".json")
    model=head(read(job)["fit"],p)
    truth=targets(rows[dev])
    tiny=np.array([v["tiny"] for v in rows[dev]],bool)
    with np.load(parent_file(job,p+".npz")) as f:
        vals,ix,t,a,b=[f[k] for k in ("value","ix","third","anchor","opposite")]
        assert vals.shape==(n,len(LOOKUPS),3136)
    np.testing.assert_array_equal(ix,np.stack([placements(*u,r.k) for u in zip(vals,a,b,strict=True)]))
    tab=neighborhoods(56)
    cache={};out=[];savevals={};baseline=None
    idx=np.arange(n)
    fine=np.zeros((n,3136),bool)
    fine[idx[:,None],a[:,:4*r.k]]=True
    for u,code in enumerate(LOOKUPS):
        expired()
        for j,view in enumerate(VIEWS):
            arm=code+"."+view
            loc=ix[:,u,j]
            field=vals[:,u]
            near=field[idx[:,None,None],tab[loc]]
            s=near[:,:,4].astype(float).mean(1)
            x=(near.astype(float)-s[:16].mean())/s[:16].std()
            pt=centers(x,loc,t[:,u,j],56,model)
            inv,circ=quality_at(truth,pt[dev],56*SUB,tiny,engine,cache)
            stats,flag,_,mass=summarize(s,g,rows)
            flags=flag[dev]
            if baseline is None:
                assert arm=="EE.raster"
                with np.load(parent_file(prior,p+".npz")) as f:
                    for key,y in dict(s=s,ix=loc,point=pt).items():
                        np.testing.assert_array_equal(y,f[r.name+"."+key])
                    np.testing.assert_array_equal(f[r.name+".quality"][:,1],inv)
                    np.testing.assert_array_equal(f[r.name+".quality"][:,0],circ)
                baseline=s,loc,pt,flags,mass,inv
            old,raw,orig,left,w,z=baseline
            y=inv[:,1,1]
            z=z[:,1,1]
            compact=784+3*r.k
            q=3136 if code[0]=="E" else compact
            refs=8*(3136 if code[1] in "ED" else compact)
            outer=~fine[idx[:,None],loc].all(1)
            changed=(loc!=raw).any(1)
            exact=(pt!=orig).any(1)
            b=left*z
            diff=flags*y-b
            row=dict(arm=arm,product=p,route=r.name,lookup=code,view=view,queries=q,keys=refs,
                 compact_products=q*refs,**stats,global_changes=changed[dev].sum(),
                 tiny_changes=changed[dev][tiny].sum(),outside=outer[dev][tiny].sum(),
                 center_changes=exact[dev][tiny].sum(),score_changes=(s[dev]!=old[dev]).sum(),
                 max_error=abs(s-old).max(),up=(flags&~left&tiny).sum(),down=(left&~flags&tiny).sum(),
                 half_up=(diff>0).sum(),half_down=(diff<0).sum(),pure=y.sum(),half=flags@y,
                 location=left@y,alarm=flags@z,circle=flags@circ[:,1,1],half512=flags@inv[:,0,1],
                 cover=flags@inv[:,1,2],all_half=flags@inv[:,1,3],ends=flags@inv[:,1,7],
                 m14_half=mass@y[tiny]/tiny.sum(),m14_cover=mass@inv[tiny,1,2]/tiny.sum(),
                 m14_alarm=mass@z[tiny]/tiny.sum(),m14_location=w@y[tiny]/tiny.sum())
            if view=="fine":
                assert not outer.any()
            out.append(row)
            savevals.update({arm+"."+k:v for k,v in dict(s=s,ix=loc,pt=pt,q=inv).items()})
    np.savez_compressed(OUT/(p+".npz"),**savevals)
    save(p+".json",meta)
    print(p,len(cache),flush=True)
    return out


def main():
    job,prior=parents()[:2]
    info=read(job)
    assert not info["probe"] and info["lookups"]==list(LOOKUPS) and info["views"]==list(VIEWS)
    r=Route(**info["route"])
    engine=Review()
    by=[v for p in P for v in compute(job,prior,p,r,engine)]
    data=defaultdict(list)
    for v in by:
        data[v["arm"]].append(v)
    rows=[]
    for arm,d in data.items():
        assert [v["product"] for v in d]==list(P)
        out={}
        for k in d[0]:
            if k in ("arm","lookup","view","route","queries","keys","compact_products"):
                out[k]=d[0][k]
            elif k not in ("product","cut"):
                op=np.max if k=="max_error" else np.mean if k.startswith(("m14","roc","auc")) else np.sum
                out[k]=op([v[k] for v in d])
        rows.append(out)
    table("macro.csv",rows)
    table("by.csv",by)
    dump_metrics([metric("DINO44b","six-dev",r["arm"],"m14_half",r["m14_half"],"ratio","macro.csv")
                  for r in rows])
    save("summary.json",dict(job=job,prior=prior,engine=engine.meta,route=info["route"],
       comparisons="relative to EE.raster. Location uses original alarms, alarm uses original location.",
       lookups="E expanded. C actual compact. S expanded at phase. O expanded at opposite. D repeated compact keys.",
       views="raster copies. anchor restricts score candidates to one canonical per merged cell. fine excludes merged cells.",
       note="queries and keys count mapped distance vectors before peak masks. Dense dot count excludes prefix and graph."))


if __name__=="__main__":
    main()
