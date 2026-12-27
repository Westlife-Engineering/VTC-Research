"""O02. Post-hoc same-site competition, with and without a constant offset.

Each mask is reused on every normal comparator for that query. Only
region attribution uses a mask. The endpoints are unmodified O01 scores.
"""
from itertools import product
import numpy as np
from common import expired,save,parent_file,OUT
from contextual.ridge import ARMS,DEPTHS,MODELS,SIDES,variants
from contrast.score import P,NAMES,load
from evidence.verify import mask_cells
from retrieval.score import local
from scale.score import alerts
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce


def regions(mat,mask):
    a=[]
    for keep in (mask,~mask):
        scores=np.stack([np.sort(mat[:,r],axis=-1)[:,-2:] if r.sum()>=2 else
                         np.c_[np.full(len(mat),-np.inf),mat[:,r]] for r in keep])
        assert np.isfinite(scores[...,1]).all()
        a.append(scores)
    return a


def combine(left,right):
    # Each region contributes at most two peak values. No approximation.
    return reduce(np.concatenate([left,right],axis=2),2)


def m14(s):
    return alerts(s[:,0,None]>s[:,1:],14)


def study(g,raw,maps,rows,counts,control,fields):
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    keep=counts[g["tiny"][pos]]>0
    select=np.c_[tiny,np.broadcast_to(neg,(len(tiny),len(neg)))]
    assert keep.all(1).sum()==0 and keep.any(1).all()
    # Only the visible object and its controls enter a row.
    def split(x):
        return [v[np.arange(len(tiny))[:,None],select] for v in regions(x,keep)]
    b,c=split(raw)
    before=m14(combine(b,c))
    summary=[];evidence={}
    j=fields["depth"]
    for mode in ARMS:
        x=maps[mode]
        z=reduce(x,2)
        assert np.array_equal(z,control[f"rank16.{j}.{mode}"])
        assert np.array_equal(np.argsort(-x,axis=1,kind="stable")[:,:2],control[f"peak.{j}.{mode}"])
        u,v=split(x)
        after=m14(combine(u,v))
        assert np.array_equal(after,alerts(z[tiny,None]>z[neg],14))
        d=dict(**fields,mode=mode,**local(x,g,len(rows),counts))
        d.update(m14=after.mean(),diff=(after-before).mean(),
                 hit=np.sum((u[:,0,1]>v[:,0,0])),tie=np.sum((u[:,0,1]==v[:,0,0])),
                 control_hit=np.mean(u[:,1:,1]>v[:,1:,0]),
                 control_tie=np.mean(u[:,1:,1]==v[:,1:,0]))
        base=raw[:16].mean()-x[:16].mean()
        d["offset"]=base
        signals=[before,after]
        for key,offset in (("zero",0.),("fit",base)):
            i=m14(combine(u+offset,c))
            o=m14(combine(b,v+offset))
            # The same constant on both sides cancels; use the original
            # endpoint to avoid changing ties due to floating arithmetic.
            inner=.5*(i-before+after-o)
            outer=.5*(o-before+after-i)
            assert np.allclose(inner+outer,after-before,atol=1.e-12)
            signals.extend([i,o,inner,outer])
            for k,val in (("inside_step",i),("outside_step",o),("inside_effect",inner),("outside_effect",outer)):
                d[key+"_"+k]=val.mean()
        summary.append(d)
        evidence[f"b{j}.{mode}"]=np.stack(signals)
    return summary,evidence


def main():
    o01=parents()[0]
    source=read(o01)["source"]
    idx=read(source)["index"]
    q=[];total=[];metrics=[]
    for p,m,side in product(P,MODELS,SIDES):
        expired()
        tag=f"{p}.{m}.{side}"
        name,size,model,rows,h,g,x,_=load(idx[p][str(side)][m])
        assert (p,m,side)==(name,model,size)
        assert [r["id"] for r in rows+h]==read(o01,tag+".json")["ids"]
        grid=side//28
        counts=mask_cells([rows[i] for i in g["pos"]],grid)
        data={}
        with np.load(parent_file(o01,tag+".npz"),allow_pickle=False) as ctrl:
            for j in DEPTHS:
                a=x[:,NAMES.index("b"+str(j))].astype(float)
                maps=variants(a,np.arange(16),grid)
                results,signals=study(g,a,maps,rows,counts,ctrl,dict(product=p,model=m,side=side,depth=j))
                q.extend(results)
                data.update(signals)
        np.savez(OUT/(tag+".npz"),**data)
        save(tag+".json",dict(ids=[rows[i]["id"] for i in g["pos"] if g["tiny"][i]]))
    for m,side,j,arm in product(MODELS,SIDES,DEPTHS,ARMS):
        args=dict(model=m,side=side,depth=j,mode=arm)
        use=[r for r in q if all(r[k]==v for k,v in args.items())]
        assert [r["product"] for r in use]==list(P)
        d=dict(arm=f"{m}.{side}.b{j}.{arm}",**args)
        for k in use[0]:
            if k not in args and k!="product":
                values=[r[k] for r in use]
                d[k]=sum(values) if k in ("hit","tie","inside_win","outside_win","inside_tie","outside_tie") else np.mean(values)
        total.append(d)
        metrics.append(metric("O02","six-dev",d["arm"],"inside_m14",d["inside_m14"],"fraction","macro.csv"))
        if arm in ("raw","mean","far"):
            print(d["arm"],*(round(d[k],4) for k in "m14 inside_m14 outside_m14 inside_win outside_win hit fit_inside_effect fit_outside_effect".split()))
    table("macro.csv",total)
    table("product.csv",q)
    dump_metrics(metrics)
    save("summary.json",dict(source=o01,normal_bank=source,n=506,tiny=213,matched_tiny=145,
        use="Mask-based diagnostics only. Each positive supplies the same regions for all its normal comparators and matched hidden auxiliary.",
        local="Within a region use 2 strongest values or one if a single cell. Paired strict wins and ties.",
        hit="One or more target cells strictly above the second-highest outside cell. Ties separate.",
        steps="Start from raw. Apply O01 change first inside or first outside, recompute the mixed top two and m14.",
        zero="Unshifted residual versus raw. Mixing different offsets can induce artificial competition.",
        fit="Before mixing, add back one scalar restoring mean over trainfit maps. Final ranks unaffected. Effects average both orders.",
        fields=["before","after","zero_i","zero_o","zero_inner","zero_outer","fit_i","fit_o","fit_inner","fit_outer"]))


if __name__=="__main__":
    main()
