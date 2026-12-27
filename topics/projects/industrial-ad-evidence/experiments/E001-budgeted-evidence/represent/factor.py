"""DINO63d. Balanced 2x2 contrasts on two disjoint global XOR pairs."""
import numpy as np
from accelerated.tail import bootstrap
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from represent.geometry import TEMPLATES,SIZES,MODES
from represent.stability import rank_cell,comparison,CHECKS
from scorecard import parents,read,table

# Coordinates are (query phase toggled, reference phase toggled).
EDGES=dict(query=(((0,0),(1,0)),((0,1),(1,1))),
           reference=(((0,0),(0,1)),((1,0),(1,1))),
           matched=(((0,0),(1,1)),),
           opposite=(((0,1),(1,0)),))
METRICS=("first","pair","pure","flips","half")
GROUPS=("every","tiny","normal","tiny_both98")


def block(score,p,rows,source,k):
    cfg=read(score)
    job=cfg["job"]
    assert read(job)["source"]==source and cfg["k"]==k
    meta=read(source,p+".json")
    assert read(score,p+".json")==meta==read(job,p+".json")
    sel=slice(16,len(rows)+16)
    assert meta["ids"][sel]==[r["id"] for r in rows]
    tiny=np.array([bool(v["tiny"]) for v in rows])
    name=p+".npz"
    with np.load(parent_file(source,name)) as f:
        rank=np.argsort(-f["aligned"][sel],axis=1,kind="stable").argsort(1)
        native=f["s784.b11.ix"][sel]
    with np.load(parent_file(job,name)) as g:
        raw=g["s"]
        z=(raw-raw[...,:16].mean(-1,keepdims=True))/raw[...,:16].std(-1,keepdims=True)
        peaks=g["ix"][:,:,:,sel]
    with np.load(parent_file(score,name)) as f:
        data={key:f[key] for key in f.files if key.split(".")[-1] in MODES}
    arrays={}
    assert list(MODES)==read(job)["modes"] and list(TEMPLATES)==read(job)["templates"]
    for ri,rule in enumerate(CHECKS):
        def obs(t,q,r):
            i=TEMPLATES.index(t)
            assert q^r in (0,3)
            mode=int(q!=r)
            return z[i,q,mode],peaks[i,q,mode],data[f"{t}.{q}.{MODES[mode]}"][ri]
        for t in TEMPLATES:
            expired()
            for a in (0,1):
                b=a^3
                square={(u,v):obs(t,q,r) for u,q in enumerate((a,b)) for v,r in enumerate((a,b))}
                for edge,pairs in EDGES.items():
                    parts=[comparison(square[left],square[right],rule,native,tiny,k,rank) for left,right in pairs]
                    fields=parts[0][1]
                    arrays[k,t,rule,a,edge]=np.stack([v[0] for v in parts])
    # obs binds the rule index, so restore T16 explicitly for the isolated anchor.
    ri=0
    anchor,_=comparison(obs("parity",0,0),obs("same",0,0),"T16",native,tiny,k,rank)
    return arrays,rank_cell(native,rank),fields,anchor


def decomposition(q,r,m,o):
    # Binary events use ordinary squared differences. Categorical peak identities
    # use one-hot vectors scaled by 1/sqrt(2), giving squared distance 1 if unequal.
    d=.5*(m+o)
    fq=(q+d-r)/8
    fr=(r+d-q)/8
    fi=(q+r-d)/8
    assert min(fq.min(),fr.min(),fi.min()) > -1.e-11
    total=(q+r+d)/8
    np.testing.assert_allclose(total,fq+fr+fi,atol=1.e-12,rtol=0)
    return fq,fr,fi,total


def main():
    low,high,source,earlier=parents()[:4]
    assert read(earlier)["scores"]==[low,high] and read(earlier)["source"]==source
    rows=[];by=[];initial=[];ranks=[]
    for p in P:
        batch=groups(p)[0][16:]
        rows.extend(batch)
        x,a,fields,h=block(low,p,batch,source,98)
        y,b,other,g=block(high,p,batch,source,392)
        np.testing.assert_array_equal(a,b)
        assert fields==other
        initial.append(np.stack([h,g]))
        by.append({**x,**y})
        ranks.append(a)
        print(p,len(rows),flush=True)
    rank=np.concatenate(ranks)
    weights=bootstrap(rows).astype(float)
    assert len(rows)==506 and [v["id"] for v in rows]==read(earlier)["ids"]
    assert read(earlier)["fields"]==list(fields)
    initial=np.concatenate(initial,axis=1)
    totals={x:np.concatenate([part[x] for part in by],axis=1) for x in by[0]}
    np.savez_compressed(OUT/"squares.npz",initial=initial,ranks=rank,**{".".join(map(str,k)):v for k,v in totals.items()})
    tiny=np.array([v["tiny"] for v in rows],bool)
    normal=np.array([not v["label"] for v in rows])
    masks=dict(every=np.ones(len(rows),bool),tiny=tiny,normal=normal,tiny_both98=tiny&(rank.max(1)<98))
    assert tuple(masks)==GROUPS and [int(v.sum()) for v in masks.values()]==[506,213,231,142]
    edges=[];fact=[];anchor=[]
    with np.load(parent_file(earlier,"observed.npz")) as prior:
        np.testing.assert_array_equal(rank,prior["ranks"])
        for k,init in zip(SIZES,initial,strict=True):
            for rule in CHECKS:
                for t in TEMPLATES:
                    expired()
                    # Each square gets half the mass. Each edge on one axis
                    # has the same mass as the parallel edge on that square.
                    panel={edge:.5*(totals[k,t,rule,0,edge].mean(0)+totals[k,t,rule,1,edge].mean(0)) for edge in EDGES}
                    for group,mask in masks.items():
                        ident=dict(k=k,rule=rule,template=t,group=group,n=mask.sum())
                        for edge,u in panel.items():
                            edges.append(dict(**ident,edge=edge,**dict(zip(fields,u[mask].sum(0),strict=True))))
                        col=[fields.index(key) for key in METRICS]
                        q,r,m,o=[v[mask][:,col] for v in panel.values()]
                        var=decomposition(q,r,m,o)
                        bounds=np.percentile(weights[:,mask]@(q-r),[2.5,97.5],axis=0)
                        for j,key in enumerate(METRICS):
                            fq,fr,fi,total=[v[:,j].sum() for v in var]
                            fact.append(dict(**ident,metric=key,query=q[:,j].sum(),reference=r[:,j].sum(),
                                     paired=m[:,j].sum(),opposite=o[:,j].sum(),difference=(q-r)[:,j].sum(),
                                     lo=bounds[0,j],hi=bounds[1,j],var_q=fq,var_r=fr,var_i=fi,total=total))
                    if t=="parity":
                        old=prior[f"{k}.{rule}.parity.within"]
                        assert np.all(panel["matched"][:,col]<=3*old[:,col]+1.e-9)
            for p in ("all",*P):
                flag=normal if p=="all" else normal&np.array([v["product"]==p for v in rows])
                for direction,sign in (("gain",1),("loss",-1)):
                    use=flag&(sign*init[:,fields.index("delta_alert")]>0)
                    values=dict(zip(fields,init[use].sum(0),strict=True))
                    assert abs(values["flips"]-use.sum())<1.e-8
                    anchor.append(dict(k=k,product=p,group="normal",direction=direction,n=flag.sum(),
                                       flips=values["flips"],score=values["score"],threshold=values["threshold"]))
    assert [v["flips"] for v in anchor if v["product"]=="all"]==[14.,3.,4.,0.]
    table("edges.csv",edges)
    table("factorial.csv",fact)
    table("anchor.csv",anchor)
    save("summary.json",dict(earlier=earlier,fields=fields,edges=EDGES,scores=[low,high],source=source,
       metrics=METRICS,note="Both switches equally likely independently. Conditional variance averaged across XOR squares and common R30 draws. First/pair use scaled one-hot."))


if __name__=="__main__":
    main()
