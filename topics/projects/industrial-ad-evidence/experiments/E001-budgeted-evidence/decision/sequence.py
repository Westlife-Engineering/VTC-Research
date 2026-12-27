"""U22. Reverse clipping with a forward short circuit for binary decisions.

For strict z>t and c = clip(z,x-r,x+r), decide low when x+r<=t, high when
x-r>t, and use z>t otherwise. The identity holds even with intersecting or
mutually disjoint intervals across stages. Offline reference score is
independent of t. A forward pass that exits early does not recover the score.
"""
from itertools import combinations
import numpy as np
from common import expired,save
from contrast.score import P,load,NAMES
from evidence.policy import standard
from scale.score import alerts
from scorecard import dump_metrics,metric,parents,read,table,roc_weights
from vision.analyze import reduce

BLOCKS=(8,12,16,20,23)
ARMS={
    "full16_23":((16,23),()),
    "clip16_50":((16,23),((16,.5),)),
    "clip16_100":((16,23),((16,1.),)),
    "tri":((16,23),((12,1.),(16,.5))),
    "quad":((16,23),((8,1.5),(12,1.),(16,.5))),
    "three_wide":((16,23),((12,1.5),(16,1.))),
    "four_wide":((16,23),((8,2.),(12,1.5),(16,1.))),
    "jump":((16,23),((8,1.5),(16,.5))),
    "full12_20":((12,20),()),
    "clip12_100":((12,20),((12,1.),)),
    "tri12":((12,20),((8,1.5),(12,1.))),
    "tri12_wide":((12,20),((8,2.),(12,1.))),
    "tri12_short":((12,20),((8,1.),(12,.5))),
    "only8":((8,8),()),"only12":((12,12),()),"only16":((16,16),())}


def reference(z,pair,guards):
    val=.5*(z[pair[0]]+z[pair[1]])
    for j,r in reversed(guards):
        val=np.clip(val,z[j]-r,z[j]+r)
    return val


def forward(lookup,t,pair,guards,shape):
    """Forward oracle: request each layer only on rows still undecided."""
    live=np.ones(shape,bool)
    out=np.zeros(shape,bool)
    depth=np.zeros(shape,dtype=np.int16)
    reads=np.zeros(shape,dtype=np.int16)
    last=None
    for j,r in guards:
        v=lookup(j,live)
        assert v.shape==(live.sum(),)
        depth[live]=j
        reads[live]+=1
        out[live]=v-r>t[live]
        nxt=(v+r>t[live])&(v-r<=t[live])
        live[live]=nxt
        last=v[nxt]
    if live.any():
        if not guards:
            last=lookup(pair[0],live)
            reads[live]+=1
        else:
            assert pair[0]==guards[-1][0]
        if pair[1]!=pair[0]:
            tail=lookup(pair[1],live)
            reads[live]+=1
        else:
            tail=last
        depth[live]=pair[1]
        out[live]=.5*(last+tail)>t[live]
    return out,depth,reads


def decisions(z,t,pair,guards):
    shape=np.broadcast_shapes(z[pair[0]].shape,np.shape(t))
    def lookup(j,mask):
        return np.broadcast_to(z[j],shape)[mask]
    return forward(lookup,np.broadcast_to(t,shape),pair,guards,shape)


def expected_cost(z,score,pair,guards,idx,neg,leave=False):
    """Exact chance that the random m14 cut lies in the cumulative intersection."""
    if not guards:
        return np.full(len(idx),float(pair[1])),np.full(len(idx),1.+(pair[0]!=pair[1]))
    lo=np.full(len(idx),-np.inf)
    hi=np.full(len(idx),np.inf)
    calls=np.ones(len(idx))
    cost=np.full(len(idx),float(guards[0][0]))
    def cdf(y):
        b=y[:,None]>score[neg]
        if leave:
            assert np.array_equal(idx,neg)
            b=b[~np.eye(len(idx),dtype=bool)].reshape(len(idx),-1)
        return alerts(b,14)
    for i,(j,r) in enumerate(guards):
        lo=np.maximum(lo,z[j][idx]-r)
        hi=np.minimum(hi,z[j][idx]+r)
        q=(cdf(hi)-cdf(lo)).clip(min=0)
        nxt=guards[i+1][0] if i+1<len(guards) else pair[1]
        cost+=(nxt-j)*q
        calls+=q
    return cost,calls


def rescale(raw,parts):
    z={}
    for j,x in raw.items():
        means=x[parts].mean(1,keepdims=True)
        sd=x[parts].std(1,keepdims=True)
        assert (sd>1.e-8).all()
        z[j]=x[None,:] if parts.shape[1]==16 else (x[None,:]-means)/sd
    return z


def main():
    root,m04,u21=parents()[:3]
    assert read(u21)["source"]==m04
    source=read(root)["index"]
    q=[];stress=[];allsets=np.asarray(list(combinations(range(16),14)))
    for p in P:
        expired()
        baseline=read(m04,p+".json")
        check=read(u21,p+".json")["decisions"]
        export=dict(ids=baseline["ids"],plans={})
        for model in ("3B","7B"):
            name,side,m,rows,h,g,x,_=load(source[p]["392"][model])
            assert (name,side,m)==(p,392,model) and [r["id"] for r in rows+h]==baseline["ids"]
            z0={j:standard(reduce(x[:,NAMES.index("b"+str(j))],2)) for j in BLOCKS}
            assert all(z0[j].tolist()==baseline["z"][f"{m}.392.b{j}"] for j in BLOCKS if j!=8)
            n=len(rows);dev=np.arange(16,n)
            pos,neg=g["pos"],g["neg"];tiny=pos[g["tiny"][pos]]
            export["plans"][m]={}
            for arm,(pair,steps) in ARMS.items():
                s=reference(z0,pair,steps)
                t=max(s[:16])
                dec,depth,reads=decisions(z0,t,pair,steps)
                assert np.array_equal(dec,s>t)
                tests=np.unique(np.concatenate([s]+[z0[j]+sign*r for j,r in steps for sign in (-1,1)]))
                matrix=decisions(z0,tests[:,None],pair,steps)[0]
                assert np.array_equal(matrix,s[None,:]>tests[:,None])
                if len(steps)==1:
                    label=f"{m}.392.b{pair[0]}+{m}.392.b{pair[1]}"
                    old=check[label]["clip"+str(int(100*steps[0][1]))]
                    assert s.tolist()==old["scores"] and t==old["cut"]
                    assert np.flatnonzero(depth==pair[1]).tolist()==old["request"]
                export["plans"][m][arm]=dict(scores=s.tolist(),cut=float(t),depth=depth.tolist(),reads=reads.tolist())
                full=reference(z0,pair,())
                raw=full>max(full[:16])
                m14=alerts(s[tiny,None]>s[neg],14)
                control=alerts(full[tiny,None]>full[neg],14)
                match=s[g["ix"]]-s[n:]
                row=dict(product=p,model=m,arm=arm,items=len(dev),tests=matrix.size,cut=t,
                     blocks=int(depth[dev].sum()),reads=int(reads[dev].sum()),
                     normal_blocks=int(depth[neg].sum()),normal_reads=int(reads[neg].sum()),
                     late=int((depth[dev]==pair[1]).sum()),fp=int(dec[neg].sum()),
                     tp=int(dec[pos].sum()),micro=int(dec[tiny].sum()),win=int((match>0).sum()),tie=int((match==0).sum()),
                     rescue=int((dec[tiny]&~raw[tiny]).sum()),loss=int((~dec[tiny]&raw[tiny]).sum()),
                     add=int((dec[neg]&~raw[neg]).sum()),clear=int((~dec[neg]&raw[neg]).sum()),
                     roc05=roc_weights(s,neg)[tiny].mean(),roc05_all=roc_weights(s,neg)[pos].mean(),
                     m14=m14.mean(),m14_diff=(m14-control).mean())
                for j in BLOCKS:
                    row["exit"+str(j)]=int((depth[dev]==j).sum())
                for k,ix in (("pos",pos),("neg",neg)):
                    a,b=expected_cost(z0,s,pair,steps,ix,neg,k=="neg")
                    row["exp14_blocks_"+k]=a.sum()
                    row["exp14_reads_"+k]=b.sum()
                q.append(row)
                z=rescale(z0,allsets)
                v=reference(z,pair,steps)
                th=np.take_along_axis(v,allsets,1).max(1,keepdims=True)
                act,exit_at,counts=decisions(z,th,pair,steps)
                assert (act==(v>th)).all()
                unconstrained=reference(z,pair,())
                pred=unconstrained>np.take_along_axis(unconstrained,allsets,1).max(1,keepdims=True)
                stress.append(dict(product=p,model=m,arm=arm,sets=len(allsets),
                    blocks=exit_at[:,dev].sum(1).mean(),reads=counts[:,dev].sum(1).mean(),
                    changed_exit=(exit_at[:,dev]!=depth[dev]).sum(1).mean(),
                    flip_tiny=(act[:,tiny]!=dec[tiny]).sum(1).mean(),
                    flip_neg=(act[:,neg]!=dec[neg]).sum(1).mean(),
                    tiny=act[:,tiny].sum(1).mean(),fp=act[:,neg].sum(1).mean(),
                    lost=(pred[:,tiny]&~act[:,tiny]).sum(1).mean(),gained=(~pred[:,tiny]&act[:,tiny]).sum(1).mean(),
                    dec_diff=(pred[:,dev]!=act[:,dev]).sum(1).mean()))
        save(p+".json",export)
    def aggregate(parts):
        totals=[]
        for m in ("3B","7B"):
            for arm in ARMS:
                d=dict(model=m,arm=arm)
                items=[r for r in parts if r["model"]==m and r["arm"]==arm]
                assert [r["product"] for r in items]==list(P)
                for k in items[0]:
                    if k in ("model","arm","product","cut","sets"):
                        continue
                    v=np.asarray([r[k] for r in items])
                    d[k]=v.mean() if k in ("roc05","roc05_all","m14","m14_diff") else v.sum()
                    if k=="m14_diff":
                        loo=(v.sum()-v)/5
                        d["leave_min"],d["leave_max"]=loo.min(),loo.max()
                d["blocks_mean"]=d["blocks"]/506
                d["reads_mean"]=d["reads"]/506
                if "normal_reads" in d:
                    assert sum(d["exit"+str(j)] for j in BLOCKS)==506
                    d["normal_mean"]=d["normal_blocks"]/231
                    d["exp14_mean"]=(d["exp14_blocks_neg"]+d["exp14_blocks_pos"])/506
                totals.append(d)
        return totals
    out=aggregate(q);deletes=aggregate(stress)
    metrics=[]
    for r in out:
        if r["model"]=="7B":
            print(r["arm"],*(round(r[k],4) for k in ("blocks_mean","reads_mean","normal_mean","micro","fp","m14","roc05")))
        for k,unit in (("blocks_mean","blocks"),("m14","fraction")):
            metrics.append(metric("U22","six-dev",r["model"]+"."+r["arm"],k,r[k],unit,"macro.csv"))
    table("macro.csv",out)
    table("product.csv",q)
    table("delete.csv",deletes)
    table("delete-product.csv",stress)
    dump_metrics(metrics)
    save("summary.json",dict(source=root,m04=m04,u21=u21,n=506,products=P,definitions=ARMS,
        check=int(sum(r["tests"] for r in out)),delete_sets=120,
        late="Number reaching the last depth, including all for a fixed arm.",
        cost="Layer counts and memory readouts only. Global layers, synchronization and preprocessing vary.",
        threshold="Strictly greater than trainfit max of the recursively clipped terminal score."))


if __name__=="__main__":
    main()
