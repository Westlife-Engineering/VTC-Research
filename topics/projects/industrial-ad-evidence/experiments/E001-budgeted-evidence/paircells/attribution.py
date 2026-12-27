"""First support. Exact four-factor outcome contrasts for terminal maps."""
import itertools
import numpy as np
from common import OUT,save,parent_file,expired
from contrast.score import P
from reexpand.panel import Panel,EVENTS
from reexpand.dense import centers,head
from reexpand.split_cross import draw
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics
from paircells.score import decompose

NAMES=("core","middle","tail","gallery")
ALL=EVENTS+("common","only","plus","minus")
EDGES=[(i,i|(1<<k),k) for i in range(16) for k in range(4) if not i&(1<<k)]
PATHS=list(itertools.permutations(range(4)))


def process(p,engine,job,old,rng):
    panel=Panel(p,engine)
    panel.start(0)
    meta=read(job,p+".json")
    assert meta["ids"]==panel.ids
    reg=head(read(job)["fit"],p)
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(old,p+".npz")) as prev:
        for i in range(16):
            s,ix,t,near,h=(f[f"{i}."+n] for n in ("s","ix","point","near","third"))
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            model=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,56,reg)
            np.testing.assert_array_equal(t,model)
            q=panel.add(str(i),s,ix,t,keep=True)
            if i in (0,15):
                key="f0.k196."+("same" if i else "repeat")
                np.testing.assert_array_equal(prev[key+".s"],s)
                np.testing.assert_array_equal(prev[key+".q"],q)
    arrays=[]
    v=np.stack([panel.raw[str(i)][-1] for i in range(16)],1)
    assert np.isfinite(v).all()
    for i,j,k in EDGES:
        raw=decompose(panel,str(j),str(i))
        np.testing.assert_allclose(raw[:,0],v[:,j,0]-v[:,i,0],atol=1.e-10)
        arrays.append(np.column_stack([v[:,j]-v[:,i],raw[:,1],raw[:,2]-raw[:,3],raw[:,2:4]]))
    save(p+".json",dict(ids=panel.ids))
    np.savez_compressed(OUT/(p+".npz"),**panel.saved)
    print(p,flush=True)
    return v,np.stack(arrays,axis=1),draw(rng,panel.dev)


def main():
    job,old=parents()[:2]
    assert read(job)["job"]==read(old)["jobs"][0] and read(old)["first"]
    engine=Review()
    rng=np.random.default_rng(7901)
    vals,deltas,draws=zip(*(process(p,engine,job,old,rng) for p in P))
    vertices=np.concatenate(vals,0)
    diffs=np.concatenate(deltas,0)
    u=np.concatenate(draws,1)
    assert diffs.shape==(506,32,len(ALL))
    out=[dict(arm=str(i),**dict(zip(EVENTS,v))) for i,v in enumerate(vertices.sum(0))]
    edge=[dict(before=i,after=j,factor=NAMES[k],**dict(zip(ALL,v))) for (i,j,k),v in zip(EDGES,diffs.sum(0),strict=True)]
    orders=[]
    per=[]
    for order,seq in enumerate(PATHS):
        expired()
        before=0
        x=np.zeros((506,4,len(ALL)))
        for at,k in enumerate(seq):
            after=before|(1<<k)
            x[:,k]=diffs[:,EDGES.index((before,after,k))]
            orders.append(dict(order=order,step=at,before=before,after=after,factor=NAMES[k],**dict(zip(ALL,x[:,k].sum(0)))))
            before=after
        np.testing.assert_allclose(x[:,:,:len(EVENTS)].sum(1),vertices[:,15]-vertices[:,0],atol=1.e-10)
        per.append(x)
    avg=np.mean(per,0)
    totals=np.stack(per).sum(1)
    effects=[]
    for i,factor in enumerate(NAMES):
        value=avg[:,i]
        limits=np.quantile(u@value,[.025,.975],axis=0)
        for j,field in enumerate(ALL):
            x=totals[:,i,j]
            effects.append(dict(factor=factor,field=field,mean=value[:,j].sum(),lo=limits[0,j],hi=limits[1,j],
                            order_min=x.min(),order_max=x.max(),order_span=np.ptp(x)))
    np.testing.assert_allclose(avg[:,:,0],avg[:,:,len(EVENTS)]+avg[:,:,len(EVENTS)+1],atol=1.e-10)
    for name,data in dict(vertices=out,edges=edge,orders=orders,factors=effects).items():
        table(name+".csv",data)
    dump_metrics([metric("DINO79c","six-dev",v["arm"],"R30_half",v["half"],"items","vertices.csv") for v in out])
    save("summary.json",dict(job=job,baseline=old,orders=24,edges=32,seed=7901,bootstrap=4096,
          engine=engine.meta,factors=NAMES,items=506))


if __name__=="__main__":
    main()
