"""DINO72b. Compare real and synthetic KV mass over exactly the same normal set."""
import numpy as np
from common import parent_file,expired,save
from contrast.score import P
from reexpand.dense import head,centers
from reexpand.key_weight import Mode,configs,L,H,MODES
from reexpand.panel import Panel,merge,BOOT,EVENTS
from reviewpath.cpu import Review
from scorecard import parents,read,table


def tests():
    for q in (L,H):
        zero=Mode(q,"zero",-1).name
        for m in MODES:
            first,last=(Mode(q,m,j).name for j in (0,1))
            yield "timing",first,last
            yield "first",first,zero
            yield "last",last,zero
        for j in (0,1):
            for name,a,b in (("content","wide","next"),("mass_fine","wide","fine"),
                             ("duplicate","physical","next"),("target","next","tail"),
                             ("target","next","spread")):
                yield name,Mode(q,a,j).name,Mode(q,b,j).name


def collect(panel,job,back,base,plans,drift):
    p=panel.p
    info=read(job)
    fold=info["fold"]
    panel.start(fold)
    meta=read(job,p+".json")
    assert not info["probe"] and (info["back"],info["old"])==(back,base)
    assert meta==read(back,p+".json")==read(base,p+".json")
    assert meta["ids"]==panel.ids and meta["observed"]==panel.ids+meta["rest"]
    reg=head(info["fit"],p)
    with np.load(parent_file(job,p+".npz")) as f:
        anchor=f[Mode(L,"zero",-1).name+".support"]
        for cfg in configs():
            expired()
            k=cfg.name
            s,ix,pt,h,near,rank=[f[k+"."+a] for a in ("s","ix","point","third","near","support")]
            np.testing.assert_array_equal(rank,anchor)
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,h,56,reg))
            panel.add(k,s,ix,pt,keep=True)
            if cfg.method=="physical":
                cmp=Mode(cfg.q,"next",cfg.phase).name
                t=f[cmp+".s"]
                d=np.abs(s-t)
                drift.append(dict(product=p,fold=fold,arm=k,ref=cmp,n=len(s),avg=d.mean(),maximum=d.max(),
                      changed=int((d>0).sum()),pair_diff=int(np.any(ix!=f[cmp+".ix"],1).sum()),
                      point_diff=int(np.any(pt!=f[cmp+".point"],1).sum()),
                      T_flip=int(((s[panel.sel]>s[:16].max())!=(t[panel.sel]>t[:16].max())).sum())))
    panel.compare(plans)


def effects(data,plans,rows):
    def term(q,m):
        a=plans.index(("timing",Mode(q,m,0).name,Mode(q,m,1).name))
        return np.eye(len(plans))[a]
    def contrasts(q):
        front,tail,spread,fine,wide,copy=[term(q,m) for m in MODES]
        return dict(total=wide,repeat=copy,controlled=front,by_content=wide-front,by_content_at_mass1=fine,
             by_mass_at_fine=wide-fine,by_mass_at_coarse=front,interaction=wide-front-fine,
             site_vs_tail=front-tail,site_vs_spread=front-spread,tail=tail,spread=spread,numeric=copy-front)
    w=np.concatenate([r[3] for r in data],axis=1)
    v=np.concatenate([r[2] for r in data],axis=0)
    u=np.stack([r[2].sum(0) for r in data])
    output=[]
    for q in (L,H,"difference"):
        for k,y in contrasts(H if q=="difference" else q).items():
            if q=="difference":
                y=y-contrasts(L)[k]
            change=np.einsum("a,nab->nb",y,v)
            part=np.einsum("a,pab->pb",y,u)
            lo,hi=np.quantile(w@change,[.025,.975],axis=0)
            for j,event in enumerate(EVENTS):
                z=part[:,j]
                np.testing.assert_allclose(z.sum(),sum(c*r[event] for c,r in zip(y,rows,strict=True)),atol=1.e-9)
                output.append(dict(query=q,effect=k,outcome=event,delta=z.sum(),lo=lo[j],hi=hi[j],
                          positive=int((z>1.e-9).sum()),min_loo=z.sum()-z.max(),max_loo=z.sum()-z.min()))
    table("effects.csv",output)


def main():
    jobs=parents()[:8]
    prior=read(parents()[8])
    assert [read(j)["fold"] for j in jobs]==list(range(8))
    plans=list(tests())
    batches=[];drift=[]
    rng=np.random.default_rng(7202)
    engine=Review()
    for p in P:
        panel=Panel(p,engine)
        for j,k,b in zip(jobs,prior["jobs"],prior["olds"],strict=True):
            collect(panel,j,k,b,plans,drift)
        batches.append(panel.finish(rng))
    macro,rows=merge(batches,plans,"DINO72b")
    effects(batches,plans,rows)
    table("numerics.csv",drift)
    save("summary.json",dict(jobs=jobs,prior=parents()[8],arms=len(macro),tests=len(rows),
          engine=engine.meta,seed=7202,draws=BOOT,design="First minus last. Next vs tail or spread share mass 4. "
          "2x2 prior mass 1 vs 4, detail vs repeated mean. SDPA zero-mask controls. "
          "Numerics compare physical repeated K/V against log(4) prior."))


if __name__=="__main__":
    main()
