"""C14b. Keep a fixed image score and fixed alert when comparing equal-area review outputs."""
import numpy as np
from common import OUT,save,expired,parent_file,read_jsonl,product_rows
from scorecard import read,table,metric,parents,dump_metrics
from evidence.verify import mask_pixels
from semanticpair.score_box import touch,P
from semanticpair.offset_score import geometry
from semanticpair.dino_box import SIDES,NAMES,points

R=4096


def collect(run):
    raw=read_jsonl(parent_file(run,"predictions.jsonl"))
    records={r["id"]:r for r in raw}
    arms=read(run)["arms"]
    positive=[]
    negative=[]
    values=[]
    wrong=[]
    for p in P:
        expired()
        rows=product_rows(p,"manifest" if p in P[:2] else "extension",("dev",))["dev"]
        pos=[]
        for r in rows:
            q=records.pop(r["id"])
            assert q["product"]==p
            for name,m in q["maps"].items():
                assert name in NAMES and m["alert"]==int(m["score"]>m["threshold"])
                assert m["points"]==points(np.array(m["positions"]),m["shape"]).tolist()
            if r["label"]:
                pos.append((q,r))
            else:
                negative.append(q)
        rect=np.array([[[[q["arms"][str(s)][m]["rect"][a] for a in arms] for s in SIDES] for m in NAMES] for q,r in pos])
        assert rect.shape==(len(pos),len(NAMES),len(SIDES),len(arms),4)
        assert np.all(np.prod(rect[...,2:]-rect[...,:2],axis=-1)==np.array(SIDES)[None,None,:,None]**2)
        cov=[]
        for i,(rec,row) in enumerate(pos):
            xy=mask_pixels(row["mask_path"],row["mask_sha256"])
            z=touch(xy,rect)/len(xy[0])
            cov.append(z)
            g={}
            for l,m in enumerate(NAMES):
                for j,s in enumerate(SIDES):
                    k=rec["arms"][str(s)][m]["k"]
                    if k:
                        a=geometry(xy,rect[i,l,j,arms.index("AD")])
                        assert abs(a["original"]-z[i,l,j,arms.index("AD")])<1.e-12
                        g[m,s]=a
            positive.append(dict(**rec,tiny=row["tiny"],geom=g))
        a=np.stack(cov)
        ix=np.arange(len(pos))
        values.append(a[ix,ix])
        wrong.append((a.sum(0)-a[ix,ix])/(len(pos)-1))
    assert not records and len(positive)==275 and len(negative)==231
    return positive,negative,np.concatenate(values),np.concatenate(wrong),arms


def main():
    source=parents()[0]
    records,negative,cov,wrong,arms=collect(source)
    tab=[]
    contrasts=[]
    geo=[]
    shifts=[]
    overview=[]
    a=np.array([r["tiny"] for r in records])
    assert a.sum()==213
    p=np.array([r["product"] for r in records])
    points_by={m:np.array([r["maps"][m]["points"] for r in records]) for m in NAMES}
    flags={m:np.array([r["maps"][m]["alert"] for r in records],bool) for m in NAMES}
    dist=np.linalg.norm(points_by["D336"][:,0]-points_by["D784"][:,0],axis=1)
    for m in NAMES:
        overview.append(dict(model=m,normal=len(negative),fp=sum(r["maps"][m]["alert"] for r in negative),
            positive=len(records),alerts=int(flags[m].sum()),tiny=int(a.sum()),tiny_alerts=int(flags[m][a].sum()),
            pair_med=np.median(np.linalg.norm(points_by[m][:,0]-points_by[m][:,1],axis=1)),
            from336_med=np.median(np.linalg.norm(points_by[m][:,0]-points_by["D336"][:,0],axis=1))))
    def column(name,s,arm):
        return cov[:,NAMES.index(name),SIDES.index(s),arms.index(arm)]
    for pool,take in (("all",np.ones_like(a,bool)),("tiny",a),("large",~a),("near32",a&(dist<=32)),
                      ("mid32_100",a&(dist>32)&(dist<=100)),("far100",a&(dist>100))):
        ids=np.flatnonzero(take)
        if not len(ids):
            continue
        rng=np.random.default_rng(6141)
        boot=np.hstack([rng.choice(ids[p[ids]==name],(R,int((p[ids]==name).sum())))
                        for name in P if (p[ids]==name).any()])
        for j,s in enumerate(SIDES):
            expired()
            key=dict(pool=pool,n=len(ids),side=s)
            def delta(target,method,base,alt):
                u=column(target,s,method)
                v=column(base,s,alt)
                d=u-v
                z=(u>.5).astype(int)-(v>.5)
                lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
                hl,hh=np.quantile(z[boot].sum(1),[.025,.975])
                contrasts.append(dict(**key,model=target,arm=method,ref=base,control=alt,
                    delta=d[ids].mean(),lo=lo,hi=hi,up=int((d[ids]>0).sum()),down=int((d[ids]<0).sum()),
                    gain=int((z[ids]>0).sum()),loss=int((z[ids]<0).sum()),half_lo=hl,half_hi=hh))
            for k,m in enumerate(NAMES):
                sub=[r["arms"][str(s)][m] for r in records]
                v=flags[m]
                for prod in (("all",*P) if pool in ("tiny","all") else ("all",)):
                    ix=ids if prod=="all" else ids[p[ids]==prod]
                    if not len(ix):
                        continue
                    for u,arm in enumerate(arms):
                        z=cov[ix,k,j,u]
                        b=v[ix]
                        row=dict(pool=pool,n=len(ix),product=prod,side=s,model=m,arm=arm,
                            cover=z.mean(),half=int((z>.5).sum()),hit=int((z>0).sum()),full=int((z==1).sum()),
                            wrong=wrong[ix,k,j,u].mean(),alerts=int(b.sum()),alert_cover=(z*b).mean(),
                            alert_half=int(((z>.5)&b).sum()),alert_hit=int(((z>0)&b).sum()))
                        tab.append(row)
                include=[records[i]["geom"][m,s] for i in ids if (m,s) in records[i]["geom"]]
                if include:
                    geo.append(dict(**key,model=m,long=len(include),**{
                        t:np.mean([r[t] for r in include]) for t in include[0]}))
                sep=np.linalg.norm(points_by[m][:,0]-points_by[m][:,1],axis=1)
                for group,g in (("all",np.ones(len(sub),bool)),("fits",np.array([r["peaks_fit"] for r in sub])),
                               ("apart",np.array([not r["peaks_fit"] for r in sub]))):
                    ix=ids[g[ids]]
                    if not len(ix):
                        continue
                    shifts.append(dict(pool=pool,n=len(ix),side=s,model=m,pair=group,disp_median=np.median(dist[ix]),
                        local_sep=np.median(sep[ix]),wide=sum(sub[i]["k"]==1 for i in ix),
                        tall=sum(sub[i]["k"]==2 for i in ix),tie=sum(sub[i]["all_ties"][sub[i]["k"]]>1 for i in ix),
                        **{arm:column(m,s,arm)[ix].mean() for arm in arms}))
                for arm,base in (("AD","QS"),("AD","peak"),("AD","AT"),("AD","rawD"),("AD","AS"),
                          ("AD","safe"),("QS","peak"),("mid","peak"),("safe","peak"),("hull","mid"),
                          ("menuD","menuS"),("peakD","peak")):
                    delta(m,arm,m,base)
            for target,base in (("D784","D336"),("D784","Q392"),("D336","Q392"),("D392","Q392")):
                for arm in ("AD","QS","peak","safe","menuD","menuS"):
                    delta(target,arm,base,arm)
    table("panel.csv",tab)
    table("contrasts.csv",contrasts)
    table("geometry.csv",geo)
    table("peak.csv",shifts)
    table("alerts.csv",overview)
    np.savez_compressed(OUT/"items.npz",cov=cov,wrong=wrong,
        ids=np.array([r["id"] for r in records]),tiny=a,models=np.array(NAMES),sides=SIDES,arms=np.array(arms))
    estimates=[r for r in tab if r["pool"]=="tiny" and r["product"]=="all" and r["arm"]=="AD"]
    dump_metrics([metric("C14","dev",r["model"]+"."+str(r["side"]),"coverage",r["cover"],"fraction","panel.csv")
                 for r in estimates])
    save("summary.json",dict(source=source,n=len(records),main=estimates,
         note="Full heatmap, single rectangle; alert evaluated separately at fixed per-product trainfit max."))
if __name__=="__main__":
    main()
