"""D42d. Conditional ordering inside one given cell. No detector chooses cells from labels."""
from contextlib import ExitStack
import numpy as np
import pandas as pd
from common import OUT, parent_file, save, expired
from scorecard import parents, read
from contrast.score import P
from evidence.verify import groups, mask_cells

IDX = np.arange(3136).reshape(28,2,28,2).transpose(0,2,1,3).reshape(784,4)
MODES = "OO RO uO OR RR ZO OZ ZZ SO OS SS".split()
KEYS = ["layout","role","stop","mode"]


def outcomes(v,y):
    assert np.isfinite(v).all()
    compare = y[..., :,None] & ~y[..., None,:]
    pairs = compare.sum((-1,-2))
    assert np.isin(pairs,[3,4]).all()
    win = ((v[..., :,None]>v[..., None,:]) & compare).sum((-1,-2))
    ties = ((v[..., :,None]==v[..., None,:]) & compare).sum((-1,-2))
    top = v==v.max(-1,keepdims=True)
    mult = top.sum(-1)
    return dict(auc=(win+.5*ties)/pairs, hit=(top&y).sum(-1)/mult,
                top_tie=(mult>1).astype(float), pair_tie=ties/pairs, ties=ties)


def roles(f):
    x = f["fine"].astype(int)
    flags = np.zeros((len(x),3136),bool)
    flags[np.arange(len(x))[:,None],x] = True
    levels = flags[:,IDX].sum(-1)
    assert np.isin(levels,[0,4]).all()
    return levels==4


def arrays(p,a,b,rows,h,refs,layout,g,denominator):
    old = read(a,p+".json")
    assert old==read(b,p+".json")
    assert old["ids"]==[r["id"] for r in rows+h] and old["refs"]==[r["id"] for r in refs]
    pos,neg=g["pos"],g["neg"]
    assert all(rows[i]["role"]=="dev" and not rows[i]["label"] for i in neg)
    x=mask_cells([rows[i] for i in pos],56)[:,IDX]
    n=(x>0).sum(-1)
    q,c=np.nonzero((n>0)&(n<4))
    ix=pos[q]
    y=x[q,c]>0
    bit=read(a).get("parity")
    with ExitStack() as ctx:
        fa=ctx.enter_context(np.load(parent_file(a,p+".npz")))
        fb=ctx.enter_context(np.load(parent_file(b,p+".npz"))) if a!=b else fa
        keep=roles(fa)
        assert np.array_equal(keep,roles(fb))
        kept=keep[ix,c]
        match=keep[neg][:,c].T==kept[:,None]
        count=match.sum(1)
        denom=np.where(count>0,count,np.nan)
        k=y.sum(1)
        frame=pd.DataFrame(dict(product=p, id=[rows[i]["id"] for i in ix], tiny=g["tiny"][ix],
                        layout=layout,bit=bit if bit is not None else -1, role=np.where(kept,"kept","outer"),
                        cell=c, touched=k, chance=k/4, pairs=k*(4-k), controls=count))
        if bit!=1:
            for j,i in enumerate(pos):
                denominator.append(dict(product=p,id=rows[i]["id"],tiny=g["tiny"][i],layout=layout,
                                      active=(n[j]>0).sum(),full=(n[j]==4).sum(),usable=(q==j).sum()))
        for depth in (11,12):
            assert np.array_equal(fa[str(depth)+"OO.field"],fb[str(depth)+"OO.field"])
            for mode in MODES:
                raw=fb if "S" in mode else fa
                z=raw[str(depth)+mode+".field"]
                v=z[ix[:,None],IDX[c]]
                w=z[neg][:,IDX[c]].transpose(1,0,2)
                query=outcomes(v,y)
                control=outcomes(w,y[:,None,:])
                if depth==11:
                    if mode=="OO":
                        orig=v
                    elif mode in ("uO","OR"):
                        np.testing.assert_array_equal(v,orig)
                    elif mode in ("RO","RR"):
                        np.testing.assert_array_equal(v,np.where(kept[:,None],orig,np.roll(orig,1,axis=1)))
                    if mode in ("ZO","ZZ"):
                        assert (query["auc"][~kept]==.5).all()
                        assert (query["hit"][~kept]==k[~kept]/4).all()
                avg={"neg_"+s:(match*t).sum(1)/denom for s,t in control.items()}
                yield frame.assign(stop=depth,mode=mode,**query,**avg)


def summary(f):
    assert not f.duplicated(KEYS+["id","cell"]).any()
    counts=["auc","hit","chance","pair_tie","top_tie","neg_auc","neg_hit","neg_pair_tie","neg_top_tie"]
    x=f.groupby(KEYS+["product","id","tiny"],as_index=False)[counts].mean()
    x["adv"]=x.hit-x.chance
    x["adv_auc"]=x.auc-x.neg_auc
    x["adv_hit"]=x.hit-x.neg_hit
    counts+=["adv","adv_auc","adv_hit"]
    def grouped(keys):
        report=x.groupby(keys,as_index=False)[counts].mean()
        den=f.groupby(keys,as_index=False).agg(n=("id","nunique"),cells=("id","size"),pairs=("pairs","sum"),
                pair_ties=("ties","sum"),top_ties=("top_tie","sum"),supported=("controls",lambda a:(a>0).sum()),
                min_normal=("controls","min"),total_normal_cells=("controls","sum"))
        return report.merge(den,on=keys,validate="1:1")
    return grouped(KEYS),grouped(KEYS+["product"]),x


def main():
    a,b,c=parents()[:2],parents()[2:4],parents()[4:6]
    assert [read(i)["k"] for i in a+b]==[98,392]*2 and [read(i)["parity"] for i in c]==[0,1]
    denominator=[]
    data=[]
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        for x,y,name in ((a[0],b[0],"phase98"),(a[1],b[1],"mean392"),(c[0],c[0],"paired"),(c[1],c[1],"paired")):
            data.extend(arrays(p,x,y,rows,h,refs,name,g,denominator))
        print(p,len(data),flush=True)
    d=pd.DataFrame(denominator)
    assert len(d)==275*3 and (d.active==d.full+d.usable).all()
    f=pd.concat(data,ignore_index=True)
    base=f[(f.stop==11)&(f["mode"]=="OO")]
    for k,portion in d.groupby("layout"):
        for role in (["outer","kept"] if k=="paired" else [None]):
            sub=base[base.layout==k]
            if role: sub=sub[sub.role==role]
            assert np.array_equal(sub.groupby("id").size().reindex(portion.id,fill_value=0),portion.usable)
    d.to_csv(OUT/"eligibility.csv",index=False)
    f.to_csv(OUT/"cells.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    full=[]
    prod=[]
    events=[]
    for scope,z in (("tiny",f[f.tiny]),("all",f)):
        for subset,w in (("all",z),("matched",z[z.controls>0])):
            score,by,ev=summary(w)
            if subset=="all":
                for table in (score,by,ev):
                    table[["adv_auc","adv_hit","neg_auc","neg_hit","neg_pair_tie","neg_top_tie"]] = np.nan
            full.append(score.assign(scope=scope,subset=subset))
            prod.append(by.assign(scope=scope,subset=subset))
            if scope=="all":
                events.append(ev.assign(subset=subset))
    pd.concat(full).to_csv(OUT/"local.csv",index=False)
    pd.concat(prod).to_csv(OUT/"local_by.csv",index=False)
    pd.concat(events).to_csv(OUT/"per_image.csv",index=False)
    save("summary.json",dict(inputs=parents(),products=len(P),loaded=275,qualified=int((d[d.layout=="paired"].usable>0).sum()),
             cells=int(d[d.layout=="paired"].usable.sum()),diagnostic="Post hoc within-cell discrimination only"))


if __name__=="__main__":
    main()
