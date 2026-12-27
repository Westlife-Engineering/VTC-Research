"""F01L. Read annotations only after a separate lock run. The type audit never feeds choices."""
from pathlib import Path
import re
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.verify import groups,mask_cells
from F01.lock import load
from scorecard import parents,read,table,metric,dump_metrics

B=8192
SEED=4101
VECTORS=("delta","query","normal","wrong","single","even","odd")


def guided(x,choice):
    return x[np.arange(len(x)),choice]


def collect(source):
    meta=read(source)
    codes=meta["questions"]["codes"]
    methods=meta["methods"]
    allrows=[]; cases=[]; match=[]; kind=[];details=[]
    for p in P:
        rows,h,g,_=groups(p)
        z=load(source,p+".npz")
        np.testing.assert_array_equal(z["ids"],[r["id"] for r in rows+h])
        n=len(rows)
        idx=methods.index("b20")
        side=z["choice"][:,idx]
        score=z["full"]
        alert=score>score[:16].max()
        wins=z["win"]
        pos,micro=g["pos"],g["tiny"]
        pixels=mask_cells([rows[i] for i in pos],14)
        proxy=pixels[:,wins[pos]].sum(-1)
        true=proxy[np.arange(len(pos)),np.arange(len(pos))]
        cover=true/pixels.sum(1)[:,None]
        other=((proxy>0).sum(0)-(true>0))/(len(pos)-1)
        vis={j:t for t,j in enumerate(pos)}
        actual={}
        for j,r in enumerate(rows):
            if j<16:
                assert r["role"]=="trainfit"
                continue
            label=bool(r["label"])
            assert r["role"]=="dev" and label==(j in vis)
            a=dict(product=p,id=r["id"],tiny=bool(micro[j]),positive=label,alert=bool(alert[j]))
            if label:
                t=vis[j]
                path=Path(r["path"])
                obj=path.parts[-3]
                code=re.search(r"_NG_([A-Z]{2})_C1_",path.name)[1]
                assert code in codes[:-1] and obj in codes[:-1]
                actual[j]=(obj,code)
                hit=true[t]>0
                hard=hit.sum()==1
                target=int(hit.argmax()) if hard else side[j]
                c=dict(**a,object=obj,code=code,hit=hit.tolist(),hard=bool(hard),none=not hit.any(),
                    top=int(target),correct=bool(target==side[j]))
                for name in VECTORS:
                    c[name]=z[name][j,target]-z[name][j,1-target]
                cases.append(c)
                a.update(hit=hit,cover=cover[t],other=other[t],code=code,hard=bool(hard))
                kind.append(dict(product=p,id=r["id"],object=obj,code=code,first=int(hit[0]),second=int(hit[1]),
                    b20=side[j],tiny=int(a["tiny"]),alert=int(alert[j])))
            else:
                a.update(hit=np.zeros(2,bool),cover=np.zeros(2),other=np.zeros(2),code="OK",hard=False)
            a.update(choice=z["choice"][j],values=z["values"][j])
            allrows.append(a)
        for u,v in enumerate(g["ix"]):
            i=n+u
            assert actual[v][0]==h[u]["type"] and h[u]["matched_id"]==rows[v]["id"]
            c=dict(product=p,id=rows[v]["id"],code=actual[v][1],object=actual[v][0],
                   close=bool(g["close"][u]),hit=bool(true[vis[v],side[v]]))
            for name in VECTORS:
                c[name]=z[name][v,side[v]]-z[name][i,side[i]]
            c["value"]=z["values"][v,side[v]]-z["values"][i,side[i]]
            c["full"]=score[v]-score[i]
            match.append(c)
        for group,s in (("normal",g["neg"]),("visible",pos),("fit",np.arange(16)),("hidden",np.arange(n,n+len(h)))):
            top=z["top"][s]
            details.append(dict(product=p,group=group,n=len(s),mass=z["mass"][s].mean(),valid=z["free"][s].mean(),
                agree=(top==top[:,:,:1]).all(-1).mean(),normal=(top==8).mean(),
                valid_count=z["free"][s].sum(),letters=top.size))
    assert (len(allrows),len(cases),len(match))==(506,275,172)
    assert sum(c["hard"] for c in cases)==197 and sum(c["none"] for c in cases)==64
    assert sum(c["close"] for c in match)==163
    return methods,codes,allrows,cases,match,kind,details


def semantic(codes,values,title,fields=("product",)):
    rng=np.random.default_rng(SEED)
    key=[tuple(r[k] for k in fields) for r in values]
    cls=np.array([codes.index(r["code"]) for r in values])
    n=len(key)
    indices=np.arange(n)
    # Within-product assignment. Reuse the identical permutations for every vector head.
    perms=np.zeros((B,n),dtype=int)
    labels=[]
    expected=np.zeros((n,8))
    for group in sorted(set(key)):
        ix=np.array([j for j,v in enumerate(key) if v==group])
        y=cls[ix]
        expected[ix]=np.bincount(y,minlength=8)/len(ix)
        perms[:,ix]=y[rng.random((B,len(ix))).argsort(1)]
        if np.unique(y).size>1:
            labels.extend(ix)
    groups=[]
    for p in P:
        a=np.array([r["product"]==p for r in values])
        if a.any():
            groups.append((p,a))
    for c in np.unique(cls):
        groups.append((codes[c],cls==c))
    groups.append(("all",np.ones(n,bool)))
    informative=np.isin(indices,labels)
    records=[];by_item=[]
    for name in VECTORS:
        x=np.stack([r[name] for r in values])
        z=x-x.mean(-1,keepdims=True)
        y=z[indices,cls]
        pred=(z*expected).sum(-1)
        null=z[indices[None,:],perms]
        raw=x[indices,cls]
        if title=="hard" and name=="delta":
            for j,r in enumerate(values):
                by_item.append(dict(product=r["product"],id=r["id"],code=r["code"],score=y[j],expected=pred[j],
                               raw=raw[j],informative=int(informative[j]),**dict(zip(codes[:-1],z[j]))))
        pos=ok=0
        for p,s in groups:
            if p in P and informative[s].any():
                ok+=1; pos+=int(y[s].sum()>pred[s].sum()+1.e-10)
            v=y[s].mean()
            sim=null[:,s].mean(1)
            # The per-type row summarizes contributions in the original strata only.
            eligible=p in P or p=="all"
            records.append(dict(arm=name,scope=title,group=p,n=s.sum(),eligible=informative[s].sum(),
                     mean=v,expected=pred[s].mean(),gap=(y[s]-pred[s]).mean(),raw=raw[s].mean(),
                     positive=(y[s]>0).sum(),rank1=(z[s].argmax(1)==cls[s]).sum(),
                     p=(1+int((sim>=v-1.e-12).sum()))/(B+1) if eligible else "",
                     q025=np.quantile(sim,.025) if eligible else "",q975=np.quantile(sim,.975) if eligible else "",
                     products=ok if p=="all" else "",wins=pos if p=="all" else ""))
    return records,by_item


def geometry(data,methods):
    n=len(data)
    def f(k):
        return np.array([r[k] for r in data])
    side=f("choice")
    hits=f("hit").astype(int)
    covered=f("cover")
    products=f("product")
    y=f("positive")
    alert=f("alert")
    tiny=f("tiny")
    rng=np.random.default_rng(SEED)
    out=[]
    for scope,g in (("visible",y),("tiny",tiny),("alert",alert&y),("alert_tiny",alert&tiny),
                    ("normal",~y),("only_one",f("hard"))):
        for p in ("all",*P):
            s=g if p=="all" else g&(products==p)
            if not s.any():
                continue
            masks=[s&(products==q) for q in P if (s&(products==q)).any()]
            if p=="all":
                ix=np.hstack([rng.choice(np.flatnonzero(m),(4096,m.sum())) for m in masks])
            for j,k in enumerate(methods):
                chosen=side[:,j]
                got=guided(hits,chosen)
                shift=chosen!=side[:,methods.index("b20")]
                base=guided(hits,side[:,methods.index("b20")])
                alt=guided(hits,1-side[:,methods.index("b20")])
                expect=sum((alt[m]-base[m]).sum()*shift[m].mean() for m in masks)
                d=got-base
                lo,hi=np.quantile(d[ix].sum(1),[.025,.975]) if p=="all" else ("","")
                ref=guided(hits,side[:,methods.index("b720")])
                out.append(dict(scope=scope,product=p,arm=k,n=s.sum(),hit=got[s].sum(),cover=guided(covered,chosen)[s].mean(),
                    other=guided(f("other"),chosen)[s].sum(),half=(guided(covered,chosen)[s]>=.5).sum(),
                    second=chosen[s].sum(),changes=shift[s].sum(),rescue=(d[s]>0).sum(),lost=(d[s]<0).sum(),
                    effect=d[s].sum(),random=base[s].sum()+expect,lo=lo,hi=hi,
                    v7win=(got[s]>ref[s]).sum(),v7lose=(got[s]<ref[s]).sum()))
    for arm,x in (("first",169),("b16",188),("b20",190)):
        assert next(r for r in out if (r["product"],r["scope"],r["arm"])==("all","visible",arm))["hit"]==x
    return out


def main():
    source=parents()[0]
    methods,codes,data,cases,match,kind,details=collect(source)
    hard=[c for c in cases if c["hard"]]
    groups=[("hard",hard,("product",)),("hard_side",hard,("product","top")),
            ("hard_strict",hard,("product","top","tiny","correct")),
            ("hard_tiny",[c for c in hard if c["tiny"]],("product",)),
            ("neither",[c for c in cases if c["none"]],("product",)),
            ("paired",match,("product",)),("close",[c for c in match if c["close"]],("product",)),
            ("paired_hit",[c for c in match if c["hit"]],("product",))]
    tests=[]; items=[]
    for name,rows,fields in groups:
        expired()
        result,special=semantic(codes,rows,name,fields)
        tests+=result;items+=special
    geom=geometry(data,methods)
    paired=[]
    for name,rows,_ in groups[5:]:
        v=np.stack([r["value"] for r in rows])
        for key,x in zip(methods+["full"],[*v.T,np.array([r["full"] for r in rows])],strict=True):
            paired.append(dict(scope=name,arm=key,n=len(rows),wins=(x>0).sum(),ties=(x==0).sum(),
                               lost=(x<0).sum(),average=x.mean()))
    table("cases.csv",kind)
    table("details.csv",details)
    table("items.csv",items)
    table("semantic.csv",tests)
    table("geometry.csv",geom)
    table("paired.csv",paired)
    table("ontology.csv",[dict(key=k,n=sum(r["code"]==k for r in kind),hard=sum(r["code"]==k and r["first"]!=r["second"] for r in kind),
                  matched=sum(r["code"]==k for r in match)) for k in codes[:-1]])
    panel=[r for r in geom if r["product"]=="all" and r["scope"]=="visible"]
    dump_metrics([metric("F01L","six-dev",r["arm"],"hit",r["hit"],"items","geometry.csv") for r in panel])
    save("summary.json",dict(inputs=parents(),type_mismatch=sum(r["object"]!=r["code"] for r in kind),
          n=len(data),hard=len(hard),visible=len(cases),paired=len(match),seed=SEED,draws=B,
          valid=sum(int(r["valid_count"]) for r in details),letters=sum(r["letters"] for r in details)))


if __name__=="__main__":
    main()
