"""D49e. A T16-only CV ratio across all eight reference blocks."""
from itertools import product
from collections import defaultdict
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from reexpand.stage import Route
from reexpand.cutoffs import values
from productmix.upper import load_csv
from scorecard import parents,read,table

WIDTH=(98,196,392)
RULES=("T","R","Rc")
KEYS=("micro","fp","tp","half","cover","pure","requests","positions","attention","macro_half")
INDEX=np.arange(6)
DESIGN=list(product((12,11),("phase","mean")))


def name(d,r,width):
    return Route(784,d,3,d,width,r).name


def selection(fixed):
    chosen={};by=[];blocks=[]
    for f,src in enumerate(fixed):
        assert read(src)["fold"]==f
        groups=[]
        inputs=defaultdict(list)
        for p in P:
            groups.append(read(src,p+".json")["refs"])
            with np.load(parent_file(src,p+".npz")) as z:
                for d,r in DESIGN:
                    def cv(width):
                        x=z[name(d,r,width)+".s"][:16]
                        assert x.min()>0 and x.std()>0
                        return x.std()/x.mean()
                    inputs[d,r].append(cv(98)/cv(392))
        blocks.append(groups)
        for (d,r),v in inputs.items():
            assert len(set(v))==len(P)
            order=np.argsort(-np.array(v),kind="stable").argsort()
            for i,p in enumerate(P):
                by.append(dict(fold=f,product=p,depth=d,rep=r,ratio=v[i],rank=order[i]+1))
            for n in (2,3):
                chosen[f,d,r,n]=order<n
    assert [len(set(np.ravel(b))) for b in zip(*blocks,strict=True)]==[64]*6
    assert chosen[0,12,"phase",3].tolist()==[True,False,False,True,True,False]
    table("ranks.csv",by)
    return chosen,blocks


def extract(q,rule,main=False):
    prefix=rule if main else dict(T="T",R="R30",Rc="R30c")[rule]
    def field(key):
        suffix="2048" if not main and key in ("half","cover") else ""
        return float(q[prefix+"_"+key+suffix])
    n=float(q["n"])
    count=float(q["selected"]) if main else n*int(".n392." in q["arm"])
    mult=1 if main else n
    return np.array([field(k) for k in KEYS[:5]]+[float(q["pure_half" if main else "pure"]),
                count,float(q["positions"])*mult/506,float(q["pairs"])*mult/506,
                field("half")/float(q["tiny"])/6])


def panel(fixed,dynamic,chosen,check):
    out=[];detail=[];reg=0
    for f,(job,online) in enumerate(zip(fixed,dynamic,strict=True)):
        assert read(online)["fixed"]==job
        static={(v["arm"],v["product"]):v for v in load_csv(job,"by")}
        dyn={v["product"]:v for v in load_csv(online,"by") if v["arm"]==read(online)["primary"]}
        for p in P:
            dyn[p]["tiny"]=static[name(12,"phase",98),p]["tiny"]
        for rule in RULES:
            def retrieve(d,r,k):
                return np.stack([extract(static[name(d,r,k),p],rule) for p in P])
            for d,r in DESIGN:
                lo,mid,hi=[retrieve(d,r,k) for k in WIDTH]
                for n in (2,3):
                    own=chosen[f,d,r,n]
                    selected=np.where(own[:,None],hi,lo)
                    options=dict(cv=selected,perm=(lo*(6-n)+hi*n)/6,low=lo,mid=mid,high=hi)
                    if d==11 and n==2:
                        for j,p in enumerate(P):
                            old=check[f,r,p]
                            assert bool(int(old["high"]))==own[j]
                            expected=[float(old[rule+"_"+k]) for k in KEYS[:5]]+[float(old["pure"])]
                            np.testing.assert_allclose(selected[j,:6],expected,rtol=0,atol=1.e-9)
                            reg+=1
                    if (d,r,n)==(12,"phase",3):
                        options.update(reverse=np.where(own[:,None],lo,hi),mean11=retrieve(11,"mean",392),
                                       main=np.stack([extract(dyn[p],rule,True) for p in P]))
                    for tag,a in options.items():
                        row=dict(fold=f,depth=d,rep=r,high_products=n,rule=rule,name=tag)
                        out.append(dict(**row,**dict(zip(KEYS,a.sum(0)))))
                        if (d,r,n)==(12,"phase",3):
                            detail.extend(dict(**row,product=p,**dict(zip(KEYS,x))) for p,x in zip(P,a,strict=True))
    assert reg==8*6*2*3
    table("support_by.csv",detail)
    table("support.csv",out)
    return out,reg


def report(rows):
    grouped=defaultdict(list)
    for v in rows:
        for which in ("all","other"):
            if which=="other" and v["fold"]==0:
                continue
            key=(which,*(v[k] for k in ("depth","rep","high_products","rule","name")))
            grouped[key].append([v[k] for k in KEYS])
    avg=[]
    for key,data in grouped.items():
        a=np.array(data)
        row=dict(zip(("which","depth","rep","high_products","rule","name"),key))
        for other in ("perm","mid","main"):
            alt=(*key[:-1],other)
            if alt not in grouped:
                continue
            diff=a-np.array(grouped[alt])
            row[other+"_wins"]=(diff[:,3]>1.e-9).sum()
            row[other+"_half"]=diff[:,3].mean()
            row[other+"_fp"]=diff[:,1].mean()
        avg.append(dict(**row,**dict(zip(KEYS,a.mean(0)))))
    table("folds.csv",avg)


def pair_data(job,i,p,old,blocks):
    meta=read(job,p+".json")
    assert set(meta["rest"])==set(np.ravel([v[i] for v in blocks]))-set(meta["refs"])
    assert old["train"]==meta["ids"][:16]
    m=len(old["pos"])
    assert meta["ids"][16:16+m]==old["ids"]
    pair=[name(12,"phase",k) for k in (98,392)]
    with np.load(parent_file(job,p+".npz")) as f:
        x=np.stack([f[k+".s"] for k in pair])
        q=np.stack([f[k+".q"][:,1,1] for k in pair])
    count=(x[:,-56:,None]>=x[:,None,16:16+m])
    y=np.stack(np.broadcast_arrays(old["tiny"],~old["pos"],old["pos"],q),axis=2)
    def solve(j,rule):
        keep=~np.isin(meta["rest"],blocks[j][i])
        assert keep.sum()==48
        if rule=="T":
            pr=x[:,16:16+m]>x[:,:16].max(1,keepdims=True)
        else:
            rank=2 if rule=="R" else 1
            pr=np.array(values(48,30,rank))[count[:,keep,:].sum(1)]
        return (pr[:,:,None]*y).sum(1)
    return solve


def paired(fixed,chosen,blocks,prior):
    audit=read(read(prior)["summary"])["source"]
    log=load_csv(audit,"all")
    targets=[]
    for p in P:
        group=[v for v in log if v["product"]==p and v["arm"]=="main"]
        targets.append(dict(train=read(read(audit)["source"],p+".json")["train"],ids=[v["id"] for v in group],
            pos=np.array([int(v["positive"]) for v in group],bool),tiny=np.array([int(v["tiny"]) for v in group],bool)))
    out=[];avg=[]
    for f,job in enumerate(fixed):
        expired()
        funcs=[pair_data(job,i,p,targets[i],blocks) for i,p in enumerate(P)]
        own=chosen[f,12,"phase",3]
        for j in range(8):
            if f==j:
                continue
            other=chosen[j,12,"phase",3]
            for rule in RULES:
                results=np.stack([fn(j,rule) for fn in funcs])
                row=dict(current=f,source=j,rule=rule,changed=(own!=other).sum())
                for label,pick in (("own",own),("other",other)):
                    total=results[INDEX,pick.astype(int)].sum(0)
                    row.update({label+"_"+key:x for key,x in zip(KEYS[:4],total,strict=True)})
                out.append(row)
    for group,fn in (("original",lambda v:v["source"]==0),
                     ("other",lambda v:min(v["current"],v["source"])>0),("all",lambda v:True)):
        for rule in RULES:
            part=[v for v in out if v["rule"]==rule and fn(v)]
            avg.append(dict(group=group,rule=rule,n=len(part),
                **{k:np.mean([v[k] for v in part]) for k in part[0] if k not in ("current","source","rule")}))
    table("cross.csv",out)
    table("cross_summary.csv",avg)


def main():
    prior,*jobs=parents()
    fixed,dynamic,check=jobs[:8],jobs[8:16],jobs[16]
    chosen,blocks=selection(fixed)
    old={(int(v["fold"]),v["rep"],v["product"]):v for v in load_csv(check,"chosen") if v["loc"]=="vh"}
    rows,reg=panel(fixed,dynamic,chosen,old)
    report(rows)
    paired(fixed,chosen,blocks,prior)
    save("summary.json",dict(prior=prior,jobs=jobs[:17],verified=reg,products=P,
             primary="B12 phase, top 3. Other excludes fold zero. Pairwise CV transfer reserves 48 for donor draws.",
             work="positions and attention as analytic per-item counts; requests counts high service calls, 506 items."))

if __name__=="__main__":
    main()
