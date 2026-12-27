"""NN02. Link only previously answered panels using query and reference roles."""
from collections import Counter
from PIL import Image
from common import expired,parent_file,read_jsonl,save,sha
from identical.freeze import restore
from multitask.panel import key,panel,rgb
from multitask.release import SOURCES
from scorecard import parents,read,table

ROLES=("query","reference")


def gather(ids):
    mu,mf,nh,three,seven=ids[:5]
    assert read(mu)["inputs"][0]==mf
    jobs=restore(mu)
    target=read(nh)["inputs"][-1]
    info=read(target)
    assert info["frozen"]==mu and info["model"]=="7B" and info["n"]==129
    examples=read_jsonl(parent_file(target,"unsupervised.jsonl"))
    train=panel(mf)
    for (d,rs),ex in zip(jobs,examples,strict=True):
        assert d["uid"]==ex["uid"]
        for r,u in zip(rs,ex["cases"],strict=True):
            assert r["sha256"]==u["image"] and r["reference_sha256"]==u["reference"]
    raw=[]
    for name,run in zip(("3B","7B"),(three,seven)):
        source=read(run)["inputs"][-1]
        m=read(source)
        assert m["panel"]==mf and m["model"]==name and m["n"]==144
        data=read_jsonl(parent_file(source,"multi.jsonl"))
        for r,u in zip(train,data,strict=True):
            assert r["id"]==u["id"] and r["sha256"]==u["image"] and r["reference_sha256"]==u["reference"]
        raw.append((m,data))
    return train,raw,jobs,info,examples


def keys(r,ref):
    im=rgb(r,ref).resize((392,392),Image.Resampling.BICUBIC)
    h=sha(im.tobytes())
    g=key(dict(r,id=r["reference_id"])) if ref else key(r)
    return (r["reference_sha256" if ref else "sha256"],h,sha(str(g).encode()))


def union(rows):
    return set().union(*(set(k) for r in rows for k in r))


def components(groups):
    labels=list(range(len(groups)))
    lookup={}
    for j,keys_ in enumerate(groups):
        ids={labels[lookup[k]] for k in keys_ if k in lookup}|{j}
        labels=[min(ids) if t in ids else t for t in labels]
        for k in keys_:
            lookup[k]=j
    return labels


def main():
    ids=parents()
    train,_,jobs,_,_=gather(ids)
    test=[r for d,rs in jobs for r in rs]
    assert len(test)==258 and len(train)==144
    summary=[]
    for axis in [train,test]:
        for r in axis:
            expired()
            r["keys"]=[keys(r,i) for i in (False,True)]
    for name in ("all","abnormal"):
        x,y=[[z for z in group if name in ("all",z["status"])] for group in (train,test)]
        for i,l in enumerate(ROLES):
            for j,v in enumerate(ROLES):
                for a,k in enumerate(("bytes","rgb","group")):
                    counts=[Counter(r["keys"][b][a] for r in block) for b,block in ((i,x),(j,y))]
                    u,w=counts
                    shared=set(u)&set(w)
                    summary.append(dict(panel=name,mf=l,mu=v,match=k,units_mf=len(u),units_mu=len(w),
                              shared=len(shared),affected_mf=sum(u[t] for t in shared),affected_mu=sum(w[t] for t in shared)))
    table("overlap.csv",summary)
    linked=union(r["keys"] for r in test)
    all_train=[r for r in train if r["status"]=="abnormal"]
    clean=[r for r in all_train if not linked&union([r["keys"]])]
    assert len(all_train)==96 and len(clean)>0
    g=[(d,rs) for d,rs in jobs if rs[0]["status"]=="abnormal"]
    assert len(g)==92 and all(r["status"]=="abnormal" for d,rs in g for r in rs)
    labels=components([union(r["keys"] for r in rs) for d,rs in g])
    counts=[]
    for s in ("all",*SOURCES):
        ix=[i for i,(d,rs) in enumerate(g) if s in (d["source"],"all")]
        sizes=Counter(labels[i] for i in ix)
        subset=lambda z:[r for r in z if s in ("all",r["source"])]
        counts.append(dict(source=s,train=len(subset(all_train)),kept=len(subset(clean)),pairs=len(ix),
                           components=len(sizes),largest=max(sizes.values(),default=0)))
    assert sum(d["components"] for d in counts[1:])==counts[0]["components"]
    table("roles.csv",counts)
    save("links.json",dict(mf=[r["sha256"] for r in clean],mu=[d["uid"] for d,rs in g],cluster=labels,
          matched={r["sha256"]:r["keys"] for r in train+test}))
    save("summary.json",dict(inputs=ids,**counts[0]))
    print(counts)


if __name__=="__main__":
    main()
