"""F01L. Derive all potential choices before opening any type or pixel annotations."""
import numpy as np
from common import OUT, expired, parent_file, read_jsonl, save
from contrast.score import P
from scorecard import parents,read,table


def load(job,name):
    with np.load(parent_file(job,name)) as f:
        return {k:f[k] for k in f}


def decode(z):
    i,j=np.indices((9,9))
    a=z[...,i,(i+j)%9]
    wrong=z[...,i,(j-i)%9]
    assert np.array_equal(a.sum(axis=-1),z.sum(axis=-1))
    return a,wrong


def odds(z):
    return z[...,:8]-z[...,-1:]


def any_defect(z):
    return np.logaddexp.reduce(z,axis=-1)


def features(rows,bank,ref):
    n=len(rows)
    qr=[w for row in rows for w in row["obs"]]
    temp=[bank[x["ref"]] for x in qr]
    for row in rows:
        for w,x in zip(row["win"],row["obs"],strict=True):
            assert x["ref"]==f"{row['product']}.{w[0]}.{int(np.argmin(x['rgb']))}"
    def matrix(q,k):
        return np.array([v[k] for v in q]).reshape(n,2,-1)
    z=matrix(qr,"z").reshape(n,2,9,9)
    t=matrix(temp,"z").reshape(n,2,9,9)
    a,aw=decode(z)
    b,bw=decode(t)
    true=odds(a.mean(2))
    normal=odds(b.mean(2))
    difference=true-normal
    raw=odds(a)-odds(b)
    wrong=odds(aw.mean(2))-odds(bw.mean(2))
    mass=matrix(qr,"mass")
    modes=matrix(qr,"mode")
    prob=np.isin(modes,ref["keys"])
    choices=dict(peak=difference.max(-1),mean=difference.mean(-1),
        total=any_defect(true)-any_defect(normal),raw=true.max(-1),template=normal.max(-1),
        negative=-normal.max(-1),wrong=wrong.max(-1),specific=difference.max(-1)-difference.mean(-1),
        single=raw[:,:,0].max(-1),rgb=matrix(qr,"rgb").min(-1)**.5,
        local=np.sort(matrix(qr,"local"),axis=-1)[:,:,-2:].mean(-1))
    for i in range(9):
        choices["code"+str(i)]=raw[:,:,i].max(-1)
    vectors=dict(delta=difference,query=true,normal=normal,wrong=wrong,single=raw[:,:,0],
                 even=raw[:,:,::2].mean(2),odd=raw[:,:,1::2].mean(2))
    details=dict(mass=mass,free=prob,keys=np.array(ref["keys"]),top=a.argmax(-1),raw=raw)
    return choices,vectors,details


def main():
    vis,a,b=parents()[:3]
    question=read(a)["questions"]
    assert read(b)["questions"]==question
    assert question["changing"] and len(question["changing"])==9
    registry={};bank={};diag=[]
    for job in (a,b):
        ans=read(job)
        rows=read_jsonl(parent_file(job,"observations.jsonl"))
        tm=read_jsonl(parent_file(job,"templates.jsonl"))
        assert len(rows)==ans["n"] and len(tm)==ans["templates"]
        registry.update({r["id"]:r for r in rows})
        bank.update({x["key"]:x for x in tm})
        diag+=ans["checks"]
    assert len(registry)==774 and len(bank)==sum(read(x)["templates"] for x in (a,b))
    stats=[];controls=[];paths=[]
    for p in P:
        expired()
        meta=load(vis,p+".npz")
        rows=[registry.pop(i) for i in meta["ids"]]
        np.testing.assert_array_equal([x["win"] for x in rows],meta["win"])
        assert all(x["product"]==p for x in rows)
        arms,vectors,detail=features(rows,bank,question)
        arms.update({k:meta[k] for k in ("b16","b20","b720")})
        arms["first"]=np.broadcast_to([1.,0.],meta["b20"].shape)
        n=len(rows)
        for k in ("b20","b720"):
            baseline=arms[k]
            sigma=baseline[:16].std()
            for name in ("peak","total","specific","mean","wrong","raw","single","local","rgb"):
                second=arms[name]
                sd=second[:16].std()
                assert sigma>0 and sd>0
                arms[k+"+"+name]=baseline/sigma+second/sd
                controls.append(dict(product=p,base=k,name=name,sd_base=sigma,sd_extra=sd))
        keys=list(arms); paths.append(keys)
        x=np.stack(list(arms.values()),axis=-1)
        assert x.shape==(n,2,len(keys)) and np.isfinite(x).all()
        ix=(x[:,0]<x[:,1]).astype(np.int8)
        np.savez_compressed(OUT/(p+".npz"),**vectors,**detail,win=meta["win"],ids=meta["ids"],
            full=meta["full20"],choice=ix,values=x)
        top=detail["top"]
        stats.append(dict(product=p,n=n,mass=detail["mass"].mean(),valid=detail["free"].mean(),
                  agree=(top==top[:,:,0:1]).all(-1).mean(),normal=(top==8).mean()))
    assert not registry and all(z==paths[0] for z in paths)
    table("question.csv",stats)
    table("normal.csv",controls)
    save("summary.json",dict(inputs=parents(),n=774,methods=paths[0],questions=question,
                             batch=diag,templates=len(bank),qa=(774*2+len(bank))*9))


if __name__=="__main__":
    main()
