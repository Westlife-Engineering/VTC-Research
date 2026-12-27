"""C16d. Predict a replacement second point using local, current low evidence."""
import json
import numpy as np
from common import OUT,expired,parent_file,read_jsonl,sha,save
from evidence.verify import groups
from mapfusion.pair import source
from mapfusion.subpixel import SUB,move
from scorecard import read,parents
from semanticpair.review import VIEWS
from semanticpair.score_box import P
from subpatch.features import quantize,average
from subpatch.online import neighborhoods,DELTA

N=20
Q=N*SUB
TAB=neighborhoods(N)


def joined(v,z):
    raw=np.asarray(z)
    raw=raw.reshape(-1,9)
    x=raw-raw[:,4:5]
    scale=np.maximum(raw.std(1,keepdims=True),1.e-9)
    med=average(np.maximum(raw-np.median(raw,axis=1,keepdims=True),0),DELTA)
    warm=average(np.exp(raw-raw.max(axis=1,keepdims=True)),DELTA)
    return np.column_stack([v.astype(float),x/scale,x,med,warm])


def delta2(ix,n):
    return np.stack(np.divmod(ix,n),-1)


def choices(uid,pair,heat,values,w,bias):
    a,b=map(int,pair)
    neighbors=np.unique(TAB[a])
    others=neighbors[neighbors!=a]
    sites=np.r_[pair,others]
    q=joined(values[sites],heat[TAB[sites]])
    delta=quantize(q@w+bias)
    vh=move(sites,N,delta)
    no=move(sites,N,delta*0)
    rev=move(sites,N,-delta)
    loc=delta2(others,N)
    center=delta2(a,N)
    adj=loc-center
    direct=adj/np.linalg.norm(adj,axis=1)[:,None]
    priority=np.argsort(-heat[others],kind="stable")
    valid=np.all(loc//2==center//2,axis=1)
    nearest=np.linalg.norm(delta2(vh[2:],Q)-delta2(vh[0],Q),axis=1)
    k=int(priority[0])
    direction=int((direct@delta[0]).argmax()) if np.any(delta[0]) else k
    methods=dict(top=k,runner=int(priority[1]),bottom=int(priority[-1]),
        sibling=int(np.where(valid,heat[others],-np.inf).argmax()),
        opposite=int((direct@direct[k]).argmin()),ray=direction,
        away=int((direct@direct[direction]).argmin()),nearest=int(nearest.argmin()),
        random=int(sha(("C16d/"+uid).encode())[:12],16)%len(others))
    coords=dict(old=int(vh[1]),single=int(vh[0]))
    for method,i in methods.items():
        for name,vec in (("vh",vh),("center",no),("reverse",rev)):
            coords[method+"."+name]=int(vec[i+2])
    return dict(first=int(vh[0]),options=coords,adjacent=vh[2:].tolist(),index=methods,
                raw=sites.tolist(),shift=delta.tolist()),q[:2]


def main():
    cache,plan=parents()[:2]
    cfg=read(plan)
    job=cfg["job"]
    heads=read(job)
    assert read(cache)["job"]==job
    curve=read(cfg["curve"])
    frozen={r["id"]:r for r in read_jsonl(parent_file(plan,"predictions.jsonl"))}
    n=0
    with (OUT/"local.jsonl").open("x") as log:
        for p in P:
            expired()
            rows,h,_,refs=groups(p)
            ids=[r["id"] for r in rows+h]
            assert ids==read(cache,p+".json")["ids"]
            field,_,pair=source(curve,p,280,ids,refs,"g2")
            values=np.load(parent_file(cache,p+".npy"),allow_pickle=False,mmap_mode="r")
            with np.load(parent_file(heads["fit"],p+".models.npz")) as model:
                w=model["VH.weight"];bias=model["VH.bias"]
            with np.load(parent_file(heads["index"][p],p+".npz")) as check:
                baseline=check["280b12.features"][:,:,:406]
            for i,r in enumerate(rows[16:],16):
                uid=r["id"];prior=frozen.pop(uid)
                if not prior["early"]:
                    continue
                loc,q=choices(uid,pair[i],field[i].ravel(),values[i],w,bias)
                assert np.array_equal(q,baseline[i])
                assert [loc["first"],loc["options"]["old"]]==prior["output"][VIEWS[0]]["centers"]["VH"]
                print(json.dumps(dict(id=uid,product=p,far=prior["far"],**loc),allow_nan=False),file=log)
                n+=1
            print(p,n,flush=True)
    assert n==168 and not frozen
    save("summary.json",dict(cache=cache,plan=plan,n=n,methods=list(loc["options"]),orientation=list(loc["index"])))

if __name__=="__main__":
    main()
