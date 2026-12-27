"""D49a. Remove normal-image identity, pixels, labels and product names."""
import csv
import numpy as np
from common import OUT,expired,save,parent_file,sha
from scorecard import read,parents


def token(p):
    return sha(("DINO49a-nominal-slot/"+p).encode())


def ordered(products):
    return sorted(products,key=token)


def main():
    sources=parents()[:3]
    jobs={p:job for job in sources for p in read(job)["products"]}
    assert len(jobs)==6
    keys=read(sources[0])["arms"]
    assert len(keys)==10
    info=[]
    stats={}
    slot_ids=[]
    for p in ordered(jobs):
        expired()
        slot_ids.append(token(p))
        src=jobs[p]
        assert read(src,p+".json")["arms"]==keys
        with parent_file(src,p+".csv").open() as f:
            rows=list(csv.DictReader(f))
        tags=[r["site"]+"."+r["shape"]+"."+r["amplitude"] for r in rows]
        assert tags==tags[:8]*56 and len(set(tags))==8
        assert all(int(r["origin"])==i//8 for i,r in enumerate(rows))
        info.append(dict(pixels=[int(r["count"]) for r in rows],sign=[int(r["delta"])>0 for r in rows]))
        def stash(name,v):
            stats.setdefault(name,[]).append(v)
        with np.load(parent_file(src,p+".npz")) as f:
            ref=f["s784.b12.loc"][16::9]
            for key in keys:
                s=f[key+".val"]
                assert len(s)==520
                raw=s[16:].reshape(56,9)
                v=f[key+".loc"][16::9]
                side=int(key.split(".")[0][1:])//14*15
                pos=lambda x,n:(np.stack(np.divmod(x,n),axis=2)+.5)/n
                pair=pos(v,side)
                target=pos(ref,840)
                error=np.minimum(*[np.linalg.norm(pair-q,axis=2).mean(1) for q in (target,target[:,::-1])])
                stash("error",error)
                stash("normal",raw[:,0])
                stash("cut",np.max(s[:16]))
                stash("fit",s[:16])
                stash("edits",raw[:,1:])
                stash("ratio",f[key+".ratio"].reshape(56,8))
    output={k:np.array(a).reshape(6,10,*a[0].shape) for k,a in stats.items()}
    for k in ("pixels","sign"):
        output[k]=np.array([z[k] for z in info]).reshape(6,56,8)
    np.savez_compressed(OUT/"normal.npz",**output)
    save("schema.json",dict(names=keys,slots=slot_ids,probes=tags[:8]))
    save("summary.json",dict(jobs=sources,sha=sha((OUT/"normal.npz").read_bytes()),slots=6,probes=2688))


if __name__=="__main__":
    main()
