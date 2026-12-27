"""D50a. Freeze workpiece groups, prepare head-free training labels and separate held-out reports."""
import numpy as np
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from evidence.verify import mask_pixels
from mapfusion.subpixel import SUB,move
from reexpand.stage import Route
from reexpand.robust import block
from reexpand.allocation import signals,labels
from reviewpath.cpu import Review
from reviewpath.live import style
from scorecard import parents,read,table

REPS=("mean","phase")
WIDTHS=(98,196,392)
LABELS=("signed","pure","risk","abnormal","tiny")


def partition(dev):
    groups=[v["group"] for v in dev]
    assert len(set(groups))==len(dev)
    hashes=np.array([sha(("D50/5001/"+str(g)).encode()) for g in groups])
    assert len(set(hashes))==len(dev)
    return np.argsort(hashes,kind="stable").argsort()%2


def features(a):
    fields=signals(a)
    raw=np.stack(list(fields.values()),1)
    assert raw.shape==(len(a),11) and np.isfinite(raw).all()
    t=raw[:16]
    z=((raw-t.mean(0))/np.maximum(t.std(0),1.e-8)).clip(-5.,5.)
    return np.c_[z,z*z],raw,list(fields)


def masks(dev):
    items={}
    for i,r in enumerate(dev):
        if r["tiny"]:
            y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
            assert r["label"] and 0<len(x)==r["mask_pixels"]
            items[i]=1024*y+x
    return items


def quality(idx,truth,engine,cache,side):
    n=side//14
    coords=move(idx,n,np.zeros((*idx.shape,2),int))
    z=np.zeros((len(idx),3))
    for i,mask in truth.items():
        center=coords[i]
        key=(n,i,*center.tolist())
        if key not in cache:
            order=engine(center,n*SUB,style(center,n*SUB,"inverse"),2048)
            assert len(np.unique(order))==2048
            value=np.isin(mask,order,assume_unique=True).mean()
            cache[key]=(int(value>0),int(value>=.5),value)
        z[i]=cache[key]
    return z


def targets(score,q,pos,tiny):
    # q and score only pertain to the training objects. q uses unshifted peak centers.
    p=q[:,:,1]
    alert=score>score[:16].max(0)
    joint=alert[16:]*p
    assert np.logical_not(q[~tiny]).all() and len(joint)==len(tiny)
    return np.column_stack((joint[:,1]-joint[:,0],p[:,1]-p[:,0],tiny.astype(float)-joint[:,0],pos,tiny))


def main():
    jobs=parents()
    engine=Review()
    checks=[]
    count=0
    dev_groups=set()
    for p in P:
        cache={}
        all_refs=[]
        for fold,src in enumerate(jobs[:8]):
            expired()
            before=read(src)["job"]
            assert before==jobs[9+fold] and read(src)["fold"]==fold
            rows,h,g,meta=block(before,p)
            assert meta==read(src,p+".json")
            dev=rows[16:]
            split=partition(dev)
            pos,tiny=labels(dev)
            if not fold:
                truth=masks(dev)
                ids=[dict(id=r["id"],group=r["group"],half=int(k)) for r,k in zip(dev,split,strict=True)]
                assert not any(r["group"] in dev_groups for r in dev)
                dev_groups.update(r["group"] for r in dev)
                save(p+".json",dict(ids=ids,train=[r["id"] for r in rows[:16]]))
            else:
                assert ids==[dict(id=r["id"],group=r["group"],half=int(k)) for r,k in zip(dev,split,strict=True)]
            all_refs.extend(meta["refs"])
            stop=len(rows)
            sel=np.r_[np.arange(stop),np.arange(stop+len(h),stop+len(h)+56)]
            files={}
            with np.load(parent_file(src,p+".npz")) as f,np.load(parent_file(before,p+".npz")) as prior:
                aligned=f["aligned"][sel]
                np.testing.assert_array_equal(aligned,prior["aligned"][sel])
                x,raw,keys=features(aligned)
                stem=f"{p}-{fold}"
                np.savez_compressed(OUT/(stem+".visible.npz"),x=x,raw=raw)
                routes=[(rep+str(k),Route(784,11,3,11,k,rep)) for rep in REPS for k in WIDTHS]
                routes.append(("native",Route(588,12)))
                for key,r in routes:
                    s=f[r.name+".s"][sel]
                    idx=prior[r.name+".ix"][16:stop].astype(int)
                    np.testing.assert_array_equal(s,prior[r.name+".s"][sel])
                    q=quality(idx,truth,engine,cache,r.side)
                    vh=f[r.name+".q"][:,1,:3]
                    assert q.shape==vh.shape and np.array_equal(vh[:,1],vh[:,2]>=.5)
                    files[key+".s"]=s
                    files[key+".vh"]=vh
                    files[key+".center"]=q
                for rep in REPS:
                    a,b=(rep+str(k) for k in (98,392))
                    scores=np.stack((files[a+".s"][:stop],files[b+".s"][:stop]),1)
                    q=np.stack((files[a+".center"],files[b+".center"]),1)
                    y=targets(scores,q,pos,tiny)
                    for k in (0,1):
                        ix=np.flatnonzero(split==k)
                        np.savez_compressed(OUT/(stem+f".{rep}.train{k}.npz"),ix=ix,y=y[ix])
                    d=y[:,0]
                    checks.append(dict(product=p,fold=fold,rep=rep,n=len(dev),tiny=tiny.sum(),
                        up=int((d>0).sum()),down=int((d<0).sum()),net=int(d.sum()),
                        pure_up=int((y[:,1]>0).sum()),pure_down=int((y[:,1]<0).sum())))
                np.savez_compressed(OUT/(stem+".test.npz"),pos=pos,tiny=tiny,**files)
        assert len(set(all_refs))==len(all_refs)==64
        count+=len(cache)
        print(p,len(cache),flush=True)
    assert len(dev_groups)==506
    table("opportunity.csv",checks)
    save("summary.json",dict(inputs=jobs,groups=len(dev_groups),cache=count,engine=engine.meta,
                              fields=keys,labels=LABELS,seed=5001,
                              order="T16, development, 56. Teacher and test files are separate."))


if __name__=="__main__":
    main()
