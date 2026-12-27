"""C17b. Freeze display coordinates before consulting development masks."""
import numpy as np
from common import OUT,expired,parent_file,save
from scorecard import read,parents
from evidence.verify import groups
from subpatch.transfer import fetch
from subpatch.features import quantize
from subpatch.online import neighborhoods
from mapfusion.pair import source,resize
from mapfusion.subpixel import move
from semanticpair.score_box import P
from semanticpair.fair_cache import VIEWS,sites
from semanticpair.review_local import joined,delta2

FIX=("280b12","588b12","588b12f","784b12f")
METHODS=("old","top","mix","ray","topR","mixR","rayR")


def choose(cells,z,features,weight,bias,n):
    field=z.reshape(len(z),n*n)
    lookup=neighborhoods(n)[cells]
    batch=np.arange(len(z))
    heat=field[batch[:,None,None],lookup]
    q=joined(features.reshape(-1,384),heat)
    delta=quantize(q@weight+bias).reshape(len(z),18,2)
    vh=move(cells,n,delta)
    diff=delta2(cells,n)-delta2(cells[:,0:1],n)
    far=np.sum(diff[:,1]**2,axis=-1)*1024**2>(100*n)**2
    score=heat[:,:,4]
    out=dict(old=vh[:,:2],far=far)
    for suffix,start in (("",2),("R",10)):
        methods=[]
        for i,row in enumerate(cells):
            valid=np.flatnonzero(row[start:start+8]!=row[0])+start
            top=valid[np.argmax(score[i,valid])]
            v=diff[i,valid]
            direction=v/np.linalg.norm(v,axis=1,keepdims=True)
            ray=valid[np.argmax(direction@delta[i,0])] if np.any(delta[i,0]) else top
            methods.append([top,ray if far[i] else top,ray if far[i] else 1])
        for k,ix in zip(("top","mix","ray"),np.asarray(methods).T,strict=True):
            out[k+suffix]=np.column_stack((vh[:,0],vh[batch,ix]))
    return out,q.reshape(len(z),18,406)[:,:2]


def main():
    cache,low,curve,prior=parents()[:4]
    job=read(cache)["job"]
    cfg=read(job)
    assert read(low)["job"]==job
    total=0
    for p in P:
        expired()
        rows,h,_,refs=groups(p)
        ids=[r["id"] for r in rows+h]
        assert read(low,p+".json")["ids"]==ids==read(job,p+".json")["ids"]
        dev=ids[16:len(rows)]
        z,_,pair=source(read(curve),p,280,ids,refs,"g2")
        coarse=resize(z,56,"near")
        cells=sites(pair[16:len(rows)],20)
        f=np.load(parent_file(low,p+".npy"),mmap_mode="r")
        data={"280b12":(cells,z[16:len(rows)],f[np.arange(16,len(rows))[:,None],cells])}
        for side,views in VIEWS.items():
            with np.load(parent_file(cache,f"{p}.{side}.npz")) as archive:
                assert archive["ids"].tolist()==dev and tuple(archive["views"])==views
                for j,k in enumerate(views):
                    if k=="shape50":
                        z=.5*(coarse+data["fine"][1])
                    else:
                        z,_,pair=source(read(curve),p,side,ids,refs,"far32" if k.endswith("f") else "g2")
                        if side==784:
                            data["fine"]=(None,z,None)
                    data[k]=(archive["cells"][:,j],z[16:len(rows)],archive["values"][:,j])
        del data["fine"]
        out=dict(ids=dev)
        with np.load(parent_file(cfg["fit"],p+".models.npz")) as model, \
             np.load(parent_file(cfg["index"][p],p+".npz")) as test, \
             np.load(parent_file(job,p+".loc.npz")) as loc, \
             np.load(parent_file(cfg["fixed"],p+".npz")) as base:
            for k,(cells,z,b3) in data.items():
                n=z.shape[-1]
                pair=fetch(base,k,n)[16:len(rows)]
                assert np.array_equal(cells,sites(pair,n))
                pos,q=choose(cells,z,b3,model["VH.weight"],model["VH.bias"],n)
                np.testing.assert_array_equal(q,test[k+".features"][16:len(rows),:,:406])
                np.testing.assert_array_equal(pos["old"],loc[k+".VH.ix"][16:len(rows)])
                if k==FIX[0]:
                    old=read(prior,p+".loc.json")
                    assert old["ids"]==dev
                    for key in ("top","mix","ray"):
                        np.testing.assert_array_equal(pos[key],old[key])
                        np.testing.assert_array_equal(pos[key+"R"],old[key])
                out.update({k+"."+key:v for key,v in pos.items()})
                total+=len(dev)
        np.savez_compressed(OUT/(p+".npz"),**out)
        print(p,total,flush=True)
    assert total==506*5
    save("summary.json",dict(cache=cache,low=low,curve=curve,prior=prior,job=job,views=[*FIX,"shape50"],
         methods=METHODS,n=total))
if __name__=="__main__":
    main()
