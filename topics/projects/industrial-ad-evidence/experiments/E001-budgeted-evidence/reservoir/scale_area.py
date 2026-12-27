"""DINO29g. Exchange physical pitch, candidate and cohort while holding the first center fixed.

Each geometry is decided before the first mask is opened. Coordinates are
embedded exactly on a common 2100x2100 lattice. Use int64 squared distances,
breaking ties in raster order only after assigning the closest center.
"""
import sys
import numpy as np
from common import OUT,expired,save,parent_file
from contrast.score import P
from evidence.verify import groups,mask_pixels
from mapfusion.area import square
from mapfusion.subpixel import SUB
from peakspace.peaks import distance
from scorecard import parents,read,table,metric,dump_metrics

N=2100
AREAS=(256,512,1024,1045,1536,2048,3072,4014,4096)
VARS=("VH","rayTop","single","top","ray","away","swapPitch","swapSecond","swapVector","swapFirst")
BLOCKS=("8x0","8x1","8x2","8x3","8x4","8x5","8x6","8x7","32x0","64x0")


def embed(ix,n):
    assert N%n==0 and (N//n)%2
    return np.stack(np.divmod(ix,n),axis=-1)*(N//n)+(N//n)//2


def pixels(points,budget):
    dy,dx=square(budget)
    assert points.shape==(2,2) and np.min(points)>=0 and np.max(points)<N and budget<=4096
    pieces=[]
    p=(2*points+1)*1024
    for k,(oy,ox) in enumerate(p):
        if k and np.array_equal(points[0],points[1]):
            break
        y=dy+oy//(2*N)
        x=dx+ox//(2*N)
        inside=(y>=0)&(y<1024)&(x>=0)&(x<1024)
        y,x=y[inside],x[inside]
        yd,xd=(2*y+1)*N,(2*x+1)*N
        a=(yd-oy)**2+(xd-ox)**2
        if not np.array_equal(points[0],points[1]):
            b=(yd-p[1-k,0])**2+(xd-p[1-k,1])**2
            use=(a<b if k else a<=b)
            a,y,x=a[use],y[use],x[use]
        # Unlike the remote center, the local square can safely be packed.
        assert not len(a) or a.max()<2**43
        pieces.append((a<<20)+(y<<10)+x)
    costs=np.concatenate(pieces)
    keep=np.partition(costs,budget-1)[:budget]
    ids=np.sort(keep)&((1<<20)-1)
    assert len(np.unique(ids))==budget
    return ids


def panel(p,run,block,tiny,ids):
    job=read(run)["source"]
    meta=read(job)
    src=meta["source"]
    n=meta["first"]//14
    assert meta["last"]==784 and n in (20,28)
    assert read(job,p+".json")["ids"]==ids==read(src,p+".json")["ids"]
    tag="lo."+block+"."
    with np.load(parent_file(src,p+".npz")) as d,np.load(parent_file(job,p+".npz")) as pos:
        x=d[tag+"score"]
        s=d[block+"_"+block+".score"]
        early=x[tiny]-1.5>s[:16].max()
        peak=d[tag+"ix"][tiny]
        radius=distance(peak,n)
        far=radius>100
        loc={k:embed(pos[tag+k][tiny],SUB*n) for k in ("VH","top","ray","away")}
        loc["rayTop"]=np.where(far[:,None,None],loc["ray"],loc["top"])
        loc["single"]=np.repeat(loc["VH"][:,:1],2,axis=1)
        raw=loc["VH"]//(N//n)
        np.testing.assert_array_equal(raw[:,:,0]*n+raw[:,:,1],peak)
    with np.load(parent_file(run,p+".npz")) as f:
        np.testing.assert_array_equal(f["tiny"],tiny)
        truth={k:f[tag+k] for k in ("VH","top","ray","away","single")}
    return dict(side=n*14,early=early,radius=radius,far=far,loc=loc,old=truth)


def exchange(u,v):
    a=u["loc"]["rayTop"]
    b=v["loc"]["rayTop"]
    step=(a[:,1]-a[:,0])
    length=N//(SUB*(u["side"]//14))
    alt=N//(SUB*(v["side"]//14))
    assert np.all(step%length==0)
    u["loc"]["swapPitch"]=np.stack((a[:,0],a[:,0]+step//length*alt),axis=1)
    u["loc"]["swapSecond"]=np.stack((a[:,0],b[:,1]),axis=1)
    u["loc"]["swapVector"]=np.stack((a[:,0],a[:,0]+b[:,1]-b[:,0]),axis=1)
    u["loc"]["swapFirst"]=np.stack((b[:,0],a[:,1]),axis=1)
    return u


def evaluate(p,run1,run2,block):
    rows,h,g,_=groups(p)
    ids=[r["id"] for r in rows+h]
    tiny=g["pos"][g["tiny"][g["pos"]]]
    u,v=[panel(p,k,block,tiny,ids) for k in (run1,run2)]
    assert (u["side"],v["side"])==(280,392)
    exchange(u,v);exchange(v,u)
    out={"tiny":tiny}
    masks=[]
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(y*1024+x)
        assert len(x)==rows[i]["mask_pixels"]>0
    out["sizes"]=np.array(list(map(len,masks)))
    cache={}
    for a in (u,v):
        prefix=str(a["side"])+"."
        for key in ("early","radius","far"):
            out[prefix+key]=a[key]
        for name in VARS:
            expired()
            k=prefix+name+"."
            points=a["loc"][name]
            out[k+"clipped"]=np.any((points<0)|(points>=N),axis=(1,2))
            fixed=points.clip(0,N-1)
            out[k+"yx"]=fixed
            out[k+"spacing"]=np.linalg.norm(fixed[:,1]-fixed[:,0],axis=-1)*(1024/N)
            counts=[]
            errors=[]
            for j,(mask,pts) in enumerate(zip(masks,fixed,strict=True)):
                key=(j,*sorted((tuple(pts[0]),tuple(pts[1]))))
                if key not in cache:
                    ix=pixels(pts,max(AREAS))
                    hits=np.isin(ix,mask,assume_unique=True)
                    cache[key]=hits.cumsum()[np.array(AREAS)-1]
                counts.append(cache[key])
                ground=np.stack(np.divmod(mask,1024),axis=1)+.5
                dist=np.linalg.norm(ground[None]-((pts[:,None]+.5)*(1024/N)),axis=-1)
                errors.append(dist.min(1))
            out[k+"error"]=np.stack(errors)
            out[k+"area"]=np.stack(counts)
            if name in a["old"]:
                np.testing.assert_array_equal(out[k+"area"][:,[AREAS.index(512),AREAS.index(2048)]],a["old"][name])
    for a,b in ((280,392),(392,280)):
        np.testing.assert_array_equal(out[str(a)+".swapSecond.area"],out[str(b)+".swapFirst.area"])
    np.savez_compressed(OUT/(p+".npz"),**out)
    print(block,p,len(cache),flush=True)
    return out


def rows(data,block):
    d={k:np.concatenate([v[k] for v in data]) for k in data[0]}
    products=np.concatenate([np.repeat(p,len(v["tiny"])) for p,v in zip(P,data,strict=True)])
    sizes=d["sizes"]
    assert len(sizes)==213
    result=[]
    for s,t in (("280.","392."),("392.","280.")):
        a=d[s+"early"];b=d[t+"early"]
        f=d[s+"far"]
        cohorts=dict(all=np.ones_like(a),own=a,other=b,common=a&b,ownOnly=a&~b,late=~a,
                     commonFar=a&b&f,commonNear=a&b&~f,wide=a&f,near=a&~f)
        for group,c in cohorts.items():
            if not c.any():
                continue
            n=c.sum()
            mask={p:products[c]==p for p in P if np.any(products[c]==p)}
            base=d[s+"VH.area"][c]
            own=d[s+"rayTop.area"][c]
            for name in VARS:
                k=s+name+"."
                now=d[k+"area"][c]
                hit=now>0
                first,second=d[k+"error"][c].T
                for j,area in enumerate(AREAS):
                    half=2*now[:,j]>=sizes[c]
                    before=2*base[:,j]>=sizes[c]
                    mix=2*own[:,j]>=sizes[c]
                    change=half.astype(int)-before
                    macro=np.asarray([change[m].mean() for m in mask.values()])
                    result.append(dict(arm=s+group+"."+name+"."+str(area),block=block,side=int(s[:-1]),
                        group=group,method=name,budget=area,n=n,products=len(mask),clipped=d[k+"clipped"][c].sum(),
                        spacing=np.median(d[k+"spacing"][c]),first_error=np.median(first),second_error=np.median(second),
                        hit=hit[:,j].sum(),half=half.sum(),capture=(now[:,j]/sizes[c]).mean(),
                        delta_capture=((now[:,j]-base[:,j])/sizes[c]).mean(),base=before.sum(),
                        gain=(half&~before).sum(),loss=(before&~half).sum(),net=change.sum(),
                        gain_mix=(half&~mix).sum(),loss_mix=(mix&~half).sum(),macro=macro.mean(),
                        up=(macro>0).sum(),down=(macro<0).sum()))
    return result


def main():
    a,b=parents()[:2]
    block=sys.argv[1]
    assert block in BLOCKS
    data=[evaluate(p,a,b,block) for p in P]
    r=rows(data,block)
    table("all.csv",r)
    focus=[v for v in r if v["budget"] in (512,2048) and v["group"] in ("all","own","common")]
    table("focus.csv",focus)
    dump_metrics([metric("DINO29g","six-dev",block+"."+v["arm"],"half_delta",v["net"],"count","all.csv")
                  for v in focus if v["method"]=="rayTop"])
    save("summary.json",dict(source=[a,b],block=block,grid=N,areas=AREAS,methods=VARS,ntiny=213,
        note="Counterfactual low locations for each cohort. No new alerts. Native first, transplanted site or vector.",
        ties="Distance then original raster. Common lattice is exact. Transplanted coordinates clamped at edges."))


if __name__=="__main__":
    main()
