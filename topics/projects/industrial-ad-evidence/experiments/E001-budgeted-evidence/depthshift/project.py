"""D41a. Join cube, independent threshold donors, late and early location templates."""
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from peakspace.peaks import select,distance
from reservoir.guard import targets,scores,DIST,ENDPOINTS
from reviewpath.cpu import Review
from scorecard import parents,read,table
from smalltower.pairs import formula
from subpatch.fixed import BUDGET

NAMES=("mix","shape","late","mid","small")


def get(p,k,meta,locfile,job,low):
    offsets=read(meta,p+".json")
    assert offsets["ids"]==read(job,p+".json")["ids"]==read(locfile,p+".json")["ids"]
    with np.load(parent_file(job,p+".npz")) as f,np.load(parent_file(locfile,p+".npz")) as g:
        base="lo."+k
        end="hi."+k
        pair=k+"_"+k
        v={low:f[end+".score"],low+"_sites":g[end+".VH"]}
        if low=="late":
            far=distance(f[base+".ix"],20)>100
            v.update(x=f[base+".score"],pair=f[pair+".score"],far=far,
                     mix_sites=np.where(far[:,None],g[base+".ray"],g[base+".top"]),shape_sites=g[pair+".VH"])
    return v


def ready(p,run,proj,orig):
    rows,h,g,refs=groups(p)
    dev=rows[16:]
    y=np.array([r["label"] for r in dev],bool)
    tiny=np.array([r["tiny"] for r in dev],bool)&y
    target=targets(dev)
    meta=read(run,p+".json")
    assert meta["ids"]==[r["id"] for r in rows+h]
    assert meta["refs"]==read(read(run)["source"],p+".json")["refs"]
    info=read(proj)
    inputs=[]
    for j in info["sources"]:
        loc=read(j)["source"]
        src=read(loc)["source"]
        inputs.append((loc,src))
    cfg=read(orig)
    check={(read(r)["last"],k):r for r in read(cfg["sources"])["source"] for k in read(r)["blocks"]}
    return dict(queries=meta["ids"],y=y,tiny=tiny,matched=g["ix"]-16,close=g["close"],
                long=np.array([i in target and len(target[i][2])>0 for i in range(len(y))]),
                separated=np.array([i in target and len(target[i][1])>0 for i in range(len(y))])),target,inputs,check


def verify(p,k,d,lookup):
    count=0
    for s,j,op in ((784,1,0),(588,4,1)):
        if (s,k) not in lookup:
            continue
        with np.load(parent_file(lookup[s,k],p+"."+k+".npz")) as f:
            np.testing.assert_array_equal(f["positive"],d["y"])
            np.testing.assert_array_equal(f["tiny"],d["tiny"])
            for a,b in (((1,0),(2,1),(3,2)) if s==784 else ((3,4),)):
                np.testing.assert_array_equal(f["centers"][:,a],d["sites"][:,b])
                np.testing.assert_array_equal(f["dist"][:,a],d["dist"][:,b])
                q=f["vals"][np.arange(len(d["y"])),a,(d["dist"][:,b]>DIST).astype(int)]
                np.testing.assert_array_equal(q,d["values"][:,b])
                count+=len(q)
    return count


def product(p,run,proj,orig,engine):
    data,target,inputs,lookup=ready(p,run,proj,orig)
    raw=np.load(parent_file(run,p+".npy"),mmap_mode="r")
    dev=len(data["y"])
    sl=slice(16,16+dev)
    m=len(data["queries"])
    assert raw.shape==(64+m,64,3136)
    idx=np.arange(dev)
    cache={}
    for k in read(run)["blocks"]:
        expired()
        a,b=map(int,k.split("x"))
        donors=np.r_[0:a*b,a*(b+1):64]
        v=get(p,k,run,*inputs[0],"late")
        v.update(get(p,k,run,*inputs[1],"small"))
        with np.load(parent_file(run,p+".npz")) as f:
            assert f["ids"].tolist()==data["queries"]
            mid=select(raw[:,b*a:(b+1)*a].min(1),56,"far32").score
            np.testing.assert_array_equal(mid[64:],f[k+".score"])
            v["mid"]=standard(mid[64:])
            v["mid_sites"]=f[k+".loc"]
        np.testing.assert_array_equal(v["pair"],formula(v["x"],v["late"],"r15"))
        sites=np.stack([v[j+"_sites"][16:] for j in NAMES],axis=1)
        n=np.array([300,840,840,840,630])
        yy,xx=np.divmod(sites,n[None,:,None])
        dist=np.hypot(yy[:,:,0]-yy[:,:,1],xx[:,:,0]-xx[:,:,1])*1024/n
        display=dist[:,0]>DIST
        out=dict(**data,rest=donors,far=v["far"][16:],display=display,sites=sites[:dev],dist=dist[:dev])
        assert len(out["far"])==m-16
        for arm in ("x","pair","late","mid","small"):
            out[arm]=v[arm][16:]
            out["t_"+arm]=np.max(v[arm][:16])
        out["r_mid"]=(mid[donors]-mid[64:80].mean())/mid[64:80].std()
        if a<64:
            with np.load(parent_file(proj,p+"."+k+".npz")) as f:
                assert f["ids"].tolist()==data["queries"][sl]
                np.testing.assert_array_equal(f["rest"],donors)
                for arm,old in (("x","s280"),("late","s784"),("pair","d784"),("small","s588")):
                    q=f[old]
                    np.testing.assert_array_equal(np.r_[q[:16],q[16+len(donors):]],v[arm][:16+dev])
                    out["r_"+arm]=q[16:16+len(donors)]
                np.testing.assert_array_equal(out["far"][:dev],f["distance"]>100)
        val=np.zeros((dev,len(NAMES),2,len(ENDPOINTS)))
        for i,t in target.items():
            expired()
            for j,w in enumerate(n):
                c=sites[i,j]
                key=(i,w,*c)
                if key not in cache:
                    mode="axis" if dist[i,j]>DIST else "circle"
                    px=engine(c,w,mode,2048)
                    cache[key]=scores(px,t,bool(data["tiny"][i]))
                val[i,j]=cache[key]
        out.update(values=val)
        count=verify(p,k,out,lookup)
        np.savez_compressed(OUT/(p+"."+k+".npz"),**out)
        yield dict(product=p,block=k,checked=count,normal=(~data["y"]).sum(),tiny=data["tiny"].sum(),
                   long=data["long"].sum(),two=data["separated"].sum(),g02=len(data["matched"]))


def main():
    run,orig=parents()[:2]
    proj=read(orig)["projection"]
    assert tuple(BUDGET)==(512,2048)
    engine=Review()
    out=[]
    for p in P:
        out.extend(product(p,run,proj,orig,engine))
        print(p,len(out),flush=True)
    table("by.csv",out)
    save("summary.json",dict(source=run,prior=orig,projection=proj,products=P,blocks=read(run)["blocks"],
              checked=sum(r["checked"] for r in out),views=NAMES,metrics=ENDPOINTS,budget=BUDGET))

if __name__=="__main__":
    main()
