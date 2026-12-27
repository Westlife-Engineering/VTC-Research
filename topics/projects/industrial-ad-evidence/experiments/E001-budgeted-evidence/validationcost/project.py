"""DINO33a. Development-only readback of D29b/d, with disjoint cutoff donors."""
import csv
import numpy as np
from common import OUT,parent_file,expired,save,PRODUCTS,EXPAND
from scorecard import parents,read,table
from peakspace.peaks import select,distance
from evidence.policy import standard
from smalltower.pairs import formula,gate

P=PRODUCTS+EXPAND
BLOCKS=tuple(f"{m}x{j}" for m in (8,32) for j in range(64//m))
FIX=("s280","s588","s784")
HIGH=(784,588)
MODES=("need","wide","mix","positive")
METHODS=FIX+tuple(f"d{s}.{v}" for s in HIGH for v in MODES)

def extract(p,prior,sources):
    with np.load(parent_file(prior,p+".npz")) as a:
        ids,y,tiny,raw=(a[k] for k in ("ids","positive","tiny","raw"))
    L=len(y)
    out={k:dict(y=y,tiny=tiny,ids=ids[72:]) for k in BLOCKS}
    for s,j in ((280,0),(588,2),(784,3)):
        job=read(prior)["cubes"][str(s)]
        meta=read(job,p+".json")
        assert meta["ids"][:16+L]==[*ids[:16],*ids[72:]] and meta["refs"][8:]==list(ids[16:72])
        assert len(set(meta["refs"]+meta["ids"][:16+L]))==80+L
        cube=np.load(parent_file(job,p+".npy"),mmap_mode="r",allow_pickle=False)
        assert list(cube.shape)==meta["shape"]
        for k,d in out.items():
            expired()
            m,i=map(int,k.split("x"))
            rest=np.r_[0:m*i,m*(i+1):64]
            assert not np.isin(rest,np.arange(m*i,m*(i+1))).any()
            ix=np.r_[64:80,rest,80:80+L]
            heat=cube[ix,m*i:m*(i+1)].min(1)
            peak=select(heat,s//14,"g2" if s==280 else "far32")
            if k=="8x0":
                np.testing.assert_array_equal(peak.score,raw[:,j])
            d["rest"]=rest
            d["s"+str(s)]=standard(peak.score)
            if s==280:
                d["distance"]=distance(peak.positions[-L:],20)
    for source,s in zip(sources,HIGH,strict=True):
        loc=read(source)["source"]
        cfg=read(loc)
        job=cfg["source"]
        assert cfg["last"]==s and cfg["first"]==280 and cfg["mismatches"]==0
        assert read(job,p+".json")["ids"][:16+L]==[*ids[:16],*ids[72:]]
        with np.load(parent_file(source,p+".npz")) as area,np.load(parent_file(job,p+".npz")) as data:
            np.testing.assert_array_equal(area["tiny"],np.flatnonzero(tiny)+16)
            for k,d in out.items():
                def put(name,a):
                    if name in d: np.testing.assert_array_equal(a,d[name])
                    d[name]=a
                lo,hi,pair="lo."+k,"hi."+k,k+"_"+k
                dual="d"+str(s)
                put(dual,formula(d["s280"],d["s"+str(s)],"r15"))
                for v,key in (("s280",lo),("s"+str(s),hi),(dual,pair)):
                    x=d[v]
                    np.testing.assert_array_equal(np.r_[x[:16],x[-L:]],data[key+".score"][:16+L])
                    put(v+"area",area[key+".VH"]/area["sizes"][:,None])
                put("distance",distance(data[lo+".ix"][16:16+L],20))
                put("mixarea",np.where((d["distance"][tiny]>100)[:,None],
                    area[lo+".ray"],area[lo+".top"])/area["sizes"][:,None])
    return out

def flags(d,arm,t):
    n=len(d["y"])
    x=d["s280"][-n:]
    keep=d[arm.split(".")[0]][-n:]>t
    if arm.startswith("s"):
        need=keep&False
        return keep,need,need,np.ones_like(keep)
    a,b=arm.split(".")
    must=gate(x,t,"r15")
    early=x-1.5>t
    assert np.array_equal(early,keep&~must)
    call=must|(early&((b=="positive")|((b=="wide")&(d["distance"]>100))))
    return keep,must,early,call

def outcome(d,arm,t,budget=1):
    keep,must,early,call=flags(d,arm,t)
    idx=d["tiny"]
    area=d[arm.split(".")[0]+"area"][:,budget]
    alt=d["mixarea" if arm.endswith("mix") else "s280area"][:,budget]
    cover=keep[:,idx]*np.where(call[:,idx],area,alt)
    return keep,call,cover

def verify(d,k,p,old):
    for arm in METHODS:
        t=d[arm.split(".")[0]][:16].max()
        for i,px in enumerate((512,2048)):
            flag,call,cov=outcome(d,arm,np.array([[t]]),i)
            r=dict(micro=flag[:,d["tiny"]].sum(),fp=flag[:,~d["y"]].sum())
            if arm.startswith("s"):
                if i==0: continue
                s=arm[1:]
                v=old[p,s,("lo." if s=="280" else "hi.")+k]
                r.update(joint=(cov>0).sum(),half=(cov>=.5).sum(),cover=cov.mean())
            else:
                a,b=arm.split(".")
                v=old[p,a[1:],k+"_"+k+"."+("rayTop" if b=="mix" else b)]
                r.update({"joint"+str(px):(cov>0).sum(),"half"+str(px):(cov>=.5).sum(),
                        "cover"+str(px):cov.mean(),"calls":call.sum()})
            for name,value in r.items():
                assert abs(value-float(v[name]))<1.e-12,(p,arm,k,name,v[name],value)

def main():
    prior,*sources=parents()[:3]
    old={}
    for source,s in zip(sources,HIGH,strict=True):
        for name in ("by.csv","fixed_by.csv"):
            with parent_file(source,name).open() as f:
                for r in csv.DictReader(f):
                    old[r["product"],r.get("side",str(s)),r["arm"]]=r
    checks=[]
    for p in P:
        print(p,flush=True)
        for k,d in extract(p,prior,sources).items():
            verify(d,k,p,old)
            np.savez_compressed(OUT/(p+"."+k+".npz"),**d)
            checks.append(dict(product=p,group=k,n=len(d["y"]),micro=d["tiny"].sum(),
                neg=(~d["y"]).sum(),spare=len(d["rest"]),methods=len(METHODS),mismatch=0))
    assert sum(r["n"] for r in checks if r["group"]=="8x0")==506
    table("checks.csv",checks)
    save("summary.json",dict(prior=prior,sources=sources,products=P,blocks=BLOCKS,arms=METHODS,
        scope="strict T16 max against D29d3. R from 64 minus support. No test, true calibration, or G02 outcomes."))
if __name__=="__main__":
    main()
