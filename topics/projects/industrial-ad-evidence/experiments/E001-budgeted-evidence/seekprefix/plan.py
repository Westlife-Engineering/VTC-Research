"""Compile 2048 unique-pixel orders directly from unlabelled measured service replies."""
import numpy as np
from common import OUT,expired,parent_file,read_jsonl,save,sha
from dose.prefix import tangent,single,merge
from scorecard import parents,read

ARMS=("mixed","high11","either11")
ORDER=ARMS+("reverse","random","same1","same2","point1","point2","zoom")
K=2048
CUT=512


def expand(out):
    pair=out["center"]
    n=(20 if out["report"]=="mix" else 56)*15
    axis=tangent(pair,n) if out["shape"]=="axis" else None
    seq=[single(p,n,axis) for p in pair]
    original=merge(*seq)[0][:K]
    assert sha(original.astype(np.int32).tobytes())==out["sha"]
    return original,[v[0] for v in seq]


def rerank(ids,pair,n,axis):
    y,x=np.divmod(ids.astype(np.int64),1024)
    dy=(2*y+1)*n-(2*(pair//n)+1)*1024
    dx=(2*x+1)*n-(2*(pair%n)+1)*1024
    a,b=axis if axis is not None else (0,1)
    d=4*(a*a+b*b)*(dy*dy+dx*dx)
    if axis is not None:
        d-=3*(dy*a+dx*b)**2
    return ids[np.lexsort((ids,d))]


def append(prefix,more):
    out=np.r_[prefix,more[~np.isin(more,prefix,assume_unique=True)]][:K]
    assert len(out)==len(np.unique(out))==K
    return out


def main():
    job,audit=parents()[:2]
    assert read(job)["checks"]==1072*8 and read(audit)
    logs={}
    for v in read_jsonl(parent_file(job,"latency.jsonl")):
        if v["arm"] in ARMS and v["phase"]!="warm":
            d=logs.setdefault(v["id"],{})
            key=(v["arm"],v["phase"])
            assert key not in d
            d[key]=v
    assert len(logs)==506
    plans=np.full((len(logs),len(ORDER),K),-1,dtype=np.int32)
    info=[]
    for i,(id,d) in enumerate(logs.items()):
        expired()
        assert len(d)==6
        ms=[];calls=[]
        for arm in ARMS:
            x,y=[d[arm,phase] for phase in ("forward","reverse")]
            assert all(x[k]==y[k] for k in ("center","shape","flag","early","report","sha","called","product"))
            assert x["flag"]==d["mixed","forward"]["flag"]
            ms.append([x["ms"],y["ms"]]);calls.append(x["called"])
        a,b,c=[d[arm,"forward"] for arm in ARMS]
        info.append(dict(id=id,product=a["product"],flag=a["flag"],early=a["early"],ms=ms,calls=calls))
        if not a["flag"]:
            continue
        base,singles=expand(a)
        high,_=expand(b)
        either,_=expand(c)
        assert np.array_equal(either,high if c["called"] else base)
        if not a["early"]:
            np.testing.assert_array_equal(high,base)
        axis=tangent(a["center"],(20 if a["report"]=="mix" else 56)*15) if a["shape"]=="axis" else None
        same=[rerank(base,p,(20 if a["report"]=="mix" else 56)*15,axis) for p in a["center"]]
        rng=np.random.default_rng(int(sha(("D61a/"+id).encode())[:16],16))
        plans[i]=np.stack([base,high,either,base[::-1],rng.permutation(base),*same,
                           *[append(base[:CUT],q) for q in (*singles,high)]])
        assert np.array_equal(np.sort(plans[i,3:7]),np.tile(np.sort(base),(4,1)))
        assert np.all(plans[i,7:,:CUT]==base[:CUT]) and 0<=plans[i].min()<=plans[i].max()<1024**2
    assert sum(r["flag"] for r in info)==237 and sum(r["early"] for r in info)==168
    assert np.sum([r["calls"] for r in info],axis=0).tolist()==[156,324,225]
    np.savez_compressed(OUT/"plans.npz",pixels=plans)
    save("ids.json",info)
    save("summary.json",dict(inputs=parents(),items=len(logs),orders=ORDER,alerts=237,checked=237*3,split=CUT))


if __name__=="__main__":
    main()
