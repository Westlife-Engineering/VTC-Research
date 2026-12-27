"""DINO34a. Exact top K comparison over geometric fixtures and all dev reports from a specified run."""
import hashlib
import numpy as np
from common import OUT,expired,parent_file,read_jsonl,save
from dose.prefix import tangent,normal,single,merge
from mapfusion.area import pixel_set
from mapfusion.subpixel import SUB
from reviewpath.cpu import Review
from scorecard import read,parents,table


def fixture(n):
    mid=n//2*(n+1)
    last=n*n-1
    points=[(0,0),(0,1),(0,last),(0,last-1),(n-1,n-2),(n-1,last-n+1),
        (mid,mid-1),(mid,mid+n-1),(mid,mid+n+2),(mid,mid+17*n-19),
        (n,1),(last,last-1),(n//2,last-n//2)]
    points.extend(map(tuple,np.random.default_rng([516,n]).integers(n*n,size=(12,2))))
    return points


def compare(engine,n,pair,shapes,checks):
    t=tangent(pair,n)
    stats=[]
    for k,axis in zip(("circle","axis","normal"),(None,t,normal(t)),strict=True):
        if k not in shapes:
            continue
        ref=merge(single(pair[0],n,axis),single(pair[1],n,axis))[0]
        if k=="circle":
            np.testing.assert_array_equal(ref,pixel_set(pair,n,8192))
        for size in checks:
            got=engine(pair,n,k,size)
            np.testing.assert_array_equal(got,ref[:size])
            np.testing.assert_array_equal(got,engine(pair[::-1],n,k,size))
            stats.append((k,size,hashlib.sha256(got.tobytes()).hexdigest()))
    return stats


def main():
    run=parents()[0]
    info=read(run)
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==1072*len(info["keys"]) and not info["probe"]
    engine=Review()
    groups={}
    for n in (300,420,630,840):
        groups[f"fixture{n}"]={(n,int(a),int(b)) for a,b in fixture(n)}
    for v in events:
        if v["flag"] and v["phase"]=="forward":
            a,b=v["center"]
            n=SUB*(v["side"]//14)
            groups.setdefault(f"actual{n}",set()).add((n,a,b))
    counts=[];total=0
    for label,s in groups.items():
        synthetic=label.startswith("fixture")
        sizes=(1,13,512,2048,4096,8192) if synthetic else (512,2048,8192)
        choices=("circle","axis","normal") if synthetic else ("circle","axis")
        rows=[]
        for n,a,b in sorted(s):
            expired()
            stats=compare(engine,n,(a,b),choices,sizes)
            rows.extend(dict(n=n,a=a,b=b,shape=k,budget=bgt,sha256=h) for k,bgt,h in stats)
        table(label+".csv",rows)
        npx=sum(r["budget"] for r in rows)
        counts.append(dict(group=label,pairs=len(s),lists=len(rows),pixels=npx,mismatches=0))
        total+=npx
        print(label,counts[-1],flush=True)
    table("check.csv",counts)
    save("summary.json",dict(source=run,events=info["events"],compiler=engine.meta,pixels=total,checks=counts,
        note="Counts exclude reversals and the extra circle baseline. Stored pairs and entire list digests."))


if __name__=="__main__":
    main()
