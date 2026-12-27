"""Independent brute-force audits of reassignment and source decisions."""
import csv
from itertools import combinations,product
from collections import Counter
import numpy as np
from common import parent_file,save,expired
from scorecard import parents,read
from phasetransfer.contrast78 import exact,holm


def exhaustive():
    cases=0
    rng=np.random.default_rng(7803)
    for n in range(1,12):
        for _ in range(24):
            key=rng.integers(0,3,size=n)
            w=rng.random(n)<rng.random()
            y=rng.integers(-2,3,size=n)
            groups=[np.where(key==k)[0] for k in set(key)]
            counts=Counter()
            for take in product(*[list(combinations(a,w[a].sum())) for a in groups]):
                counts[sum(y[i] for b in take for i in b)/2]+=1
            row,table=exact(key,w,y)
            assert {r["value"]:r["count"] for r in table}==dict(counts)
            assert row["p"]==sum(c for v,c in counts.items() if v>=sum(y[w])/2)/sum(counts.values())
            cases+=1
    np.testing.assert_allclose(holm([.08,.01,.12,.08]),[.24,.04,.24,.24])
    return cases


def main():
    prep,analysis=parents()[:2]
    cfg=read(prep)
    assert read(analysis)["inputs"][0]==prep
    assert cfg["modes"]==["mean","672","784"]
    paths=cfg["inputs"][2:5]
    origin={}
    n=0
    for mode,job in zip(cfg["modes"],paths,strict=True):
        for p in cfg["products"]:
            expired()
            with np.load(parent_file(job,p+".npz")) as a,np.load(parent_file(prep,p+"."+mode+".npz")) as b:
                tiny=b["tiny"]
                for t in ("fit","lock"):
                    for j in range(13):
                        prefix=f"{j}.{'QR' if j else 'base'}.{t}."
                        y=a[prefix+"score"][tiny]>max(a[prefix+"tr"])
                        loc=a[prefix+"cover"][tiny]>=.5
                        origin.setdefault((mode,t,j),[]).extend((y&loc).tolist())
                        n+=len(y)
    checks=0
    for row in csv.DictReader(parent_file(analysis,"sides.csv").open()):
        def get(role,side):
            return origin[row[role],row["ruler"],int(row[side])]
        x,z,y,a=(
          get("default_arm","start"),get("alternative","start"),get("default_arm","end"),get("alternative","end"))
        selected=[i for i in range(len(y)) if z[i] and not x[i]]
        tot=sum(a[i] if i in selected else y[i] for i in range(len(y)))
        win=sum(a[i] and not y[i] for i in selected)
        loss=sum(y[i] and not a[i] for i in selected)
        ideal=sum(u or v for u,v in zip(y,a))
        for field,value in (("net",tot-sum(y)),("source",len(selected)),("rescue",win),("loss",loss),("regret",ideal-tot)):
            assert float(row[field])==value
            checks+=1
    save("summary.json",dict(inputs=parents(),decisions=n,checks=checks,permutations=exhaustive(),holm=True))


if __name__=="__main__":
    main()
