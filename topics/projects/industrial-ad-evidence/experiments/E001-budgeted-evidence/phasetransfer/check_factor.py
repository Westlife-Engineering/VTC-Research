"""Independent scalar check of a frozen source on each destination in D78b."""
from csv import DictReader
import itertools
from collections import defaultdict
import numpy as np
from common import parent_file,save
from scorecard import read,parents
from phasetransfer.factor import shuffling


def main():
    prep,study,cross=parents()[:3]
    cfg=read(prep)
    assert read(cross)["inputs"][:2]==[prep,study]
    accum=defaultdict(list)
    for p in cfg["products"]:
        for m in cfg["modes"]:
            with np.load(parent_file(prep,p+"."+m+".npz")) as z:
                t=z["tiny"]
                for j in [0,1,2,3,4,7,8]:
                    for r in ("Q","R","QR"):
                        for rule in ("fit","lock"):
                            prefix=f"{m}.{rule}.{'base' if not j else r}.{j}."
                            for ep in ("half","pure","micro"):
                                accum[m,rule,r,ep,j].extend(z[prefix+ep][t].tolist())
    count=0
    for row in DictReader(parent_file(cross,"factor.csv").open()):
        desc=row["geometry"]
        x,y=(7,8) if "28" in desc else (3,4)
        if "balanced" in desc:
            x,y=y,x
        totals=defaultdict(int)
        for i,j,k,l in [(0,1,x,2),(0,2,y,1)]:
            pairs=[(i,k,"match"),(j,l,"match"),(i,l,"cross"),(j,k,"cross")]
            for u,v,label in pairs:
                if "back" in desc:
                    u,v=v,u
                def field(m,index):
                    return accum[row[m],row["t"],row["role"],row["endpoint"],index]
                for b1,a1,b2,a2 in zip(field("arm",u),field("replace",u),field("arm",v),field("replace",v),strict=True):
                    if not b1 and a1:
                        if label=="match":
                            totals["chosen"]+=1
                        totals[label+"_win"]+=int(a2 and not b2)
                        totals[label+"_lose"]+=int(b2 and not a2)
                        totals[label]+=int(a2)-int(b2)
        totals["diff"]=totals["match"]-totals["cross"]
        for f,v in totals.items():
            assert float(row[f])*4==v
            count+=1
    a=np.array([[1,-1],[1,0],[0,1],[1,0]])
    b=np.array([[1,-2],[0,0],[1,0],[1,1]])
    s=shuffling(np.zeros(4),a,b,n=65536)
    perf=[int((a[list(o)]*b).sum())/4 for o in itertools.permutations(range(4))]
    p=np.mean(np.array(perf)>=s["observed"])
    assert s["expected"]==np.mean(perf) and abs(s["p"]-p)<.01
    t=shuffling(np.arange(4),a,b,n=10)
    assert t["expected"]==t["observed"] and t["p"]==1 and t["swappable"]==0
    save("summary.json",dict(inputs=parents(),checks=count,exact=p,mc=s["p"],constant=True))


if __name__=="__main__":
    main()
