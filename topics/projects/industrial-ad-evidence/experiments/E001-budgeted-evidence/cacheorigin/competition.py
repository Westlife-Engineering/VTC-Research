"""X04f. Distinguish a changed negative from an order-statistic competitor."""
import csv
import numpy as np
from cacheorigin.subsets import read_input
from cacheorigin.leverage import decompose
from common import save,parent_file
from scorecard import parents,read,table
from vision.analyze import reduce


def main():
    prev=parents()[0]
    job=read(prev)["parent"]
    data=read(job)["index"]["bottle_cap"]
    rows,h,g,x,keep=read_input(data,"bottle_cap")
    p=g["pos"]
    tiny=p[g["tiny"][p]]
    neg=g["neg"]
    details=[];changes=[]
    control=list(csv.DictReader(parent_file(prev,"bottle.csv").open()))
    for a,name in enumerate(("U","M")):
        scores=[]
        for donor in (2,0):
            ids=np.array([i for i in range(8) if i+1!=donor])
            raw=x[ids,a,0]
            nearest=raw.min(0)
            y=nearest.max(-1)
            v=reduce(y,2)
            scores.append(v)
            reference=next(t for t in control if t["support"]=="local" and t["mode"]==name and int(t["removed"])==donor)
            assert v[46]==float(reference["score"]) and v[:16].max()==float(reference["cut"])
            for idx in (2,4,16,46):
                assert rows[idx]["role"]==("trainfit" if idx<16 else "dev") and not rows[idx]["label"]
                top=np.argsort(-y[idx],kind="stable")[:2]
                for j,cell in enumerate(top,1):
                    patch=nearest[idx,cell].argmax()
                    d=raw[:,idx,cell,patch]
                    details.append(dict(mode=name,removed=donor,row=idx,score=v[idx],
                        higher_tiny=(v[tiny]>v[idx]).sum(),order=j,cell=np.flatnonzero(keep[idx])[cell],
                        patch=patch,nearest=ids[d.argmin()]+1,ties=(d==d.min()).sum(),distance=d.min()))
        before,after=scores
        assert np.all(after<=before)
        for idx in (16,46):
            d=decompose(before,after,tiny,neg,idx)
            changes.append(dict(mode=name,row=idx,**d))
    table("grid.csv",details)
    table("channel.csv",changes)
    save("summary.json",dict(parent=prev,rows=[2,4,16,46],product="bottle_cap",context="Post hoc X04e maximum switches."))


if __name__=="__main__":
    main()
