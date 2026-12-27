"""Recompute decisions using Fraction on original 1024 pixel support."""
from fractions import Fraction
from csv import DictReader
from collections import Counter
import numpy as np
from common import parent_file,save,expired
from scorecard import parents,read
from shiftphase.design import SHIFTS
from shiftphase.paired import VIEWS
from phasetransfer.project import score,DEN,topk


def project(pt,shift):
    cells=[0,0]
    for ax,delta in zip(divmod(int(pt),720),shift):
        orig=1024*(Fraction(2*ax+1,1440)-Fraction(delta,672))
        for i,n in enumerate((48,56)):
            pos=orig*n/1024+Fraction(delta,14)
            cells[i]+=(pos%1-Fraction(1,2))**2
    return cells[0]-cells[1]


def main():
    prep,prior=parents()[:2]
    assert read(prior)["inputs"][0]==prep
    src=read(prep)
    results={}
    totals=Counter()
    for p in src["products"]:
        expired()
        with np.load(parent_file(prep,p+".672.npz")) as a,np.load(parent_file(prep,p+".mean.npz")) as b:
            for t in ("fit","lock"):
                for r in ("Q","R","QR"):
                    for j in range(13):
                        key=f".{t}.{'base' if j==0 else r}.{j}."
                        aa="672"+key
                        bb="mean"+key
                        tr=max(a[aa+"tr"])
                        flag=a[aa+"score"]>tr
                        tiny=a["tiny"]
                        first=a[aa+"point"][:,0]
                        sh=SHIFTS[j][1:] if "Q" in r else (0,0)
                        c=np.array([project(pt,sh) for pt in first[flag]])
                        np.testing.assert_array_equal(c*DEN**2,score(first[flag],*sh)["projection"])
                        totals["checked"]+=int(flag.sum())
                        totals["equal"]+=int(sum(c==0))
                        take=np.zeros(len(flag),bool)
                        take[flag]=c>0
                        loc=a[aa+"cover"].copy()
                        loc[take]=b[bb+"cover"][take]
                        obs=dict(paid=take,fp=flag&~a["pos"],paid_fp=take&~a["pos"],result=flag&tiny&(loc>=.5))
                        results.setdefault((t,r,j),Counter()).update({k:int(v.sum()) for k,v in obs.items()})
    for row in DictReader(parent_file(prior,"projection.csv").open()):
        if row["method"]!="gate":
            continue
        js=VIEWS[row["view"]] if row["view"]!="zero" else [0]
        for col in ("paid","fp","paid_fp","result"):
            assert float(row[col])==sum(results[row["t"],row["role"],j][col] for j in js)/len(js)
            totals["cells"]+=1
    np.testing.assert_allclose(topk(np.array([1.,2.,2.,3.]),2),[0,.5,.5,1])
    save("summary.json",dict(inputs=parents(),checks=dict(totals),ties=True))


if __name__=="__main__":
    main()
