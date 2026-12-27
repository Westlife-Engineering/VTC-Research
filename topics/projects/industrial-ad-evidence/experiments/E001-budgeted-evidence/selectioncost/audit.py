"""D75a/b. Direct loops and uniform correction to expose a winner that equals the anchor."""
from itertools import combinations
import numpy as np
import pandas as pd
from common import save,parent_file
from scorecard import read,parents,table


def main():
    prep,panel,redraw,expand,detail,checks=parents()[:6]
    assert read(checks)["ok"] and read(checks)["tests"]==4
    with np.load(parent_file(prep,"panel.npz")) as f:
        raw=f["counts"][0,...,0]
        den=f["denominators"][:,0]
    src=pd.read_csv(parent_file(panel,"selection.csv"))
    mc=pd.read_csv(parent_file(redraw,"redraw.csv"))
    reference=mc[(mc.condition=="full56")&~mc.guard].set_index("size")
    grouped=[]
    for row in src.itertuples():
        if row.method!="pooled" or row.choose!="R30" or row.score!="R30":
            continue
        s=[]
        for i in ([0] if row.selection=="zero" else range(8)):
            for j in ([i] if row.change=="product" else [v for v in range(8) if v!=i]):
                for selected in combinations(range(6),row.size):
                    target=selected if row.change=="bank" else tuple(y for y in range(6) if y not in selected)
                    a=100*raw[i,list(selected)].sum(0)/den[list(selected)].sum()
                    b=100*raw[j,list(target)].sum(0)/den[list(target)].sum()
                    choices=np.flatnonzero(a.max()-a<=1.e-10)
                    s.append([a[choices].mean(),b[choices].mean(),a[0],b[0],a.mean(),b.mean(),
                             b.max()-b[choices].mean()])
        assert len(s)==row.splits
        x,y,u,v,h,t,regret=np.mean(s,axis=0)
        np.testing.assert_allclose([x-u,y-v,t-v,regret],[row.apparent,row.verified,row.uniform,row.regret],
                                   rtol=0,atol=1.e-9)
        if row.selection=="zero" and row.change in ("both","bank"):
            a=reference.loc[row.size]
            after=a.verified if row.change=="both" else a.bank
            np.testing.assert_allclose([x-u,y-v],[a.apparent,after],rtol=0,atol=1.e-9)
        grouped.append(dict(size=row.size,selection=row.selection,change=row.change,chosen=x,target=y,
                    benchmark=u,bench_target=v,uniform=h,uniform_target=t,absolute_loss=x-y,
                    base_loss=x-u-y+v,menu_gain=x-h,menu_verified=y-t,menu_loss=x-h-y+t,regret=regret))
    assert len(grouped)==20
    a=pd.read_csv(parent_file(expand,"sizes.csv"))
    b=pd.read_csv(parent_file(detail,"covariance.csv"))
    for r in a[(a.menu=="3pct")&~a.guard].itertuples():
        d=b[(b.products==r.products)&(b.folds==r.folds)].set_index("metric")
        np.testing.assert_allclose([d.loc[k,"actual"] for k in ("gain","fp")],[r.verified,r.fp_verified],atol=1.e-10,rtol=0)
    table("anchor.csv",grouped)
    save("summary.json",dict(inputs=parents(),cells=len(grouped),oracle="per evaluation panel",
         checked="direct splits, same reference endpoints, random anchoring and identity tables"))


if __name__=="__main__":
    main()
