"""DINO47a. Direct paired strong controls plus a same-object difference of fusion gains."""
import numpy as np
import pandas as pd
from common import OUT,parent_file
from contrast.score import P
from mergeheads.compare import main
from reexpand.stage import Route
from scorecard import parents,table

if __name__=="__main__":
    ref=Route(784,11,3,11,392,"mean").name
    late,early="mean392.late.avgto11","mean392.open.avgto11"
    native="native.avgto11"
    tests=[(k,h,a,b) for k,a in (("late",late),("open",early),("single",ref))
           for h,b in (("native.avg",native),("native.11","s784.b11"),("native588","s588.b12"))]
    tests+=[("open","late",early,late)]
    main(tests)
    source=parents()[10]
    ids=pd.read_csv(parent_file(source,"ids.csv"))
    assert ids.equals(pd.read_csv(OUT/"ids.csv"))
    keys=pd.read_csv(parent_file(source,"keys.csv"))
    idx=lambda route:keys.index[(keys.route==route)&(keys.comparison=="avg11-11")].item()
    old=np.load(parent_file(source,"item.npy"))
    cur=np.load(OUT/"item.npy")
    rng=np.random.default_rng(4701)
    boot=np.zeros((4096,len(ids)),np.int32)
    for p in P:
        m=ids["product"].to_numpy()==p
        for sub in (ids.tiny,(ids.label==1)&~ids.tiny,ids.label==0):
            j=np.flatnonzero(m&sub.to_numpy())
            if len(j): boot[:,j]=rng.multinomial(len(j),np.ones(len(j))/len(j),size=len(boot))
    out=[]
    for tag in ("late","open"):
        d=old[:,idx("mean392."+tag)]-old[:,idx("native")]
        pair=lambda a,b:next(i for i,t in enumerate(tests) if (a,b)==t[:2])
        expected=cur[:,pair(tag,"native.avg")]-cur[:,pair("single","native.11")]
        np.testing.assert_allclose(d,expected,atol=1.e-12,rtol=0)
        for j,key in enumerate(("half","micro","fp","tp")):
            lo,hi=np.percentile(boot@d[:,j],[2.5,97.5])
            z={p:d[ids["product"]==p,j].sum() for p in P}
            out.append(dict(route=tag,field=key,total=d[:,j].sum(),lo=lo,hi=hi,**z))
    table("interaction.csv",out)
