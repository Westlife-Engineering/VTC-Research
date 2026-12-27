"""D45a. Rehearse scoring with only D38 controls and deterministic synthetic routing."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from common import expired,parent_file,save
from crossdata.records import CATS,V03,samples,LOCK
from scorecard import parents,read
from shiftlight.geometry import locations
from shiftlight.plan import PLAN,regular
from shiftlight.score import per_light,gates,lighting,reduce,random_law
from subpatch.stratify import signed_law
from transfergeometry.score import load
from transfergeometry.rectangle import Rectangle
from vten.maskaudit import masks
from vten.read_maps import view


def main():
    manifest,anchor,previous=parents()[:3]
    assert manifest==V03 and read(anchor)["manifest"]==LOCK and read(anchor)["job"]==previous
    engine=Rectangle(True)
    rows=[];laws=defaultdict(list);count=0
    for p in CATS:
        _,records=samples(p)
        z,_=load(anchor,p)
        dev=records[16:]
        h,w=dev[0]["height"],dev[0]["width"]
        reg=np.array(regular(records))[16:]-16
        assert np.all(z["lights"][reg]=="regular")
        n=len(dev)
        with np.load(parent_file(previous,p+".336.npz")) as f:
            pt=f["high"][2,16:]
        src=read(read(previous)["prior"])["index"][p]
        _,s,_=view(src,672,records,"far32")
        expected=z["area"][:,0,1,2,0,:,1,:]
        far=expected[:,0,8].astype(bool)
        pix=np.stack([expected[:,0,:2],expected[np.arange(n),far.astype(int),:2]],1)
        for i in np.flatnonzero(z["y"])[:5]:
            expired()
            a,b=locations(pt[i],720,h,w,int(z["K"][1]),engine)
            assert b==far[i]
            ids=np.array([masks(dev[i]),masks(dev[reg[i]])],dtype=object)
            for j in range(2):
                assert np.array_equal(pix[i,:,j],np.isin(a,np.asarray(ids[j],int)).sum(1))
            count+=1
        z.update(reg=reg,b3=np.arange(n+16)[:,None]%7,size=z["meta"][:,:2])
        plans,_=gates(z)
        for k in PLAN:
            z[k+".score"]=s;z[k+".pixels"]=pix;z[k+".far"]=far
        for j in range(2):
            for name,ix in lighting(z):
                a,_=per_light(p,z,plans,j,name,ix,laws)
                rows.extend(a)
    by,summary=reduce(rows,("shape","arm"),True)
    trials=random_law(summary,laws)
    assert all(np.isclose(r["expected"],r["observed"]) for r in trials)
    assert all(r["half"]==3 for r in summary if r["condition"]=="regular")
    x=np.array([1,-1,-1,1,1,0,0])
    for k in range(8):
        picks=[k+sum(v) for v in combinations(x,k)]
        expected=np.bincount(picks,minlength=2*k+1)/len(picks)
        np.testing.assert_allclose(signed_law(x,k),expected)
    save("summary.json",dict(manifest=LOCK,checked=count,arms=len(summary),controls=len(trials),
        note="672 fixed geometry and scores duplicated across test routes. No comparative estimates."))


if __name__=="__main__":
    main()
