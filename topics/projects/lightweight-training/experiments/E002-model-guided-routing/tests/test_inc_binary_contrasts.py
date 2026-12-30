import unittest
from collections import defaultdict

import numpy as np
from e002 import inc_binary_contrasts as bc,inc_shift_stats as shift


def fixture():
    pairs={f"p{i:02d}-{j:02d}":dict(product=f"x{i:02d}",batch=j//10,camera=j%5,
                    bin="tiny" if j%2 else "larger",code="QS" if j%3==0 else "x")
           for i in range(18) for j in range(20)}
    design=bc.Design(pairs,8)
    rng=np.random.default_rng(512)
    x=rng.normal(size=(360,2,2))
    x[:,0,0]+=1
    return design,x


class BinaryEffects(unittest.TestCase):
    def test_expanded_donors(self):
        study,x=fixture()
        rows,folds,flags,ok=study.gate(x,x,"m+g16",False)
        self.assertEqual(len(folds),36)
        self.assertTrue(ok.all())
        subset=study.subgroups["QS"]
        conditional=study.mean(flags["hit10"],subset)
        for draw,w in enumerate(study.weights):
            num,den=0,0
            for j in np.flatnonzero(w):
                for batch in range(2):
                    fit=np.flatnonzero((study.batch==batch)&(study.group!=j))
                    train=np.repeat(x[fit,1],w[study.group[fit]],axis=0)
                    idx=np.flatnonzero((study.batch==batch)&(study.group==j))
                    mu,sd=train.mean(0),train.std(0)
                    scores=((x[idx]-mu)/sd).sum(-1)
                    calibration=sorted(((train-mu)/sd).sum(-1),reverse=True)
                    rule=scores>calibration[len(train)//10]
                    for i,key in enumerate(("hit10","fp10")):
                        self.assertTrue(np.array_equal(rule[:,i],flags[key][draw,idx]))
                    num+=w[j]*rule[subset[idx],0].sum()
                    den+=w[j]*subset[idx].sum()
            self.assertAlmostEqual(conditional[draw],num/den,places=14)

    def test_zero_and_fixed(self):
        study,x=fixture()
        for method in ("m","m+g16","g16"):
            _,_,flags,_=study.gate(x,x,method,False)
            _,_,initial,_=study.gate(x,x,method,True)
            for k,v in flags.items():
                self.assertTrue(np.array_equal(v[0],initial[k]))
        # Shifting both classes by 100 preserves the refitted operating point only.
        new=x.copy()
        new[:,:,0]+=100
        _,_,old,_=study.gate(x,x,"m",False)
        _,_,fixed,_=study.gate(new,x,"m",True)
        _,_,refit,_=study.gate(new,new,"m",False)
        self.assertTrue(fixed["fp10"].all())
        self.assertTrue(np.array_equal(old["hit10"],refit["hit10"]))
        self.assertTrue(np.array_equal(old["fp10"],refit["fp10"]))

    def test_full_table(self):
        design,x=fixture()
        tables=defaultdict(list)
        rows=[[dict(m=a,g16=b,tie=0,yes=int(a>0),invalid=0) for a,b in pair] for pair in x]
        estimates={}
        for i in shift.CELLS:
            estimates[i]=bc.estimate(design,rows,None,shift.METHODS,{},dict(z=x[:,0,0]),tables,dict(cell=i))
        for r in ("all28","full"):
            for s in ("R1","R2"):
                ctx=dict(route=r,support=s,cell="10")
                for ref in ("00","grid14","rev"):
                    bc.contrast(tables,dict(**ctx,reference=ref),estimates,{"10":1,ref:-1})
                bc.contrast(tables,dict(route=r,support=s,cell="aligned",reference="misaligned"),
                            estimates,{"10":.5,"01":.5,"00":-.5,"11":-.5})
        self.assertFalse(shift.screen(tables))
        self.assertEqual(len(tables["decision"]),4)
        self.assertTrue(all(z["contrast"]==z["lo"]==z["hi"]==0 for z in tables["paired"]+tables["strata"]))
        self.assertTrue(all(t["added"]==t["lost"]==0 for t in tables["flips"]))
