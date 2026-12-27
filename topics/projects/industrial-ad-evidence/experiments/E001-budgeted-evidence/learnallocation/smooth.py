"""D50b. Prepare uncorrected, group-separated teacher files. No held product R donors are read by the fit."""
import numpy as np
from common import OUT,parent_file,save,expired
from contrast.score import P
from learnallocation.prepare import REPS
from learnallocation.score import files
from reexpand.robust import chances
from scorecard import parents,read,table

BASE=("signed","pure","cover","Tcover")
EXTRA=("Rhalf","Rcover")
HEADS=[(kind,scope,name) for kind in ("other","same") for scope in ("one","seven")
       for name in (BASE+EXTRA if kind=="other" else BASE)]
NAMES=[".".join(k) for k in HEADS]


def differences(d,rep):
    vals=[]
    for size in ("98","392"):
        key=rep+size
        s=d[key+".s"]
        a=s[16:-56]>max(s[:16])
        p=chances(s[16:-56],s[-56:],30,2)
        _,h,c=d[key+".center"].T
        vals.append(np.stack([a*h,h,c,a*c,p*h,p*c],axis=-1))
    return vals[1]-vals[0]


def main():
    src=parents()[0]
    out=[]
    for p in P:
        expired()
        ids=read(src,p+".json")["ids"]
        split=np.array([r["half"] for r in ids])
        base=[files(src,p,k) for k in range(8)]
        for rep in REPS:
            all_y=np.stack([differences(v,rep) for v in base])
            for fold in range(8):
                direct=all_y[fold]
                avg=np.delete(all_y,fold,0).mean(0)
                for j,name in enumerate(BASE+EXTRA):
                    out.append(dict(product=p,rep=rep,fold=fold,target=name,
                                one=direct[:,j].sum(),seven=avg[:,j].sum(),
                                nz=(np.abs(direct[:,j])>1.e-9).sum(),nz7=(np.abs(avg[:,j])>1.e-9).sum(),
                                square=(direct[:,j]**2).sum(),square7=(avg[:,j]**2).sum(),
                                inner=(avg[:,j]*direct[:,j]).sum()))
                for h in (0,1):
                    stem=f"{p}-{fold}.{rep}.train{h}"
                    ix=np.flatnonzero(split==h)
                    with np.load(parent_file(src,stem+".npz")) as old:
                        np.testing.assert_array_equal(ix,old["ix"])
                        np.testing.assert_array_equal(direct[ix,:2],old["y"][:,:2])
                    for kind,cols in (("other",6),("same",4)):
                        y=np.c_[direct[ix,:cols],avg[ix,:cols]]
                        np.savez_compressed(OUT/(stem+"."+kind+".npz"),ix=ix,y=y)
        print(p,len(out),flush=True)
    table("teachers.csv",out)
    save("summary.json",dict(inputs=parents(),source=src,names=NAMES,base=BASE,extra=EXTRA,
        note="One observation per training item. R labels only allowed on other products. No VH targets."))
if __name__=="__main__":
    main()
