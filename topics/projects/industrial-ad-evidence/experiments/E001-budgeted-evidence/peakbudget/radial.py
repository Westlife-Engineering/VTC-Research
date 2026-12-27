"""Pure radial prior and reversal, with deterministic handling of identical radius histograms."""
import numpy as np
from scipy.special import softmax
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from peakbudget.fit import assign
from scorecard import parents,read


def main():
    source,prior=parents()[:2]
    co=np.arange(28)*2-27
    rr=(co[:,None]**2+co**2).ravel()
    r=np.sqrt(rr)
    z=(r-r.mean())/r.std()
    priorprob=softmax(np.stack([-z,z],1),axis=0)
    for p in P:
        ids=read(source,p+".json")["ids"]
        for fold in range(8):
            expired()
            with np.load(parent_file(source,f"{p}-{fold}.npz")) as a:
                raw=a["raw"]
            chosen=np.argsort(-raw,axis=1,kind="stable")[:,98:392]
            ix=np.take_along_axis(chosen,np.argsort(rr[chosen],axis=1),axis=1)
            total=priorprob[ix].sum(1)
            cuts=np.sort(total[:16],axis=0)[-5]
            np.savez_compressed(OUT/f"{p}-{fold}.npz",priorprob=priorprob,scores=total,cuts=cuts)
            for h in (0,1):
                fname=f"{p}-{fold}.mean.{h}.npz"
                with np.load(parent_file(prior,fname)) as b:
                    use=b["ix"]
                show=total[np.r_[np.arange(16),use+16,np.arange(len(raw)-56,len(raw))]]
                a=np.zeros_like(show,dtype=bool)
                tie=np.array([sha(("D50/tie/"+str(ids[i]["group"])).encode()) for i in use])
                key56=np.array([sha(("D50/n/"+str(i)).encode()) for i in range(56)])
                for j,m in enumerate(show.T):
                    a[16:-56,j]=assign(m[16:-56],round(len(use)/3),tie)
                    a[-56:,j]=assign(m[-56:],19,key56)
                np.savez_compressed(OUT/fname,ix=use,quota=a,online=show>cuts)
    save("summary.json",dict(inputs=parents(),names=["center","periphery"]))


if __name__=="__main__":
    main()
