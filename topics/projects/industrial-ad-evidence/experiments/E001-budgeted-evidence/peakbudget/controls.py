"""D66c. Fit every same-product cyclic mismatch and two diffuse target controls."""
import numpy as np
from scipy.special import softmax
from common import OUT,parent_file,expired,save,sha
from contrast.score import P
from peakbudget.fit import features,teacher,assign
from scorecard import parents,read,table

CYCLIC=tuple(f"roll{k:02}" for k in range(1,16))
NAMES=("space",)+CYCLIC+("others","every","raw","rank","near","interior","combo","entropy","noedge","nohood","edgeonly")


def main():
    source,prior=parents()[:2]
    stats=[];rounding=0.;changes=[0,0]
    for f in range(8):
        data={}
        for q in P:
            with np.load(parent_file(source,f"{q}-{f}.npz")) as b:
                data[q]=(*features(b["raw"]),b["peaks"])
        for p in P:
            expired()
            group=[q for q in P if q!=p]
            xx=np.concatenate([data[q][0][:16] for q in group])
            yy=np.stack([data[q][2] for q in group])
            y=[np.roll(yy,k,axis=1).reshape(80,2) for k in range(16)]
            targets=y[1:]+[np.concatenate(y[1:],axis=1),np.concatenate(y,axis=1)]
            with np.load(parent_file(prior,f"{p}-{f}.predict.npz")) as original:
                true,shuffled=original["weights"][:2]
                actual=original["scores"]
            coefs=[true]
            for j,m in enumerate(targets):
                w,it,g=teacher(xx,m,6)
                coefs.append(w)
                stats.append(dict(product=p,fold=f,name=NAMES[j+1],it=it,gradient=g))
            np.testing.assert_array_equal(coefs[1],shuffled)
            z,rank,near,local,resid,edge=np.eye(6)
            coefs.extend([z,rank,near,-edge,(rank+near-edge)/np.sqrt(3),z,
                          true*(1-edge),true*(z+rank+edge),true*edge])
            weights=np.stack(coefs)
            assert len(weights)==len(NAMES)
            x,r,_=data[p]
            probability=softmax(x@weights.T,axis=1)
            scores=(probability*((r>=98)&(r<392))[:,:,None]).sum(1)
            # Rank-only mass over a fixed rank interval is constant exactly.
            z_rank=-np.log(np.arange(1.,785.))
            fixed=float(softmax((z_rank-z_rank.mean())/z_rank.std())[98:392].sum())
            at=NAMES.index("rank")
            rounding=max(rounding,float(abs(scores[:,at]-fixed).max()))
            assert rounding<1.e-12
            scores[:,at]=fixed
            v=probability[:,:,NAMES.index("raw")]
            scores[:,NAMES.index("entropy")]=(-v*np.log(v)).sum(1)
            np.testing.assert_allclose(scores[:,[0,1,18]],actual[:,[0,1,3]],rtol=0,atol=1.e-12)
            old=read(source,p+".json")["ids"]
            cuts=np.sort(scores[:16],axis=0)[-5]
            np.savez_compressed(OUT/f"{p}-{f}.npz",scores=scores,weights=weights,cuts=cuts)
            for half in (0,1):
                ix=np.array([j for j,r in enumerate(old) if r["half"]==half])
                sel=np.r_[np.arange(16),ix+16,np.arange(len(x)-56,len(x))]
                quota=np.zeros((len(sel),len(weights)),bool)
                tie=np.array([sha(("D50/tie/"+str(old[i]["group"])).encode()) for i in ix])
                key56=np.array([sha(("D50/n/"+str(i)).encode()) for i in range(56)])
                for j,m in enumerate(scores[sel].T):
                    quota[16:-56,j]=assign(m[16:-56],round(len(ix)/3),tie)
                    quota[-56:,j]=assign(m[-56:],19,key56)
                online=scores[sel]>cuts
                filename=f"{p}-{f}.mean.{half}.npz"
                with np.load(parent_file(prior,filename)) as oldfile:
                    for field,v in (("quota",quota),("online",online)):
                        np.testing.assert_array_equal(v[:,[0,1,18]],oldfile[field][:,[0,1,3]])
                assert not online[:,at].any()
                with np.load(parent_file(parents()[3],filename)) as priorfile:
                    for jn,(field,arr) in enumerate((("quota",quota),("online",online))):
                        different=(arr!=priorfile[field])
                        assert not different[:,np.arange(len(NAMES))!=at].any()
                        changes[jn]+=int(different[16:-56].sum())
                np.savez_compressed(OUT/filename,ix=ix,quota=quota,online=online)
        print(f,len(stats),flush=True)
    table("fits.csv",stats)
    save("summary.json",dict(inputs=parents(),names=NAMES,roll=CYCLIC,heads=len(stats),rounding=rounding,changed=changes))


if __name__=="__main__":
    main()
