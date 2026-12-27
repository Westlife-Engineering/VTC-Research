"""DINO17b. Paired complementary normal pools with the same draws as DINO14."""
import sys
import numpy as np
from common import OUT,EXPAND,expired,save,parent_file
from contrast.score import P
from normalfit.design import KEYS,TRACES,data,streams,rank,classify
from normalshift.regroup import NMC,ARMS,FIELDS
from scorecard import read,parents,table,metric,dump_metrics

FIELDS17 = ("m14","micro","fp","tp","calls","normal_calls","beta","radius","lowgate")
MODES = ("TT","TF","FT","FF")
LABELS = ("AA","AB","BA","BB")


def simulate(raw,ref,g,perm,p=None,arm=None,ids=None,truth=None):
    n = len(perm)
    a,b = np.split(perm,2,axis=1)
    moments = np.empty((len(KEYS),4,len(FIELDS17),n))
    states = {}
    for i,fit in enumerate((a,b)):
        for k,(name,x,z,mu,sd) in enumerate(streams(raw,ref,fit)):
            assert name==KEYS[k]
            m14 = rank(z,g)
            for j,cut in enumerate((a,b)):
                t,flag,call = classify(name,x,z,cut)
                log = [m14,flag[:,g["micro"]].sum(1),flag[:,g["neg"]].sum(1),flag[:,g["pos"]].sum(1),
                       call[:,32:].sum(1),call[:,g["neg"]].sum(1),sd[0,:,0]/sd[1,:,0],
                       1.5*sd[0,:,0], (t[:,0]-1.5)*sd[0,:,0]+mu[0,:,0]]
                if name.startswith("full"):
                    # No alarm interval in an all-read scheme.
                    log[-2:] = [np.zeros(n),np.zeros(n)]
                moments[k,2*i+j] = np.stack(log)
                if p is not None:
                    assert n==1
                    key = name+"."+MODES[2*i+j]
                    if name=="std" and i==j==0:
                        for r,item in (("score",z),("call",call),("flag",flag)):
                            np.testing.assert_allclose(item[0,32:],truth[r],rtol=0,atol=1.e-12)
                    states[key] = dict(cut=float(t[0,0]),units=sd[:,0,0].tolist(),mu=mu[:,0,0].tolist(),
                        score=z[0].tolist(),call=np.flatnonzero(call[0]).tolist(),alert=np.flatnonzero(flag[0]).tolist())
    if p is not None:
        save(p+".json",dict(ids=ids,states=states,arm=arm))
    assert np.isfinite(moments).all()
    for k,name in enumerate(KEYS):
        if name.startswith("loo8") or name=="fullraw":
            assert np.array_equal(moments[k,:2],moments[k,2:])
    return moments


def spread(v):
    dif = v[:,0]-v[:,2]
    cut = v[:,0]-v[:,1]
    total = v[:,0]-v[:,3]
    rows = []
    for k,name in enumerate(KEYS):
        for j,field in enumerate(FIELDS17):
            z = v[k,0,j]
            delta = z-v[0,0,j]
            rows.append(dict(method=name,metric=field,average=z.mean(),sd=z.std(),p05=np.percentile(z,5),
                             p95=np.percentile(z,95),delta=delta.mean(),delta05=np.percentile(delta,5),
                             delta95=np.percentile(delta,95),win=np.mean(delta>1.e-12),
                             lose=np.mean(delta< -1.e-12),fit_mad=np.abs(dif[k,j]).mean(),
                             cut_mad=np.abs(cut[k,j]).mean(),joint_mad=np.abs(total[k,j]).mean()))
    return rows


def main():
    arm = sys.argv[1]
    base, split, loo = parents()[:3]
    assert arm in TRACES and read(split)["source"]==base
    actual, perturb, results = [],[],[]
    normal_n = {}
    for p in P:
        expired()
        ids,raw,ref,g,truth = data(base,loo,p,arm)
        normal_n[p] = len(g["neg"])
        val = simulate(raw,ref,g,np.arange(32)[None],p,arm,ids,truth)
        for k,name in enumerate(KEYS):
            for j,label in enumerate(MODES):
                actual.append(dict(product=p,method=name,pool=label,**dict(zip(FIELDS17,val[k,j,:,0],strict=True))))
        if p not in EXPAND:
            continue
        with np.load(parent_file(split,p+".npz")) as src:
            perm = src["order"].astype(int)
            control = src["draws"][:,list(ARMS).index(arm)]
        assert perm.shape==(NMC,32)
        assert np.array_equal(np.sort(perm,axis=1),np.broadcast_to(np.arange(32),perm.shape))
        pieces = []
        for i in range(0,len(perm),256):
            expired()
            pieces.append(simulate(raw,ref,g,perm[i:i+256]))
        v = np.concatenate(pieces,-1)
        for j,k in enumerate(FIELDS):
            np.testing.assert_allclose(v[0,:,FIELDS17.index(k)],control[:,j],rtol=0,atol=1.e-12)
        np.savez_compressed(OUT/(p+".npz"),draws=v)
        perturb += [dict(product=p,**r) for r in spread(v)]
        results.append(v)
        print(arm,p,len(perm),flush=True)
    assert len(results)==4
    joint = np.sum(results,axis=0)
    for field in ("m14","beta","radius","lowgate"):
        joint[:,:,FIELDS17.index(field)] /= 4.
    perturbed = spread(joint)
    summary = []
    for name in KEYS:
        for label in MODES:
            subset = [r for r in actual if r["method"]==name and r["pool"]==label]
            assert len(subset)==6
            item = dict(method=name,pool=label,arm=name+"."+label)
            for f in FIELDS17:
                arr = [r[f] for r in subset]
                item[f] = np.mean(arr) if f in ("m14","beta","radius","lowgate") else np.sum(arr)
            item["max_normal_rate"] = max(r["normal_calls"]/normal_n[r["product"]] for r in subset)
            summary.append(item)
    table("by.csv",actual)
    table("macro.csv",summary)
    table("perturb.csv",perturbed)
    table("per_product.csv",perturb)
    dump_metrics([metric("DINO17b","six-dev",r["arm"],"m14",r["m14"],"ratio","macro.csv") for r in summary])
    save("summary.json",dict(arm=arm,base=base,split=split,loo=loo,repeats=NMC,methods=KEYS,fields=FIELDS17,
        configs=LABELS,products=EXPAND,main=MODES,main_products=P,first="280.12.g2",
        same="Use the exact DINO14c draws and reproduce its standard A/B and B/A scores.",
        reference="Eight bank scores obtained with other seven references only. No exchangeability claim.",
        actual="16 training or original normals fit and/or max. Only P1 has two same-source pools.",
        units="beta = weight on high raw score relative to low before clipping. radius,lowgate use low raw units, zero for full.",
        effects="Abs change of the aggregate on swapping the fit, threshold, or both. Delta is vs std in AA."))


if __name__=="__main__":
    main()
