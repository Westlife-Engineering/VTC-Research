"""D42b pairing quality and a pre-identified near-tied failure of D42a."""
import numpy as np
import pandas as pd
from common import OUT, expired, parent_file, save
from contrast.score import P
from scorecard import read,parents
from residualtest.swap import assign


def quality(job,p):
    k=read(job)["k"]
    with np.load(parent_file(job,p+".assignment.npz")) as f:
        first,stats,links = f["first"].astype(int),f["stats"],f["links"].astype(int)
    with np.load(parent_file(job,p+".npz")) as f:
        fine = np.concatenate([f["ref"],f["fine"]]).astype(int)
        checks = f["checks"]
    assert len(first)==len(fine)==len(checks) and np.isfinite(stats).all()
    original = np.arange(3136)
    scope = []
    for j in range(len(first)):
        cells = first[j,:,None]+np.array([0,1,56,57])
        np.testing.assert_array_equal(np.sort(np.r_[cells.ravel(),fine[j]]),original)
        np.testing.assert_array_equal(links[j],assign(stats[j],cells))
    i = np.arange(len(first))[:,None]
    feat = np.log(np.maximum(stats.astype(float),1.e-12))
    feat = (feat-feat.mean(1,keepdims=True))/np.maximum(feat.std(1,keepdims=True),1.e-10)
    for mode,j in [("match",0),("random",1)]:
        donor = links[:,j]
        old = first
        new = first[i,donor]
        assert np.array_equal(np.sort(new,1),first)
        assert np.array_equal(old%4,new%4) and np.array_equal(old//112%2,new//112%2)
        d = np.linalg.norm(feat-feat[i,donor],axis=-1)
        diff = np.abs(stats-stats[i,donor])
        loc = np.hypot(old//56-new//56,old%56-new%56)*(1024/56)
        scope.append(dict(k=k,product=p,mode=mode,rows=len(old),packs=old.size,self=(old==new).sum(),
                          distance=d.sum(),energy=diff[:,:,0].sum(),representative=diff[:,:,1].sum(),
                          earth=loc.sum(),d95=np.percentile(d,95),mse=checks[:,j].sum(),
                          centered=checks[:,2].sum(),association=checks[:,3].sum(),
                          center_err=checks[:,4].max(),base=checks[:,5].sum()))
    return scope


def example(job,summary):
    p = "plastic_plug"
    cfg=read(job)
    assert cfg["k"]==392
    ids=read(job,p+".json")["ids"]
    item,=[i for i,x in enumerate(ids) if x.startswith("a7da1d4d")]
    out=[]
    with np.load(parent_file(job,p+".npz")) as f, np.load(parent_file(summary,f"{p}-392.npz")) as z:
        for mode in cfg["modes"]:
            tag="12"+mode
            data=f[tag+".field"][item]
            peak=f[tag+".ix"][item]
            group=z[tag+".new.area"][item]
            current=f["fine"][item]
            out.append(dict(mode=mode,id=ids[item],coverage=group,alert=z[tag+".new.alarm"][item],
                            support=z["prop"][item],first=peak[0],second=peak[1],left=data[1297],right=data[1298],
                            left_kept=1297 in current,right_kept=1298 in current,
                            margin=float(data[1297])-float(data[1298])))
    return out


def main():
    new,old=parents()[:2]
    records=[]
    cases=[]
    for a,b in zip(read(new)["inputs"][:2],read(old)["inputs"][:2],strict=True):
        assert read(a)["k"]==read(b)["k"]
        for p in P:
            expired()
            records += quality(a,p)
            with np.load(parent_file(a,p+".npz")) as left,np.load(parent_file(b,p+".npz")) as right:
                for name in ("fine","ref","undo","11OO.field","12OO.field"):
                    np.testing.assert_array_equal(left[name],right[name])
        if read(a)["k"]==392:
            cases += example(a,new)+example(b,old)
    t=pd.DataFrame(records)
    t.to_csv(OUT/"assignment_by.csv",index=False)
    h=t.drop(columns="product").groupby(["k","mode"]).agg({k:"max" if k in ("d95","center_err") else "sum"
        for k in t if k not in ("product","k","mode")})
    for k in ("distance","energy","representative","earth"):
        h[k]=h[k]/h.packs
    for k in ("mse","centered","base","association"):
        h[k]=h[k]/h.rows
    h.to_csv(OUT/"assignment.csv")
    pd.DataFrame(cases).drop_duplicates().to_csv(OUT/"example.csv",index=False)
    save("summary.json",dict(inputs=parents(),rows=int(h.rows.sum()/2),packs=int(h.packs.sum()/2),same=int(h.self.sum())))


if __name__=="__main__":
    main()
