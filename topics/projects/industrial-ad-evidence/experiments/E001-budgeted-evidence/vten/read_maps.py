"""V10a. Fixed alarm function and mask-blind coordinate reports on archived AD2 maps."""
import csv
import numpy as np
from common import OUT,expired,parent_file,save,sha
from crossdata.records import CATS,LOCK,V03,samples
from evidence.policy import standard
from mapfusion.pair import resize
from mapfusion.translate import shifts
from peakspace.peaks import select
from phasegrid.score import split
from scorecard import parents,read,table
from smalltower.pairs import gate

SCALES = ((336,672),(392,896))
WEIGHTS = {"shape25":.25,"shape50":.50}
REVIEW = "20261227T001826Z-gpu39-d22d6f45dab84b90afcdedb16a692d06"


def view(run,side,rows,readout):
    ids = [r["id"] for r in rows]
    assert read(run)["ids"]==ids
    data = np.load(parent_file(run,f"{side}.npy"),allow_pickle=False)
    checks = [r for r in csv.DictReader(parent_file(run,"checks.csv").open()) if int(r["side"])==side]
    assert [r["id"] for r in checks]==ids
    assert all(sha(x.tobytes())==r["sha"] for x,r in zip(data,checks,strict=True))
    raw = data[:,read(run)["support"].index("global")]
    raster = split(raw,side)
    peak = select(raster,side//14,readout)
    if readout=="g2":
        val = np.sort(raw.max(2),axis=1)[:,-2:].astype(float).mean(1)
        assert np.array_equal(val,peak.score)
    z = (raster.astype(float)-peak.score[:16].mean())/peak.score[:16].std()
    np.testing.assert_allclose(select(z,side//14,readout).score,standard(peak.score),atol=1.e-12,rtol=0)
    return z.reshape(len(z),side//14,side//14),standard(peak.score),peak.positions


def main():
    v03,review,prior,*sources = parents()[:7]
    assert v03==V03 and review==REVIEW
    assert read(review)["low"]==280 and read(review)["high"]==784
    assert set(sources)==set(read(prior)["parents"][1:])
    index = {read(r)["product"]:r for r in sources}
    assert set(index)==set(CATS)
    stats = []
    for p in CATS:
        ref,rows = samples(p)
        source = index[p]
        info = read(source)
        assert info["manifest_sha256"]==LOCK and info["refs"]==[r["id"] for r in ref] and info["layer"]==12
        for low,high in SCALES:
            expired()
            a,x,first = view(source,low,rows,"g2")
            b,y,last = view(source,high,rows,"far32")
            n = high//14
            q = resize(a,n,"near")
            z = np.clip((x+y)/2,x-1.5,x+1.5)
            t = z[:16].max()
            need = gate(x,t,"r15")
            assert np.array_equal(z>t,np.where(need,(x+y)/2,x)>t)
            positions = {"first":first,"high":last}
            for name,w in WEIGHTS.items():
                for tag,dy,dx in list(shifts(n))[:16]:
                    v = w*np.roll(q,(dy,dx),axis=(1,2))+(1-w)*b
                    loc = select(v.reshape(len(x),-1),n,"far32")
                    positions[name+("."+tag if tag!="same" else "")] = loc.positions
            assert len(positions)==34 and all(np.all(v[:,0]!=v[:,1]) for v in positions.values())
            key = f"{p}.{low}"
            np.savez_compressed(OUT/(key+".npz"),x=x,y=y,s=z,need=need,flag=z>t,**positions)
            h,w = {(r["height"],r["width"]) for r in rows[16:]}.pop()
            assert all((r["height"],r["width"])==(h,w) for r in rows[16:])
            stats.append(dict(product=p,low=low,high=high,height=h,width=w,n=len(rows)-16,
                         fit_cut=t,calls=int(need[16:].sum()),alert=int((z[16:]>t).sum())))
        save(p+".json",dict(ids=info["ids"],ref=info["refs"],source=source))
    table("inputs.csv",stats)
    save("summary.json",dict(index=index,manifest=LOCK,scales=SCALES,review=review,prior=prior,
         outputs=list(positions),arms=34,rule="mean.bound fixed alarm. First g2, later far32. Aligned and shifted reports."))


if __name__=="__main__":
    main()
