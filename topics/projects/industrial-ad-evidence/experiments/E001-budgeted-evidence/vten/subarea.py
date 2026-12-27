"""V11b. Exact native/square area for the locked micro subset at subpatch resolution."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import OUT,expired,parent_file,save
from crossdata.records import CATS,V03,LOCK,samples
from scorecard import parents,read,table
from vten.geometry import GEOMS,BUDGETS,Frame
from vten.maskaudit import masks


def evaluate(p):
    src,pay,manifest = parents()[:3]
    info,ref = read(src),read(pay)
    assert manifest==V03 and info["manifest"]==ref["manifest"]==LOCK and info["source"]==ref["source"]
    _,rows = samples(p)
    dev = rows[16:]
    assert [r["id"] for r in dev]==read(pay,p+".json")["ids"]
    idx = np.array([j for j,r in enumerate(dev) if r["label"] and r["tiny"]])
    (h,w), = {(r["height"],r["width"]) for r in dev}
    coords = [np.divmod(masks(dev[j]),w) for j in idx]
    keys,scales = info["keys"],info["scales"]
    with np.load(parent_file(pay,p+".npz")) as raw:
        zero = raw["cover"][:,:,:,ref["outputs"].index("first")][:,:,idx]
        assert np.array_equal(raw["pixels"][idx],[len(y) for y,x in coords])
    result = np.zeros((len(GEOMS),len(scales),len(idx),len(keys),len(BUDGETS)),dtype=np.int32)
    for s,(low,high) in enumerate(scales):
        n = low//14*info["sub"]
        with np.load(parent_file(src,f"{p}.{low}.npz")) as data:
            peaks = np.stack([data[k][16:][idx] for k in keys],axis=1)
        for g,how in enumerate(GEOMS):
            frame = Frame(h,w,how)
            bound = (2*n*h*frame.sy)**2+(2*n*w*frame.sx)**2
            assert bound<2**63
            for i,(y,x) in enumerate(coords):
                expired()
                for k,j in enumerate(peaks[i]):
                    result[g,s,i,k] = frame.covered(n,j,y,x)
            frame.clear()
    assert np.array_equal(result[:,:,:,keys.index("zero")],zero)
    assert np.all(np.diff(result,axis=-1)>=0)
    np.savez_compressed(OUT/f"{p}.npz",cover=result,idx=idx)
    return dict(product=p,micro=len(idx),matches=zero.size,checks=result.size)


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        stats = list(pool.map(evaluate,CATS))
    table("regression.csv",stats)
    src,pay = parents()[:2]
    info = read(src)
    save("summary.json",dict(centers=src,source=info["source"],original=pay,
         manifest=LOCK,checks=stats,keys=info["keys"],scales=info["scales"],budget=BUDGETS,geometry=GEOMS))


if __name__=="__main__":
    main()
