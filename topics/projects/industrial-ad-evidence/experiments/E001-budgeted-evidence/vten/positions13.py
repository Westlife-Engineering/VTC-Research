"""V13b: same winning positions; add local RGB and distance terms to the fixed readout."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from common import OUT,expired,parent_file,save,sha
from crossdata.records import CATS,LOCK,V03,samples
from mapfusion.subpixel import SUB,move
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from subpatch.features import quantize
from vten.read_maps import view
from vten.source13 import METHODS,stack


def evaluate(product):
    weights,baseline,prior,manifest,*parts = parents()[:10]
    index = read(prior)["index"]
    cfg = read(weights)
    assert manifest==V03 and list(METHODS)==cfg["methods"]
    assert set(index.values())==set(parts[2:]) and read(baseline)["source"]==prior
    _,rows = samples(product)
    scales = read(prior)["scales"]
    with np.load(parent_file(weights,"readout.npz")) as src:
        w,b = src["weight"],src["bias"]
        assert all(sha(src[k].tobytes())==v for k,v in cfg["hashes"].items())
    cache,anchors = {},{}
    for (side,_),job in zip(scales,parts[:2],strict=True):
        assert read(job)["side"]==side and read(job)["manifest"]==LOCK
        z,x,sites = view(index[product],side,rows,"g2")
        with np.load(parent_file(prior,f"{product}.{side}.npz")) as raw:
            assert np.array_equal(sites,raw["first"]) and np.array_equal(x,raw["x"])
        record = read(job,product+".json")
        assert record["ids"]==[r["id"] for r in rows]
        with np.load(parent_file(job,product+".npz")) as raw:
            values = raw["values"]
            assert np.array_equal(sites,raw["sites"]) and sha(values.tobytes())==record["features"]
        anchors[side] = z,sites,values
        cache[side] = []
    for i,r in enumerate(rows):
        expired()
        im = load_rgb(r)
        for side,_ in scales:
            n = side//14
            rgb = np.asarray(Small.resize(None,im,side))
            assert rgb.shape==(side,side,3) and rgb.dtype==np.uint8
            y,x = np.divmod(anchors[side][1][i],n)
            patches = rgb.reshape(n,14,n,14,3).transpose(0,2,1,3,4)
            crop = patches[y,x]
            assert np.array_equal(crop,patches.reshape(n*n,14,14,3)[anchors[side][1][i]])
            cache[side].append(crop)
    stats = []
    for side,_ in scales:
        n = side//14
        z,ix,features = anchors[side]
        joined,med = stack(features,np.stack(cache[side]),z,ix,n)
        prediction = np.stack([np.stack([joined@w[h,j]+b[h,j] for j in (0,1)]) for h in range(6)])
        mean = prediction.mean(0).reshape(2,-1,2,2)
        assert np.isfinite(mean).all()
        u,v = quantize(mean)
        with np.load(parent_file(baseline,f"{product}.{side}.npz")) as old:
            assert np.array_equal(move(ix,n,quantize(med.reshape(-1,2,2))),old["median"])
            coords = dict(zero=old["zero"],median=old["median"],values3=old["linear"],
                         linear=move(ix,n,u),away=move(ix,n,-u),scramble=move(ix,n,v))
        np.savez_compressed(OUT/f"{product}.{side}.npz",**coords,mean=mean,joined=joined)
        for tag,d in zip(METHODS,mean[:,16:],strict=True):
            a = quantize(d)
            stats.append(dict(product=product,side=side,method=tag,peaks=a.size//2,
                   unchanged=(np.abs(a).sum(2)==0).sum(),edge=(np.abs(d)>=.5).any(2).sum(),
                   mean_patch=np.linalg.norm(a/SUB,axis=2).mean(),median_diff=0))
    return stats,list(coords)


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(evaluate,CATS))
    weights,baseline,prior = parents()[:3]
    assert all(k==records[0][1] for _,k in records)
    table("V13-motion.csv",[d for stats,_ in records for d in stats])
    save("summary.json",dict(source=prior,controls=baseline,weights=weights,manifest=LOCK,
          scales=read(prior)["scales"],sub=SUB,keys=records[0][1],
          rule="linear=joined.near. scramble=joined.all_shuffled. values3=V12. Six-head continuous average."))


if __name__=="__main__":
    main()
