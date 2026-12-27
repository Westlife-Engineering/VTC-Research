"""DINO14a. Original development fit pool for the exact DINO4/9/11 reads."""
import numpy as np
import torch

from common import expired, parent_file, save, sha
from evidence.verify import groups
from peakspace.peaks import select
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small
from smalltower.grid import Memory
from stability.repeat import P, original
from vision.analyze import reduce

SOURCES = {280:(11,12),588:(11,12),784:(12,)}


@torch.inference_mode()
def main():
    probe,curve,origin,peaks = parents()
    cfg,prev = read(curve),read(origin)
    assert prev["curves"]==curve and prev["probe"]==probe
    model = Small(read(probe)["asset"])
    index,checks = {},[]
    for p in P:
        rows,h,g,ref = groups(p)
        fit = original(p)
        pool = rows+h+fit+ref
        for key in ("id","group","file_sha256","rgb_sha256"):
            assert len(set(r[key] for r in pool))==len(pool)
        source,old = prev["index"][p],read(curve,p+".json")
        ids = [r["id"] for r in rows+h]
        assert old["ids"]==ids==read(peaks,p+".json")["ids"]
        assert source["refs"]==[r["id"] for r in ref] and source["fit"]==[r["id"] for r in fit]
        assert source["source"]==fit[0]["official_pool"]
        scores = {"336.12":source["scores"]["336"]}
        with np.load(parent_file(peaks,p+".npz"),allow_pickle=False) as archive:
            known = archive["784.far32.score"][0]
        images = [load_rgb(r) for r in ref+[rows[0]]+fit]
        for side,taps in SOURCES.items():
            expired()
            meta = read(cfg["index"][p][str(side)],"design.json")
            assert meta["probe"]==probe and meta["refs"]==source["refs"] and meta["ids"]==ids
            def feature(im):
                return model.features(im,side,taps)
            reps = [feature(im) for im in images[:8]]
            banks = {j:Memory([e[j] for e in reps],side) for j in taps}
            out = {j:[] for j in taps}
            for i,img in enumerate(images[8:]):
                expired()
                f = feature(img)
                for j in taps:
                    a = banks[j](f[j],check=i==0)[2].cpu().numpy()
                    out[j].append(a)
                    checks.append(dict(product=p,id=([rows[0]]+fit)[i]["id"],side=side,layer=j,sha=sha(a.tobytes())))
            for j in taps:
                mat = np.stack(out[j])
                v = reduce(mat.max(-1),2)
                assert v[0]==old["scores"][f"{side}.half.b{j}.global.cell2"][0]
                scores[f"{side}.{j}"] = v[1:].tolist()
                if side==784:
                    n = side//14
                    raster = mat.reshape(-1,n//2,n//2,2,2).transpose(0,1,3,2,4).reshape(-1,n*n)
                    assert np.array_equal(select(raster,n,"g2").score,v)
                    far = select(raster,n,"far32").score
                    assert far[0]==known
                    scores["784.far"] = far[1:].tolist()
            del banks,reps
        index[p] = dict(fit=source["fit"],refs=source["refs"],source=source["source"],scores=scores)
        print(p,len(scores),flush=True)
    table("checks.csv",checks)
    save("summary.json",dict(index=index,probe=probe,curve=curve,origin=origin,peaks=peaks,
         recomputed_controls=36,reused="336.12",peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
