"""DINO38a. Replay V05 and gather high and aligned peaks using V12b conventions."""
import sys
import torch
import torch.nn.functional as F
import numpy as np
from common import OUT,expired,parent_file,save,sha
from crossdata.records import CATS,LOCK,V03,samples
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small,digest
from smalltower.grid import Memory,SUPPORT
from phasegrid.score import split
from peakspace.peaks import select
from smalltower.peaks import raster


@torch.inference_mode()
def main(side):
    source,asset,prior,*jobs = parents()[:7]
    assert side in (672,896) and source==V03
    low={672:336,896:392}[side]
    index = read(prior)["index"]
    assert set(jobs)==set(index.values()) and set(index)==set(CATS)
    tower = Small(asset)
    n = side//14
    lookup = raster(torch.arange(n*n,device="cuda"),n)
    result = []
    for p in CATS:
        refs,rows = samples(p)
        job = index[p]
        info = read(job)
        assert info["manifest_sha256"]==LOCK and info["asset"]==asset
        assert info["ids"]==[r["id"] for r in rows] and info["refs"]==[r["id"] for r in refs]
        bank = Memory([tower.features(load_rgb(r),side,(12,))[12] for r in refs],side)
        assert info["keys"][str(side)]==digest(bank.keys)
        dist = np.load(parent_file(job,f"{side}.npy"),allow_pickle=False)
        with np.load(parent_file(prior,f"{p}.{low}.npz")) as z:
            first = np.concatenate([z["high"],z["shape50"]],axis=1)
        taps,raw = [],[]
        for i,r in enumerate(rows):
            expired()
            rgb = load_rgb(r)
            y = tower.features(rgb,side,(3,12))
            value = bank(y[12]).cpu().numpy()
            assert np.array_equal(value,dist[i])
            ix = torch.tensor(first[i],device="cuda",dtype=torch.long)
            vector = F.normalize(y[3].float().view(-1,384),dim=-1)
            q = vector.index_select(0,lookup.index_select(0,ix))
            if i in (0,16):
                px = tower.pixels(rgb,side)
                a = tower.network(pixel_values=px,output_hidden_states=True)
                norm = tower.network.layernorm(a.hidden_states[3])[:,1:]
                gt = F.normalize(norm[0].float(),dim=-1).index_select(0,ix)
                assert torch.equal(gt,q) and torch.equal(tower.tap(a.hidden_states[12],side),y[12])
            taps.append(q.half().cpu().numpy())
            raw.append(value[SUPPORT.index("global")])
        ref = select(split(np.stack(raw),side),n,"far32")
        assert np.array_equal(ref.positions,first[:,:2])
        values = np.stack(taps)
        assert values.shape==(len(rows),4,384) and np.isfinite(values).all()
        np.savez_compressed(OUT/f"{p}.npz",values=values,sites=first)
        save(p+".json",dict(ids=info["ids"],features=sha(values.tobytes()),source=job))
        result.append(dict(product=p,high=side,n=len(rows),sites=first.size,patch_changes=0,peak_changes=0))
    table(f"D38-taps-{side}.csv",result)
    save("summary.json",dict(source=source,asset=asset,keys=["high","shape50"],prior=prior,side=side,manifest=LOCK,index=index,
         dtype="float16",peak_changes=0,patch_changes=0,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main(int(sys.argv[1]))
