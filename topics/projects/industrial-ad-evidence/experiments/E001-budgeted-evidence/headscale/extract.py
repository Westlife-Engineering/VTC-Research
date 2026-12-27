"""D73a. Replay each D26 edit through the frozen first eight pipelines."""
import csv
import sys
import numpy as np
import torch
from common import OUT, expired, parent_file, save
from fastpixels import device_rgb, prepare
from reexpand.stage import Route, programs, build
from reexpand.folds import observe
from roles.data import load_rgb
from scorecard import read, parents
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.generate import generate
from subpatch.online import grid
from susceptibility.design import population

PATHS = {"N672":Route(672,11), "N784":Route(784,11), "M392":Route(784,11,3,11,392,"mean"),
         "D672":Route(672,12)}
MAIN = tuple(PATHS)[:3]
KEYS=("s","ix","near","third")


def source(k, main, native):
    return (native,"f0."+PATHS[k].name+".") if k=="N672" else (main, PATHS[k].name+".")


@torch.inference_mode()
def main():
    fit, full, native, asset, old=parents()[:5]
    p=sys.argv[1]
    probe="probe" in sys.argv
    assert read(fit)["index"][p]==old and read(full)["fit"]==read(native)["fit"]==fit
    assert read(full)["asset"]==read(native)["assets"]==asset
    refs,stats,bases=population(p)
    prior=read(old)
    assert [b["id"] for b in bases]==prior["bases"]
    assert [b["rgb_sha256"] for b in bases]==prior["inputs"]
    assert [b["id"] for b in refs]==prior["refs"]==read(full,p+".json")["refs"]
    assert read(native,p+".json")["members"][:8]==prior["refs"]
    assert prior["ids"][:16]==[r["id"] for r in stats]
    meta=list(csv.DictReader(parent_file(old,"metadata.csv").open()))
    assert len(meta)==960
    with np.load(parent_file(old,"truth.npz")) as src:
        idx,truth=src["index"],src["raster"]
    prepare([672,784])
    models,taps=programs(Small(asset),tuple(PATHS.values()))
    banks=build(models,taps,[device_rgb(load_rgb(r)) for r in refs])
    lookup={s:grid(s) for s in (672,784)}
    readings={k:[] for k in PATHS}

    def run(im):
        rgb=device_rgb(im)
        for k,r in PATHS.items():
            z,third,_=upload(models[r],rgb)
            readings[k].append(observe(z,third,banks[r][0],lookup[r.side]))

    for row in stats:
        expired()
        run(load_rgb(row))
    checked=0
    for k in MAIN:
        job,prefix=source(k,full,native)
        with np.load(parent_file(job,p+".npz")) as f:
            for name,a in zip(KEYS,map(np.stack,zip(*readings[k])),strict=True):
                np.testing.assert_array_equal(a,f[prefix+name][:16])
                checked+=a.size
    print(p,"original B11 T16 values",checked,flush=True)
    count=0
    for b,row in enumerate(bases[:1] if probe else bases):
        im=load_rgb(row)
        for site in range(2 if probe else 20):
            expired()
            for variant,label,raster in generate(im,b,site):
                before=meta[count]
                assert all(str(v)==before[k] for k,v in label.items())
                assert before["id"]==row["id"] and int(before["index"])==count
                np.testing.assert_array_equal(raster,truth[idx[count]:idx[count+1]])
                run(variant)
                count+=1
        print(p,b,count,flush=True)
    result={}
    for k,stored in readings.items():
        for name,x in zip(KEYS,map(np.stack,zip(*stored)),strict=True):
            assert len(x)==16+count and np.isfinite(x).all()
            result[k+"."+name]=x
        np.testing.assert_array_equal(result[k+".s"],result[k+".near"][:,:,4].astype(float).mean(1))
    np.savez_compressed(OUT/"observations.npz",**result)
    save("summary.json",dict(inputs=parents(),fit=fit,old=old,full=full,native=native,asset=asset,
         product=p,probe=probe,edits=count,checked=checked,bases=prior["bases"],refs=prior["refs"],
         peak_mib=torch.cuda.max_memory_allocated()/2**20,paths={k:r.name for k,r in PATHS.items()}))


if __name__=="__main__":
    main()
