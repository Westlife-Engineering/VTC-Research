"""DINO17a. Nearest distances within the 8-reference bank, leave one image out."""
import numpy as np
import torch
from common import expired, OUT, save, sha
from contrast.score import P
from evidence.verify import groups
from peakspace.peaks import select
from phasegrid.score import split
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small, digest
from smalltower.grid import Memory

SIZES = (280,336,392,504,588,672,784,896)
LEVELS = (11,12)


def leaveout(bank):
    # Reuse the global gallery as in DINO3a, yet retain one distance
    # for each image to verify actual self-exclusion and inspect leverage.
    all_scores = []
    n = bank.n * 4
    for x in bank.ref:
        q = x.reshape(n,384)
        gram = q @ bank.keys.T
        sim = gram.view(n,n//4,8,4).amax((1,3))
        all_scores.append((1.-sim).T.contiguous())
    d = torch.stack(all_scores)
    self_error = float(d.diagonal(dim1=0,dim2=1).abs().max())
    assert self_error < 4.e-6
    example = torch.arange(8,device=d.device)
    d[example, example] = 3.
    reduced = d.amin(1)
    # Rebuild a bank without image i and recompute every query position
    # for the first and last reference. Guard against a layout error.
    error = 0.
    for i in (0,7):
        others = bank.ref[example!=i].reshape(-1,384)
        check = 1-(bank.ref[i].reshape(-1,384) @ others.T).amax(-1)
        error = max(error,float((reduced[i]-check).abs().max()))
    assert error < 4.e-6 and torch.isfinite(d).all()
    return d.cpu().numpy(), self_error, error


@torch.inference_mode()
def main():
    asset, curve = parents()[:2][:2]
    tower = Small(asset)
    info = read(curve)
    logs = []
    for p in P:
        refs = groups(p)[3]
        ids = [r["id"] for r in refs]
        assert len(set(ids))==8 and all(r["label"]==0 for r in refs)
        images = [load_rgb(r) for r in refs]
        scores = {}
        raw = {}
        for s in SIZES:
            expired()
            prior = info["index"][p][str(s)]
            cfg = read(prior,"design.json")
            assert ids == cfg["refs"] and read(cfg["probe"])["asset"]==asset
            keys = read(prior,"half."+str(s)+".json")["ref_keys"]
            f = [tower.features(im,s) for im in images]
            for j in LEVELS:
                k = str(s)+"."+str(j)
                bank = Memory([v[j] for v in f],s)
                assert digest(bank.keys)==keys[str(j)]
                d,self_error,err = leaveout(bank)
                raw[k] = d
                z = split(d.min(1).reshape(8,-1,4),s)
                for mode in ("g2","far32"):
                    peak = select(z,s//14,mode)
                    scores[k+"."+mode] = peak.score.tolist()
                logs.append(dict(product=p,side=s,depth=j,ref_keys=keys[str(j)],source=prior,
                             self_error=self_error,direct_error=err,sha=sha(d.tobytes())))
            del f
        np.savez_compressed(OUT/(p+".npz"),**raw)
        save(p+".json",dict(ids=ids,scores=scores))
        print(p,len(logs),flush=True)
    table("check.csv",logs)
    save("summary.json",dict(asset=asset,curve=curve,products=P,sizes=SIZES,depths=LEVELS,n=len(logs),
        maxerr=max(d["direct_error"] for d in logs),self_error=max(d["self_error"] for d in logs),
        layout="8 queries by 8 images by cell-major 14px patch, diagonal excluded with finite sentinel 3.",
        scope="Reference statistics only, leave-one-out uses seven keys per spatial position. No cal.",
        peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
