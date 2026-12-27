"""DINO39b. Re-encode frozen synthetic edits with a second scale. No real outcomes."""
import csv
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import expired, parent_file, save, sha, OUT
from scorecard import read, parents
from roles.data import load_rgb
from fastpixels import prepare, device_rgb
from susceptibility.design import population
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import PeakBank, raster
from smalltower.service import upload
from subpatch.generate import generate
from subpatch.online import neighborhoods


def norm(x):
    return F.normalize(x.float().view(-1, 384), dim=-1)


class Read:
    def __init__(self, asset, refs):
        prepare((280, 784))
        model = Small(asset)
        self.low = Several(model, 280, (3, 12))
        self.high = Several(model, 784, (3, 11, 12))
        z = [tuple(t.clone() for t in upload(self.high, device_rgb(load_rgb(r)))) for r in refs]
        self.banks = {k: PeakBank(torch.stack(vals), 784, tile=0) for k, vals in
                      zip((11, 12), list(zip(*z, strict=True))[1:], strict=True)}
        self.raster = {n: raster(torch.arange(n*n, device="cuda"), n) for n in (20, 56)}
        self.local = torch.as_tensor(neighborhoods(56), device="cuda")
        self.low_ix = neighborhoods(20)

    def read(self, im, pair=None):
        rgb = device_rgb(im)
        out = {}
        if pair is not None:
            p = np.r_[pair, self.low_ix[pair[0]]]
            f = upload(self.low, rgb)[0]
            q = torch.as_tensor(p, device="cuda")
            out["local"] = norm(f)[self.raster[20][q]].half()
        feats = upload(self.high, rgb)
        vec = norm(feats[0])
        for k, x in zip((11, 12), feats[1:], strict=True):
            bank = self.banks[k]
            d = bank.whole(norm(x))
            s, _, peak = bank.choose(d, "far32")
            tag = str(k) + "_"
            out[tag + "sites"] = peak
            out[tag + "values"] = vec[self.raster[56][peak]].half()
            out[tag + "heat"] = raster(d, 56)[self.local[peak]]
            out[tag + "score"] = s
        return {k: d.cpu().numpy() for k, d in out.items()}


@torch.inference_mode()
def main():
    p = sys.argv[1]
    asset, original, dense, score = parents()[:4]
    cfg = read(original)
    refs, stats, bases = population(p)
    assert cfg["product"] == p and cfg["bases"] == [r["id"] for r in bases]
    assert cfg["refs"] == [r["id"] for r in refs] and cfg["ids"][:16] == [r["id"] for r in stats]
    assert not set(cfg["ids"]).intersection(cfg["bases"])
    with np.load(parent_file(original, "edited.npz")) as f:
        sites = f["sites"][:, :2]
        source = f["values"][:, :2, 0]
    meta = list(csv.DictReader(parent_file(original, "metadata.csv").open()))
    tower = Read(asset, refs)
    base_score = [tower.read(load_rgb(r)) for r in stats]
    with np.load(parent_file(dense, p + ".npz")) as f:
        for k in (11, 12):
            name = f"784.far32.{k}"
            ix = np.stack([z[f"{k}_sites"] for z in base_score])
            raw = np.array([z[f"{k}_score"] for z in base_score])
            np.testing.assert_array_equal(ix, f[name + ".ix"][:16])
            np.testing.assert_allclose(raw, f[name + ".raw"][:16], atol=3.e-6, rtol=0)
    values = []
    for i, r in enumerate(bases):
        im = load_rgb(r)
        for j in range(20):
            for image, info, _ in generate(im, i, j):
                expired()
                q = len(values)
                assert meta[q]["id"] == r["id"] and meta[q]["digest"] == info["digest"]
                d = tower.read(image, sites[q])
                np.testing.assert_array_equal(d["local"][:2], source[q])
                values.append(d)
        print(p, i, len(values), flush=True)
    assert len(values) == 960
    arrays = {k: np.stack([r[k] for r in values]) for k in values[0]}
    np.savez_compressed(OUT / "extra.npz", **arrays)
    save("summary.json", dict(product=p, original=original, dense=dense, checked=len(values), nfit=len(stats),
        peak=torch.cuda.max_memory_allocated(), hashes={k:sha(v.tobytes()) for k,v in arrays.items()}))


if __name__ == "__main__":
    main()
