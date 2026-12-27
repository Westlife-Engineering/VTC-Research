"""V09. Paired normal-only diagnostic on fixed V05 scores and bank.
The held-out normal scene is never used to derive an other-scene field.
The self-LUT uses both images of the pair and has no deployment meaning.
"""
from collections import defaultdict
import csv

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from common import expired, parent_file, save
from crossdata.records import CATS, LOCK, samples
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small, digest
from smalltower.grid import Memory
from vfive.residual import load, SIDE, peaks


def functions(model,ref):
    bank = Memory([model.features(load_rgb(r),SIDE,(12,))[12] for r in ref],SIDE)
    def score(a):
        px = model.normalize(a)
        x = model.forward(px,SIDE,(12,))[12]
        d = bank(x)[-1].cpu().numpy()
        return d
    return score,digest(bank.keys)


def hist(q,r):
    # Count/sum tables are additive and retain exactness on the uint8 grid.
    return np.asarray([[np.bincount(a.flatten(),minlength=256),
                        np.bincount(a.flatten(),weights=b.flatten(),minlength=256)]
                      for a,b in zip(q.transpose(2,0,1),r.transpose(2,0,1),strict=True)])


def apply_lut(q,bins):
    n,b = bins[:,0],bins[:,1]
    m = np.where(n>0,b/np.maximum(n,1),np.arange(256))
    return torch.from_numpy(m).cuda()[torch.arange(3,device="cuda"),q.long()]


def median(z):
    a = z.median(0).values
    return a if len(z)%2 else .5*(a-(-z).median(0).values)


def variants(q,orig,field,other,row,donors):
    assert q.shape==orig.shape==(SIDE,SIDE,3)
    low = F.avg_pool2d(field.permute(2,0,1).unsqueeze(0),28,28)
    low = F.interpolate(low,(SIDE,SIDE),mode="bilinear",align_corners=False)[0].permute(1,2,0)
    wrong = field.roll((SIDE//2,SIDE//2),(0,1))
    yield "base",q
    yield "regular",orig
    yield "same",q-field
    yield "offset",q-wrong
    yield "reverse",q+field
    yield "other",q-other
    yield "low",q-low
    yield "high",q-(field-low)
    yield "lut_self",apply_lut(q,row)
    yield "lut_others",apply_lut(q,donors)
    yield "inject",orig+field
    yield "inject_offset",orig+wrong


def produce(source,model,events,records):
    cfg = read(source)
    p = cfg["product"]
    ref,rows = samples(p)
    assert cfg["manifest"]==LOCK and cfg["asset"]==read(events["first"])["asset"]
    prev = read(cfg["source"])
    assert cfg["ids"]==[r["id"] for r in rows] and cfg["refs"]==[r["id"] for r in ref]
    assert cfg["ids"]==prev["ids"] and prev["refs"]==cfg["refs"]
    raw = np.load(parent_file(cfg["source"],"672.npy"),allow_pickle=False,mmap_mode="r")
    old = lambda i:raw[i,prev["support"].index("global")]
    def pair_score(d):
        hi = d.max(-1).astype(float)
        loc = peaks(hi)
        return float(hi[loc].mean()),loc.tolist()
    cut = max(pair_score(old(i))[0] for i in range(16))
    score,h = functions(model,ref)
    assert h==prev["keys"]["672"]
    scenes = defaultdict(dict)
    for i,r in enumerate(rows):
        if r["role"]=="dev" and not r["label"]:
            scenes[r["group"]][r["source_lighting"]] = i
    gs = list(scenes)
    lights = sorted(set(scenes[gs[0]])-{"regular"})
    sibling = {}
    for category in (True,False):
        order = [k for k in lights if k.startswith("shift")==category]
        assert len(order)>=2
        sibling.update(zip(order,order[1:]+order[:1],strict=True))

    def acquire(l):
        ims = [load(rows[scenes[g][l]]) for g in gs]
        return ims,torch.from_numpy(np.stack(ims)).cuda().float()
    orig,orig_gpu = acquire("regular")
    photos,hists = {},{}
    for light in lights:
        expired()
        items,photos[light] = acquire(light)
        hists[light] = np.stack([hist(x,y) for x,y in zip(items,orig,strict=True)])
    for i,g in enumerate(gs):
        donors = [j for j in range(len(gs)) if j!=i]
        assert len(donors)>=3 and i not in donors
        delta = {l:median(photos[l][donors]-orig_gpu[donors]) for l in lights}
        original = old(scenes[g]["regular"])
        z0,loc0 = pair_score(original)
        for light in lights:
            expired()
            ci = scenes[g][light]
            changed = old(ci)
            z,loc = pair_score(changed)
            detail = events[g,light]
            assert float(detail["cut"])==cut and float(detail["delta"])==z-z0
            assert (z>cut)==bool(int(detail["fp"])) and z0<=cut
            seq = variants(photos[light][i],orig_gpu[i],delta[light],delta[sibling[light]],
                           hists[light][i],hists[light][donors].sum(0))
            for arm,x in seq:
                clipped = ((x<0)|(x>255)).float().mean().item()
                a = x.round().clamp(0,255).to(torch.uint8).contiguous()
                rms = float((a.float()-orig_gpu[i]).square().mean().sqrt())
                d = score(a)
                if arm in ("base","regular"):
                    assert np.array_equal(d,changed if arm=="base" else original)
                y,picks = pair_score(d)
                hit = y>cut
                records.append(dict(product=p,group=g,light=light,arm=arm,kind=detail["kind"],
                    other=sibling[light],ndonor=len(donors),fp=int(hit),was=int(z>cut),
                    keep=int(hit and z>cut),new=int(hit and z<=cut),removed=int(not hit and z>cut),
                    cut=cut,z=y,base=z,z0=z0,delta=y-z0,mad=abs(y-z0),change=y-z,ppm=1.e6*clipped,
                    rms=rms,peak_overlap=len(set(picks)&set(loc))*.5,
                    reg_overlap=len(set(picks)&set(loc0))*.5,first=picks[0],second=picks[1]))
    print(p,len(gs),len(lights),len(records),flush=True)


@torch.inference_mode()
def main():
    v8,*sources = parents()[:5]
    checks = read(v8)
    assert checks["runs"]==sources and checks["manifest"]==LOCK
    assert {read(r)["product"] for r in sources}==set(CATS)
    detail = {(r["group"],r["light"]):r for r in csv.DictReader(parent_file(v8,"details.csv").open())}
    assert len(detail)==140
    detail["first"] = sources[0]
    model = Small(read(sources[0])["asset"])
    records = []
    for source in sources:
        produce(source,model,detail,records)
    assert len(records)==12*140
    table("events.csv",records)
    save("summary.json",dict(source=v8,runs=sources,manifest=LOCK,assets=read(sources[0])["asset"],
         scenarios=27,paired=140,records=len(records),check="V05 exact patch regression on base and regular",
         scope="Normal event intervention only, leave one scene out for all transferred fields. No deployment claim."))


if __name__=="__main__":
    main()
