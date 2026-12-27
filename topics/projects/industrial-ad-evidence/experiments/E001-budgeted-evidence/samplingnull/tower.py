"""ALIAS2. DINOv2-S global bank on clean and low-resolution-identical edits.

Store all high-resolution patch distances. Evaluate clean 280 once and
verify equality to the original DINO3a maps. No edit mask or outcome is
used to select positions, layers, or magnification.
"""
import csv
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT, expired, parent_file, product_rows, save, sha
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small, digest
from smalltower.grid import Memory,TAPS
from smalltower.score import load
from samplingnull.geometry import MODES, edit, resize, SIDE
from samplingnull.verify_rgb import DESIGN, HIGH
from samplingnull.signed import MODES3, PLANS, signed_images

VIEWS = ("resize","crop")
TAP = (9,12)
EDGE = (1024-HIGH)//2


def transform(rgb,kind):
    if kind == "crop":
        return rgb.crop((EDGE,EDGE,EDGE+HIGH,EDGE+HIGH))
    return resize(rgb, SIDE if kind=="low" else HIGH)


class Model:
    def __init__(self,net,refs,kind):
        self.kind = kind
        self.side = SIDE if kind=="low" else HIGH
        self.net = net
        features = [self.encode(im) for im in refs]
        self.bank = {j:Memory([r[j] for r in features],self.side) for j in TAP}

    def encode(self,im):
        rgb = transform(im,self.kind)
        return self.net.forward(self.net.normal(rgb),self.side,TAP)

    def __call__(self,im):
        x = self.encode(im)
        out = []
        for j in TAP:
            q = F.normalize(x[j].float().view(-1,384),dim=-1)
            d = 1.-(q@self.bank[j].keys.T).amax(1)
            out.append(d)
        return torch.stack(out).view(len(TAP),-1,4).cpu().numpy()


def control(curve,p,side,rows,refs,model):
    job = curve["index"][p][str(side)]
    cfg = read(job,"design.json")
    assert [r["id"] for r in refs]==cfg["refs"] and [r["id"] for r in rows]==cfg["ids"][:16]
    expected = read(job,"half."+str(side)+".json")["ref_keys"]
    assert all(digest(model.bank[j].keys)==expected[str(j)] for j in TAP)
    return load(job,"half",side)[:16,[TAPS.index(j) for j in TAP],cfg["support"].index("global")]


@torch.inference_mode()
def main():
    asset, version, geometry = parents()[:3]
    info = read(geometry)
    p = info["product"]
    curve = read(version)
    rows = product_rows(p,"trainfit",("trainfit",))["trainfit"]
    refs = product_rows(p,"extra",("extra",))["extra"]
    assert info["ids"]==[r["id"] for r in rows]
    assert len(set(r["id"] for r in rows+refs))==24 and not any(r["label"] for r in rows+refs)
    signed = "sites" in info
    design,modes = (PLANS,MODES3) if signed else (DESIGN,MODES)
    assert info["errors"]==0 and info["design"]==[list(a) for a in design]
    assert info["modes"]==list(modes)
    if signed:
        assert info["refs"]==[r["id"] for r in refs]
    whole = np.load(parent_file(geometry,"plans.npy"),allow_pickle=False)
    audit = {(int(r["base"]),int(r["problem"]),r["mode"]):r for r in
             csv.DictReader(parent_file(geometry,"cases.csv").open())}
    net = Small(asset)
    images = [load_rgb(r) for r in refs]
    views = {v:Model(net,images,v) for v in ("low",*VIEWS)}
    low = control(curve,p,SIDE,rows,refs,views["low"])
    high = control(curve,p,HIGH,rows,refs,views["resize"])
    records = []
    maps = []
    for i,row in enumerate(rows):
        expired()
        im = load_rgb(row)
        array = np.asarray(im)
        ll = views["low"](im)
        np.testing.assert_array_equal(ll,low[i])
        original = np.stack([views[v](im) for v in VIEWS])
        np.testing.assert_array_equal(original[0],high[i])
        series = [original]
        for k,(template,cap) in enumerate(design):
            patch = whole[i,k]
            sequence = (signed_images(array,patch,template) if signed else
                        zip(modes,edit(array,patch,template),strict=True))
            for mode,rgb in sequence:
                expired()
                r = audit[i,k,mode]
                assert r["id"]==row["id"] and r["plan"]==sha(patch.tobytes())
                assert r["image"]==sha(rgb.tobytes())
                assert r["high"]==sha(transform(rgb,"resize").tobytes())
                if i==0:
                    np.testing.assert_array_equal(views["low"](rgb),ll)
                d = np.stack([views[v](rgb) for v in VIEWS])
                if int(r["source_energy"])==0:
                    np.testing.assert_array_equal(d,original)
                series.append(d)
        out = np.stack(series)
        assert np.isfinite(out).all()
        maps.append(out)
        records.append(dict(product=p,base=i,id=row["id"],source=sha(out.tobytes()),
                            head=sha(ll.tobytes()),count=len(series)))
        print(p,i+1,len(series),flush=True)
    output = np.stack(maps)
    assert output.shape==(16,1+len(design)*len(modes),2,2,(HIGH//28)**2,4)
    np.save(OUT/"maps.npy",output)
    np.save(OUT/"low.npy",low)
    table("checks.csv",records)
    save("summary.json",dict(asset=asset,curve=version,geometry=geometry,product=p,tap=TAP,views=VIEWS,
        controls=16,control_variants=len(design)*len(modes),refs=[r["id"] for r in refs],bases=len(rows),
        design=design,modes=modes,signed=signed,
        shape=output.shape,precision="FP16 SDPA / FP32 global retrieval",peak_mib=torch.cuda.max_memory_allocated()/2**20,
        scope="Synthetic changes of normal trainfit only. Views resize and center crop each use their own 8 supports."))


if __name__=="__main__":
    main()
