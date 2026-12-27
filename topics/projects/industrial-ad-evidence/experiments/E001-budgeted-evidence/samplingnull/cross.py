"""ALIAS4. Exchange residual fields on the same scene; no second input query."""
import csv
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT, expired, parent_file, product_rows, save, sha
from roles.data import load_rgb
from scorecard import parents, read, table
from samplingnull.signed import PLANS, MODES3, signed_images
from samplingnull.tower import TAP, HIGH
from samplingnull.intervention import EDITS, DOMAINS, TESTS, changes, render
from smalltower.encoder import Small
from smalltower.grid import Memory

SITES = tuple(j for j,(_,cap) in enumerate(PLANS) if cap==48)


def encode(net,a):
    a = torch.from_numpy(np.array(a,copy=True)).to("cuda")
    return net.forward(net.normalize(a),HIGH,TAP)


def features(net,bank,bg,a):
    x = encode(net,a)
    ds = []
    for j in TAP:
        q = F.normalize(x[j].float().view(-1,384),dim=-1)
        ds.append(1-(q@bank[bg,j].keys.T).amax(1))
    return torch.stack(ds).view(len(TAP),-1,4).cpu().numpy()


@torch.inference_mode()
def main():
    original,check = parents()[:2]
    meta = read(original)
    p = meta["product"]
    cfg = read(meta["geometry"])
    assert read(check)["index"][p]==original and meta["signed"] and cfg["errors"]==0
    assert meta["tap"]==list(TAP) and meta["modes"]==list(MODES3)
    masks = np.load(parent_file(meta["geometry"],"plans.npy"),allow_pickle=False)
    audit = {(int(r["base"]),int(r["problem"]),r["mode"]):r for r in
             csv.DictReader(parent_file(meta["geometry"],"cases.csv").open())}
    target = np.load(parent_file(original,"maps.npy"),allow_pickle=False)
    rows = product_rows(p,"trainfit",("trainfit",))["trainfit"]
    refs = product_rows(p,"extra",("extra",))["extra"]
    assert cfg["ids"]==[r["id"] for r in rows] and cfg["refs"]==[r["id"] for r in refs]
    net = Small(meta["asset"])
    references = [render(load_rgb(row)) for row in refs]
    bank = {}
    for bg in DOMAINS:
        ref = [encode(net,item[bg]) for item in references]
        for j in TAP:
            bank[bg,j] = Memory([v[j] for v in ref],HIGH)
    clean = []
    logs = []
    buffer = np.lib.format.open_memmap(OUT/"changes.npy",mode="w+",dtype=np.float32,
                         shape=(16,len(SITES),2,len(TESTS),2,len(TAP),(HIGH//28)**2,4))
    compared = checks = 0
    for i,row in enumerate(rows):
        expired()
        source = load_rgb(row)
        base = render(source)
        image = np.asarray(source)
        clean.append(np.stack([features(net,bank,bg,base[bg]) for bg in DOMAINS]))
        np.testing.assert_array_equal(clean[-1][:2],target[i,0])
        compared+=2
        for r,k in enumerate(SITES):
            patch = masks[i,k]
            site,cap = PLANS[k]
            variants = {}
            for name,rgb in signed_images(image,patch,site):
                if name[:-1] not in EDITS:
                    continue
                rec = audit[i,k,name]
                assert rec["image"]==sha(rgb.tobytes()) and rec["plan"]==sha(patch.tobytes())
                obs = render(rgb)
                assert rec["high"]==sha(obs["scale"].tobytes())
                variants[name] = obs
            for pol,s in enumerate(("+","-")):
                labels = [name+s for name in EDITS]
                inputs = [variants[name] for name in labels]
                for t,(bg,res,method,out,e,clipped) in enumerate(changes(base,inputs)):
                    expired()
                    assert TESTS[t]==(bg,res,method)
                    if method=="common":
                        assert e[0]==e[1]
                    if method=="l2":
                        assert abs(e[0]-e[1])<=255
                    dist = np.stack([features(net,bank,bg,a) for a in out])
                    assert np.isfinite(dist).all()
                    buffer[i,r,pol,t] = dist
                    if bg==res and method=="native" and bg!="blur":
                        j = DOMAINS.index(bg)
                        for z,name in zip(dist,labels,strict=True):
                            prev = 1+k*len(MODES3)+MODES3.index(name)
                            np.testing.assert_array_equal(z,target[i,prev,j])
                            compared+=1
                    logs.append(dict(id=row["id"],base=i,problem=k,site=site,polarity=s,arm=t,bg=bg,
                        residual=res,method=method,e_line=e[0],e_ctrl=e[1],clip_line=clipped[0],clip_ctrl=clipped[1],
                        rgb=sha(out.tobytes()),distance=sha(dist.tobytes())))
                    checks+=2
        buffer.flush()
        print(p,i+1,checks,compared,flush=True)
    np.save(OUT/"clean.npy",np.stack(clean))
    table("checks.csv",logs)
    assert compared==16*(2+len(SITES)*2*2*2)
    save("summary.json",dict(product=p,source=original,check=check,asset=meta["asset"],
        ids=cfg["ids"],refs=cfg["refs"],geometry=meta["geometry"],arms=TESTS,domains=DOMAINS,edits=EDITS,
        tap=TAP,sites=SITES,shape=buffer.shape,processed=checks,exact=compared,
        scope="Observed high-resolution interventions at cap 48. Matched 784 input only, no score recalibration.",
        peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
