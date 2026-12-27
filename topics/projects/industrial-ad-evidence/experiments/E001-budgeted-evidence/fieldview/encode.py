"""FOV1a. A common central grid across content, position, context and support.

The center of 1008 and the 784 crop are identical at source and after
normalization. Position-only uses the 784 convolution with the central
positional embeddings of 1008. Full context uses 1008 features, then
retains the exact same central sites. Store global and restricted banks.
"""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,parent_file,save,sha
from evidence.verify import groups
from roles.data import load_rgb
from samplingnull.tower import TAP,HIGH,EDGE
from samplingnull.geometry import resize
from scorecard import parents,read,table
from smalltower.encoder import Small,digest

WIDE = 1008
BORDER = (1024-WIDE)//2
SHIFT = (WIDE-HIGH)//28
INPUTS = ("native","filtered")
UNITS = ("crop","position","wide")


def interior(emb):
    assert emb.shape[-2:]==(1+(WIDE//14)**2,384)
    x = emb[:,1:].view(1,WIDE//14,WIDE//14,384)
    return torch.cat([emb[:,:1],x[:,SHIFT:-SHIFT,SHIFT:-SHIFT].reshape(1,-1,384)],1)


def read_tower(net,state,side):
    features = {}
    for j,layer in enumerate(net.network.encoder.layer,1):
        state = layer(state)[0]
        if j in TAP:
            features[j] = net.tap(state,side)
        if j==max(TAP):
            break
    return features


def inputs(im):
    # The filtered variant follows the exact ALIAS4 model input.
    low = resize(im,HIGH)
    return [im,resize(low,1024)]


def encode(net,im,case,errors):
    rgb = im.crop((BORDER,BORDER,1024-BORDER,1024-BORDER))
    wide = net.normalize(torch.from_numpy(np.array(rgb,copy=True)).to("cuda"))
    k = EDGE-BORDER
    crop = wide[:,:,k:-k,k:-k].contiguous()
    assert crop.shape[-2:]==(HIGH,HIGH)
    E = net.network.embeddings
    a = E(crop)
    b = E(wide)
    c = E.patch_embeddings(crop)
    w = E.patch_embeddings(wide)
    seed = torch.cat((E.cls_token,c),1)
    other = interior(torch.cat((E.cls_token,w),1))
    assert torch.equal(seed+E.interpolate_pos_encoding(a,HIGH,HIGH),a)
    pe = interior(E.interpolate_pos_encoding(b,WIDE,WIDE))
    changed = seed+pe
    assert torch.equal(other+pe,interior(b))
    errors.append(dict(case=case,patch_max=float((seed-other).abs().max()),
                  patch_count=int((seed!=other).sum()),embedding_max=float((changed-interior(b)).abs().max()),
                  same=float(F.cosine_similarity(seed.float(),other.float(),dim=-1).mean())))
    return dict(crop=read_tower(net,a,HIGH),position=read_tower(net,changed,HIGH),
                wide=read_tower(net,b,WIDE))


def as_keys(features):
    # Use the exact reference order of DINO3a (cell, image, subpatch).
    return F.normalize(torch.stack(features).float(),dim=-1).permute(1,0,2,3).reshape(-1,384).contiguous()


def prepare(net,refs,case,errors):
    z = [encode(net,im[case],case,errors) for im in refs]
    return {(kind,j):as_keys([r[kind][j] for r in z]) for kind in UNITS for j in TAP}


def query(z,key,kind):
    q = F.normalize(z.float().view(-1,384),dim=-1)
    similarity = q@key.T
    if kind!="wide":
        return (1.-similarity.amax(1)).reshape(-1,4)
    n = WIDE//28
    k = SHIFT//2
    x = similarity.view(len(q),n,n,32).amax(-1)
    inner = x[:,k:-k,k:-k].amax((1,2))
    full = x.amax((1,2))
    assert torch.all(inner<=full)
    return (1.-torch.stack([inner,full])).reshape(2,-1,4)


def check_bank(curve,p):
    # The resized view for this control is the original (not cropped)
    # 784 and will be supplied to the scorer by DINO3a.
    src = curve["index"][p][str(HIGH)]
    original = read(src,"design.json")
    return original["ids"],original["refs"]


@torch.inference_mode()
def main():
    asset,curves,alias4 = parents()[:3]
    cfg = read(alias4)
    p = cfg["product"]
    rows,h,g,refs = groups(p)
    ids = [r["id"] for r in rows+h]
    assert [r["id"] for r in refs]==cfg["refs"] and ids[:16]==cfg["ids"]
    assert cfg["asset"]==asset
    assert check_bank(read(curves),p)==(ids,cfg["refs"])
    previous = np.load(parent_file(alias4,"clean.npy"),allow_pickle=False)
    errors = []
    net = Small(asset)
    ref = [inputs(load_rgb(r)) for r in refs]
    bank = [prepare(net,ref,i,errors) for i in range(2)]
    checks = []
    maps = {k:[] for k in UNITS}
    for i,item in enumerate(rows+h):
        expired()
        views = inputs(load_rgb(item))
        states = [encode(net,image,j,errors) for j,image in enumerate(views)]
        for mode in UNITS:
            z = torch.stack([torch.stack([query(features[mode][t],memory[mode,t],mode) for t in TAP])
                            for features,memory in zip(states,bank,strict=True)])
            a = z.cpu().numpy()
            if mode=="crop" and i<16:
                np.testing.assert_array_equal(a,previous[i,1:])
            checks.append(dict(id=ids[i],mode=mode,sha=sha(a.tobytes())))
            maps[mode].append(a)
        if i%20==0:
            print(p,i,len(ids),torch.cuda.max_memory_allocated()/2**20,flush=True)
    for name,v in maps.items():
        a = np.stack(v)
        assert np.isfinite(a).all()
        np.save(OUT/(name+".npy"),a)
    table("checks.csv",checks)
    table("projection.csv",errors)
    save("summary.json",dict(product=p,asset=asset,curve=curves,alias=alias4,ids=ids,refs=cfg["refs"],
        levels=TAP,inputs=INPUTS,units=UNITS,wide=WIDE,center=HIGH,border=BORDER,patch_offset=SHIFT,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,patch_max=max(r["patch_max"] for r in errors),
        patch_count=sum(r["patch_count"] for r in errors),crop_matches=16*len(INPUTS)*len(TAP),
        wide_memory=["center","full"],location="Identical center pixels at both sizes. No labels in the crop.",
        keys=[{k+"."+str(j):digest(b[k,j]) for k,j in b} for b in bank]))


if __name__=="__main__":
    main()
