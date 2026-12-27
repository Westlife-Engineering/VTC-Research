"""V07. One bounded code-gain estimate per image. Fixed eight-reference retrieval."""
from copy import copy
import sys

import numpy as np
import torch
from torch.nn import functional as F
from common import OUT, expired, parent_file, save, sha
from crossdata.records import LOCK, V03, samples
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small, digest
from smalltower.grid import Memory, SUPPORT

SIDES = (336,672)
ARMS = ("base","linear","reverse","mean","inverse","render","same","wrong")
MAX = 8
Q = 16
LUT = {j:np.rint(np.arange(256)*2**(j/Q)).clip(0,255).astype(int).tolist()*3
       for j in range(-MAX,MAX+1)}


def describe(rgb):
    v = np.asarray(rgb,dtype=np.float64)
    y = (v[:,:,0]*54+v[:,:,1]*183+v[:,:,2]*19)/256
    return np.log2(8+np.quantile(y,[.10,.25,.50,.75,.90]))


def controls(rows):
    """Never move coefficients between trainfit and query. Metadata control only."""
    rank = lambda v:sha(("V07/42/"+str(v)).encode())
    fit = sorted(range(16),key=lambda i:rank(rows[i]["id"]))
    base = dict(zip(fit,fit[1:]+fit[:1],strict=True))
    lookup = {(r["group"],r["source_lighting"]):i for i,r in enumerate(rows) if i>=16}
    groups = sorted(set(k[0] for k in lookup),key=rank)
    lights = sorted(set(k[1] for k in lookup),key=rank)
    assert len(groups)*len(lights)==len(rows)-16
    for _ in range(2):
        m = dict(base)
        for j,g in enumerate(groups):
            for l,u in enumerate(lights):
                m[lookup[g,u]] = lookup[groups[(j+1)%len(groups)],lights[(l+_)%len(lights)]]
        assert sorted(m.values())==list(range(len(rows))) and all(k!=v for k,v in m.items())
        yield [m[i] for i in range(len(rows))]


def encode(model,im,side,j):
    v = im if j==0 else im.point(LUT[j])
    rgb = torch.from_numpy(np.array(v,copy=True)).cuda()
    return model.forward(model.normalize(rgb),side,(12,))[12]


def shifted(bank,keys):
    m = copy(bank)
    m.keys = keys
    return m


@torch.inference_mode()
def main(product):
    assert parents()[0]==V03
    source = parents()[1]
    old = read(source)
    ref,rows = samples(product)
    assert old["manifest_sha256"]==LOCK and old["product"]==product
    assert old["refs"]==[r["id"] for r in ref] and old["ids"]==[r["id"] for r in rows]
    assert tuple(old["support"])==SUPPORT and old["layer"]==12
    model = Small(old["asset"])
    images = {s:[] for s in SIDES}
    levels = []
    for row in ref+rows:
        expired()
        rgb = load_rgb(row)
        levels.append(describe(model.resize(rgb,280)))
        for s in SIDES:
            images[s].append(model.resize(rgb,s))
    offset = np.asarray(levels[8:])-np.median(levels[:8],axis=0)
    raw = np.median(offset,axis=1)
    coef = np.rint(raw*Q).clip(-MAX,MAX).astype(int).tolist()
    same,wrong = controls(rows)
    table("inputs.csv",[dict(id=r["id"],offset=raw[i],code=coef[i],same=same[i],wrong=wrong[i])
                        for i,r in enumerate(rows)])
    info = {}
    for s in SIDES:
        old_maps = np.load(parent_file(source,f"{s}.npy"),allow_pickle=False)
        ims = images[s][:8]
        banks = {}
        for j in range(-MAX,MAX+1):
            expired()
            banks[j] = Memory([encode(model,im,s,j) for im in ims],s).keys
        b = Memory([encode(model,im,s,0) for im in ims],s)
        assert digest(b.keys)==old["keys"][str(s)] and torch.equal(banks[0],b.keys)
        def adapt(j,mean=False):
            if j==0:
                return b
            delta = banks[MAX if j>0 else -MAX]-b.keys
            if mean:
                delta = delta.mean(0)
            return shifted(b,F.normalize(b.keys+abs(j)/MAX*delta,dim=-1))
        out = np.empty((len(rows),len(ARMS),*old_maps.shape[1:]),dtype=np.float32)
        for i,im in enumerate(images[s][8:]):
            expired()
            j = coef[i]
            query = encode(model,im,s,0)
            inverse = encode(model,im,s,-j)
            mats = [b(query),adapt(j)(query),adapt(-j)(query),adapt(j,True)(query),b(inverse),
                    shifted(b,banks[j])(query),adapt(coef[same[i]])(query),adapt(coef[wrong[i]])(query)]
            z = torch.stack(mats).cpu().numpy()
            assert np.array_equal(z[0],old_maps[i])
            assert np.isfinite(z).all() and np.all(z[:,:-1]>=z[:,1:])
            if j==0:
                assert np.all(z[0]==z[1:6])
            out[i] = z
            if i%40==0:
                print(product,s,i,len(rows),flush=True)
        np.save(OUT/f"{s}.npy",out,allow_pickle=False)
        info[s] = dict(bank_bytes=b.keys.numel()*b.keys.element_size(),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                       regression=old_maps.size,hashes={j:digest(arr) for j,arr in banks.items()})
    save("summary.json",dict(product=product,source=source,manifest=LOCK,asset=old["asset"],
            ids=old["ids"],refs=old["refs"],sides=SIDES,arms=ARMS,support=SUPPORT,
            q=Q,maximum=MAX,info=info,code="round(16*median_i(log2(Y_i+8)-ref_i)), bounded to [-8,8]"))


if __name__=="__main__":
    main(sys.argv[1])
