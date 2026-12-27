"""DINO24a. Same-position transfer followed by a complete replay of remaining blocks."""
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,expired,save,sha
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small,TAPS,digest
from smalltower.grid import Memory,SUPPORT
from smalltower.score import load

SIDE,G = 672,24
N = G*G
EARLY = (9,11)
TAPS3 = (*EARLY,12)
ARMS = ("peak","next","mirror","random","radius")
RASTER = np.arange(4*N).reshape(G,2,G,2).transpose(0,2,1,3).reshape(N,4)+1
COORDS = np.stack(np.divmod(np.arange(N),G),axis=-1)


def top(x):
    return np.argsort(-x,kind="stable")[:2]


def distances(t):
    return np.square(COORDS[:,None]-COORDS[t]).sum(2).min(1)


def regions(early,late,key):
    order = np.argsort(-early,kind="stable")
    s = order[:2]
    t = top(late)
    rng = np.random.default_rng(int(sha(("D24/42/"+key).encode())[:16],16))
    controls = [s,order[2:4],N-1-s,rng.choice(np.setdiff1d(np.arange(N),s),size=2,replace=False)]
    dist = distances(t)
    chosen = []
    for here in s:
        pool = order[~np.isin(order,np.r_[s,t,chosen].astype(int))]
        chosen.append(pool[np.argmin(abs(dist[pool]-dist[here]))])
    controls.append(np.asarray(chosen))
    assert all(len(set(z))==2 for z in controls)
    return dict(zip(ARMS,controls,strict=True))


def baseline(model,row):
    px = model.pixels(load_rgb(row),SIDE)
    x = model.network.embeddings(px)
    stack = {}
    for k,layer in enumerate(model.network.encoder.layer,1):
        x = layer(x)[0]
        if k in TAPS3:
            stack[k] = x
    return stack


def refs(model,pictures,source):
    feats = [baseline(model,r) for r in pictures]
    hashes = read(source,"half.672.json")["ref_keys"]
    banks = {j:Memory([model.tap(stack[j],SIDE) for stack in feats],SIDE) for j in TAPS3}
    for j,m in banks.items():
        assert digest(m.keys)==hashes[str(j)]
    return {j:torch.cat([v[j] for v in feats]) for j in EARLY},banks


def donor(model,reference,j,x,pick):
    idx = torch.as_tensor(RASTER[pick].reshape(-1),device=x.device)
    query = x.index_select(1,idx)
    candidates = reference[j].index_select(1,idx)
    norm = lambda h:F.normalize(model.network.layernorm(h).float(),dim=-1)
    sim = (norm(query)*norm(candidates)).sum(2).mean(1)
    k = int(sim.argmax())
    value = candidates[k:k+1]
    relative = float((query-value).float().norm()/query.float().norm())
    return idx,value,k,float(1-sim[k]),relative


def replace(x,idx,values):
    y = x.clone()
    y.index_copy_(1,idx,values)
    return y


def finish(model,x,j):
    for k in range(j,12):
        x = model.network.encoder.layer[k](x)[0]
    return x


def distance(model,bank,x):
    return bank(model.tap(x,SIDE))[-1].cpu().numpy()


def original(source,rr,reference):
    cfg = read(source,"design.json")
    assert cfg["ids"]==[r["id"] for r in rr]
    assert cfg["refs"]==[r["id"] for r in reference]
    return load(source,"half",SIDE)[:,:,SUPPORT.index("global")]


@torch.inference_mode()
def main(p):
    curve,probe = parents()[:2]
    source = read(curve)["index"][p][str(SIDE)]
    model = Small(read(probe)["asset"])
    rows,h,_,reference = groups(p)
    rr = rows+h
    old = original(source,rr,reference)
    ref,banks = refs(model,reference,source)
    queries = rr[16:]
    maps = np.empty((len(queries),2,len(ARMS),N,4),np.float32)
    events = []
    for i,r in enumerate(queries):
        expired()
        base = baseline(model,r)
        for j in TAPS3:
            assert np.array_equal(distance(model,banks[j],base[j]),old[16+i,TAPS.index(j)])
        late = old[16+i,TAPS.index(12)].max(1)
        for sj,j in enumerate(EARLY):
            early = old[16+i,TAPS.index(j)].max(1)
            for a,(arm,pick) in enumerate(regions(early,late,r["id"]).items()):
                idx,values,k,shift,relative = donor(model,ref,j,base[j],pick)
                if arm=="peak":
                    selfswap = replace(base[j],idx,base[j].index_select(1,idx))
                    assert torch.equal(finish(model,selfswap,j),base[12])
                moved = finish(model,replace(base[j],idx,values),j)
                new = distance(model,banks[12],moved)
                assert np.isfinite(new).all()
                maps[i,sj,a] = new
                events.append(dict(id=r["id"],depth=j,arm=arm,left=int(pick[0]),right=int(pick[1]),
                                   donor=k,cosine=shift,relative=relative,sha256=sha(new.tobytes())))
        if i%25==0:
            print(p,i,len(queries),flush=True)
    np.save(OUT/"maps.npy",maps,allow_pickle=False)
    table("regions.csv",events)
    save("summary.json",dict(product=p,curve=curve,source=source,probe=probe,asset=read(probe)["asset"],
        refs=[r["id"] for r in reference],ids=[r["id"] for r in queries],side=SIDE,
        layers=EARLY,arms=ARMS,records=len(events),peak_mib=torch.cuda.max_memory_allocated()/2**20,
        checks=dict(full_maps=len(queries)*3,identity_trajectories=2*len(queries))))


if __name__=="__main__":
    main(sys.argv[1])
