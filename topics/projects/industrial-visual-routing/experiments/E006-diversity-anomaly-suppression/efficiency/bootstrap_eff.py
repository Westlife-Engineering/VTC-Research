"""Only resample natural images, carrying both rounds and arms together."""
from common_eff import *
import numpy as np

B = 2000
LEVELS = (.5,.95)


def plan():
    assert hashfile(TIMER) == TIME_SHA
    src = load(TIMER)["real"]["defect"]["timed"]
    assert len({i["group"] for i in src}) == len(src) == 100
    # Keep E004 order within each stratum and draw each stratum as a B x size block.
    rng = np.random.default_rng(42)
    blocks, groups = [], []
    for d in DS:
        for label in (0,1):
            ids = [i for i,r in enumerate(src) if (r["source"],r["truth"]) == (d,label)]
            assert len(ids) == (16 if d == "KSDD2" else 17)
            block = rng.choice(ids, size=(B,len(ids)), replace=True)
            assert np.isin(block,ids).all()
            blocks.append(block)
            groups.append(dict(source=d,truth=label,positions=ids))
    return src, groups, np.concatenate(blocks, axis=1).astype("<i4")


def freeze():
    src, groups, draws = plan()
    dest = U/"bootstrap.npy"
    with dest.open("xb") as out:
        np.save(out, draws, allow_pickle=False)
    receipt(U/"bootstrap.json",dict(method="PCG64 choice; C order within block; percentile linear",
        generator="numpy "+np.__version__, seed=42, B=B, sha=TIME_SHA, source=ref(TIMER),
        ids=[r["id"] for r in src], groups=groups, data=ref(dest), script=ref(__file__)))
    print(ref(dest))


def read_draws():
    src, groups, draws = plan()
    receipt_ = load(U/"bootstrap.json")
    assert receipt_["groups"] == groups and receipt_["script"] == ref(__file__)
    path = U/"bootstrap.npy"
    assert receipt_["data"] == ref(path) and (np.load(path,allow_pickle=False)==draws).all()
    return src, draws


def bootstrap(x, positions, draws):
    """x = images x rounds x arms x metrics. Preserve identical sampled IDs in subgroups."""
    positions = np.asarray(positions,dtype=int)
    assert x.shape[:3] == (len(positions),2,2) and np.isfinite(x).all() and np.min(x)>0
    assert len(positions)==len(set(positions))
    lookup = np.full(100,-1,int)
    lookup[positions] = np.arange(len(positions))
    ix = lookup[draws]
    nonempty = (ix>=0).any(axis=1)
    ix = ix[nonempty]
    n = 2*(ix>=0).sum(axis=1)
    by_draw = np.arange(len(n))
    distrib = np.empty((len(n),2,x.shape[3]))
    padded = np.concatenate([x,np.full_like(x[:1],np.inf)],axis=0)
    for j in range(x.shape[3]):
        # Drop IDs outside the stratum/subgroup before computing the two empirical quantiles.
        samples = padded[...,j][ix].reshape(len(ix),-1,2)
        samples.sort(axis=1)
        for q,p in enumerate(LEVELS):
            t = (n-1)*p
            a,b = np.floor(t).astype(int), np.ceil(t).astype(int)
            u,v = samples[by_draw,a], samples[by_draw,b]
            quantile = u + (v-u)*(t-a)[:,None]
            distrib[:,q,j] = quantile[:,0]/quantile[:,1]
    assert np.isfinite(distrib).all()
    return distrib


if __name__ == "__main__":
    freeze()
    src,draws = read_draws()
    for pos in (list(range(100)),[3,29,80], [1]):
        x = np.random.default_rng(0).lognormal(size=(len(pos),2,2,3))
        dist = bootstrap(x,pos,draws)
        count = 0
        for index in draws:
            ids = [pos.index(int(k)) for k in index if int(k) in pos]
            if not ids:
                continue
            q = np.quantile(x[ids],LEVELS,axis=(0,1))
            np.testing.assert_allclose(dist[count], q[:,0]/q[:,1], rtol=1e-13)
            count += 1
            if count==12:
                break
        print(len(pos), len(dist), count)
