"""DINO17b. Fit means, unit conversion and bounds without looking at labels."""
from math import comb
import numpy as np
from common import parent_file
from evidence.verify import groups
from normalshift.routing import VIEWS
from scorecard import read
from stability.repeat import original

KEYS = ("std","raw","center","ratio","half","mad","gini","loo8","loo8ratio","joint24",
        "logpool","fullstd","fullraw")
TRACES = {"g2": "784.12", "far": "784.far"}


def data(base, loo, p, arm):
    rows,h,g,refs = groups(p)
    cfg = read(base,p+".json")
    fit = original(p)
    ids = [r["id"] for r in rows+h+fit]
    assert ids == cfg["ids"] and read(base)["views"] == list(VIEWS)
    meta = read(loo,p+".json")
    assert meta["ids"] == [r["id"] for r in refs]
    high = TRACES[arm]
    ref = np.stack([meta["scores"][s] for s in ("280.12.g2","784.12."+("far32" if arm=="far" else "g2"))])
    ix = np.r_[0:16,len(ids)-16:len(ids),16:len(rows)]
    with np.load(parent_file(base,p+".npz"),allow_pickle=False) as f:
        raw = f["raw"][[0,VIEWS.index(high)]][:,ix]
        truth = {k:f["TTT."+arm+"."+k][ix[32:]] for k in ("call","score","flag")}
    g = dict(micro=g["pos"][g["tiny"][g["pos"]]]+16,neg=g["neg"]+16,pos=g["pos"]+16)
    assert np.all(np.sort(np.r_[g["neg"],g["pos"]])==np.arange(32,raw.shape[1]))
    assert ref.shape==(2,8)
    return [ids[j] for j in ix],raw,ref,g,truth


def units(fit, ref):
    # fit shape (2,d,16), one paired product and d resamples. All
    # calculations use the same image of an object in the two channels.
    a,b = fit
    mean = fit.mean(2,keepdims=True)
    sd = fit.std(2,keepdims=True)
    assert np.all(sd>1.e-8) and np.all(mean>0)
    yield "std", mean, sd
    yield "raw", np.zeros_like(mean), np.repeat(sd[:1],2,0)
    yield "center", mean, np.repeat(sd[:1],2,0)
    yield "ratio", mean, sd[:1]*mean/mean[:1]
    yield "half", mean, np.sqrt(sd[:1]*sd)
    center = np.median(fit,axis=2,keepdims=True)
    mad = np.median(abs(fit-center),axis=2,keepdims=True)
    yield "mad", center, mad/.6744897501960817
    u = np.sort(fit,axis=-1)
    gini = (u*(np.arange(16)*2-15)).sum(2,keepdims=True)/comb(16,2)
    yield "gini", mean, gini*np.sqrt(np.pi)/2.
    ref = np.broadcast_to(ref[:,None,:],fit.shape[:-1]+(8,))
    m = ref.mean(-1,keepdims=True)
    v = ref.std(-1,keepdims=True)
    yield "loo8", m, v
    yield "loo8ratio", m, v[:1]*m/m[:1]
    mix = np.concatenate([fit,ref],axis=-1)
    yield "joint24", mix.mean(-1,keepdims=True), mix.std(-1,keepdims=True)
    yield "logpool", (2*mean+m)/3., np.cbrt(sd**2*v)
    yield "fullstd", mean, sd
    yield "fullraw", np.zeros_like(mean), np.ones_like(sd)


def streams(raw, ref, halves):
    for name, mu, sd in units(raw[:,halves],ref):
        assert sd.min()>1.e-8
        x,y = (raw[:,None,:]-mu)/sd
        z = (x+y)/2
        if not name.startswith("full"):
            z = np.clip(z,x-1.5,x+1.5)
        yield name, x, z, mu, sd


def rank(z, g):
    n = len(g["neg"])
    w = np.array([comb(j,14)/comb(n,14) for j in range(n+1)])
    beats = (z[:,g["micro"],None]>z[:,None,g["neg"]]).sum(-1)
    return w[beats].mean(-1)


def classify(name, x, z, cuts):
    t = np.take_along_axis(z,cuts,axis=1).max(-1,keepdims=True)
    flag = z>t
    use = np.ones_like(flag) if name.startswith("full") else (x-1.5<=t)&(x+1.5>t)
    assert np.array_equal(np.where(use,z,x)>t,flag)
    return t,flag,use
