"""U01. Predict the final binary decision from early z and fit-only error ranges."""
from dataclasses import dataclass
import numpy as np
from common import expired, save
from contrast.score import P
from evidence.verify import groups
from scorecard import dump_metrics, metric, parents, read, table

PLANS = {"7B": ("7B.392.b16", "7B.392.b23"),
         "3B": ("3B.392.b16", "3B.392.b23"),
         "cross": ("7B.392.b20", "3B.672.b23")}
FIT = np.arange(16)[None, :]
BOUND = ("range", "symmetric", "low_only", "high_only", "linear", "foreign", "band", "center")
MATCH = ("range", "symmetric", "linear", "foreign", "band", "center")


@dataclass
class Inputs:
    product: str
    ids: list
    z: dict
    y: np.ndarray
    tiny: np.ndarray


def load(root, trial):
    assert read(trial)["source"] == root
    data = {}
    for p in P:
        r = read(root, p+".json")
        old = read(trial, p+".json")
        rows, h, _, _ = groups(p)
        assert r["ids"] == old["ids"] == [q["id"] for q in rows+h]
        assert all(q["role"] == "trainfit" for q in rows[:16])
        assert all(q["role"] == "dev" for q in rows[16:])
        z = {k: np.array(v[:len(rows)], float) for k,v in r["z"].items()}
        assert all(abs(a[:16].mean()) < 1e-10 and abs(a[:16].std()-1) < 1e-10 for a in z.values())
        for a,b in PLANS.values():
            x = z[a]
            go = abs(x-x[:16].max()) <= 1
            calls = [i for i in r["plans"][a+"+"+b]["actions"] if i < len(rows)]
            assert calls == np.flatnonzero(go).tolist()
        for key in ("b16", "b16_23", "b18", "b16_18", "b12_16_18", "band16_23"):
            s = old["scores"][key][:len(rows)]
            if key == "band16_23":
                x, b = (z[k] for k in PLANS["7B"])
                val = np.where(abs(x-x[:16].max()) <= 1, (x+b)/2, x)
                calls = [i for i in old["calls"][key] if i < len(rows)]
                assert calls == np.flatnonzero(abs(x-x[:16].max()) <= 1).tolist()
            else:
                val = np.mean([z["7B.392.b"+k] for k in key[1:].split("_")], axis=0)
            assert np.array_equal(s,val)
        y, tiny = [np.array([bool(q[field]) for q in rows[16:]]) for field in ("label","tiny")]
        assert not (tiny & ~y).any()
        data[p] = Inputs(p, r["ids"][:len(rows)], z, y, tiny)
    assert tuple(sum(k) for k in zip(*[(len(d.y),d.y.sum(),d.tiny.sum()) for d in data.values()])) == (506,275,213)
    return data


def samples(d, name, part=FIT, recenter=True):
    def std(raw):
        if recenter and part.shape[1] < 16:
            values = raw[part]
            sd = values.std(1)
            assert sd.min() > 1e-8
            return (raw[None,:]-values.mean(1)[:,None])/sd[:,None]
        return np.broadcast_to(raw, (len(part),len(raw)))
    x,b = (std(d.z[k]) for k in PLANS[name])
    f = .5*(x+b)
    return x,f


def training(x,part):
    return np.take_along_axis(x, part, axis=1)


def donor(data,name,p):
    residuals = []
    for q,d in data.items():
        if p != q:
            a,f = (d.z[k][:16] for k in PLANS[name])
            residuals.append(.5*(f-a))
    v = np.concatenate(residuals)
    assert len(v) == 80
    return v.min(), v.max()


def predict(x, ftrain, tx, threshold, foreign, extra=True):
    """No evaluation final scores enter this function. Arrays are scenario x object."""
    t = threshold
    p = x > t
    delta = ftrain-tx
    lo,hi = delta.min(1,keepdims=True),delta.max(1,keepdims=True)
    assert (lo <= 0).all() and (hi >= 0).all()
    wider = np.maximum(-lo,hi)
    def gate(a,b):
        return (x+a <= t) & (x+b > t)
    go = gate(lo,hi)
    always = np.ones_like(p, bool)
    yield "full",always,p
    yield "first",~always,p
    yield "range",go,p
    yield "symmetric",gate(-wider,wider),p
    yield "low_only",go|p,p
    yield "high_only",go|~p,p
    mu = tx.mean(1,keepdims=True)
    mf = ftrain.mean(1,keepdims=True)
    tx0 = tx-mu
    ss = (tx0**2).sum(1,keepdims=True)
    beta = (tx0*(ftrain-mf)).sum(1,keepdims=True)/ss
    hat = 1/tx.shape[1] + tx0**2/ss
    assert hat.max() < 1
    err = (ftrain-(mf+beta*tx0))/np.sqrt(1-hat)
    pos = mf+beta*(x-mu)
    radius = np.sqrt(1 + 1/tx.shape[1] + (x-mu)**2/ss)
    line = (pos+radius*err.min(1,keepdims=True) <= t) & (pos+radius*err.max(1,keepdims=True) > t)
    yield "linear",line,pos>t
    yield "foreign",gate(*foreign),p
    yield "band",np.broadcast_to(abs(x-tx.max(1,keepdims=True))<=1,p.shape),p
    yield "center",abs(x-t)<=1,p
    if extra:
        yield "linear_first",~always,pos>t


def stats(d,go,answer,reference):
    add = answer & ~reference
    miss = reference & ~answer
    y,t = d.y,d.tiny
    counts = {"calls":go,"normal_calls":go & ~y,"pos_calls":go & y,"tiny_calls":go & t,
              "miss":miss,"extra":add,"pos_miss":miss & y,"pos_extra":add & y,
              "tiny_miss":miss & t,"tiny_extra":add & t,"cleared":miss & ~y,"added":add & ~y,
              "tp":answer & y,"micro":answer & t,"fp":answer & ~y,"mismatch":miss|add}
    return {k:v.sum(-1) for k,v in counts.items()}


def sumby(raw, keys):
    out = {}
    for row in raw:
        label = tuple(row[k] for k in keys)
        val = out.setdefault(label,{k:row[k] for k in keys})
        for k,v in row.items():
            if k not in (*keys,"product"):
                val[k] = val.get(k,0)+v
    return list(out.values())


def main():
    root,trial = parents()
    data = load(root,trial)
    observed,detail,range_audit = [],[],[]
    for name in PLANS:
        for p,d in data.items():
            expired()
            x,f = samples(d,name)
            tx,tf = x[:,:16],f[:,:16]
            cut = tf.max()
            q = f[:,16:]
            ref = q>cut
            residual = tf-tx
            lo,hi = residual.min(),residual.max()
            diff = q-x[:,16:]
            for role,mask in [("normal",~d.y),("pos",d.y),("tiny",d.tiny)]:
                vals = diff[0,mask]
                range_audit.append(dict(plan=name,product=p,group=role,n=len(vals),first_max=tx.max(),
                     threshold=cut,lo=lo,hi=hi,below=int((vals<lo).sum()),above=int((vals>hi).sum()),
                     minimum=vals.min(),maximum=vals.max(),mean=vals.mean()))
            saved = dict(ids=d.ids[16:],first=x[0,16:].tolist(),full=q[0].tolist(),cut=cut,policies={})
            def put(key,act,ans):
                vals = stats(d,act,ans,ref)
                observed.append(dict(plan=name,method=key,product=p,**{k:int(v.item()) for k,v in vals.items()}))
                saved["policies"][key] = dict(call=np.flatnonzero(act).tolist(),alarm=np.flatnonzero(ans).tolist())
            for key,go,pred in predict(x,tf,tx,cut,donor(data,name,p)):
                a,b = go[:,16:],pred[:,16:]
                ans = np.where(a,ref,b)
                put(key,a,ans)
                if key == "range":
                    assert np.array_equal((ref & ~ans),((q>cut) & (x[:,16:]+hi <= cut)))
                    assert np.array_equal((~ref & ans),((q<=cut) & (x[:,16:]+lo > cut)))
                if key == "band":
                    mix = np.where(go,f,x)
                    put("band_recut",a,mix[:,16:]>mix[:,:16].max())
                if key not in MATCH:
                    continue
                # Equal calls per product. Nearest uses the batch quota. Random mean
                # is exact under permutations because each object's inclusion is k/n.
                k = int(a.sum())
                nearest = np.argsort(abs(x[:,16:]-cut),kind="stable").argsort()<k
                for comp,act in [("nearest",nearest),("shuffle",np.zeros_like(a))]:
                    if comp == "shuffle":
                        no = stats(d,act,b,ref)
                        yes = stats(d,~act,ref,ref)
                        v = {u:float((no[u]+(yes[u]-no[u])*k/a.size).item()) for u in no}
                    else:
                        v = {u:int(r.item()) for u,r in stats(d,act,np.where(act,ref,b),ref).items()}
                    detail.append(dict(plan=name,product=p,method=key,control=comp,**v))
            none = np.zeros_like(ref)
            put("first_recut",none,x[:,16:]>tx.max())
            if name == "7B":
                for kk in [(18,), (16,18), (12,16,18), (23,)]:
                    z = np.mean([d.z[f"7B.392.b{j}"] for j in kk],axis=0)
                    put("fixed_"+"_".join(map(str,kk)),none,z[None,16:]>z[:16].max())
            save(f"{p}-{name}.json",saved)
    total = sumby(observed,("plan","method"))
    controls = sumby(detail,("plan","method","control"))
    by = {r["method"]:r for r in total if r["plan"]=="7B"}
    assert [by["full"][k] for k in ("tp","micro","fp")] == [148,111,8]
    assert [by["band_recut"][k] for k in ("calls","tp","micro","fp")] == [182,148,111,7]
    for key,r in by.items():
        print(key,*(r[k] for k in ("calls","miss","extra","micro","fp")))
    for filename,items in [("total",total),("product",observed),("control",controls),("control-product",detail),("residual",range_audit)]:
        table("u01-"+filename+".csv",items)
    dump_metrics([metric("U01","six-dev",k,"disagreement",r["mismatch"],"count","u01-total.csv") for k,r in by.items()])
    save("summary.json",dict(source=root,fixed=trial,plans=PLANS,n=506,products=P,
         target="F=(first_z+last_z)/2 > highest 16 training-normal F per product",
         units="counts. Fixed baselines have no optional calls. Nearest is batch only. Shuffle is exact mean."))


if __name__ == "__main__":
    main()
