"""A10g. Compare within-step and cumulative both-minus-CE shifts on training traces."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import gradient_readout as gr, gradient_semantic as gs, null_gradient as ng
from .exposure_audit import expect, read
from .fit_choice import save
from .locks import ROOT, digest, disk
from .records import EXP, new
from .score_io import NONE, check
from .supervision_ledger import training

PLAN = "1a31371f75766119892db70c22bf8f3e136512060c8e11061e4e832381deb18c"
READOUT = ROOT/"scores/gradient-readout-20261228T104317Z-abe0c2cf-3522-4f51-b236-76cb2ec3ab40-tables"
SEMANTIC = ROOT/"scores/gradient-semantic-20261228T105705Z-f695281b-6ff2-4aed-b763-e29acf60bce6-tables"
SUMMARY = "gradient_cancellation.csv"
CLASSES = "gradient_cancellation_by_class.csv"
LOCKS = {
    READOUT/"summary.json": "71787484f1e1b2c529032229d3f0295e932a0927cd4a2df9455516572cc81c26",
    SEMANTIC/"summary.json": "b789716461401e3d0360f55cdc650537e5e6b94f04e5d064c459bdecea37c834",
    EXP/"results"/SUMMARY: "0c92f0944effb6b2b227874bd3bf220c9c98929f0a7876fef1ec3a1b7bc1fc50",
    EXP/"results"/CLASSES: "974cd0c9971e249ed16f04cebb1144550f4fb53621ef7e0a9069a9227400853f",
}


def inputs():
    check(all(p.resolve() == p and digest(p) == h for p,h in LOCKS.items()), "A10b/c/f inputs")
    branches, manifest = gr.accepted()
    branches = {k:b for k,b in branches.items() if b["mode"] == "both"}
    w, model = gr.weights()
    expect(read(READOUT/"summary.json"), model=model, account_sha256=gr.ACCOUNT_SHA, manifest=manifest)
    s = read(SEMANTIC/"summary.json")
    expect(s, account_sha256=gr.ACCOUNT_SHA, manifest=manifest,
           semantic_order={f:[*codes,NONE] for f,codes in gs.LABELS.items()})
    for f,h in s["modules"].items():
        if f.startswith("lt/"):
            check(digest(EXP/f) == h, "A10c module " + f)
    check(digest(SEMANTIC/"derivatives.npz") == s["outputs"]["derivatives.npz"], "A10c archive")
    for label,b in branches.items():
        check(s["traces"][label] == [dict(run=r["run"],trace_sha256=r["files"][ng.TRACE])
                                     for r in b["runs"]], "A10c trace")
    provenance = dict(manifest=manifest, model=model, traces={k:s["traces"][k] for k in branches},
                      inputs={str(p):h for p,h in LOCKS.items()}, account=str(gr.ACCOUNT),
                      account_sha256=gr.ACCOUNT_SHA, derivatives_sha256=s["outputs"]["derivatives.npz"])
    return branches, training(ng.PANEL.stem), w, provenance


def token_order(rows, field):
    codes = [*gs.LABELS[field], NONE]
    letters = list(gr.LETTERS[:len(codes)])
    menus = [row["questions"][field] for row in rows]
    check(all(q["letters"] == letters and set(q["option_ids"].values()) == set(codes)
              for q in menus), "letter/semantic identity")
    return np.array([[codes.index(q["option_ids"][a]) for a in letters] for q in menus])


def derivatives(x, y, order):
    """Inputs in semantic order, null last. Rebuild in token ID order, then invert."""
    k = x.shape[1]-1
    check(k > 1 and x.shape == order.shape and np.isfinite(x).all() and y.shape == (len(x),)
          and np.issubdtype(order.dtype,np.integer) and np.issubdtype(y.dtype,np.integer)
          and np.all((y >= 0) & (y <= k)) and np.all(np.sort(order,axis=1) == np.arange(k+1)),
          "invalid scores or menu")
    z = np.take_along_axis(x.astype(float), order, axis=1)
    concrete = order != k
    prob = np.exp(z-z.max(axis=1,keepdims=True))
    prob /= prob.sum(axis=1,keepdims=True)
    ce = prob - (order == y[:,None])
    # d_both - d_ce = (sum concrete CE components) * (uniform - q) on concrete options.
    masked = np.where(concrete,z,-np.inf)
    q = np.exp(masked-masked.max(axis=1,keepdims=True))
    q /= q.sum(axis=1,keepdims=True)
    delta = (ce*concrete).sum(axis=1,keepdims=True) * (concrete/k-q)
    inverse = order.argsort(axis=1)
    return tuple(np.take_along_axis(v,inverse,axis=1) for v in (ce,delta))


def coordinates(delta, order, w):
    token = np.take_along_axis(delta,order,axis=1)
    # L L^T = W W^T, so row vectors d L have the same inner products as d W.
    factor = np.linalg.cholesky(w @ w.T)
    return dict(semantic=delta[:,:-1], token=token, head=token @ factor)


def groups(v, states):
    check(len(v) == len(states) and len(v)%8 == 0 and np.isfinite(v).all(), "batch layout")
    for name,count in (("normal",2),("invisible",2),("visible",4)):
        check(np.all((states == name).reshape(-1,8).sum(axis=1) == count), "step composition")
    visible = states == "visible"
    return tuple(v[m].reshape(-1,4,v.shape[1]) for m in (~visible,visible))


def norm(v):
    return np.linalg.norm(v,axis=-1)


def fraction(remain, total):
    return 1-remain/total if total else None


def pairs(n,p):
    a,b,r = norm(n),norm(p),norm(n+p)
    def divide(num,den):
        return np.divide(num,den,out=np.full_like(den,np.nan),where=den>0)
    c = divide((n*p).sum(axis=-1),a*b)
    ratio = 1-divide(r,a+b)
    return a,b,r,ratio,c


def shifted_residuals(n,p,block):
    """For every nonzero lag, sum residual lengths. Never cross a block boundary."""
    check(len(n) == len(p) and block > 1 and len(n)%block == 0, "lag blocks")
    a,b = (v.reshape(-1,block,v.shape[1]) for v in (n,p))
    return np.array([norm(np.roll(a,j,axis=1)+b).sum() for j in range(1,block)])


def describe(x, prefix):
    v = x[np.isfinite(x)]
    vals = (v.mean(),*np.quantile(v,[.05,.50,.95])) if len(v) else (None,)*4
    return {prefix+k:t for k,t in zip(("valid","mean","p05","median","p95"),(len(v),*vals))}


def stats(neg,vis,block=96):
    n,p = neg.sum(axis=1),vis.sum(axis=1)
    a,b,r,f,c = pairs(n,p)
    d = (a+b).sum()
    an,bp,net,overall,cos = pairs(n.sum(axis=0,keepdims=True),p.sum(axis=0,keepdims=True))
    ratios = 1-shifted_residuals(n,p,block)/d if d else None
    main = fraction(r.sum(),d)
    return dict(steps=len(n),neg_sum=a.sum(),vis_sum=b.sum(),net_sum=r.sum(),step_cancel=main,
                **describe(f,"cancel_"),gt_half=int((f>.5).sum()),**describe(c,"cos_"),
                cos_negative=int((c<0).sum()),neg_within=fraction(a.sum(),norm(neg).sum()),
                vis_within=fraction(b.sum(),norm(vis).sum()),cum_neg=an[0],cum_vis=bp[0],cum_net=net[0],
                cum_cancel=overall[0] if d and an[0]+bp[0] else None,
                cum_cos=cos[0] if an[0]*bp[0] else None,shifts=block-1,
                shift_mean=ratios.mean() if d else None,shift_min=ratios.min() if d else None,
                shift_max=ratios.max() if d else None,paired_gap=main-ratios.mean() if d else None)


def reference():
    ref = {}
    for filename in (SUMMARY,CLASSES):
        with (EXP/"results"/filename).open() as f:
            for r in csv.DictReader(f):
                if r["trajectory"] == "both":
                    key = r["arch"],r["field"],int(r["first"]),int(r["last"]),r.get("code")
                    check(key not in ref, "duplicate A10f record")
                    ref[key] = r
    return ref


def audit(ref,header,neg,vis,y,record):
    key = tuple(header[k] for k in ("arch","field","first","last"))
    n,p = neg.sum(axis=(0,1)),vis.sum(axis=(0,1))
    r = ref.pop((*key,None))
    errors = [abs(record["cum_"+col]-float(r[name])) for col,name in zip(
        ("neg","vis","net","cancel","cos"),("negative_l2","visible_l2","net_l2","cancel_l2","cosine"))]
    errors.append(abs(fraction(abs(n+p).sum(),abs(n).sum()+abs(p).sum()) - float(r["cancel_l1"])))
    for j,code in enumerate(gs.LABELS[header["field"]]):
        row = ref.pop((*key,code))
        check(int(row["truth"]) == (y==j).sum(), "A10f semantic counts")
        errors.extend(abs(v-float(row[k])) for v,k in zip((n[j],p[j],n[j]+p[j]),("negative","visible","net")))
    check(max(errors)<1e-9, "A10f mismatch")
    return max(errors)


def collect(branches,rows,w,archive):
    states = np.array([r["visibility"] for r in rows])
    ref = reference()
    table, raw, checks = [], {}, {}
    for label,b in sorted(branches.items()):
        for field,x,g,y in gs.menus(b,rows):
            name = label+"_"+field
            order = token_order(rows,field)
            ce,ideal = derivatives(x,y,order)
            delta = g-ce
            errors = dict(ce=float(abs(archive[name+"_ce"]-ce).max()),both=float(abs(delta-ideal).max()),
                          null=float(abs(delta[:,-1]).max()),a10f=0.,step_cancel=0.,cum_cancel=0.)
            check(np.array_equal(archive[name+"_trace"],g) and np.array_equal(archive[name+"_target"],y)
                  and errors["ce"]<1e-12 and errors["both"]<1e-6, "A10c/trace mismatch")
            weights = w[:x.shape[1]]
            control = coordinates(ideal,order,weights)
            for space,v in coordinates(delta,order,weights).items():
                neg,vis = groups(v,states)
                n0,p0 = groups(control[space],states)
                raw[name+"_"+space+"_negative"] = neg.sum(axis=1)
                raw[name+"_"+space+"_visible"] = vis.sum(axis=1)
                for first,last in gs.PERIODS:
                    s = slice(first,last)
                    header = dict(arch=b["arch"],trajectory="both",field=field,space=space,first=first+1,last=last)
                    record = stats(neg[s],vis[s])
                    if space == "semantic":
                        err = audit(ref,header,neg[s],vis[s],y[8*first:8*last],record)
                        errors["a10f"] = max(errors["a10f"],float(err))
                    exact = stats(n0[s],p0[s])
                    for key in ("step_cancel","cum_cancel"):
                        errors[key] = max(errors[key],float(abs(record[key]-exact[key])))
                    table.append(dict(header,**record))
            checks[name] = errors
            print(name,errors,flush=True)
    check(not ref and len(table)==60, "A10f or batch coverage")
    return table, raw, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    d = parser.parse_args().out
    started = time.monotonic()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.uname().nodename == "gpu41",
          "GPU41 CPU only")
    check(d.parent == ROOT/"scores" and d.resolve()==d and not d.exists(), "fresh output")
    disk(1<<26)
    check(sha256((EXP/"records/GRADIENT-BATCH.md").read_bytes()[:2332]).hexdigest()==PLAN, "plan lock")
    branches,rows,w,provenance = inputs()
    with np.load(SEMANTIC/"derivatives.npz",allow_pickle=False) as archive:
        table,raw,checks = collect(branches,rows,w,archive)
    d.mkdir()
    save(d,"gradient_batch",table)
    np.savez_compressed(d/"steps.npz",**raw)
    files = ("gradient_batch","gradient_readout","gradient_semantic","score_io","supervision_ledger",
             "null_gradient","locks","exposure_audit","host","fit_choice","records","dispatch")
    modules = [f"lt/{m}.py" for m in files] + ["tests/test_gradient_batch.py"]
    new(d/"summary.json",dict(command=sys.orig_argv,cpu=sorted(os.sched_getaffinity(0)),
        host=os.uname().nodename,python=sys.version,numpy=np.__version__,torch=str(gr.torch.__version__),
        plan=PLAN,elapsed=time.monotonic()-started,max_abs_differences=checks,**provenance,
        modules={f:digest(EXP/f) for f in modules},outputs={p.name:digest(p) for p in sorted(d.iterdir())}))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
