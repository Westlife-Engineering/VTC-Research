"""K2. Is across-product alignment parallel to a shared V-minus-N direction?

Hold out both product endpoints. Reconstruct the direction in every product
bootstrap draw. Project the two *unit* differences and keep the remainder
in the original normalization. No labels, regression or fitting in the axis.
The conditional slices on alarm strength are secondary stress tests only.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import inc_semantic_geometry as kg
from .config import digest
from .inc_account import table
from .inc_label_stats import MODELS, MENU, ROLE, load
from .inc_stats import bootstrap
from .runlog import write_json


FIELDS = ("Z.sel", "L14.mean.stem", "L14.mean.pred", "L21.mean.query", "L21.mean.sep",
          "L21.mean.stem", "L21.mean.pred", "L28.mean.stem", "L28.mean.pred", "Scores.mean.centered")
MEASURES = ("raw","parallel","residual","energy","scrambled","scrambled_energy")
EPS = 1.e-9


def checked(folder, name, hashes):
    audit, path = folder/"audit.json",folder/name
    hashes[str(audit)],hashes[str(path)] = digest(audit),digest(path)
    assert hashes[str(path)]==json.loads(audit.read_bytes())["sha"][name]
    return path


def rows(folder,name,hashes):
    with checked(folder,name+".csv",hashes).open() as f:
        return list(csv.DictReader(f))


def orientation(diff):
    if any(abs(z)<=EPS for z in diff):
        return "tie"
    if min(diff)>EPS:
        return "+"
    if max(diff)<-EPS:
        return "-"
    return "unstable"


def compare(a,b):
    if "tie" in (a,b):
        return "tie"
    if "unstable" in (a,b):
        return "unstable"
    assert a in ("+","-") and b in ("+","-")
    return "same" if a==b else "opposite"


def strengths(root,items,data,cases,records,hashes):
    domains = []
    for model,folder,arm in (("ad","ablate","ad-h24-nocmp"),("qwen","x1","late24.avg64")):
        binary = {z["pair_id"]:float(z["v"]) for z in rows(root/"summary"/folder,"cases",hashes)
                  if z["arm"]==arm}
        assert set(binary)==set(items)
        # mean(log p_class) - log p_none, independently of which answer wins.
        # Gate in the J8 source is max(log p_class) - log p_none.
        g = {}
        for pid in items:
            obs = [data[model,"SS",m,pid,"V"] for m in MENU]
            g[pid] = np.array([float(z["gate"])+z["p"].mean()-z["p"].max() for z in obs])
        for e in cases:
            i,j = e["left"],e["right"]
            assert items[i]["code"]+"-"+items[j]["code"]==e["labels"]
            b = binary[i]-binary[j]
            x,y = g[i]-g[j]
            e[model+"_m"] = orientation([b])
            e[model+"_g"] = orientation([x,y])
            e[model+"_dm"],e[model+"_dg1"],e[model+"_dg2"] = b,x,y
    for axis in ("m","g"):
        for model in (*MODELS,"both"):
            col = model+"_"+axis
            for r in records:
                if model in MODELS:
                    r[col] = compare(cases[r["left"]][col],cases[r["right"]][col])
                else:
                    a,b = (r[k+"_"+axis] for k in MODELS)
                    r[col] = a if a==b else "disagree"
                for s in ("same","opposite"):
                    r[col+"_"+s] = int(r[col]==s)
            domains.extend([col+"_opposite",col+"_same"])
    return domains


def stratum(records,sub,products,mult):
    # Also report sparse strata, without silently counting empty draws as zero.
    take = np.flatnonzero([r[sub] for r in records])
    ps = [(records[t]["p"],records[t]["q"]) for t in take]
    codes = [records[t]["labels"] for t in take]
    pairs = sorted(set(ps))
    groups = Counter(zip(ps,codes))
    counts = Counter(p for p,l in groups)
    w = np.array([1./counts[p]/groups[p,c] for p,c in zip(ps,codes)])
    inv = np.array([pairs.index(p) for p in ps])
    ii,jj = [[products.index(z[k]) for z in pairs] for k in (0,1)]
    draw = mult[:,ii]*mult[:,jj]
    total = draw.sum(1)
    valid = total>0
    assert valid[0]
    dw = draw[valid]/total[valid,None]
    np.testing.assert_allclose(np.bincount(inv,w),np.ones(len(pairs)))
    info = dict(subset=sub,n=len(take),n_codes=len(set(codes)),n_products=len(set(ii+jj)),
                n_pairs=len(pairs),draws=len(dw)-1)
    return take,inv,w,dw,valid,info,pairs


def weighted(z, design):
    take,inv,w,dw,_,_,_ = design
    return dw@np.stack([np.bincount(inv,col[take]*w) for col in z.T],axis=1)


def split_axes(multi, p, q, seed=1201):
    """Same 32 balanced splits for every layer and model. Exclude both target products."""
    active = np.delete(np.arange(multi.shape[1]),[p,q])
    d = len(active)
    assert d%2==0
    rng = np.random.default_rng(seed+100*p+q)
    side = np.zeros((32,d))
    for z in side:
        z[rng.permutation(d)[:d//2]] = 1
    assert (side.sum(1)==d//2).all()
    return active,side


def products_of_projections(gram, directions, left, right, edge_weights):
    """Numerically exact through a Gram matrix in product space."""
    n2 = np.einsum("ij,ij->i",directions@gram,directions)
    valid = n2>1.e-24
    clean = np.where(valid,n2,1)
    unit = directions*(valid/np.sqrt(clean))[:,None]
    z,energy = [],[]
    for a,b in zip(left,right):
        # Aggregate outer products over a fixed product pair, then evaluate
        # this quadratic form once per bootstrap sample.
        ab,aa,bb = (x.T@(y*edge_weights[:,None]) for x,y in ((a,b),(a,a),(b,b)))
        z.append(np.einsum("ij,ij->i",unit@ab,unit))
        energy.append(np.einsum("ij,ij->i",unit@((aa+bb)/2),unit))
    return np.stack(z,axis=1),np.stack(energy,axis=1),valid


def project(axes, diffs, endpoints, products, design, multi):
    """differences are [role,edge,dim], axes are [product,dim]."""
    a,b = endpoints
    raw = np.einsum("rid,rid->ir",diffs[:,a],diffs[:,b])
    assert np.isfinite(raw).all()
    take,inv,w,draw,valid,_,pairs = design
    assert np.all(valid) and len(take)==len(a) and multi.shape[0]==len(draw)
    cos = weighted(raw,design)
    gram = axes@axes.T
    dot = diffs@axes.T
    summary = np.zeros((len(draw),2,4))
    diagnostics = []
    for col,(p,q) in enumerate(pairs):
        i,j = products.index(p),products.index(q)
        ids = np.flatnonzero(inv==col)
        ww = w[ids]
        assert abs(ww.sum()-1)<1.e-10
        active,side = split_axes(multi,i,j)
        g = gram[np.ix_(active,active)]
        d = np.vstack((multi[:,active],2*side-1))
        left,right = (dot[:,src[take[ids]]][:,:,active] for src in (a,b))
        par,en,good = products_of_projections(g,d,left,right,ww)
        n = len(multi)
        assert good[0] and good[n:].all()
        u,v = side,1-side
        def ip(x,y):
            return np.einsum("ij,ij->i",x@g,y)
        agreement = ip(u,v)/np.sqrt(ip(u,u)*ip(v,v))
        assert np.isfinite(agreement).all()
        diagnostics.append(dict(p=p,q=q,n=len(ids),norm=float(np.linalg.norm(axes[active].mean(0))),
                 typical_norm=float(np.linalg.norm(axes[active],axis=1).mean()),
                 half_cos=float(agreement.mean()),half_min=float(agreement.min()),
                 null_norm=float(np.linalg.norm((2*side-1)@axes[active],axis=1).mean()/len(active)),
                 degenerate_draws=int((~good[:n] & (draw[:,col]>0)).sum())))
        summary[:,:,0] += draw[:,col,None]*par[:n]
        summary[:,:,1] += draw[:,col,None]*en[:n]
        # Balanced signs are a fixed point diagnostic, not a bootstrap interval.
        summary[0,:,2] += draw[0,col]*par[n:].mean(0)
        summary[0,:,3] += draw[0,col]*en[n:].mean(0)
    par,en,null,ne = np.moveaxis(summary,2,0)
    assert np.max(en)<=1+EPS and np.max(np.abs(par)-en)<EPS
    out = dict(raw=cos,parallel=par,residual=cos-par,energy=en,scrambled=null,scrambled_energy=ne)
    assert np.max(np.abs(out["parallel"]+out["residual"]-cos))<1.e-12
    return out,raw,diagnostics

def compute(root, data, items, cases, matches, hashes, designs, products, multi):
    trace = root/"summary/semtrace"
    reader = rows(trace,"cases",hashes)
    endpoints = [np.array([r[k] for r in matches]) for k in ("left","right")]
    result,condition,control = defaultdict(dict),defaultdict(dict),[]
    for model in MODELS:
        order = kg.load_order(reader,model,items)
        pos = {v:i for i,v in enumerate(order)}
        ix = {role:[np.array([pos[e[k],role] for e in cases]) for k in ("left","right")] for role in ROLE}
        cells = np.array([[[pos[i,role] for i in sorted(items) if items[i]["product"]==p]
                            for p in products] for role in ROLE])
        assert cells.shape==(2,18,20)
        tensors = torch.load(checked(trace,model+".pt",hashes),map_location="cpu",weights_only=True)
        by = defaultdict(list)
        for key,t in kg.vector_fields(tensors,data,order,model):
            tag = key.replace(".shift.",".mean.").replace(".base.",".mean.")
            if tag not in FIELDS:
                continue
            diffs = np.stack([kg.unit_difference(t,*ix[role])[0] for role in ROLE])
            mat = t[cells].astype(np.float64)
            axes = (mat[0]-mat[1]).mean(1)
            out,raw,diag = project(axes,diffs,endpoints,products,designs["all"],multi)
            by[tag].append((key,out,raw))
            control.extend(dict(model=model,name=key,**z) for z in diag)
        assert set(by)==set(FIELDS)
        for field,values in by.items():
            assert len(values)==(2 if ".mean." in field else 1)
            result[field][model] = {k:np.mean([v[1][k] for v in values],axis=0) for k in MEASURES}
            raw = np.mean([v[2] for v in values],axis=0)
            condition[field][model] = {s:weighted(raw,design) for s,design in designs.items()}
    return result,condition,control


def contrast(store):
    ad,qw = [store[m] for m in MODELS]
    for model,x in zip((*MODELS,"ad-qwen"),(ad,qw,ad-qw)):
        for role,z in zip(("V","N","V-N"),(x[:,0],x[:,1],x[:,0]-x[:,1])):
            yield model,role,z


def point(a, fixed):
    if fixed:
        return dict(value=a[0],lo="",hi="")
    lo,hi = np.quantile(a[1:],(.025,.975))
    return dict(value=a[0],lo=lo,hi=hi)


def main(root,out):
    assert not out.exists()
    f = root/"summary/semantic-geometry"
    data,items,by,hashes = load(root)
    cases = rows(f,"edges",hashes)
    records = rows(f,"matches",hashes)
    baseline = {(z["name"],z["model"],z["metric"]):z for z in rows(f,"main",hashes)
                if not z["reference"] and z["subset"]=="all"}
    assert len(records)==5434 and len(cases)==355
    for i,z in enumerate(cases):
        assert i==int(z["edge"])
    for z in records:
        for k in ("left","right","all"):
            z[k]=int(z[k])
        a,b = (cases[z[k]] for k in ("left","right"))
        assert z["all"]==1 and a["labels"]==b["labels"]==z["labels"]
        assert {z["p"],z["q"]}=={a["product"],b["product"]} and z["p"]<z["q"]
    domains = strengths(root,items,data,cases,records,hashes)
    products = sorted({z["product"] for z in cases})
    assert len(products)==18
    mult = bootstrap(len(products),4000,42)
    designs = {s:stratum(records,s,products,mult) for s in ["all"]+domains if any(z[s] for z in records)}
    counts = {s:dict(Counter(z[s] for z in records)) for s in
              (model+"_"+k for model in (*MODELS,"both") for k in ("m","g"))}
    estim,cond,diag = compute(root,data,items,cases,records,hashes,designs,products,mult)
    primary,slices = [],[]
    for name in FIELDS:
        for key in MEASURES:
            vals = {m:estim[name][m][key] for m in MODELS}
            for model,metric,x in contrast(vals):
                row = dict(name=name,model=model,metric=metric,component=key,
                           **point(x,key.startswith("scrambled")))
                if key=="raw":
                    b = baseline[name,model,metric]
                    assert max(abs(float(b[t])-row[t]) for t in ("value","lo","hi"))<1.e-9
                primary.append(row)
        for s,des in designs.items():
            for model,metric,x in contrast({m:cond[name][m][s] for m in MODELS}):
                slices.append(dict(name=name,model=model,metric=metric,**des[5],**point(x,False)))
    out.mkdir()
    for key,z in (("main",primary),("slices",slices),("diagnostic",diag),("matches",records),("edges",cases)):
        table(out/(key+".csv"),z)
    write_json(out/"audit.json",dict(code=digest(__file__),inputs=hashes,root=str(root),
        sha={p.name:digest(p) for p in out.glob("*.csv")},products=products,
        degeneracy=sum(z["degenerate_draws"] for z in diag),counts=counts,
        designs=[d[5] for d in designs.values()],seed=42,bootstrap=4000,
        note="For each discovery pair: all 16 other products, V-N average, no class labels. "
             "Axes rebuilt on every product draw. 32 balanced sign flips kept fixed as point controls. "
             "A zero-norm axis contributes zero projection. N uses the V stratum. No held-out review data."))
    print(len(primary),len(slices),len(diag),counts)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    main(**vars(ap.parse_args()))
