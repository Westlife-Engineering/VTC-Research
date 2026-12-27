"""Post-prediction audit for H01, G04 and related map-producing runs.

Every score is computed without masks. Mask counts are projected by original
pixel centres, using no bilinear interpolation or dilation. A null reassigns
maps to every other positive in its product, preserving location preferences.
"""
import json
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from common import (EXPAND, PRODUCTS, OUT, cutoff, expired, paired, parent_file, product_rows,
                    read_jsonl, save, sha)
from scorecard import dump_metrics, metric, parents, read, roc_weights, table
from bias.pair_score import sample_groups, summary
from vision.analyze import reduce


def groups(p):
    rows,h,g=sample_groups(p)
    tr=product_rows(p,"trainfit",roles=("trainfit",))["trainfit"]
    ref=product_rows(p,"extra",roles=("extra",))["extra"]
    assert g["nfit"]==len(tr)==16 and len(ref)==8
    rows=tr+rows[len(tr):]
    assert all(v["official_pool"]=="train" and not v["label"] for v in ref+tr)
    assert all(len({r[k] for r in ref+rows+h})==len(ref+rows+h) for k in ("group","id","file_sha256"))
    return rows,h,g,ref


def load_map(run,mode="H01"):
    cfg=read(run,"protocol.json" if mode=="H01" else "design.json")
    p,side=cfg["product"],cfg["side"]
    rows,h,g,ref=groups(p)
    order=rows+h
    if mode=="H01":
        assert [r["id"] for r in order]==cfg["ids"]
        assert [r["id"] for r in ref]==cfg["references"]
        names=cfg["channels"]
    else:
        assert [r["id"] for r in ref]==cfg["refs"]
        names=cfg["arms"]
    query=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(query,order)
    x=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert np.isfinite(x).all() and x.shape==(len(order),len(names),(side//28)**2)
    if mode=="H01":
        assert all(sha(d.tobytes())==r["sha"] for d,r in zip(x,query,strict=True))
    elif mode=="G04":
        p0,s0,_,_,_,old,base=load_map(cfg["parent"])
        assert (p0,s0)==(p,side) and np.array_equal(x[:,0],base[:,old.index("20.raw.eight")])
    return p,side,rows,h,g,names,x


@lru_cache(None)
def mask_pixels(path,digest):
    raw=Path(path).read_bytes()
    assert sha(raw)==digest
    with Image.open(BytesIO(raw)) as im:
        mask=np.asarray(im.convert("L"))>0
    assert mask.shape==(1024,1024)
    return np.nonzero(mask)


def mask_cells(rows,grid):
    """Rows here contain only original, labelled positives, in the supplied order."""
    counts=[]
    for row in rows:
        assert row["role"]=="dev" and row["label"]
        y,x=mask_pixels(row["mask_path"],row["mask_sha256"])
        assert len(x)==row["mask_pixels"]>0 and (400*len(x)<1024**2)==bool(row["tiny"])
        iy=(2*y+1)*grid//2048
        ix=(2*x+1)*grid//2048
        counts.append(np.bincount(iy*grid+ix,minlength=grid*grid))
    return np.stack(counts)


def localization(maps,counts,k=2):
    """Return per-positive hit, defect pixel fraction, and exact leave-one-out map-null hit.

    Negative maps, fit and hidden are deliberately absent. The map-null pairs each
    eligible mask with every *other* positive map, so it tests object specificity
    conditional on the spatial prior for that product.
    """
    assert counts.shape==maps.shape and maps.ndim==2 and len(maps)>1
    ix=np.argsort(-maps,kind="stable",axis=1)[:,:k]
    overlap=counts[:,ix].sum(-1)
    found=overlap.diagonal()
    pixels=counts.sum(-1)
    hit=found>0
    other=((overlap>0).sum(1)-hit)/(len(maps)-1)
    return dict(hit=hit,coverage=found/pixels,other=other)


def audit_maps(x,rows,g,side,k=2,counts=None):
    pos,neg,tiny=g["pos"],g["neg"],g["tiny"]
    z=reduce(x,2)
    n=len(rows)
    assert len(z)==n+len(g["ix"]) and x.shape[1]==(side//28)**2
    d=summary(z[:n],z[n:],**g)
    w=roc_weights(z,neg)
    flags=z>d["cut"]
    if counts is None:
        counts=mask_cells([rows[i] for i in pos],side//28)
    loc=localization(x[pos],counts,k)
    fair=localization(x[pos],counts,max(1,round(x.shape[1]/100)))
    for name,take in [("all",np.ones(len(pos),bool)),("tiny",tiny[pos])]:
        j=pos[take]
        a=loc["hit"][take]
        d.update({name+"_"+key:val for key,val in dict(
            hit=int(a.sum()),pixel=float(loc["coverage"][take].mean()),other=float(loc["other"][take].mean()),
            hit1pct=int(fair["hit"][take].sum()),other1pct=float(fair["other"][take].mean()),
            alert_hit=int((a&flags[j]).sum()),roc05=float(w[j].mean()),roc05_hit=float((w[j]*a).mean())).items()})
    d.update(tiles=k,tiles1pct=max(1,round(x.shape[1]/100)),fit_ties=int((z[:g["nfit"]]==d["cut"]).sum()),
             dev_ties=int((z[g["nfit"]:n]==d["cut"]).sum()))
    return d


def totals(data):
    runs=[]
    pairs=sorted({(z["arm"],z["side"]) for z in data})
    for arm,side in pairs:
        part=[r for r in data if (r["arm"],r["side"])==(arm,side)]
        assert len(part)==6 and {r["product"] for r in part}==set(PRODUCTS+EXPAND)
        counts="n_pos n_neg n_tiny tp fp micro n win tie loss near_n near_win near_tie near_loss tiny_n tiny_win tiny_tie all_hit tiny_hit all_hit1pct tiny_hit1pct all_alert_hit tiny_alert_hit v_only h_only"
        macro="auc_all v_norm h_norm v_h concordance near_concordance all_roc05 tiny_roc05 all_roc05_hit tiny_roc05_hit all_pixel tiny_pixel all_other tiny_other all_other1pct tiny_other1pct"
        row=dict(side=side,arm=arm,**{k:sum(q[k] for q in part) for k in counts.split()},
                 **{"macro_"+k:float(np.mean([q[k] for q in part])) for k in macro.split()})
        assert (row["n_pos"],row["n_neg"],row["n_tiny"],row["n"],row["near_n"])==(275,231,213,172,163)
        for k in ["all","tiny"]:
            count="n_pos" if k=="all" else "n_tiny"
            row[k+"_null_count"]=sum(q[k+"_other"]*q[count] for q in part)
            row[k+"_null_count1pct"]=sum(q[k+"_other1pct"]*q[count] for q in part)
        runs.append(row)
    return runs


def main():
    import sys
    mode=sys.argv[1]
    data=[]
    index={}
    for run in parents():
        expired()
        p,side,rows,h,g,names,x=load_map(run,mode)
        assert side not in index.setdefault(p,{})
        index[p][side]=run
        count=mask_cells([rows[i] for i in g["pos"]],side//28)
        for i,arm in enumerate(names):
            d=audit_maps(x[:,i],rows,g,side,counts=count)
            data.append(dict(product=p,side=side,arm=arm,**d))
    total=totals(data)
    table("product.csv",data)
    table("macro.csv",total)
    items=[]
    primary=[]
    for r in total:
        if mode=="H01" and not (r["arm"].endswith(".eight") or r["arm"].startswith("20.raw.")):
            continue
        primary.append(r)
        print(r["side"],r["arm"],round(r["macro_auc_all"],3),r["micro"],r["fp"],r["win"],r["near_win"],
              r["tiny_hit"],r["tiny_hit1pct"],r["tiny_alert_hit"],round(r["macro_tiny_roc05"],3))
        if mode=="H01" and r["arm"] not in ("20.raw.eight","20.cell.eight","20.dc.eight","20.local.eight"):
            continue
        key=r["arm"]+"@"+str(r["side"])
        for field,unit in [("macro_auc_all","fraction"),("win","pairs/172"),("tiny_hit1pct","objects/213")]:
            items.append(metric(mode,"six-dev" if field!="win" else "G02",key,field,r[field],unit,"macro.csv"))
    dump_metrics(items)
    table("primary.csv",primary)
    save("summary.json",dict(mode=mode,index=index,objects=506,visible=172,near=163,rows=len(data),cells="pixel-centre",
                            scoring="top2 FP64; channelwise independent fit maxima, diagnostics only",
                            localization="2 highest cells and closest integer count to 1% of area; stable row-major order"))


if __name__=="__main__":
    main()
