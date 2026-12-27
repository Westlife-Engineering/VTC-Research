"""Prespecified acquisition-control diagnostics for E01/E02 and G02.

Visible-vs-hidden requires matched NG objects and does not estimate specificity.
Equal size primary comparisons use the visible subset with a hidden match.
"""
import json
import csv
import numpy as np
from common import PRODUCTS, EXPAND, OUT, auc, cutoff, paired, parent_file, product_rows, read_jsonl, save
from vision.analyze import load_grid, reduce


def cross(a, b):
    if len(a)==0 or len(b)==0:
        return None
    return auc(np.r_[a,b],np.r_[np.ones(len(a)),np.zeros(len(b))])


def control_metrics(positive, negative, visible, hidden, fit, tiny, matched_tiny, close):
    """All arrays in object order. Hidden is paired one-to-one with visible."""
    c=cutoff(fit)
    assert np.isfinite(np.concatenate([positive,negative,visible,hidden,fit])).all()
    result=dict(auc_all=cross(positive,negative),n_pos=len(positive),n_neg=len(negative),n_tiny=int(sum(tiny)),
                tp=int((positive>c).sum()),micro=int((positive[tiny]>c).sum()),fp=int((negative>c).sum()),cut=c)
    for tag,take in [("",np.ones(len(hidden),bool)), ("near_",close),("tiny_",matched_tiny)]:
        h=hidden[take]
        v=visible[take]
        assert len(v)==len(h)
        win=int((v>h).sum())
        tie=int((v==h).sum())
        state=dict(n=len(h),v_norm=cross(v,negative),h_norm=cross(h,negative),v_h=cross(v,h),
                   win=win,tie=tie,loss=len(v)-win-tie,concordance=(win+.5*tie)/len(h) if len(h) else None,
                   v_alert=int((v>c).sum()),h_alert=int((h>c).sum()),v_only=int(((v>c)&(h<=c)).sum()),
                   h_only=int(((v<=c)&(h>c)).sum()))
        result.update({tag+k:x for k,x in state.items()})
    return result


def sample_groups(product):
    matched=product_rows(product,"visibility",roles=("hidden",))["hidden"]
    parts=product_rows(product,"manifest" if product in PRODUCTS else "extension")
    rows=parts["fit"]+parts["dev"]
    dev_ix={r["id"]:j for j,r in enumerate(rows) if r["role"]=="dev"}
    assert all(rows[dev_ix[q["matched_id"]]]["label"] and q["object_anomalous"] for q in matched)
    assert len({q["matched_id"] for q in matched})==len(matched)
    ix=np.array([dev_ix[q["matched_id"]] for q in matched])
    pos=np.array([i for i,r in enumerate(rows) if r["role"]=="dev" and r["label"]])
    neg=np.array([i for i,r in enumerate(rows) if r["role"]=="dev" and not r["label"]])
    tiny=np.array([r["tiny"] for r in rows],dtype=bool)
    close=np.array([r["time_gap"]<=300 for r in matched],dtype=bool)
    return rows, matched, dict(nfit=len(parts["fit"]),pos=pos,neg=neg,tiny=tiny,ix=ix,close=close)


def summary(z,h,nfit,pos,neg,tiny,ix,close):
    return control_metrics(z[pos],z[neg],z[ix],h,z[:nfit],tiny[pos],tiny[ix],close)


def load_matched(run,side):
    cfg=json.loads(parent_file(run,"summary.json").read_text())
    source=cfg["sizes"][str(side)]["parent"]
    product,resolution,split,values,names,x=load_grid(source)
    assert resolution==side and product==cfg["product"]
    rows,matched,groups=sample_groups(product)
    paired(values,rows)
    hidden=read_jsonl(parent_file(run,f"hidden-{side}.jsonl"))
    paired(hidden,matched)
    assert [r["matched_id"] for r in hidden]==[r["matched_id"] for r in matched]
    h=np.load(parent_file(run,f"hidden-{side}.npy"),allow_pickle=False)
    assert x.shape[1:]==h.shape[1:] and h.shape[0]==len(matched) and np.isfinite(h).all()
    return product,rows,matched,groups,names,x,h,values,hidden


def write_table(name,rows):
    with (OUT/name).open("w") as f:
        csvout=csv.DictWriter(f,fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def main():
    runs=json.loads((OUT/"config.json").read_text())["parent_run_ids"]
    data=[]
    indexes={}
    for run in runs:
        for side in [392,672,1008]:
            p,rows,matched,g,names,x,h,v,w=load_matched(run,side)
            assert indexes.setdefault(p,run)==run
            def add(key,z,a):
                data.append(dict(product=p,side=side,arm=key,**summary(z,a,**g)))
            add("lm",np.array([s["lm"]["score"] for s in v]),np.array([s["lm"]["score"] for s in w]))
            z=reduce(x,2)
            a=reduce(h,2)
            for i,key in enumerate(names):
                add(key,z[:,i],a[:,i])
            save(f"pairs-{p}-{side}.json",dict(ids=[r["id"] for r in rows],controls=[r["id"] for r in matched],
                                              columns=names,x=z.tolist(),h=a.tolist()))
    assert set(indexes)==set(PRODUCTS+EXPAND)
    write_table("all.csv",data)
    focus={"lm","b16p.near","b16c.near","b20p.near","b24p.near","b24c.near","m.near"}
    shortlist=[r for r in data if r["arm"] in focus]
    write_table("primary.csv",shortlist)
    total=[]
    for side in [392,672,1008]:
        for key in sorted(focus):
            q=[r for r in shortlist if r["side"]==side and r["arm"]==key]
            assert len(q)==6
            counts=["n_pos","n_neg","n_tiny","tp","micro","fp","n","win","tie","loss","v_only","h_only",
                    "near_n","near_win","near_tie","near_loss","near_v_only","near_h_only"]
            row=dict(side=side,arm=key,**{name:sum(r[name] for r in q) for name in counts},
                     **{f"macro_{name}":float(np.mean([r[name] for r in q])) for name in
                        ("auc_all","v_norm","h_norm","v_h","concordance","near_concordance")})
            total.append(row)
            print(side,key,*(f"{row['macro_'+k]:.3f}" for k in ("auc_all","v_norm","h_norm","v_h","concordance")),
                  row["win"],row["tie"],row["near_win"],row["near_n"])
    write_table("macro.csv",total)
    assert all(r["n"]==172 and r["near_n"]==163 for r in total)
    save("summary.json",dict(index=indexes,comparisons=len(data),matched=172,within_300=163,
                             estimand="NG view visibility, no held-out or clean-negative use of hidden controls"))


if __name__=="__main__":
    main()
