"""Paired diagnostics for scores, alerts, and localization on six dev products."""
import numpy as np
from common import EXPAND
from contrast.score import P
from scale.score import alerts,compare
from support.area import score
from vision.analyze import reduce


def record(p,side,rows,g,counts,mat,key,k,**fields):
    d,obs=score(p,side,rows,g,counts,mat,key,k)
    z=reduce(mat,k)
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    b=z[tiny,None]>z[neg]
    w=alerts(b,14)
    obs.update(beats=b,all_pos=z[pos]>d["cut"])
    d.update(m14=w.mean(),m14_hit=(w*obs["hit"]).mean(),
             m19_tiny=alerts(b,19).sum() if p in EXPAND else None,
             normal_ties=len(neg)-len(np.unique(z[neg])),**fields)
    return d,obs


def effect(left,right):
    a,u=left
    b,v=right
    row=compare(u,v)
    assert abs(row["m14_diff"]-(b["m14"]-a["m14"]))<1.e-10
    common=alerts(u["beats"]&v["beats"],14)*u["hit"]*v["hit"]
    for x,name in [(v,"up"),(u,"down")]:
        alert=alerts(x["beats"],14)
        row["joint_"+name]=(alert*x["hit"]-common).sum()
    assert abs(row["joint_up"]-row["joint_down"]-a["n_tiny"]*(b["m14_hit"]-a["m14_hit"]))<1.e-8
    row["tp_up"]=int((v["all_pos"]&~u["all_pos"]).sum())
    row["tp_down"]=int((u["all_pos"]&~v["all_pos"]).sum())
    for k in ("auc_all","tiny_roc05","tiny_pixel","m14_hit","win","tie","near_win","near_tie"):
        row["delta_"+k]=b[k]-a[k]
    return row


def check(parts):
    assert len(parts)==6 and {r["product"] for r in parts}==set(P)


def macro(parts,common):
    check(parts)
    d={k:parts[0][k] for k in common}
    for k in "n_pos n_neg n_tiny tp micro fp win tie near_win near_tie tiny_hit tiny_hit_alert null normal_ties".split():
        d[k]=sum(r[k] for r in parts)
    for k in "auc_all tiny_roc05 tiny_pixel m14 m14_hit v_norm h_norm".split():
        d[k]=np.mean([r[k] for r in parts])
    d["expand_m19"]=sum(r["m19_tiny"] for r in parts if r["product"] in EXPAND)
    assert (d["n_tiny"],d["n_pos"],d["n_neg"])==(213,275,231)
    return d


def pooled(parts,common):
    check(parts)
    d={k:parts[0][k] for k in common}
    for k in ("m14_up m14_down m14_hit_up m14_hit_down joint_up joint_down micro_up micro_down tp_up tp_down "
              "hit_up hit_down both_up both_down fp_up fp_down delta_win delta_tie delta_near_win delta_near_tie").split():
        d[k]=sum(r[k] for r in parts)
    for k in ("m14_diff","delta_auc_all","delta_tiny_roc05","delta_tiny_pixel","delta_m14_hit"):
        values=np.array([r[k] for r in parts])
        d[k]=values.mean()
        if k in ("m14_diff","delta_tiny_roc05","delta_m14_hit"):
            lo=(values.sum()-values)/5
            d[k+"_min"]=lo.min()
            d[k+"_max"]=lo.max()
    d["no_usb_m14"]=np.mean([r["m14_diff"] for r in parts if r["product"]!="usb_adaptor"])
    d["positive_products"]=sum(r["m14_diff"]>1.e-12 for r in parts)
    d["negative_products"]=sum(r["m14_diff"]< -1.e-12 for r in parts)
    return d
