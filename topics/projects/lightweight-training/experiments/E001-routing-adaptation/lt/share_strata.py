"""K5b. Exact disjoint decomposition of two-order AUROC on the locked K5 panel."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import sys

import numpy as np

from . import share_order_audit as k5
from .control_score import digest, read
from .locks import ROOT
from .pixel_audit import save
from .score_io import check, load_predictions

SOURCE = ROOT/"scores/share-order-audit-20261228T051229Z-gpu41-62622f01-4bbc-4578-95a6-e999014d53f9"
ANCHOR = "2422f852737202731a6445201af61dc8bd5410b6dd72bc2219665726f6a6f3fc"
BASES = ("DD","CC","C4")
PARTS = ("other_product","same_product_other_camera","same_cell")


def collect():
    check(digest(SOURCE/"summary.json")==ANCHOR,"K5 source")
    s = read(SOURCE/"summary.json")
    check(s["groups"]==581 and digest(Path(k5.__file__))==s["code"] and
          all(digest(SOURCE/f)==h for f,h in s["outputs"].items()) and
          all(digest(k5.EXP/"lt"/(name+".py"))==h for name,h in s["dependencies"].items()),
          "changed K5 audit")
    files,ordered = [],{}
    panels,rows = k5.o5.panels(ROOT/"manifests",files)
    for j in s["runs"]:
        d = ROOT/"runs"/j["receipt"]["run"]
        c,ledger,ev = k5.receipt(d,"eval")
        check(j["receipt"]==ev and j["record"]["run_id"]==d.name and not j["invalid"] and
              digest(d/"pred.jsonl")==ledger["pred.jsonl"]["sha256"]==j["record"]["hashes"]["pred.jsonl"],
              "K5 registration or predictions")
        k5.spec.validate(c)
        route,order = c["key_share"],c["share_order"]
        w = c["adapter"].removeprefix("k5_")
        check(c["label"]==f"K5-{w}-{route}-{order}" and (w,route,order) not in ordered,"order grid")
        data = [r for panel in c["panels"] for r in panels[panel]]
        check([r["view_id"] for r in data]==[r["view_id"] for r in rows] and
              len({r["questions"]["vis"]["prompt"] for r in data})==1,"order or question")
        expected = {r["questions"]["vis"]["question_id"]:(r,"vis",r["questions"]["vis"]) for r in data}
        arms = load_predictions([d/"pred.jsonl"],expected,files)
        scores = {}
        for arm in (*BASES,"CL"):
            pred = arms[c["adapter"],route+"__"+arm]
            values = []
            for qid,(r,_,q) in expected.items():
                p = pred[qid]
                check(p["run_id"]==d.name and p["object_id"]==r["object_id"] and
                      p["option_order"]==[q["option_ids"][x] for x in q["letters"]],"answer order")
                logits = dict(zip(p["option_order"],p["logits"],strict=True))
                values.append(logits["Yes"]-logits["No"])
            scores[arm] = np.array(values)
        ordered[w,route,order] = scores
    check(len(ordered)==8 and all(f in s["files"] for f in files),"K5 source files")
    scores = {(w,r,a):np.mean([ordered[w,r,o][a] for o in k5.ORDERS],axis=0)
              for w in k5.WEIGHTS for r in k5.ROUTES for a in (*BASES,"CL")}
    return rows,scores,dict(files=files,runs=[r["receipt"] for r in s["runs"]])


def partition(rows):
    state = np.array([r["visibility"] for r in rows])
    products,g = np.unique([r["category"] for r in rows],return_inverse=True)
    camera = np.array([r["camera"] for r in rows])
    support = np.array([r["support_view_ids"][0] for r in rows])
    pos,neg = np.flatnonzero(state=="visible"),np.flatnonzero(state!="visible")
    i,j = np.repeat(pos,len(neg)),np.tile(neg,len(pos))
    part = np.where(g[i]!=g[j],0,np.where(camera[i]!=camera[j],1,2))
    check(np.array_equal(part==2,support[i]==support[j]),"support not equivalent to cell")
    return state,products,g,i,j,part


def credit(x):
    return (x>0).astype(float)+.5*(x==0)


def shifts(old,new,g,i,j):
    """Add the product mean shift before or after residual changes. Preserve exact ties."""
    n = np.bincount(g)
    scale = max(float(v).as_integer_ratio()[1] for arr in (old,new) for v in arr)
    x,y = old*scale,new*scale
    check(max(abs(x).max(),abs(y).max())*max(n)**2*8<2**52,"integer range")
    x,y = x.astype(np.int64),y.astype(np.int64)
    total = np.zeros(len(n),dtype=np.int64)
    np.add.at(total,g,y-x)
    a,b = g[i],g[j]
    factor = n[a]*n[b]
    mean = total[a]*n[b]-total[b]*n[a]
    before,after = (x[i]-x[j])*factor,(y[i]-y[j])*factor
    u,v = credit(before),credit(after)
    only = credit(before+mean)-u
    residual = credit(after-mean)-u
    shift = (only+v-u-residual)/2
    check((mean[a==b]==0).all() and (shift[a==b]==0).all(),"invariant within product")
    return np.stack([u,v,v-u,only,residual,shift,v-u-shift],axis=1),total/scale/n


COLUMNS = ("before","after","delta","shift_only","residual_only","mean_part","residual_part",
           "cell_shift_only","cell_residual_only","cell_mean_part","cell_residual_part")


def multiplicities(ids,draws,seed):
    labels = np.unique(ids)
    n = len(labels)
    check(n>0,"empty cluster sample")
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),draws)


def replicate(x,a,b,weights):
    """Aggregate ordered pairs by both product IDs. The diagonal uses multiplicity squared."""
    p = weights.shape[1]
    ids = p*a+b
    sums = np.stack([np.bincount(ids,weights=t,minlength=p*p) for t in x.T],axis=1)
    counts = np.bincount(ids,minlength=p*p)
    mass = (weights[:,:,None]*weights[:,None,:]).reshape(len(weights),-1)
    return mass@counts,mass@sums


def once(x,ids,draws,seed):
    labels,g = np.unique(ids,return_inverse=True)
    counts = np.bincount(g)
    samples = multiplicities(labels,draws,seed)
    totals = np.stack([np.bincount(g,weights=t) for t in x.T],axis=1)
    return (samples@totals)/(samples@counts)[:,None]


def interval(data):
    return np.percentile(data,[2.5,97.5],axis=0)


def results(data,g,i,j,part,draws,seed):
    a,b = g[i],g[j]
    weights = multiplicities(g,draws,seed)
    total,baseline = replicate(data,a,b,weights)
    check((total>0).all(),"bootstrap without an endpoint")
    check(np.array_equal(baseline[:,2],baseline[:,1]-baseline[:,0]),"mass error")
    reconstructed = np.zeros_like(baseline)
    for name,mask in [("all",np.ones(len(part),bool)),*((n,part==r) for r,n in enumerate(PARTS)),
                      ("same_product",a==b)]:
        x = data[mask]
        check(len(x)>0,"empty stratum")
        n,sums = replicate(x,a[mask],b[mask],weights)
        if name in PARTS:
            reconstructed += sums
        valid = n>0
        ci = interval(sums[valid]/n[valid,None])
        share = len(x)/len(data)
        contribution_ci = interval(sums/total[:,None])
        common = dict(stratum=name,pairs=len(x),groups=len(np.unique(np.r_[i[mask],j[mask]])),
                      max_reuse=max(Counter(np.r_[i[mask],j[mask]]).values()),
                      products=len(np.unique(np.r_[a[mask],b[mask]])),weight=share,
                      improved=int((x[:,2]>0).sum()),worsened=int((x[:,2]<0).sum()),
                      reps=int(valid.sum()))
        lo1,hi1 = (None,None) if name in ("all","other_product") else interval(
            once(x[:,2:3],a[mask],draws,seed)[:,0])
        record = dict(**common,lo_once=lo1,hi_once=hi1)
        for h,col in enumerate(COLUMNS[:data.shape[1]]):
            record[col] = x[:,h].mean()
            record[col+"_lo"],record[col+"_hi"] = ci[:,h]
        record.update(contribution=share*record["delta"],contribution_lo=contribution_ci[0,2],
                      contribution_hi=contribution_ci[1,2])
        yield record
    check(np.array_equal(baseline,reconstructed),"bootstrap decomposition")


def recouple(x,g,i,j,matched,draws,seed):
    """Keep each endpoint occurrence, compare original edges to all independent crossings."""
    left,right = i[matched],j[matched]
    check(np.array_equal(g[left],g[right]),"paired product")
    products,group = np.unique(g[left],return_inverse=True)
    m = len(left)
    counts = np.bincount(group)
    w = multiplicities(products,draws,seed)
    size = w@counts
    direct = x[matched]
    original = once(direct,g[left],draws,seed)
    occurrence = np.bincount(left,minlength=len(g))[i]*np.bincount(right,minlength=len(g))[j]
    use = occurrence>0
    a,b = [np.searchsorted(products,g[idx[use]]) for idx in (i,j)]
    mass = occurrence[use]
    check(mass.sum()==m*m,"crossed multiplicity")
    samples = np.column_stack((mass,x[use]*mass[:,None]))
    _,sums = replicate(samples,a,b,w)
    check(np.array_equal(sums[:,0],size**2),"crossed bootstrap multiplicity")
    independent = sums[:,1:]/sums[:,:1]
    point = np.average(x[use],axis=0,weights=mass)
    check(abs(point[-1]-direct[:,-1].mean())<1e-12 and
          np.allclose(independent[:,-1],original[:,-1],rtol=0,atol=1e-12),"marginal mismatch")
    lo,hi = interval(independent[:,2]-original[:,2])
    independent_ci = interval(independent[:,2])
    direct_ci = interval(original[:,2])
    gap_ci = interval(original[:,-1])
    return dict(products=len(products),groups=len(set(left)|set(right)),pairs=m,crossed=m*m,
                distinct_crossed=int(use.sum()),cross_before=point[0],cross_after=point[1],
                crossed_delta=point[2],cross_lo=independent_ci[0],cross_hi=independent_ci[1],
                paired_delta=direct[:,2].mean(),paired_lo=direct_ci[0],paired_hi=direct_ci[1],
                cross_minus_paired=point[2]-direct[:,2].mean(),lo=lo,hi=hi,
                margin_gain=point[-1],margin_gain_lo=gap_ci[0],margin_gain_hi=gap_ci[1])


def anchors():
    def table(file,field):
        with (SOURCE/file).open() as stream:
            return {(s["subset"],s["train"],s["route"],s[field],s["metric"]):s for s in csv.DictReader(stream)
                    if s["panel"]=="pooled" and s["metric"] in ("auc","pair_auc","pair_gap")}
    return table("effects.csv","effect"),table("levels.csv","arm")


def verify(head,main,matched,cross,refs):
    effects,levels = refs
    key = head["negative"],head["train"],head["route"]
    errors = []
    for result,metric,interval_fields in ((main,"auc",("delta_lo","delta_hi")),
                                          (matched,"pair_auc",("lo_once","hi_once"))):
        lab = head["effect"]
        src = effects[key+(lab,metric)]
        for field,col in zip(("delta","lo","hi"),("delta",*interval_fields),strict=True):
            errors.append(abs(result[col]-float(src[field])))
        for arm,col in zip(lab.split("-"),("after","before"),strict=True):
            errors.append(abs(result[col]-float(levels[key+(arm,metric)]["value"])))
        if metric=="pair_auc":
            check(all(result[b]==int(src[a]) for a,b in (("n","pairs"),("groups","groups"),
                  ("up","improved"),("down","worsened"),("max_reuse","max_reuse"))),"edge counts")
    ref = effects[key+(head["effect"],"pair_gap")]
    errors += [abs(cross["margin_gain"]-float(ref["delta"])),
               abs(cross["paired_delta"]-matched["delta"])]
    check(max(errors)<1e-12,"K5 levels, effects or intervals")
    return max(errors)


def run(out):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.sched_getaffinity(0)<=set(range(28,32)) and
          out.resolve().parent==ROOT/"scores" and out.name.startswith("share-strata-")
          and not out.exists(),"CPU allocation or output")
    rows,scores,meta = collect()
    state,products,g,i,j,part = partition(rows)
    _,cells = np.unique([r["support_view_ids"][0] for r in rows],return_inverse=True)
    pairs,_ = k5.o5.edges(rows,"vis")
    actual = {tuple(sorted(t)) for t in zip(i[part==2],j[part==2],strict=True)}
    check(actual==set(map(tuple,pairs)) and len(actual)==775 and len(i)==84318,"matched population")
    refs = anchors()
    draws,seed = 2000,20261228
    effects,coupled,by_product,errors = [],[],[],[]
    for w in k5.WEIGHTS:
        for r in k5.ROUTES:
            for base in BASES:
                old,new = scores[w,r,base],scores[w,r,"CL"]
                x,mu = shifts(old,new,g,i,j)
                y,_ = shifts(old,new,cells,i,j)
                data = np.column_stack((x,y[:,3:]))
                header = dict(train=w,route=r,effect="CL-"+base)
                for idx,label in enumerate(products):
                    m = g==idx
                    by_product.append(dict(**header,product=label,n=int(m.sum()),mean_gain=mu[idx],
                                           **{k:int((m&(state==k)).sum()) for k in ("visible","normal","invisible")}))
                for neg in ("both","normal","invisible"):
                    keep = state[j]!="visible" if neg=="both" else state[j]==neg
                    head = dict(**header,negative=neg)
                    block = list(results(data[keep],g,i[keep],j[keep],part[keep],draws,seed))
                    check(abs(sum(z["contribution"] for z in block[1:4])-block[0]["delta"])<1e-12,
                          "stratum contributions")
                    raw = np.column_stack((x[:,:3],(new-old)[i]-(new-old)[j]))
                    cross = recouple(raw[keep],g,i[keep],j[keep],part[keep]==2,draws,seed)
                    errors.append(verify(head,block[0],block[3],cross,refs))
                    effects.extend(dict(**head,**z) for z in block)
                    coupled.append(dict(**head,**cross))
            print(w,r,"passed",flush=True)
    meta.update(command=[sys.executable,*sys.argv],code=digest(Path(__file__)),source=str(SOURCE),
                source_sha256=ANCHOR,draws=draws,seed=seed,products=len(products),groups=len(rows),
                states=dict(Counter(state)),cells=len(set(cells)),pairs=len(i),matched=len(pairs),
                conditions=len(errors),max_anchor_error=max(errors),verified=True)
    save(out,dict(strata=effects,recoupling=coupled,product=by_product),meta)
    print(out,digest(out/"summary.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args().out)
