"""A10c. Signed semantic gradient accounting on accepted A10 attribute training menus only."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import gradient_readout as gr, null_gradient as ng
from .exposure_audit import expect
from .fit_choice import save
from .locks import ROOT, digest, disk
from .records import EXP, RUNS, new
from .score_io import CODES, QUADS, NONE, check, unique_keys
from .supervision_ledger import training

PLAN_SHA = "87c2e11973de6f598196e14834f81cc586fd3c69ff97dd4e9f97db48b792cffa"
LABELS = {"type":CODES, "loc":QUADS}
PERIODS = [(0,384)] + [(i,i+96) for i in range(0,384,96)]
EPS = 1e-6


def semantic(q, tokens, labels, visible):
    """Return positions of fixed semantic IDs followed by the null, and the canonical target."""
    ids = [q["option_ids"][letter] for letter in q["letters"]]
    keys = [*labels,NONE]
    check(len(ids)==len(keys) and set(ids)==set(keys) and tokens==[ord(a)-33 for a in q["letters"]]
          and ids[q["target"]] == q["semantic_answer"] and (ids[q["target"]] != NONE)==visible,
          "semantic binding")
    return [ids.index(k) for k in keys], keys.index(q["semantic_answer"])


def menus(branch,rows):
    start = 0
    data = {k:[] for k in LABELS}
    for rec in branch["runs"]:
        path = RUNS/rec["run"]/ng.TRACE
        check(path.resolve()==path and path.parent.parent==RUNS and digest(path)==rec["files"][ng.TRACE],
              "training gradient evidence")
        end = rec["step"]*8
        with gzip.open(path,"rt") as stream:
            for row,line in zip(rows[start:end],stream,strict=True):
                item = json.loads(line,object_pairs_hook=unique_keys)
                expect(item,qids=[row["questions"][f]["question_id"] for f in ng.worker.SINGLES])
                for j,(field,labels) in enumerate(LABELS.items(),1):
                    order,y = semantic(row["questions"][field],item["tokens"][j],labels,
                                       row["visibility"]=="visible")
                    x,g = (np.asarray(item[k][j],dtype=float) for k in ("logits","gradients"))
                    check(x.shape==g.shape==(len(order),) and np.isfinite(g).all(), "trace shape")
                    data[field].append((x[order],24*g[order],y))
        start = end
    check(start==len(rows)==3072, "trace coverage")
    for field,values in data.items():
        yield field,*map(np.asarray,zip(*values))


def reconstruct(x,y):
    """Null is last. Rebuild every policy from the same forward pass, in FP64."""
    k = x.shape[1]-1
    check(y.shape==(len(x),) and np.issubdtype(y.dtype,np.integer) and np.all((y>=0)&(y<=k)), "target")
    neg = y==k
    null = np.full(len(x),k)
    ce,uniform,matched = gr.gradients(x,null)
    q = np.exp(x[:,:k]-x[:,:k].max(axis=1,keepdims=True))
    q /= q.sum(axis=1,keepdims=True)
    visible = ~neg
    ce[visible,-1] += 1
    ce[visible,y[visible]] -= 1
    shifted = ce.copy()
    shifted[visible,:k] = q[visible] - ce[visible,-1,None]/k
    shifted[visible,y[visible]] -= 1
    policies = dict(ce=ce, negative=np.where(neg[:,None],uniform,ce),
                    matched_negative=np.where(neg[:,None],matched,ce), positive=shifted,
                    both=np.where(neg[:,None],uniform,shifted))
    check(all(np.max(abs(g.sum(axis=1)))<1e-12 for g in policies.values()), "gradient sum")
    check(np.allclose(np.linalg.norm(ce,axis=1),np.linalg.norm(policies["matched_negative"],axis=1),
                      rtol=0,atol=1e-12), "matched norm")
    return policies,q


def signed(g,ce):
    """Positive logit derivative lowers the score under a direct descent step."""
    flip = (g*ce)<0
    return dict(n=len(g),positive=int((g>0).sum()),negative=int((g<0).sum()),zero=int((g==0).sum()),
                effective_pos=int((g>EPS).sum()),effective_neg=int((g < -EPS).sum()),
                lower=float(np.maximum(g,0).sum()),raise_mass=float(np.maximum(-g,0).sum()),
                ce_lower=float(np.maximum(ce,0).sum()),ce_raise=float(np.maximum(-ce,0).sum()),
                flips=int(flip.sum()),effective_flips=int((flip & (abs(g)>EPS) & (abs(ce)>EPS)).sum()))


def ranks(x):
    _,i,n = np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(n)-(n-1)/2)[i]


def spearman(x,y):
    a,b = ranks(x),ranks(y)
    if np.ptp(a)==0 or np.ptp(b)==0:
        return None
    return float(np.corrcoef(a,b)[0,1])


def rare_types(field,counts):
    return counts<=np.sort(counts)[1] if field=="type" else np.zeros(len(counts),dtype=bool)


def frequency(counts,rare,p,q):
    """Negative gradient shares, the frequency-only prediction and entropy diagnostics."""
    k = len(counts)
    total = p.sum()
    check(total>0 and counts.sum()>0 and q.shape==(len(p),k) and np.all(p>=0)
          and np.all(q>=0) and np.allclose(q.sum(axis=1),1), "frequency denominator")
    freq = counts/counts.sum()
    share = (p@q)/total
    delta = total*(1/k-share)
    predicted = total*(1/k-freq)
    signs = lambda t: np.where(abs(t)<1e-10,0,np.sign(t))
    agree = signs(delta)==signs(predicted)
    tv = abs(q-1/k).sum(axis=1)/2
    h = -(q*np.log(np.where(q>0,q,1))).sum(axis=1)/np.log(k)
    h2 = -np.log((q*q).sum(axis=1))
    factor = np.sqrt((1+np.exp(-h2))/(1+1/k))
    stats = dict(classes=k,visible=int(counts.sum()),nulls=len(p),base_total=total,
                 matched_total=float(p@factor),rho=spearman(counts,delta),
                 agree=int(agree.sum()),zero_pred=int((signs(predicted)==0).sum()),
                 zero_delta=int((signs(delta)==0).sum()),frequency_tv=abs(share-freq).sum()/2,
                 rare_n=int(rare.sum()),rare_increase=int((delta[rare]>1e-10).sum()),
                 rare_delta=delta[rare].sum() if rare.any() else None,
                 mean_entropy=float(p@h/total),entropy_tv_rho=spearman(h,tv),
                 gross_shift=float(p@tv/total),net_shift=abs(share-1/k).sum()/2)
    return stats,share,delta,predicted,agree


def balances(header,labels,rare,states,y,g,q):
    k = len(labels)
    neg,visible = y==k,y!=k
    counts = np.bincount(y[visible],minlength=k)
    p = -g["ce"][neg,k]
    stats,share,delta,predicted,agree = frequency(counts,rare,p,q[neg])
    rank = ranks(counts)
    rows = []
    for j,(code,name) in enumerate(labels.items()):
        target,other = y==j,visible & (y!=j)
        raise_mass = -g["ce"][target,j].sum()
        other_mass = g["ce"][other,j].sum()
        row = dict(header,code=code,name=name,rare=int(rare[j]),true_n=int(counts[j]),
                   true_rank=rank[j],other_n=int(other.sum()),normal_n=int((states=="normal").sum()),
                   invisible_n=int((states=="invisible").sum()),truth_share=counts[j]/counts.sum(),
                   ce_null_share=share[j],true_raise=raise_mass,other_lower=other_mass)
        for key in ("ce","negative","matched_negative"):
            derivative = g[key][:,j]
            normal = derivative[states=="normal"].sum()
            invisible = derivative[states=="invisible"].sum()
            mass = normal+invisible
            denom = mass+other_mass
            row.update({key+"_normal":normal,key+"_invisible":invisible,key+"_null":mass,
                        key+"_ratio":raise_mass/denom if denom>0 else None})
        row.update(delta=row["negative_null"]-row["ce_null"],
                   matched_delta=row["matched_negative_null"]-row["ce_null"],
                   freq_prediction=predicted[j],sign_match=int(agree[j]))
        check(abs(row["delta"]-delta[j])<1e-10 and
              abs(row["matched_negative_null"]-stats["matched_total"]/k)<1e-10, "mass identity")
        rows.append(row)
    return sorted(rows,key=lambda r:(r["true_n"],r["code"])),dict(header,**stats)


def collect(branches,rows):
    states = np.asarray([r["visibility"] for r in rows])
    check(all(Counter(states[i:i+8])==dict(normal=2,visible=4,invisible=2) for i in range(0,len(rows),8)),
          "training composition")
    balance,relations,signs,errors,raw = [],[],[],{},{}
    for label,b in sorted(branches.items()):
        mode = b["mode"]
        for field,x,observed,y in menus(b,rows):
            labels = LABELS[field]
            k = len(labels)
            check(np.array_equal(y<k,states=="visible"), "truth mapping")
            rare = rare_types(field,np.bincount(y,minlength=k+1)[:k])
            g,q = reconstruct(x,y)
            key = label+"_"+field
            err = float(abs(g[mode]-observed).max())
            check(err<EPS, "gradient mismatch "+key)
            errors[key] = err
            raw[key+"_trace"],raw[key+"_ce"],raw[key+"_target"] = observed,g["ce"],y
            for start,end in PERIODS:
                s = slice(start*8,end*8)
                header = dict(label=label,arch=b["arch"],trajectory=mode,field=field,first=start+1,last=end)
                if mode in ("negative","matched_negative"):
                    stats,rel = balances(header,labels,rare,states[s],y[s],{k:v[s] for k,v in g.items()},q[s])
                    balance.extend(stats)
                    relations.append(rel)
                for j,(code,name) in enumerate(labels.items()):
                    masks = dict(truth=y[s]==j,other=(y[s]!=j)&(y[s]<k),normal=states[s]=="normal",
                                 invisible=states[s]=="invisible")
                    check(sum(int(mask.sum()) for mask in masks.values())==8*(end-start), "partition")
                    for group,mask in masks.items():
                        amounts = signed(observed[s,j][mask],g["ce"][s,j][mask])
                        signs.append(dict(header,code=code,name=name,group=group,**amounts))
        print(label,"verified",flush=True)
    return balance,relations,signs,errors,raw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    d = ap.parse_args().out
    start = time.monotonic()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU only")
    check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists(), "fresh output")
    disk(1<<26)
    plan = (EXP/"records/GRADIENT-SEMANTIC.md").read_bytes()
    check(sha256(plan[:2538]).hexdigest()==PLAN_SHA, "comparison lock")
    branches,manifest = gr.accepted()
    balance,relations,signs,errors,raw = collect(branches,training(ng.PANEL.stem))
    check((len(balance),len(relations),len(signs))==(240,40,1920), "summary coverage")
    d.mkdir()
    save(d,"gradient_semantic",balance)
    save(d,"gradient_semantic_frequency",relations)
    save(d,"gradient_semantic_signs",signs)
    np.savez_compressed(d/"derivatives.npz",**raw)
    new(d/"summary.json",dict(command=sys.orig_argv,cpu=sorted(os.sched_getaffinity(0)),
        host=os.uname().nodename,python=sys.version,numpy=np.__version__,plan=PLAN_SHA,
        account=str(gr.ACCOUNT),account_sha256=gr.ACCOUNT_SHA,manifest=manifest,
        semantic_order={field:[*labels,NONE] for field,labels in LABELS.items()},
        traces={label:[dict(run=r["run"],trace_sha256=r["files"][ng.TRACE]) for r in b["runs"]]
                for label,b in branches.items()},max_abs_errors=errors,effective_threshold=EPS,
        modules={f:digest(EXP/f) for f in ("lt/gradient_semantic.py","lt/gradient_readout.py",
                 "lt/score_io.py","lt/supervision_ledger.py","lt/null_gradient.py","lt/fit_choice.py",
                 "tests/test_gradient_semantic.py")},elapsed=time.monotonic()-start,
        outputs={f.name:digest(f) for f in sorted(d.iterdir())}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
