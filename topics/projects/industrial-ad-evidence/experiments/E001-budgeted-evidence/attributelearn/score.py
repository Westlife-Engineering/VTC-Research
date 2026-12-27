"""PF02. Pair by source digest, with OF baseline transcripts re-opened only after inference."""
from collections import defaultdict
import csv

import numpy as np

from amend.panel import SETS
from attributelearn.design import LOSSES,partition
from attributelearn.geometry import AXES,KEYS,analyze,whole
from attributelearn.read import weights
from common import parent_file,read_jsonl,save
from scorecard import dump_metrics,metric,parents,read,table

ARMS = ("full","mean",*LOSSES)


def audit(model,ids,panel):
    seen = set()
    data = defaultdict(lambda:{k:{} for k in ARMS})
    checks,paths = [],[]
    for fold,rid in enumerate(ids):
        r = read(rid)
        assert r["model"]==model and r["fold"]==fold and r["n"]==24
        assert r["inputs"][0]==panel and r["keys"]==list(KEYS)
        cats,pics,by,rec = partition(r["inputs"],model,fold,False)
        fit = weights(r["inputs"],model,fold,{q["sha256"] for q in pics})
        assert fit==r["fit_ids"] and cats==tuple(r["categories"])
        # Hash and source-name checks ensure that every held photo is distinct from this fold's fit set.
        orig = read(panel)["inputs"]
        k = 1 if model=="3B" else 3
        prev = {x["ticket"]:x for z in orig[k:k+2] for x in read_jsonl(parent_file(z,"edits.jsonl"))}
        assert len(prev)==72
        stats = defaultdict(list)
        for row,q in zip(read_jsonl(parent_file(rid,"answers.jsonl")),pics,strict=True):
            t = row["ticket"]
            c = q["category"]
            assert t==q["ticket"] and q["sha256"]==row["digest"]==prev[t]["image"] and t not in seen
            seen.add(t)
            assert list(row["arms"])==list(ARMS)
            assert row["templates"]=={a:rec[t]["template"][a] for a in KEYS}
            for key in ARMS:
                z = row["arms"][key]
                assert z["ids"]==(list(range(196)) if key=="full" else rec[t]["ids"])
                assert tuple(z["answers"])==KEYS
                cell = (by[t]["code"],by[t]["rep"])
                assert cell not in data[c][key]
                data[c][key][cell] = z["answers"]
                if key in ("full","mean"):
                    a = prev[t]["arms"][key]
                    assert z["content"]==a["content"] and z["ids"]==a["ids"]
                    for name,b in z["answers"].items():
                        old = a["answers"][name]
                        err = max(abs(x-y) for x,y in zip(old["scores"],b["scores"],strict=True))
                        stats[key].append((b["tokens"]==old["tokens"],err,b["raw"]==old["raw"]))
                else:
                    assert np.isfinite(z["delta"]) and z["delta"]>0
                    stats[key].append(z["delta"])
        for a in ("full","mean"):
            v = np.asarray(stats[a])
            assert len(v)==144
            checks.append(dict(model=model,fold=fold,arm=a,n=len(v),exact_seq=int(v[:,0].sum()),
                exact_text=int(v[:,2].sum()),exact_scores=int((v[:,1]==0).sum()),max_error=v[:,1].max()))
        for a in LOSSES:
            curve = list(csv.DictReader(parent_file(fit[a],"train.csv").read_text().splitlines()))
            assert len(curve)==96 and [int(z["step"]) for z in curve]==list(range(96))
            for e in (0,1):
                train = [z for z in curve if int(z["epoch"])==e]
                assert len(train)==48 and not set(cats)&{z["category"] for z in train}
                means = {k:np.mean([float(z[k]) for z in train]) for k in ("loss","gap","unasked","grad")}
                paths.append(dict(model=model,fold=fold,arm=a,epoch=e,n=len(train),
                    delta_held=np.mean(stats[a]),**means))
    assert set(data)==set(SETS) and len(seen)==72
    return data,checks,paths


def calc(model,data,arms=ARMS):
    feats,allq,moves,co = [],[],[],[]
    for c in SETS:
        rows = data[c]
        for a in arms:
            assert len(rows[a])==12
            allq.append(dict(model=model,category=c,arm=a,**whole(rows[a])))
        outcome = defaultdict(dict)
        for axis in AXES:
            for a in arms:
                g,v = analyze(rows[a],axis)
                outcome[a][axis] = v
                feats.append(dict(model=model,category=c,arm=a,axis=axis,**g))
            mean,full = (outcome[a][axis] for a in ("mean","full"))
            for a in arms:
                v = outcome[a][axis]
                shift = v["gap"]-mean["gap"]
                residual = shift-shift.mean((0,1,2),keepdims=True)
                assert residual.shape==(2,2,3,2)
                t = dict(model=model,category=c,arm=a,axis=axis,changed=int((v["p"]!=mean["p"]).sum()),
                       agrees_full=int((v["p"]==full["p"]).sum()),
                       shift_rms=np.sqrt(np.mean(shift**2)),resid_rms=np.sqrt(np.mean(residual**2)),
                       err_full=np.mean(np.abs(v["gap"]-full["gap"])),
                       err_contrast=np.mean(np.abs(np.diff(v["gap"]-full["gap"],axis=0)))/2)
                for k in ("hit","direction","four"):
                    t["gain_"+k] = int((v[k]&~mean[k]).sum())
                    t["loss_"+k] = int((~v[k]&mean[k]).sum())
                    assert v[k].sum()-mean[k].sum()==t["gain_"+k]-t["loss_"+k]
                moves.append(t)
        for a in arms:
            def out(arm,axis):
                v = outcome[arm][axis]["hit"]
                if axis.endswith("where"):
                    v = v.transpose(1,0,2,3)
                return v
            # Align the two bit predictions back to defect, side, replicate, order.
            def correct(arm):
                return (out(arm,"kind"),out(arm,"where"),out(arm,"joint_kind")&out(arm,"joint_where"))
            b,curr = correct("mean"),correct(a)
            k,w,j = curr
            assert whole(rows[a])["joint"]==j.sum() and whole(rows[a])["fields"]==(k&w).sum()
            dk,dw,dj = [z.astype(int)-y.astype(int) for z,y in zip(curr,b,strict=True)]
            both_delta = (k&w).astype(int)-(b[0]&b[1]).astype(int)
            co.append(dict(model=model,category=c,arm=a,n=24,
                neither=int((~k&~w).sum()),kind_only=int((k&~w).sum()),where_only=int((~k&w).sum()),
                fields=int((k&w).sum()),joint=int(j.sum()),joint_only=int((j&~(k&w)).sum()),
                fields_only=int((~j&k&w).sum()),opposed=int((dk*dw<0).sum()),
                both_gain=int(((dk>0)&(dw>0)).sum()),both_loss=int(((dk<0)&(dw<0)).sum()),
                fields_gain=int((both_delta>0).sum()),fields_loss=int((both_delta<0).sum()),
                joint_gain=int((dj>0).sum()),joint_loss=int((dj<0).sum())))
    return feats,allq,moves,co


def summary(rows,arms=ARMS):
    out = []
    for a in arms:
        for axis in AXES:
            g = [t for t in rows if t["arm"]==a and t["axis"]==axis]
            assert len(g)==6
            h = dict(model=g[0]["model"],arm=a,axis=axis)
            for k in ("n","valid","strict","hit","both","pairs","direction","reverse","either_tie","four"):
                h[k] = sum(t[k] for t in g)
            for k in ("effect","offset","order","other","interaction","within_rms","abs_signal","abs_unasked","abs_within"):
                h[k if k in ("effect","within_rms","abs_signal","abs_unasked","abs_within") else "abs_"+k] = np.mean(
                    [t[k] if k=="effect" else abs(t[k]) for t in g])
            out.append(h)
    return out


def main():
    ids = parents()
    model = read(ids[1])["model"]
    d,checks,paths = audit(model,ids[1:4],ids[0])
    feats,reports,moves,co = calc(model,d)
    scores = summary(feats)
    for key,u in (("audit",checks),("fits",paths),("geometry",feats),("summary",scores),
                  ("reports",reports),("changes",moves),("shared",co)):
        table(key+".csv",u)
    dump_metrics([metric("OF omitted products "+model+" "+r["axis"],"mmad",r["arm"],
        "hit",r["hit"],"answers","summary.csv") for r in scores])
    save("summary.json",dict(inputs=ids,n=72,model=model,arms=ARMS,axes=AXES))


if __name__=="__main__":
    main()
