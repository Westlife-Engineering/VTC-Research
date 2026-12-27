"""RG01. Perfect one-field replacement after the native decision, no redrafting."""
import csv
from itertools import product

import numpy as np

from amend.inventory import side
from amend.panel import SETS, select
from askfield.design import ARMS, CAP, KEYS, jobs, letter, prompts
from common import parent_file, read_jsonl, save
from multitask.release import BOX, load
from scorecard import dump_metrics, metric, parents, read, table

SEED = 2712
REPS = 4096


def truth(panel):
    labels = read_jsonl(parent_file(panel, "labels.jsonl"))
    assert labels == select(read(panel)["inputs"][0])
    # Downstream arrays assume this exact product/cell/item order.
    assert [(r["category"],r["defect"],r["where"],r["order"]) for r in labels] == list(
        product(SETS,range(2),range(2),range(3)))
    boxes = load("mmad_bbox.json", BOX)
    for t in labels:
        axis, _, names, _ = SETS[t["category"]]
        assert t["uid"].split("/")[-2] == names[t["defect"]]
        box = boxes[t["uid"]]
        assert len(box["gt_boxes"]) == 1 and side(box,axis)[0] == 2*t["where"]-1
    return labels


def parse(a, swap, tokens):
    assert 0 < len(a["tokens"]) <= CAP and len(a["scores"]) == 2 and np.isfinite(a["scores"]).all()
    i = letter(a)
    if i >= 0:
        assert tokens[i] == a["tokens"][0] and a["scores"][i] == max(a["scores"])
    return i ^ swap if i >= 0 else -1


def collect(pre, run, model, labels):
    meta = read(run)
    ids = read(pre)["inputs"]
    assert meta["inputs"][0] == pre and meta["model"] == model and meta["n"] == 72
    assert meta["keys"] == [list(k) for k in KEYS] and meta["cap"] == CAP
    assert len(meta["checks"]) == 24 and meta["calls"] == 288+meta["blind_batches"]
    items = read(pre,model+".json")
    assert items == jobs(ids[0],ids[1:3] if model=="3B" else ids[3:5],model)
    by_id = {}
    for q, r in zip(items, read_jsonl(parent_file(run,"asks.jsonl")), strict=True):
        x = q["query"]
        assert r["ticket"] == x["ticket"] and r["image"] == x["sha256"]
        by_id[r["ticket"]] = (q,r)
    assert len(by_id) == 72
    data = {arm:[] for arm in ARMS}
    for t in labels:
        q,r = by_id.pop(t["ticket"])
        c = t["category"]
        assert q["query"]["category"] == c and r["image"] == t["image"]
        for arm in ARMS:
            record = q["arms"][arm]
            a = r["arms"][arm]
            assert a["content"] == record["content"] and a["prompts"] == prompts(c,record)
            expected = list(range(196)) if arm == "full" else list(y*14+x for y,x in product(range(0,14,2),repeat=2))
            assert record["ids"] == expected
            for (i,j,k), ans, blind in zip(KEYS,a["answer"],a["blind"],strict=True):
                z = record["drafts"][i]
                x,y = z["picks"]
                p,h = z["confidence"]
                d = ans["scores"][k]-ans["scores"][1-k]
                data[arm].append(dict(kind=x==t["defect"],half=y==t["where"],
                    ask=parse(ans,k,meta["tokens"]),blind=parse(blind,k,meta["tokens"]),
                    low=int(h<p),delta=d,tie=p==h,letter=ans["raw"].strip() in ("A","B") and ans["stop"]=="eos",
                    stop=ans["stop"]=="eos", mass=ans["mass"]))
    return {arm:{k:np.array([r[k] for r in rows]).reshape(6,12,2,2,2)
                 for k in rows[0]} for arm,rows in data.items()}, meta


def result(kind,half,choice):
    # 0 asks type, 1 asks half. Missing request leaves the draft intact.
    return (kind & half) | ((choice==0) & half) | ((choice==1) & kind)


def matched(kind,half,choice):
    # Exact expectation for a uniform random permutation of the 12 intact image blocks.
    return ((kind & half).astype(float) + (~kind & half)*(choice==0).mean(1,keepdims=True)
            + (kind & ~half)*(choice==1).mean(1,keepdims=True))


def count(mask):
    return float(mask.sum()/4)


def interval(diff, draws):
    by_image = diff.reshape(24,3,8).sum(-1)/4
    net = by_image[np.arange(24)[None,:,None],draws].sum((1,2))
    return [float(x) for x in np.quantile(net,[.025,.975])]


def analyze(model, arm, rows, draws, summary, orders, products, formats):
    tag = dict(model=model, arm=arm)
    k, h, a = rows["kind"], rows["half"], rows["ask"]
    margin = rows["delta"].mean(axis=(-2,-1),keepdims=True)
    choices = dict(active=a, blind=rows["blind"], low=rows["low"],
                   margin4=np.broadcast_to((margin<0).astype(int),k.shape),
                   type=np.zeros_like(a), half=np.ones_like(a), oracle=(k & ~h).astype(int))
    base = k & h
    scores = {key:result(k,h,x) for key,x in choices.items()}
    scores["draft"] = base
    assert np.array_equal(scores["type"],h) and np.array_equal(scores["half"],k)
    assert np.array_equal(scores["oracle"], k|h)
    for key,x in choices.items():
        z = scores[key]
        assert np.all(base <= z) and np.all(z <= scores["oracle"])
        ex = matched(k,h,x)
        lo,hi = interval(z.astype(float)-h,draws)
        summary.append(dict(**tag,policy=key,n=144,kind=count(k),half=count(h),
            draft=count(base),type_wrong=count(~k & h),half_wrong=count(k & ~h),both_wrong=count(~k & ~h),
            ask_type=count(x==0),ask_half=count(x==1),invalid=count(x<0),
            rescue_type=count(z & ~k),rescue_half=count(z & ~h),pass_count=count(z),
            matched=count(ex),net=count(z-ex),gain_vs_type=count(z & ~h),loss_vs_type=count(h & ~z),
            vs_type_lo=lo,vs_type_hi=hi,both_orders=int(z.all((2,3,4)).sum())))
        for i,c in enumerate(SETS):
            products.append(dict(**tag,category=c,policy=key,n=24,draft=count(base[i]),correct=count(z[i]),
                                 ask_type=count(x[i]==0),type_fixed=count(h[i]),half_fixed=count(k[i]),
                                 matched=count(ex[i]),net=count(z[i]-ex[i])))
    for j,l in product(range(2),repeat=2):
        r = a[...,j,l]
        s = scores["active"][...,j,l]
        orders.append(dict(**tag,draft_first=("type","half")[j],option_A=("type","half")[l],
                           n=r.size,ask_type=int((r==0).sum()),ask_A=int((r==l).sum()),invalid=int((r<0).sum()),
                           passed=int(s.sum()),blind=int(scores["blind"][...,j,l].sum()),
                           matched=matched(k,h,a)[...,j,l].sum()))
    formats.append(dict(**tag,n=a.size,letter=int(rows["letter"].sum()),valid=int((a>=0).sum()),
                        cap=int((~rows["stop"]).sum()),blind_valid=int((rows["blind"]>=0).sum()),
                        ask_A=int((a==np.arange(2)).sum()),blind_change=int((a!=rows["blind"]).sum()),
                        pairs=a.size//2,swap_draft=int((a[...,0,:]!=a[...,1,:]).sum()),
                        swap_option=int((a[...,0]!=a[...,1]).sum()),
                        tie_conf=count(rows["tie"]),tie_margin=int((margin==0).sum()),
                        mean_mass=float(rows["mass"].mean())))
    return scores


def main():
    ids = parents()
    pre, panel, r3, r7, audit3, audit7 = ids[:6]
    assert read(pre)["inputs"][0] == panel
    labels = truth(panel)
    draws = np.random.default_rng(SEED).integers(3,size=(REPS,24,3))
    summary, orders, products, formats, moves, checks = [], [], [], [], [], {}
    for model,run,of in (("3B",r3,audit3),("7B",r7,audit7)):
        data,meta = collect(pre,run,model,labels)
        ref = read(of)
        first = 1 if model=="3B" else 3
        assert ref["model"] == model and ref["inputs"][:3] == [panel]+read(pre)["inputs"][first:first+2]
        with parent_file(of,"decisions.csv").open() as f:
            accepted = {r["arm"]:r for r in csv.DictReader(f) if r["group"]=="all"}
        for arm in ARMS:
            k,h = data[arm]["kind"], data[arm]["half"]
            assert [count(k),count(h),count(k & h)] == [
                int(accepted[arm][x]) for x in ("class_read","loc_read","fields")]
        audit = meta["checks"]
        checks[model] = dict(n=len(audit),top=sum(t["top_match"] for t in audit),
                             peak=max(t["diff"] for t in audit),blind_batches=meta["blind_batches"])
        full,mean = [analyze(model,arm,data[arm],draws,summary,orders,products,formats) for arm in ARMS]
        # Condition retrospectively on a once-correct report losing exactly one field.
        dk, dh = data["mean"]["kind"], data["mean"]["half"]
        lost_type = full["draft"] & ~dk & dh
        lost_half = full["draft"] & dk & ~dh
        for key in full:
            x, y = full[key], mean[key]
            moves.append(dict(model=model,policy=key,n=144,full=count(x),mean=count(y),
                              gained=count(y & ~x),lost=count(x & ~y),
                              lost_type=count(lost_type),lost_half=count(lost_half),
                              lost_both=count(full["draft"] & ~dk & ~dh),
                              rescued_type=count(lost_type & y),rescued_half=count(lost_half & y)))
    for name,rows in (("policies",summary),("orders",orders),("products",products),("format",formats),("moves",moves)):
        table(name+".csv",rows)
    dump_metrics([metric("inquiry "+r["model"],"mmad",r["arm"],"active final",r["pass_count"],
                         "equivalent reports /144","policies.csv") for r in summary if r["policy"]=="active"])
    save("summary.json",dict(inputs=ids,checks=checks,seed=SEED,reps=REPS,images=len(labels),
                             units="Sum over 72 images x 2 OF orders after averaging 4 request variants."))


if __name__ == "__main__":
    main()
