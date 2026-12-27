"""MF01. Generated-answer and evidence-sharing diagnostics. Unit = image with all questions."""
from collections import Counter, defaultdict
from itertools import combinations, product
import sys

import numpy as np

from common import expired, parent_file, read_jsonl, save
from multitask.panel import key, panel
from multitask.release import SOURCES, TASKS, SHORT, BOX, load
from multitask.vqa import ABC, parse
from scorecard import dump_metrics, metric, parents, read, table

ARMS = ("full","reference","grid","mean","local","global","layout")
LIVE = ARMS[2:6]
TASK = dict(zip(TASKS,SHORT,strict=True))
ALL = ("ad.bad","ad.good",*SHORT[1:])


def verify_selection(d):
    z = np.asarray(d["values"])
    assert z.shape==(196,) and np.isfinite(z).all()
    tiles = [[14*(2*j+y)+2*i+x for y,x in product((0,1),repeat=2)] for j,i in product(range(7),repeat=2)]
    grid = [t[0] for t in tiles]
    local = sorted(max(t,key=z.__getitem__) for t in tiles)
    glob = sorted(sorted(range(196),key=lambda i:(-z[i],i))[:49])
    targets = [list(range(196))]*2+[grid,grid,local,glob,glob]
    assert set(d["arms"])==set(ARMS)
    for a,ids in zip(ARMS,targets,strict=True):
        assert ids==d["arms"][a]["selected"]
    assert d["arms"]["full"]["content"]==d["visual"]
    assert d["arms"]["reference"]["content"]==d["refvis"]


def item(q,u,token):
    n = len(q["options"])
    goal = q["answer"]
    i = ABC.index(goal)
    generated = parse(u["raw"],n)
    z = np.asarray(u["scores"][:n])
    assert n>=2 and len(z)==n and np.isfinite(z).all()
    s = z[i]-np.delete(z,i).max()
    return dict(resp=generated, hit=int(generated==goal), strict=int(s>0), margin=float(s),
                tie=int(s==0), valid=int(generated is not None), token=int(u["tokens"][0]==token[i]),
                limit=int(u["stop"]=="cap"))


def collect(inputs):
    data = []
    groups = set()
    qids = set()
    model = set()
    seen = set()
    for rid in inputs:
        h = read(rid)
        assert h["arms"]==list(ARMS) and h["cap"]==8 and h["side"]==392 and not h["reference_in_prompt"]
        model.add(h["model"])
        jobs = panel(h["panel"],h["part"],h["sources"])
        records = read_jsonl(parent_file(rid,"answers.jsonl"))
        assert len(jobs)==len(records)==h["n"] and h["calls"]==h["n"]*len(ARMS)
        assert sum(len(r["questions"]) for r in jobs)==h["questions"]
        for r,d in zip(jobs,records,strict=True):
            assert d["id"]==r["id"] and d["image"]==r["sha256"] and d["normal"]==r["reference_sha256"]
            assert key(r) not in groups
            groups.add(key(r))
            assert not {d["image"],d["normal"]}&seen and d["image"]!=d["normal"]
            seen.update([d["image"],d["normal"]])
            verify_selection(d)
            assert d["questions"]==[q["id"] for q in r["questions"]]
            assert len(d["text"])==len(d["template"])==len(d["questions"])
            out = []
            for i,q in enumerate(r["questions"]):
                assert q["id"] not in qids
                qids.add(q["id"])
                task = TASK[q["task"]]
                if task=="ad":
                    task += ".bad" if r["status"]=="abnormal" else ".good"
                by = {a:item(q,u["answers"][i],h["tokens"]) for a,u in d["arms"].items()}
                out.append((task,by))
            assert all(len(v["answers"])==len(out) for v in d["arms"].values())
            data.append((r,d,out))
    assert len(model)==1
    return data,model.pop()


def score(answers,a):
    x = [b[a] for b in answers]
    f = [b["full"] for b in answers]
    ref = [b["reference"] for b in answers]
    n = len(x)
    z = np.array([t["hit"] for t in x],bool)
    u = np.array([t["hit"] for t in f],bool)
    v = np.array([t["hit"] for t in ref],bool)
    return dict(n=n,correct=int(z.sum()),gain=int((z&~u).sum()),loss=int((~z&u).sum()),acc=z.mean(),
                changed=sum(aa["resp"]!=ff["resp"] for aa,ff in zip(x,f,strict=True)),
                full_only=int((u&~v).sum()),held=int((z&u&~v).sum()),new_vs_ref=int((z&~v).sum()),
                margin=np.mean([t["margin"] for t in x]),
                **{k:sum(t[k] for t in x) for k in ("valid","token","limit","strict","tie")})


def selections(a,b,d):
    if a==b:
        return 49
    if "mean" in (a,b):
        return 98
    return len(set(d["arms"][a]["selected"]) | set(d["arms"][b]["selected"]))


def bootstrap(groups):
    rng = np.random.default_rng(2481)
    out = []
    for group in sorted(set(groups)):
        x = np.flatnonzero(np.array(groups)==group)
        out.append(rng.choice(x,(4096,len(x))))
    return np.concatenate(out,1)


def compare_pairs(data,model):
    pairs = []
    for t1,t2 in combinations(ALL[:6],2):
        both = []
        for r,d,items in data:
            m = dict(items)
            if t1 in m and t2 in m:
                both.append((r,d,m[t1],m[t2]))
        if not both:
            continue
        boot = bootstrap([r["source"] for r,d,x,y in both])
        for a,b in combinations(LIVE,2):
            u = np.array([[x[a]["hit"],x[b]["hit"],y[a]["hit"],y[b]["hit"]] for r,d,x,y in both],bool)
            ac,bc,al,bl = u.T
            aa,bb,ab,ba = ac&al,bc&bl,ac&bl,bc&al
            both_need = (ac|bc)&(al|bl)
            conflict = both_need & ~(aa|bb)
            same = (aa & ~(bc|bl)) | (bb & ~(ac|al))
            assert np.array_equal(aa.astype(int)+bb-ab-ba,same.astype(int)-conflict)
            union = np.array([selections(a,b,d) for r,d,x,y in both])
            row = dict(model=model,t1=t1,t2=t2,a=a,b=b,n=len(u),aa=aa.sum(),bb=bb.sum(),ab=ab.sum(),ba=ba.sum(),
                       any_shared=(aa|bb).sum(),oracle=both_need.sum(),conflict=conflict.sum(),same=same.sum(),
                       conflict_ab=(conflict&ab).sum(),conflict_ba=(conflict&ba).sum(),
                       union=union.mean(),lo_k=union.min(),hi_k=union.max())
            for label,trial in (("ab",ab),("ba",ba)):
                for sign,base in (("aa",aa),("bb",bb)):
                    name = label+"_"+sign
                    low,high = np.percentile((trial.astype(int)-base)[boot].sum(1),[2.5,97.5])
                    row.update({name+"_gain":(trial&~base).sum(),name+"_loss":(~trial&base).sum(),
                                name+"_lo":low,name+"_hi":high})
            pairs.append(row)
    return pairs


def coverage(b):
    # Positive area with each half-open box. Integer cross-products avoid edge-only overlap.
    if not b:
        return set()
    w,h = b["width"],b["height"]
    return {i for i in range(196) for x,y,X,Y in b["gt_boxes"]
            if (i%14+1)*w>14*x and i%14*w<14*X and (i//14+1)*h>14*y and i//14*h<14*Y}


def associations(data,model):
    boxes = load("mmad_bbox.json",BOX)
    rows = []
    for a in ("grid","local","global"):
        groups = defaultdict(list)
        for r,d,q in data:
            if r["id"] not in boxes:
                continue
            f = coverage(boxes[r["id"]])
            assert f
            ids = set(d["arms"][a]["selected"])
            cov = len(f&ids)/len(f)
            for group in ("all","none" if cov==0 else "part" if cov<1 else "all_covered"):
                groups[group].append((cov,dict(q)))
        for group,g in groups.items():
            row = dict(model=model,arm=a,group=group,n=len(g),mean=np.mean([x[0] for x in g]))
            for t in ("ad.bad","class","loc","describe","reason"):
                assert all(t in m for _,m in g)
                row[t] = sum(m[t][a]["hit"] for _,m in g)
                row[t+"_full"] = sum(m[t]["full"]["hit"] for _,m in g)
            rows.append(row)
    return rows


def main():
    inputs = parents()[:int(sys.argv[1])]
    data,model = collect(inputs)
    out, joint, metrics = [],[],[]
    for src in ("all",*SOURCES):
        expired()
        selected = [(r,d,q) for r,d,q in data if src=="all" or r["source"]==src]
        if not selected:
            continue
        for t in ALL:
            answers = [v for _,_,q in selected for u,v in q if u==t]
            if not answers:
                continue
            for a in ARMS:
                m = score(answers,a)
                out.append(dict(model=model,source=src,task=t,arm=a,**m))
                if src=="all":
                    metrics.append(metric("mmad.dev."+t,"mmad",model+"."+a,"generated",m["acc"],"fraction","tasks.csv"))
        for status in ("abnormal","normal"):
            g = [q for r,_,q in selected if r["status"]==status]
            if not g:
                continue
            for a in ARMS:
                cnt = np.array([sum(v[a]["hit"] for _,v in q) for q in g])
                full = np.array([sum(v["full"]["hit"] for _,v in q) for q in g])
                y = np.array(list(map(len,g)))
                joint.append(dict(model=model,source=src,status=status,arm=a,n=len(g),total=y.sum(),
                                  correct=cnt.sum(),complete=(cnt==y).sum(),all_lost=((cnt<y)&(full==y)).sum(),
                                  all_gain=((cnt==y)&(full<y)).sum(),more=(cnt>full).sum(),fewer=(cnt<full).sum(),
                                  same_count_changed=sum((u==v) and any(p[a]["resp"]!=p["full"]["resp"] for _,p in q)
                                                         for q,u,v in zip(g,cnt,full,strict=True))))
    pairs = compare_pairs(data,model)
    table("tasks.csv",out)
    table("joint.csv",joint)
    table("dual.csv",pairs)
    table("geometry.csv",associations(data,model))
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,model=model,n=len(data),questions=sum(len(q) for _,_,q in data),
                             protocols="paired, fixed development panel, generated, zero reference in prompt"))


if __name__=="__main__":
    main()
