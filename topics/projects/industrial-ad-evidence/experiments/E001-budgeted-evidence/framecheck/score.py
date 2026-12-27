"""PT01. Verify the paired views, then evaluate hit risk separately from reread gain."""
import csv
from collections import Counter
from pathlib import Path
import runpy
from statistics import mean

from transformers import AutoTokenizer

from common import auc, expired, parent_file, read_jsonl, save, sha
from contrast.assets import directory
from framecheck.frames import ARMS, VIEWS, frames, inverse
from framecheck.risk import BAD, CENTER, RULES, hit, quarter, risk, within
from framecheck.controls import DRAWS, SEED, motion, paired_ci
from multitask.panel import panel, rgb
from multitask.release import BOX, SOURCES, load
from pointqa.box_read import PROMPT, CAP
from pointqa.boxrules import center, parse_box
from scorecard import parents, read, table, dump_metrics, metric


def joined():
    root, first, second, prior = parents()[:4]
    jobs = [r for r in panel(root) if r["status"] == "abnormal"]
    assert len(jobs) == len({x["id"] for x in jobs}) == len({x["sha256"] for x in jobs}) == 96
    assert [x["source"] for x in jobs] == [s for s in SOURCES for _ in range(24)]
    order = [r["id"] for piece in (False,True) for i,r in enumerate(jobs) if (i%24 < 4)==piece]
    assert read(prior)["all"] == 96 and read(prior)["model"] == "7B"
    with parent_file(prior,"images.csv").open() as f:
        old = [x for x in csv.DictReader(f) if x["arm"] in ARMS]
    for arm in ARMS:
        assert [x["id"] for x in old if x["arm"] == arm] == order
    original = {(x["id"],x["arm"]):x for x in old}
    tok = AutoTokenizer.from_pretrained(directory("7B"),local_files_only=True)
    raw, checks = [], []
    for rid, grp in zip((first,second),("01","23")):
        h = read(rid)
        assert h["sources"] == grp and h["panel"] == root and h["model"] == "7B"
        assert h["prompt"] == PROMPT and h["cap"] == CAP and h["side"] == 392
        assert h["views"] == list(VIEWS) and h["arms"] == list(ARMS)
        assert h["selected"]["full"] == list(range(196))
        assert h["selected"]["mean"] == [28*y+2*x for y in range(7) for x in range(7)]
        rows = read_jsonl(parent_file(rid,"pred.jsonl"))
        assert len(rows) == h["n"] == 48 and h["calls"] == 96
        raw.extend(rows)
        checks.extend(h["checks"])
    assert checks and all(c["top_match"] for c in checks)
    truths = load("mmad_bbox.json",BOX)
    items, details, templates = [], [], set()
    for i,(job,row) in enumerate(zip(jobs,raw,strict=True)):
        expired()
        uid = job["id"]
        assert uid == row["id"] and job["sha256"] == row["image"] and row["source"] == job["source"]
        im = rgb(job)
        b = truths[uid]
        assert b["image_path"] == uid and b["category"] == job["category"]
        w,h = b["width"], b["height"]
        assert b["gt_boxes"] and im.size == (w,h)
        truth = [(a/w,b/h,c/w,d/h) for a,b,c,d in b["gt_boxes"]]
        assert all(0 <= a < c <= 1 and 0 <= b < d <= 1 for a,b,c,d in truth)
        item = dict(id=uid,index=i,source=row["source"],part="pilot" if i%24<4 else "rest",
                    center=hit(CENTER,truth),nbox=len(truth))
        assert tuple(row["views"]) == VIEWS
        for view,frame in [*frames(im,i),("original",None)]:
            if frame is not None:
                r = row["views"][view]
                templates.add((r["template"],r["text"]))
                assert r["frame"] == sha(frame.tobytes()) and r["visual"] == r["full"]["content"]
            for arm in ARMS:
                if frame is None:
                    x = original[uid,arm]
                    assert x["part"] == item["part"] and x["source"] == item["source"]
                    status, box = parse_box(x["raw"], x["stop"])
                    assert x["status"] == status
                    tokens = int(x["tokens"])
                else:
                    z = r[arm]["answer"]
                    ids = z["tokens"]
                    tokens = len(ids)
                    eos = z["stop"] == "eos"
                    assert 0 < tokens <= CAP and (ids[-1] in (151643,151645)) == eos
                    assert tok.decode(ids,skip_special_tokens=True) == z["raw"]
                    status,box = parse_box(tok.decode(ids[:-1] if eos else ids,skip_special_tokens=False),z["stop"])
                point = center(inverse(box,i,view))
                ok = hit(point,truth)
                if frame is None:
                    assert ok == int(x["hit"])
                d = dict(view=view,arm=arm,status=status,point=point,hit=ok,tokens=tokens,
                         off=int(point is not None and not all(0 <= v < 1 for v in point)),
                         repair=int(frame is not None and bool(r["repair"])))
                item[arm,view] = d
                details.append(dict(index=i,id=uid,source=item["source"],**d))
        items.append(item)
    assert len(templates) == 1
    table("images.csv",details)
    return items,dict(checks=len(checks),first_max=max(c["diff"] for c in checks),
                      statuses=dict(Counter(x["status"] for x in details)),
                      repairs=sum(x["repair"] for x in details)//2,template=templates.pop())


def assess(rows, anchor, arm, rule, probes):
    # Every score can be computed before inspecting either full rereads or annotations.
    def compare(i,j):
        return risk(rows[i][arm,anchor]["point"], [rows[j][arm,v]["point"] for v in probes])
    idx = range(len(rows))
    scores = [compare(i,i) for i in idx]
    groups = [[i for i in idx if rows[i]["source"]==s] for s in SOURCES]
    selected = {i for g in groups for i in quarter(g,scores)}
    assert len(selected) == 24
    tags = dict(anchor=anchor,arm=arm,rule=rule)
    misses = [1-r[arm,anchor]["hit"] for r in rows]
    wins = [m*r["full",anchor]["hit"] for m,r in zip(misses,rows)]
    losses = [(1-m)*(1-r["full",anchor]["hit"]) for m,r in zip(misses,rows)]
    pred = [dict(**tags,index=i,score=scores[i],selected=int(i in selected),miss=misses[i],
                 win=wins[i],loss=losses[i]) for i in idx]
    subsets = dict(all=idx, valid=[i for i,r in enumerate(rows)
        if all(r[arm,v]["point"] is not None for v in (anchor,*VIEWS))],
        offcenter=[i for i,r in enumerate(rows) if not r["center"]],
        single=[i for i,r in enumerate(rows) if r["nbox"]==1],
        rest=[i for i,r in enumerate(rows) if r["part"]=="rest"], **dict(zip(SOURCES,groups)))
    results = []
    for cohort,g in subsets.items():
        if not g:
            continue
        pick = [i for i in g if i in selected]
        a = [scores[i] for i in g]
        m = [misses[i] for i in g]
        w = [wins[i] for i in g]
        l = [losses[i] for i in g]
        sub = [rows[i] for i in g]
        def rank(labels):
            return auc(a,labels) if len(set(labels))==2 else None
        results.append(dict(**tags,cohort=cohort,n=len(g),hit=len(g)-sum(m),bad=a.count(BAD),
            miss_auc=rank(m),within_miss=within(sub,a,m),win=sum(w),loss=sum(l),
            win_auc=rank(w),within_win=within(sub,a,w),
            win_given_miss=within([r for r,k in zip(sub,m) if k],[x for x,k in zip(a,m) if k],
                                  [x for x,k in zip(w,m) if k]),
            selected=len(pick),selected_miss=sum(misses[i] for i in pick),
            rescued=sum(wins[i] for i in pick),lost=sum(losses[i] for i in pick),
            final=len(g)-sum(m)+sum(wins[i]-losses[i] for i in pick)))
    controls = []
    for k in range(6):
        # Same source and corner. The two probe responses stay together in a shift pair.
        alt = [compare(i,24*(i//24)+(i+4*k)%24) for i in idx]
        d = [x for x in alt if x!=BAD]
        controls.append(dict(**tags,offset=4*k,n=len(d),valid_dist=mean(d) if d else None,
                             within_miss=within(rows,alt,misses),within_win=within(rows,alt,wins)))
    cost = None
    if arm == "mean":
        n = len(rows)
        counts = [sum(r[arm,v]["tokens"] for v in (anchor,*probes))
                  + (r["full",anchor]["tokens"] if i in selected else 0) for i,r in enumerate(rows)]
        cost = dict(**tags,n=n,images=n*(1+len(probes)),rereads=len(selected),
                    calls=n*(1+len(probes))+len(selected),visual_rows=n*(1+len(probes))*49+len(selected)*196,
                    decode=sum(counts),decode_min=min(counts),decode_max=max(counts))
    return results,controls,pred,cost


def main():
    runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_framecheck.py"),run_name="__main__")
    items,summary = joined()
    quality, route, controls, predictions, costs, metrics = [], [], [], [], [], []
    for view in (*VIEWS,"original"):
        for arm in ARMS:
            data = [r[arm,view] for r in items]
            quality.append(dict(view=view,arm=arm,n=len(items),valid=sum(x["status"]=="ok" for x in data),
                hits=sum(x["hit"] for x in data),off=sum(x["off"] for x in data),
                tokens=sum(x["tokens"] for x in data),min_tokens=min(x["tokens"] for x in data),
                max_tokens=max(x["tokens"] for x in data)))
    for anchor in ("pad","original"):
        for arm in ARMS:
            for rule,probes in {**RULES,**({"pad":("pad",)} if anchor=="original" else {})}.items():
                rows,ctrl,pred,cost = assess(items,anchor,arm,rule,probes)
                route.extend(rows)
                controls.extend(ctrl)
                predictions.extend(pred)
                if cost:
                    costs.append(cost)
                a = rows[0]
                if arm=="mean" and rule in ("eccentric","flip","shift","pair"):
                    for field,unit in (("within_miss","auc"),("within_win","auc"),("final","images")):
                        if a[field] is not None:
                            metrics.append(metric("framecheck",anchor+"-96",rule,field,a[field],unit,"route.csv"))
    for name,data in (("quality",quality),("route",route),("null",controls),("risk",predictions),("cost",costs)):
        table(name+".csv",data)
    table("motion.csv",motion(items))
    table("intervals.csv",paired_ci(predictions))
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),n=len(items),bootstrap_seed=SEED,draws=DRAWS,fixed=sum(r["center"] for r in items),
                             quality=quality,**summary))


if __name__ == "__main__":
    main()
