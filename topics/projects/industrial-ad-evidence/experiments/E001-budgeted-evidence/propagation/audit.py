"""DINO24a. Fixed patches, within-cell reassignment, and outer competition."""
import csv
from collections import defaultdict

import numpy as np
from common import OUT,expired,parent_file,save,sha
from contrast.score import P
from evidence.verify import groups,mask_cells
from propagation.swap import ARMS,EARLY,TAPS,N,G,top,distances,original,regions
from scorecard import parents,read,table


def support(p):
    rows,h,g,ref = groups(p)
    good = [rows[i] for i in g["pos"]]
    masks = dict(zip((r["id"] for r in good),mask_cells(good,G)>0,strict=True))
    hidden = {r["matched_id"]:r["id"] for r in h}
    return rows,h,ref,masks,hidden


def load(run,rr,refs):
    cfg = read(run)
    assert cfg["ids"]==[r["id"] for r in rr[16:]]
    assert tuple(cfg["layers"])==EARLY and tuple(cfg["arms"])==ARMS
    old = original(cfg["source"],rr,refs)
    hist = list(csv.DictReader(parent_file(run,"regions.csv").open()))
    maps = np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert maps.shape==(len(rr)-16,2,len(ARMS),N,4)
    assert len(hist)==(len(rr)-16)*2*len(ARMS)
    return old,hist,maps


def value(v):
    return float(np.partition(v,-2)[-2:].astype(float).mean())


def measure(u,v,s,t,cut):
    # Zero candidates after cropping are never assigned, all original positions remain in every map.
    a,b = u.max(1).astype(float),v.max(1).astype(float)
    inside = np.zeros(N,bool)
    inside[s] = True
    ext = ~inside
    ext[t] = False
    a0 = value(a)
    aa = value(np.where(inside,b,a))
    bb = value(np.where(inside,a,b))
    ab = value(b)
    part = .5*((a0-aa)+(bb-ab))
    assert abs(part+.5*((a0-bb)+(aa-ab))-(a0-ab))<1.e-10
    fixed = float((a[t]-b[t]).mean())
    w = u[t].argmax(1)
    patch = float((a[t]-v[t,w]).mean())
    wider = float((a[ext]-b[ext]).mean())
    assert patch>=fixed-1.e-7 and fixed>=a0-ab-1.e-7
    return dict(z=a0,local=aa,outside=bb,moved=ab,full=a0-ab,local_share=part,
            outer_share=a0-ab-part,local_only=a0-aa,outer_only=a0-bb,
            fixed=fixed,patch=patch,spread=wider,centered=fixed-wider,
            mean_abs=float(np.abs(a[ext]-b[ext]).mean()),abs_fixed=abs(fixed),
            inside_drop=float((a[s]-b[s]).mean()),reselect=fixed-(a0-ab),
            top_match=len(set(t)&set(top(b)))/2,patch_match=float((v[t].argmax(1)==w).mean()),
            alert=int(a0>cut),local_alert=int(aa>cut),outer_alert=int(bb>cut),alert_new=int(ab>cut),
            alert_down=int(a0>cut>=ab),alert_up=int(ab>cut>=a0))


def collect(run):
    p = read(run)["product"]
    rows,h,refs,masks,hidden = support(p)
    rr = rows+h
    old,hist,maps = load(run,rr,refs)
    cut = max(value(m.max(1)) for m in old[:16,TAPS.index(12)])
    records = []
    it = iter(hist)
    for i,row in enumerate(rr[16:]):
        expired()
        uid = row["id"]
        label = "hidden" if row["role"]=="hidden" else (
                "visible" if uid in hidden else "positive" if row["label"] else "normal")
        gt = masks.get(uid)
        old_i = old[16+i]
        u = old_i[TAPS.index(12)]
        t = top(u.max(1))
        dist = distances(t)
        for j,k in enumerate(EARLY):
            early = old_i[TAPS.index(k)].max(1)
            s = top(early)
            pair = "na" if gt is None else f"{int(gt[s].any())}{int(gt[t].any())}"
            inter = len(set(s)&set(t))
            metadata = dict(product=p,id=uid,depth=k,label=label,tiny=int(bool(row.get("tiny"))),
                     group=pair,overlap=inter,cut=cut,separation=int(dist[s].min()),
                     target=",".join(map(str,t)),anchor=",".join(map(str,s)),match=hidden.get(uid,""))
            block = {}
            for a,(arm,spot) in enumerate(regions(early,u.max(1),uid).items()):
                r = next(it)
                v = maps[i,j,a]
                assert r["id"]==uid and r["arm"]==arm and int(r["depth"])==k
                assert [int(r[x]) for x in ("left","right")]==spot.tolist()
                assert sha(v.tobytes())==r["sha256"]
                out = measure(u,v,spot,t,cut)
                out.update(**metadata,arm=arm,cos=float(r["cosine"]),relative=float(r["relative"]),
                      strength=float(early[spot].mean()),region_overlap=len(set(spot)&set(t)),
                      same_dist=int(np.array_equal(dist[s],dist[spot])),donor=int(r["donor"]))
                if inter==0 and out["region_overlap"]==0:
                    assert out["local_only"]<=1.e-7
                block[arm] = out
                records.append(out)
            for a,r in block.items():
                for key in CONTRAST:
                    r["contrast_"+key] = block["peak"][key]-r[key]
    assert next(it,None) is None
    return records


CONTRAST = ("fixed","patch","spread","centered","full","outer_share","abs_fixed","mean_abs",
            "cos","relative","strength","inside_drop")
MEANS = ("z","local","outside","moved","full","local_share","outer_share","local_only","outer_only",
          "fixed","patch","spread","centered","mean_abs","abs_fixed","inside_drop","reselect",
          "top_match","patch_match","cos","relative","strength","same_dist")
COUNTS = ("alert","local_alert","outer_alert","alert_new","alert_down","alert_up")


def subsets(r):
    label = r["label"]
    out = ["all",label]
    if label in ("visible","positive"):
        out.append("labelled")
        out.append("gt"+r["group"])
        if r["tiny"]:
            out.append("tiny")
        if label=="visible":
            out.append("visible"+r["group"])
    return out


def aggregate(rows,contrast=False):
    keys = ("depth","arm","subset","stratum","product")
    pools = defaultdict(list)
    for r in rows:
        if contrast and (r["overlap"] or r["region_overlap"] or r["arm"]=="peak"):
            continue
        if not contrast and r["arm"]!="peak":
            continue
        if contrast:
            parts = ["separate"]
            if r["same_dist"]:
                parts.append("exact")
            if r["separation"]>2:
                parts.append("far")
        else:
            parts = ["all",("separate","one","both")[r["overlap"]]]
        for subset in subsets(r):
            for group in parts:
                for p in ("all",r["product"]):
                    pools[r["depth"],r["arm"],subset,group,p].append(r)
    for k,z in pools.items():
        item = dict(zip(keys,k,strict=True),n=len(z))
        if contrast:
            # Positive means the original peak intervention reduced T more.
            for name in CONTRAST:
                item[name] = np.mean([r["contrast_"+name] for r in z])
            values = [r["contrast_centered"] for r in z]
            item.update(positive=int(np.sum(np.array(values)>0)),median=np.median(values),
                raw_mean=np.mean([r["centered"] for r in z]),peak_mean=np.mean([
                r["centered"]+r["contrast_centered"] for r in z]))
        else:
            for name in MEANS:
                item[name] = np.mean([r[name] for r in z])
            for name in COUNTS:
                item[name] = sum(r[name] for r in z)
        yield item


def pairs(rows):
    pools = defaultdict(list)
    source = {(r["id"],r["depth"],r["arm"]):r for r in rows}
    for a in rows:
        if a["label"]!="visible":
            continue
        b = source[a["match"],a["depth"],a["arm"]]
        assert b["label"]=="hidden" and a["product"]==b["product"]
        same = not (a["overlap"] or b["overlap"] or a["region_overlap"] or b["region_overlap"])
        for group in ("all",a["group"]):
            for scope in (("all","separate") if same else ("all",)):
                pools[a["depth"],a["arm"],group,scope].append((a,b))
    for (k,arm,group,scope),z in pools.items():
        item = dict(depth=k,arm=arm,group=group,scope=scope,n=len(z))
        for field in ("z","local","outside","moved"):
            delta = np.asarray([a[field]-b[field] for a,b in z])
            item[field+"_win"] = int((delta>0).sum())
            item[field+"_tie"] = int((delta==0).sum())
            item[field+"_margin"] = delta.mean()
        for field in ("fixed","patch","centered","full","local_share","outer_share","abs_fixed"):
            item[field] = np.mean([a[field]-b[field] for a,b in z])
        yield item


def main():
    ids = parents()[:6]
    assert {read(run)["product"] for run in ids}==set(P)
    rows = sum((collect(run) for run in ids),[])
    assert len(rows)==6780
    table("events.csv",rows)
    main_rows = list(aggregate(rows))
    contrast = list(aggregate(rows,True))
    paired = list(pairs(rows))
    assert all(r["n"]==172 for r in paired if r["group"]==r["scope"]=="all")
    table("groups.csv",main_rows)
    table("controls.csv",contrast)
    table("pairs.csv",paired)
    table("compact.csv",[r for r in main_rows if r["product"]=="all" and r["stratum"] in ("all","separate")])
    table("contrast.csv",[r for r in contrast if r["product"]=="all" and r["stratum"]=="separate"])
    table("by.csv",[r for r in contrast if r["arm"]=="radius" and
                     r["subset"] in ("visible","normal","hidden","all","labelled")])
    save("summary.json",dict(sources=ids,n=len(rows),subjects=678,pairs=172,
             sign="Peak minus control in contrasts. Positive score drop means a weakened distance.",
             threshold="Original B12 trainfit16 per product. Never refit after intervention."))


if __name__=="__main__":
    main()
