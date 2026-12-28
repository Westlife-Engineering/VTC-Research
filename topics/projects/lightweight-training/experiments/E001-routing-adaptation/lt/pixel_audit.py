"""X2. Validate cached RGB reflections and audit paired quadrant responses on dev1/dev2."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
import torch

from . import field_order as fo, pixel_mirror as pm, reference_score as rs
from .axis_audit import category, compare, mirror
from .control_score import digest, load_panels, read, stable
from .data import load_image
from .pixel_mirror import PLANS, QUADS, mirrored_target
from .resolution import LOW, pool_groups
from .score import bootstrap, interval, slices
from .score_io import check, FIELDS, NONE

EXP = Path(__file__).resolve().parents[1]
DEVS = ("dev1", "dev2")
V0 = {"m512":"20261227T232421Z-gpu41-70017a0f48ad4a04b430154baf6ca4b1",
      "e1_map":"20261227T232422Z-gpu41-84c6615955d741b3be48bfd9bb098a4c"}
OPERATOR = "1579f4857451d91dc22f8d692cc1153b3605bd2207569b7a9fc259ccce71768c"
MODES = ("query","ref","both")
OTHER = {"h":"v","v":"h"}
TOL = 5e-6


def jobs(root, paths):
    todo = {}
    check(digest(Path(pm.__file__))==OPERATOR, "pixel operator drift")
    check(set(PLANS)=={"identity", *(m+"_"+a for a in OTHER for m in MODES)}, "pixel grid")
    for d in [*(root/"runs"/name for name in V0.values()), *paths]:
        rec = read(EXP/"results"/"runs"/(d.name+".json"))
        c = read(d/"config.json")
        check(d.resolve()==(root/"runs"/d.name).resolve() and rec["label"]==c["label"]
              and rec["status"]==read(d/"exit.json")["status"]=="passed"
              and rec["config_hash"]==digest(d/"config.json")
              and rec["evidence"][0]["sha256"]==digest(d/"evidence.json"), "unregistered job")
        ad = "e1_map" if c.get("feature") else "m512"
        plan = c.get("pixel_mirror","v0")
        check((ad,plan) not in todo and plan in ("v0",*PLANS), "duplicate or unexpected job")
        if plan=="v0":
            check(d.name==V0[ad] and c["label"]=="V0-"+ad and c["adapter"]==ad
                  and c["routes"]==["wide","quad"], "wrong V0")
        else:
            check(c["label"]==f"X2-{ad}-{plan}" and c["adapter"]==f"x2_{ad}_{plan}"
                  and c["routes"]==["wide"], "wrong X2")
            src = Path(c["source_dir"])
            manifest = read(src/"sha256.json")
            for module in ("worker","host","learn","pixel_mirror","resolution","routes","routes_map","evidence"):
                f = "lt/"+module+".py"
                check(digest(src/f)==manifest[f] and (module!="pixel_mirror" or manifest[f]==OPERATOR),
                      "snapshot drift "+f)
        check(c["action"]=="eval" and c["fields"]==list(FIELDS) and c.get("micro_eval",4)==4
              and c["panels"]==list(DEVS) and c["slots"]==[0] and c["k"]==64 and c["ref_k"]==[16]
              and c["side"]==448 and c["taps"]==[16] and c["require_cache"] and c["deterministic"]
              and c["arch"]=="m512" and c.get("feature")==("map" if ad=="e1_map" else None)
              and c.get("control","aligned")=="aligned" and c["model_revision"]==rs.MODEL
              and c["dataset_revision"]==rs.DATA and (c["start"],c["stop"],c["stride"])==(0,None,1)
              and list(c["manifests"])==[str(root/"manifests"/(p+".jsonl")) for p in DEVS],
              "wrong X2 protocol")
        todo[ad,plan] = d,c
    check(set(todo)=={(a,p) for a in V0 for p in ("v0",*PLANS)}, "incomplete grid")
    return todo


def validate_trace(d, plan, rows):
    path = d/"preprocess.json"
    wrapper = pm.PixelMirrorHost(SimpleNamespace(side=448,n=256,taps=(16,)),plan)
    sha = digest(path)
    check(sha==read(d/"evidence.json")[path.name]["sha256"]
          and read(path)==[wrapper.trace(r) for r in rows], "wrong preprocess trace")
    return sha


def read_layouts(d,c,ad,plan,rows,locks):
    actual = "identity" if plan=="v0" else plan
    with gzip.open(d/"layouts.jsonl.gz") as stream:
        for row in rows:
            vid = row["view_id"]
            for route in c["routes"]:
                t = rs.parse(next(stream))
                if route!="wide":
                    continue
                check(set(t)=={"id","view_id","route","slots","positions"}, "altered slots")
                ref,q = t["slots"]
                stable(locks["ref"],(row["support_view_ids"][0],PLANS[actual][1]),ref,"pooled reference")
                idx = q["idx"]
                check(idx==sorted(set(idx)) and 0<=idx[0]<=idx[-1]<256 and len(idx)==64
                      and q["sources"]==[[i] for i in idx] and q["meta"]["name"]=="wide"
                      and q["meta"]["k"]==64 and q["meta"]["hw"]==[16,16], "invalid query slot")
                stable(locks["raw"],(vid,actual),(idx,q["feature_sha256"]),"shared query input")
                stable(locks["packed"],(ad,vid,actual),(q,t["positions"]),"V0 vs identity")
                if ad=="e1_map":
                    vals = q["meta"]["selected_wide"]
                    check(len(bytes.fromhex(q["adapted_sha256"]))==32 and len(vals)==64
                          and np.isfinite(vals).all(), "incomplete map")
                    stable(locks["map"],(vid,actual),vals,"deviation values")
                else:
                    check("adapted_sha256" not in q and "selected_wide" not in q["meta"],"unexpected map")


def collect(root, todo):
    files, runs = [], []
    panels = load_panels(root/"manifests",DEVS,1,files)
    rows = [r for p in DEVS for r in panels[p]]
    check(len(rows)==len({r["group_id"] for r in rows})==len({r["view_id"] for r in rows})==384,
          "group coverage")
    check(digest(fo.TOKENIZER)==rs.TOKENIZER,"tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    saved,values,locks = {},{},defaultdict(dict)
    for (ad,plan),(d,c) in todo.items():
        dest = defaultdict(dict)
        run = fo.collect(d,panels,1,tok,defaultdict(dict),dest,files)
        stable(locks["model"],ad,run["protocol"],"checkpoint or protocol")
        result = read(d/"result.json")
        check(result["cache_hits"]==768 and result["cache_writes"]==0,"cache budget")
        if plan!="v0":
            run["hashes"]["preprocess.json"] = validate_trace(d,plan,rows)
        read_layouts(d,c,ad,plan,rows,locks)
        run["hashes"]["evidence.json"] = digest(d/"evidence.json")
        runs.append(dict(label=c["label"],**run))
        wide = dest[c["adapter"]+"/wide"]
        saved[ad,plan] = {k:(v["first_id"],v["logits"]) for k,v in wide.items()}
        if plan!="v0":
            values[ad,plan] = {r["view_id"]:decode(r,{f:wide[r["questions"][f]["question_id"]] for f in FIELDS},plan)
                               for r in rows}
    replay = [dict(adapter=a,**compare(saved[a,"v0"],saved[a,"identity"])) for a in V0]
    return panels,values,locks,replay,dict(files=files,runs=runs,tokenizer=rs.TOKENIZER)


def read_rgb(root, uri, vid, sha):
    """One native decode, then both reflections. Read-only CPU verification of cache provenance."""
    check(uri.endswith("#"+sha),"source URI")
    rgb = np.asarray(LOW.rgb(load_image(uri)))
    native = sha256(rgb.tobytes()).hexdigest()
    result, rows = {}, []
    for axis in ("identity","h","v"):
        key = pm.cache_key(vid,sha,axis)
        ident = pm._ident(key)
        base = root/"cache/vision-448"
        path = (base if axis=="identity" else base/pm.VERSION)/(ident+".pt")
        item = pm._read(path,key,ident)
        pixels = rgb[:,::-1] if axis=="h" else rgb[::-1] if axis=="v" else rgb
        expected = sha256(pixels.tobytes()).hexdigest()
        if axis!="identity":
            check(item["native_rgb_sha256"]==native and item["rgb_sha256"]==expected,"pixel mismatch")
        result[axis] = item["data"]
        rows.append(dict(view_id=vid,axis=axis,cache_id=ident,rgb_sha256=expected,
                         z=rs.signature(result[axis]["z"]),h16=rs.signature(result[axis]["h16"])))
    return result,rows


def wide_check(q,ref,idx,feature,vals):
    check(rs.signature(q["z"][idx])==feature, "selected BF16 features")
    u,v = [torch.nn.functional.normalize(t["h16"].float().reshape(1024,1280),dim=-1) for t in (q,ref)]
    scores = (1-(u@v.T).amax(1)).view(256,4).amax(1)
    error = float((scores[idx]-torch.tensor(vals)).abs().max())
    top = set(scores.argsort(descending=True,stable=True)[:64].tolist())
    outside = sorted(set(range(256))-set(idx))
    gap = float(scores[idx].min()-scores[outside].max())
    check(error<=TOL and gap>=-2*TOL,"CPU wide replay mismatch")
    return dict(cpu_top64_overlap=len(top.intersection(idx)),cpu_gap=gap,max_abs=error)


def verify_cache(root, panels, locks):
    grouped = defaultdict(list)
    for name,rows in panels.items():
        for row in rows:
            grouped[row["support_view_ids"][0]].append((name,row))
    cache, checks = [],[]
    groups = pool_groups(448,16)
    for sid,members in grouped.items():
        r = members[0][1]
        refs,items = read_rgb(root,r["supports"][0],sid,r["support_sha256s"][0])
        cache.extend(items)
        for axis,data in refs.items():
            pooled = data["z"][torch.tensor(groups)].float().mean(1).bfloat16()
            check(locks["ref"][sid,axis]==dict(idx=[g[0] for g in groups],sources=groups,
                  meta=dict(name="pool",hw=[16,16],k=16,grid=[4,4]),feature_sha256=rs.signature(pooled)),
                  "pooled reference features")
        for panel,row in members:
            vid = row["view_id"]
            queries,items = read_rgb(root,row["image"],vid,row["image_sha256"])
            cache.extend(items)
            for plan,(qa,ra) in PLANS.items():
                audit = wide_check(queries[qa],refs[ra],*locks["raw"][vid,plan],locks["map"][vid,plan])
                checks.append(dict(panel=panel,view_id=vid,plan=plan,**audit))
    check(len({s["cache_id"] for s in cache})==len(cache), "cache alias")
    return cache,checks


def decode(row,pred,plan):
    """Retain the actual generated first symbol. Remap only the scoring key."""
    out = {}
    for f in FIELDS:
        q,p = row["questions"][f],pred[f]
        menu = [q["option_ids"][l] for l in q["letters"]]
        check(menu==p["option_order"],"menu drift")
        i = mirrored_target(q,f,plan)
        truth = menu[i] if i is not None else None
        raw = q["option_ids"].get(p["pred"],"invalid")
        scores = dict(zip(menu,p["logits"],strict=True))
        positive = [x for x in menu if x!=NONE]
        forced = max(positive,key=scores.get)
        out[f] = dict(truth=truth,raw=raw,forced=forced,scores=scores,
                      tied=sum(scores[x]==scores[forced] for x in positive)>1)
    return out


def lead(field, forced=False):
    s,y = field["scores"],field["truth"]
    check(y is not None and (not forced or y!=NONE),"unavailable margin")
    return s[y]-max(v for key,v in s.items() if key!=y and not (forced and key==NONE))


def metrics(r, answer, origin, axis, binding=False):
    hits = {f:answer[f]["raw"]==answer[f]["truth"] for f in FIELDS}
    singles = all(hits[f] for f in FIELDS[:3])
    pos = r["visibility"]=="visible"
    if binding:
        b = answer["binding"]
        check(b["truth"] is not None,"uncovered binding")
        stats = dict(binding=hits["binding"],binding_margin=lead(b),all_four=singles and hits["binding"],
                     binding_none=b["raw"]==NONE,binding_invalid=b["raw"]=="invalid")
        if pos:
            stats.update(binding_forced=b["forced"]==b["truth"],binding_forced_margin=lead(b,True))
        return stats
    v,t,l = [answer[f] for f in FIELDS[:3]]
    s = l["scores"]
    stats = dict(vis=hits["vis"],type=hits["type"],loc=hits["loc"],singles=singles,
                 alarm=v["raw"]=="Yes",vis_gap=v["scores"]["Yes"]-v["scores"]["No"],
                 type_none=t["raw"]==NONE,loc_none=l["raw"]==NONE,
                 loc_gap=max(s[k] for k in QUADS)-s[NONE],loc_margin=lead(l))
    for f in FIELDS[:3]:
        stats[f+"_invalid"] = answer[f]["raw"]=="invalid"
        stats[f+"_changed"] = origin[f]["raw"]!=answer[f]["raw"]
    if pos:
        y = r["loc"]
        m,o = mirror(y,axis),mirror(y,OTHER[axis])
        stats.update(forced_loc=l["forced"]==l["truth"],forced_tie=l["tied"],
                     forced_type=t["forced"]==t["truth"],forced_margin=lead(l,True),
                     mirror_minus_origin=s[m]-s[y],mirror_minus_orth=s[m]-s[o])
        for key in ("raw","forced"):
            stats[key+"_origin"] = l[key]==y
            stats[key+"_mirror"] = l[key]==m
            stats[key+"_orth"] = l[key]==o
    return stats


def factorial(samples):
    """Ordered as identity, query, reference, both. Never treat paired views as independent."""
    base,q,r,b = samples
    return dict(query=(base,q),ref=(base,r),both=(base,b),query_minus_ref=(r,q),
                query_after_ref=(r,b),ref_after_query=(q,b),interaction=(q-base,b-r))


def paired(rows, products, draws, seed, info):
    keys = list(rows[0][0])
    check(all(list(d)==keys for row in rows for d in row), "different metrics")
    x = np.asarray([[list(d.values()) for d in row] for row in rows],float).transpose(1,0,2)
    pairs = factorial(x)
    delta = np.column_stack([b-a for a,b in pairs.values()])
    reps = bootstrap(delta,products,draws,seed)
    ci = np.percentile(reps,[2.5,97.5],axis=0) if reps is not None else None
    for j,(effect,(a,b)) in enumerate(pairs.items()):
        for i,k in enumerate(keys):
            col = j*len(keys)+i
            diff = delta[:,col]
            yield dict(**info,effect=effect,metric=k,n=len(products),products=len(set(products)),
                       before=a[:,i].mean(),after=b[:,i].mean(),delta=diff.mean(),
                       up=int((diff>0).sum()),down=int((diff<0).sum()),
                       lo=None if ci is None else ci[0,col],hi=None if ci is None else ci[1,col])


def overlap(idx, other, axis):
    xor = {"identity":0,"h":15,"v":240}[axis]
    return len(set(other).intersection(i^xor for i in idx))/len(idx)


def quadrant(i):
    return QUADS[2*(i//16>=8)+(i%16>=8)]


def geometry(locks,vid,plan,axis):
    idx = locks["raw"][vid,plan][0]
    base = locks["raw"][vid,"identity"][0]
    peak = idx[int(np.argmax(locks["map"][vid,plan]))]
    initial = base[int(np.argmax(locks["map"][vid,"identity"]))]
    m = mirror(quadrant(initial),axis)
    o = mirror(quadrant(initial),OTHER[axis])
    return dict(overlap_same=overlap(base,idx,"identity"),overlap_mirror=overlap(base,idx,axis),
                overlap_orth=overlap(base,idx,OTHER[axis]),overlap_aligned=overlap(base,idx,PLANS[plan][0]),
                peak_same=quadrant(peak)==quadrant(initial),peak_mirror=quadrant(peak)==m,
                peak_orth=quadrant(peak)==o)


def movements(rows, by, axis, mode, key, info):
    events = Counter()
    for r in rows:
        vid = r["view_id"]
        old,new = [by[plan][vid]["loc"][key] for plan in ("identity",mode+"_"+axis)]
        events[category(old,r["loc"],axis),category(new,r["loc"],axis)] += 1
    for (a,b),n in sorted(events.items()):
        yield dict(**info,mode=mode,readout=key,source=a,target=b,n=n,
                   source_n=sum(v for (x,_),v in events.items() if x==a),total=len(rows))


def specific_response(loc,anchor):
    """H minus V quadrant preference relative to the same pre-intervention anchor."""
    h,v = mirror(anchor,"h"),mirror(anchor,"v")
    return np.asarray([loc["scores"][h]-loc["scores"][v],
                       int(loc["raw"]==h)-int(loc["raw"]==v),
                       int(loc["forced"]==h)-int(loc["forced"]==v)])


def specificity(rows, by, draws, seed, info):
    """The H/V difference cancels common shifts. Product-centered null keeps marginal preferences."""
    pos = rows[0]["visibility"]=="visible"
    for anchor in ("truth","raw_prior","forced_prior","forced_wrong"):
        if not pos and anchor in ("truth","forced_wrong"):
            continue
        picked,targets,products = [],[],[]
        for r in rows:
            vid = r["view_id"]
            loc = by["identity"][vid]["loc"]
            target = r["loc"] if anchor=="truth" else loc["raw" if anchor=="raw_prior" else "forced"]
            if target not in QUADS or (anchor=="forced_wrong" and target==r["loc"]):
                continue
            picked.append(vid)
            targets.append(QUADS.index(target))
            products.append(r["category"])
        if not picked:
            continue
        responses = []
        for mode in MODES:
            resp = []
            for vid in picked:
                h,v = [by[mode+"_"+a][vid]["loc"] for a in OTHER]
                resp.append([(specific_response(h,t)-specific_response(v,t))/2 for t in QUADS])
            responses.append(resp)
        all_y = np.asarray(responses)   # mode,view,anchor,measure
        marginal = np.empty_like(all_y)
        for name in set(products):
            ids = np.flatnonzero(np.asarray(products)==name)
            marginal[:,ids] = all_y[:,ids].mean(1,keepdims=True)
        def stack(x):
            chosen = x[:,np.arange(len(picked)),targets,:]
            return np.concatenate([np.zeros_like(chosen[:1]),chosen],axis=0)
        observed, expected = stack(all_y),stack(marginal)
        for basis,values in (("observed",observed),("within_product_null",expected),
                             ("excess",observed-expected)):
            for effect,(a,b) in factorial(values).items():
                if effect not in (*MODES,"query_minus_ref","interaction"):
                    continue
                diff = b-a
                reps = bootstrap(diff,products,draws,seed)
                for i,key in enumerate(("logit","raw","forced")):
                    yield dict(**info,anchor=anchor,basis=basis,effect=effect,metric=key,
                               n=len(picked),products=len(set(products)),value=diff[:,i].mean(),
                               **interval(None if reps is None else reps[:,i]))


def summarize(panels,values,locks,draws,seed):
    tables = defaultdict(list)
    pooled = [r for rows in panels.values() for r in rows]
    for panel,part in {**panels,"pooled":pooled}.items():
        for subset in ("visible","normal","invisible","tiny"):
            if subset=="tiny" and panel!="pooled":
                continue
            rows = [r for r in part if subset in slices(r)]
            if not rows:
                continue
            products = [r["category"] for r in rows]
            base = dict(panel=panel,subset=subset)
            for axis in OTHER:
                plans = ["identity",*(mode+"_"+axis for mode in MODES)]
                info = dict(**base,axis=axis)
                common = [r for r in rows if mirrored_target(r["questions"]["binding"],"binding",plans[1]) is not None]
                tables["coverage"].append(dict(**info,n=len(rows),eligible=len(common),
                        excluded=len(rows)-len(common),products=len({r["category"] for r in common})))
                geo = [[geometry(locks,r["view_id"],p,axis) for p in plans] for r in rows]
                tables["geometry"].extend(paired(geo,products,draws,seed,info))
                for ad in V0:
                    by = {p:values[ad,p] for p in PLANS}
                    details = dict(**info,adapter=ad)
                    for binding,eligible in ((False,rows),(True,common)):
                        if not eligible:
                            continue
                        matrix = []
                        for r in eligible:
                            vid = r["view_id"]
                            answers = [by[p][vid] for p in plans]
                            matrix.append([metrics(r,a,answers[0],axis,binding) for a in answers])
                        labels = [r["category"] for r in eligible]
                        tables["binding" if binding else "effects"].extend(paired(matrix,labels,draws,seed,details))
                    if rows[0]["visibility"]=="visible":
                        for key in ("raw","forced"):
                            for mode in MODES:
                                tables["moves"].extend(movements(rows,by,axis,mode,key,details))
            for ad in V0:
                by = {p:values[ad,p] for p in PLANS}
                tables["specificity"].extend(specificity(rows,by,draws,seed,dict(**base,adapter=ad)))
    return tables


def save(out,tables,meta):
    out.mkdir(exist_ok=True)
    outputs = {}
    for table,data in tables.items():
        path = out/(table+".csv")
        with path.open("x",encoding="utf-8",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        outputs[path.name] = digest(path)
    with (out/"summary.json").open("x") as stream:
        json.dump(dict(outputs=outputs,**meta),stream,allow_nan=False,indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs=14,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=20261228)
    a = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and a.bootstrap>0 and a.seed>=0
          and a.out.resolve().parent==(root/"scores").resolve() and a.out.name.startswith("pixel-audit-")
          and (not a.out.exists() or not any(a.out.glob("*.csv")) and not (a.out/"summary.json").exists()),
          "CPU or new output path")
    panels,values,locks,replay,meta = collect(root,jobs(root,a.runs))
    print(replay,flush=True)
    exact = all(r["first_changed"]==r["logits_changed"]==0 for r in replay)
    src = ("pixel_audit","pixel_mirror","axis_audit","reference_score","field_order","control_score",
           "score","score_io","host","resolution","data")
    meta.update(groups=384,command=sys.argv,bootstrap=a.bootstrap,seed=a.seed,replay_exact=exact,
                source={m:digest(EXP/"lt"/(m+".py")) for m in src},tolerance=TOL)
    if not exact:
        save(a.out,{"replay":replay},meta)
        raise ValueError("X2 identity vs V0, see replay.csv")
    cache,checks = verify_cache(root,panels,locks)
    meta.update(cache_entries=len(cache),wide_checks=len(checks),
                min_cpu_overlap=min(r["cpu_top64_overlap"] for r in checks),
                max_abs=max(r["max_abs"] for r in checks))
    print(meta["cache_entries"],meta["wide_checks"],meta["min_cpu_overlap"],meta["max_abs"],flush=True)
    tables = summarize(panels,values,locks,a.bootstrap,a.seed)
    tables.update(cache=cache,wide=checks,replay=replay)
    save(a.out,tables,meta)


if __name__=="__main__":
    main()
