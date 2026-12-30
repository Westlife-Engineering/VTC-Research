"""T7 / F10. Replay an original type question in place of binary then type (CPU).

python -B -m e002.inc_one_call --root Y --calibration X --out Y/summary/one-call
Requires accepted short, geom-fuse, exit, diagnosis, cascade and cascade-outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_exit, inc_geom_fuse
from .config import digest
from .inc_account import table
from .inc_fuse import TARGETS, read, require, sha
from .inc_fuse_stats import SUPPORTS, bootstrap
from .inc_guard_band_stats import paired
from .runlog import now, write_json
from .scoring import NONE, outcome

X = "b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e"
POOLS = {"96d3b6ce16b3d6d14abe6a884008ba90c7c933a8858450f8743e37283d3a3f7c": ("Y",720),
         "5a7779058177611b2fd39e69795eedb853375e5b42ed38937ece6d048991ee21": ("W",1080)}
PIN = {"geom-frozen/audit.json":"00293687b0a2070e5f1be014725203f433aabac7b4b1a2182840a4ccf0c1fb81",
       "geom-frozen/inputs.csv":"8b28b5d4112a4da367b8d9ef660d1fbe91d4a00d9937581bfb2120f7757f3699",
       "short/audit.json":"0e56b7539fb0f89949d94c0945406d843ec86d55aa58a32680a32d9c3d7ed264",
       "short/cases.csv":"4c46c54e56cc61cde1d05383ae3a4682ce23b6f29511790c8b9b871bfc756ddc"}
ROLE = {"V":"visible","N":"normal"}
ARMS = {"core12.pool":28, "late4.pool":20}
# Name -> score. fixed* keeps the original median action, all* always calls.
ROUTES = {"fixed_one":"tg", "fixed28":"mg", "all_one":"tg", "all28":"mg",
          "fixed_t":"t", "all_t":"t", "g16":"g", "all20":"m20g"}
CONTROLS = ("fixed28","all28","all20","g16")
ORDER = ("g24","h24","g16","h16")
METRICS = ("hit","hit_QS","hit_nonQS","fp","located","type_correct","joint",
           "n_position","n_type_wrong","n_concrete","n_invalid","v_none","v_invalid","v_other")
COST = ("calls","input","visual","text","generated","blocks")
META = ("product","batch","camera","code","bin")


def rows(root, name, manifest, hashes, file="cases.csv"):
    folder = root/"summary"/name
    audit = json.loads(read(folder/"audit.json",hashes))
    require(audit["manifest"] == manifest, f"{name} manifest")
    raw = read(folder/file, hashes)
    require(sha(raw) == audit.get("sha",audit.get("tables",{}))[file], f"changed {name}/{file}")
    return csv.DictReader(raw.decode().splitlines()), audit


def index(records, *keys):
    out = {}
    for r in records:
        k = tuple(r[f] for f in keys)
        require(k not in out, f"duplicate {k}")
        out[k] = r
    return out


def questions(root, pairs, hashes):
    folder = root/"dataset/data"
    lock = {n:h for h,n in (z.split() for z in read(folder/"MANIFEST.sha256", hashes).decode().splitlines())}
    raw = read(folder/"questions.jsonl", hashes)
    require(sha(raw) == lock["questions.jsonl"], "changed questions")
    result = {}
    for q in map(json.loads,raw.splitlines()):
        p, role, kind = pairs[q["pair_id"]], q["role"], q["kind"]
        key = q["pair_id"],role,kind
        require(q["view_id"] == p[role]["view_id"] and key not in result and
                q["question_id"] == q["view_id"]+"::"+kind and
                all(p[k] == q[k] for k in ("product","camera")), "question identity")
        if kind != "binary":
            require(kind in ("type","location") and q["menu"].keys() == q["options"].keys() and
                    q["menu"][q["truth_letter"]] == q["truth_semantic"] and
                    (q["truth_semantic"] == NONE) == (role == "normal"), "menu mismatch")
        result[key] = q
    return result


def type_margin(scores, menu):
    require(scores.keys() == menu.keys() and np.isfinite(list(scores.values())).all(), "bad scores")
    none, = (letter for letter,v in menu.items() if v == NONE)
    return max(v for letter,v in scores.items() if letter != none) - scores[none], none


def native_row(r, q, record, side, template):
    """Read t from scores. Grade only the actual generated text, including invalid answers."""
    kind, arm, a, sel, inp = r["kind"], r["arm"], r["answer"], r["selection"], r["input"]
    require(r["status"] == "passed" and r["asked_id"] == r["question_id"] and
            r["body_sha256"] == sha(q["body"].encode()) and all(q[k] == r[k] for k in
            ("view_id","question_id","role","pair_id","truth_letter","truth_semantic","product",
             "camera","kind","defect_code")) and a["decode_ok"] and a["first_token"] == a["ids"][0]
            and len(a["ids"]) == a["steps"] <= q["max_new_tokens"], "changed prompt or generation")
    require(inp["length"] == inp["text_tokens"]+ARMS[arm] and inp["rows_ref"] == 16 and
            inp["rows_query"] == len(sel["query_cells"]) == ARMS[arm]-16 and
            sel["ref_anchors"] == [y*24+x for y in range(0,24,6) for x in range(0,24,6)],
            "input dimensions")
    signature = (sel["template_sha256"],inp["text_tokens"])
    require(template.setdefault(q["body"],signature) == signature, "template changed")
    result = outcome(q,a,"first-token")
    tie, changed = int(a["bf16_tie"]), int(a["library_token"] != a["first_token"])
    tag = side+"_"+kind
    require((result["parsed"] or "",q["truth_letter"],int(result["correct"]),tie,changed) ==
            (record[tag+"_pred"],record[tag+"_truth"],int(record[tag]),int(record[tag+"_tie"]),
             int(record[tag+"_library_changed"])), "raw vs short answer")
    scores = r["scores"]
    none = ""
    if kind == "type":
        margin, none = type_margin(scores,q["menu"])
        require(margin == float(record[tag+"_gate"]), "wrong t")
    else:
        margin = scores["Yes"] - scores["No"]
        require(np.isfinite(margin) and margin == float(record[side.lower()]), "wrong m")
    return dict(score=margin,none=none,state=result["state"],pred=result["parsed"],truth=q["truth_letter"],
                correct=int(result["correct"]),text=inp["text_tokens"],steps=a["steps"],tie=tie,changed=changed)


def native(root, manifest, pairs, x, hashes, calibration=False):
    records, audit = rows(root,"short",manifest,hashes)
    require(audit["source"] == str(root/"dataset") and audit["n"] == len(pairs), "short source")
    q = questions(root,pairs,hashes)
    template, identity, data, output = {}, {}, {}, {}
    short = index((r for r in records if r["arm"].removesuffix(".r2") in ARMS),"arm","pair_id")
    require(len(short) == len(pairs)*4, "incomplete short")
    for name, meta in audit["shards"].items():
        path = Path(name).resolve()
        require(path.is_relative_to(root/"work"), "foreign shard")
        provenance = read(path.parents[1]/"provenance/native.json", hashes)
        info = json.loads(provenance)
        if not ARMS.keys() & set(info["arms"]):
            continue
        support = info["support"]
        require(support in SUPPORTS and not info["shift"] and info["manifest"] == manifest and
                info["source"] == str(root/"dataset"), "foreign native answers")
        sig = sha(provenance)
        raw = read(path,hashes)
        require(sha(raw) == meta["sha256"], "changed answer shard")
        for r in map(json.loads,raw.splitlines()):
            pid, role, arm, kind = r["pair_id"],r["role"],r["arm"],r["kind"]
            if arm not in ARMS or kind == "location" or (calibration and role != "normal"):
                continue
            sel = r["selection"]
            require(r["fingerprint"] == sig and r["support"] == sel["support"] == support and
                    r["variant"] == ("base" if support == "R1" else "r2") and
                    sel["support_view_id"] == pairs[pid]["support"][support], "native support")
            key = support,pid,role,arm
            proof = tuple(sel[k] for k in ("source_hash","row_hashes","ref_anchors","query_cells"))
            require(identity.setdefault(key,proof) == proof and (*key,kind) not in data, "selection or duplicate")
            rec = short[arm+(".r2" if support == "R2" else ""),pid]
            data[(*key,kind)] = native_row(r,q[pid,role,kind],rec,role[0].upper(),template)
    for i,s in enumerate(SUPPORTS):
        for j,pid in enumerate(sorted(pairs)):
            p = pairs[pid]
            require(p["support"]["R1"] != p["support"]["R2"], "identical supports")
            for d,(side,role) in enumerate(ROLE.items()):
                if calibration and side != "N":
                    continue
                for a,arm in enumerate(ARMS):
                    rec = short[arm+(".r2" if s == "R2" else ""),pid]
                    key = s,pid,role,arm
                    binary = data.pop((*key,"binary"))
                    typ = data.pop((*key,"type"),None)
                    loc = q.get((pid,role,"location"))
                    require(all(rec[k] == p[k] for k in ("product","camera","bin","code")) and
                            binary["score"] == x[i,j,d,a] and bool(typ) == ((pid,role,"type") in q)
                            == bool(rec[side+"_type_truth"]) and bool(loc) == bool(rec[side+"_location_truth"])
                            and (side == "V" or (typ and loc)), "native eligibility or F7 disagreement")
                    output[s,pid,side,ARMS[arm]] = (binary,typ,loc["truth_semantic"] if loc else None)
    require(not data, "unused native rows")
    return output


def references(root, manifest, pairs, answers, hashes):
    # Repeat the original ordered four votes, including on images with no location question.
    votes = {}
    for name in ("direct","direct2","g7direct1","g7direct2"):
        raw, audit = rows(root,name,manifest,hashes)
        s = audit["support"]
        for r in raw:
            arm = r["arm"].removesuffix(".r2")
            if arm not in {"qwen."+v+".4" for v in ORDER}:
                continue
            pid = r["pair_id"]
            require(r["arm"].endswith(".r2") == (s == "R2") and
                    all(pairs[pid][k] == r[k] for k in ("product","camera","bin")), "vote alignment")
            for side in ROLE:
                key = s,pid,side,arm.split(".")[1]
                require(key not in votes, "duplicate vote")
                votes[key] = r[side.lower()+"_loc"]
    data, audit = rows(root,"diagnosis",manifest,hashes,"location.csv")
    require(tuple(audit["order"]) == ORDER, "vote order")
    loc = index((r for r in data if r["arm"] == "core12.pool"),"support","pair_id","role")
    forced = {}
    for s in SUPPORTS:
        for pid in pairs:
            for side, role in ROLE.items():
                order = [votes.pop((s,pid,side,k)) for k in ORDER]
                require(set(order) <= {"upper-right","upper-left","lower-right","lower-left"}, "quadrant")
                vote = max(order,key=Counter(order).get)
                forced[s,pid,side] = vote
                truth = answers[s,pid,side,28][2]
                if truth:
                    r = loc.pop((s,pid,role))
                    require(r["forced"] == vote and r["truth"] == truth, "four-vote mismatch")
    require(not votes and not loc, "stray locations")
    raw, _ = rows(root,"exit",manifest,hashes,"folds.csv")
    folds = index((r for r in raw if r["policy"] == "frozen"),"support","product","batch")
    raw, audit = rows(root,"exit",manifest,hashes)
    exits = index((r for r in raw if r["arm"] in CONTROLS and r["policy"] == "frozen"),
                  "support","pair_id","role","arm")
    raw, _ = rows(root,"cascade",manifest,hashes)
    live = index(raw,"support","pair_id","role")
    raw, _ = rows(root,"cascade-outcomes",manifest,hashes)
    ref = index((r for r in raw if r["arm"] in CONTROLS),"support","pair_id","arm")
    return forced,folds,exits,live,ref,audit


def fit(s, product, old, normals, geom, batches, checks):
    """X only, 340 non-held normals in pair_id order. Keep full-call gates even after early exit."""
    donors = [i for i in sorted(old) if old[i]["product"] != product]
    require(len(donors) == 340 and len({old[i]["product"] for i in donors}) == 17, "donor fold")
    x = np.array([[normals[s,i,"N",28][0]["score"],normals[s,i,"N",20][0]["score"],
                   geom[i],normals[s,i,"N",28][1]["score"]] for i in donors])
    fold = dict(support=s, product=product, fit_sha=sha("\n".join(donors).encode()), n_fit=len(donors),
                g16_median=float(np.median(x[:,2])))
    original = {k:fold[k] for k in ("fit_sha","n_fit","g16_median")}
    for tag, cols, prior in (("mg",[0,2],"original"),("m20g",[1,2],"all20"),("tg",[3,2],None),
                             ("t",[3],None),("g",[2],"g16"),("m",[0],"m")):
        matrix = np.ascontiguousarray(x[:,cols])
        z,cuts,mu,sd = inc_geom_fuse.fit(matrix,matrix)
        for j,idx in enumerate(cols):
            key = ("m","m20","g16","t")[idx]
            if len(cols) == 2:
                for field, value in ((key+"_mean",mu[j]),(key+"_sd",sd[j])):
                    require(fold.setdefault(field,float(value)) == value, "inconsistent reduction")
                    if tag == "mg":
                        original[field] = value
        for target in TARGETS:
            cut = cuts[f"t{target}"]
            fold[f"{tag}_cut{target}"] = cut
            fold[f"{tag}_fp{target}"] = int((z>cut).sum())
            require((z>cut).sum() <= len(donors)*target//100, "calibration tie")
            if prior:
                original[f"{prior}_t{target}"] = cut
    for batch in batches:
        r = checks.pop((s,product,batch))
        require(int(r["n_held"]) == 10 and all(
            (r[k] if k == "fit_sha" else float(r[k])) == v for k,v in original.items()), "X fold mismatch")
    return fold


def action(arm, target, fold, g, binary, typ):
    """Choose the alarm before grading. A type-first alarm never forces a concrete answer."""
    score = ROUTES[arm]
    early = arm.startswith("fixed") and g < fold["g16_median"]
    fallback = score in ("tg","t") and typ is None
    if fallback:
        score = "mg" if score == "tg" else "m"
    direct = score in ("tg","t")
    first = typ if direct else binary
    if score == "g":
        value = g
    elif score in ("m","t"):
        value = first["score"]
    else:
        key = score[:-1]
        value = ((first["score"]-fold[key+"_mean"])/fold[key+"_sd"] +
                 (g-fold["g16_mean"])/fold["g16_sd"])
    cut = fold[f"{score}_cut{target}"]
    base = int(value > cut)
    alarm = base * int(not early)
    bc = int(not early and not direct and score != "g")
    tc = int(not early and typ is not None and (direct or alarm))
    active = ([binary] if bc else [])+([typ] if tc else [])
    text = sum(a["text"] for a in active)
    visual = len(active)*(20 if arm == "all20" else 28)
    return dict(alarm=alarm, base=base, score=score, margin=value, cut=cut, fallback=int(fallback and not early),
                binary=bc, type=tc, calls=len(active), text=text, visual=visual, input=visual+text,
                blocks=16+16*int(not early and (score != "g" or alarm)),
                generated=sum(a["steps"] for a in active), ties=sum(a["tie"] for a in active),
                changes=sum(a["changed"] for a in active))


def assess(arm, target, fold, g, answers, vote):
    result = {}
    for side in ROLE:
        binary,typ,loc = answers[side]
        a = action(arm,target,fold,g[side],binary,typ)
        alarm = a["alarm"]
        result.update({side+"_"+k:v for k,v in a.items()})
        # These fields describe the source, even when a call was skipped.
        result[side+"_g16"] = g[side]
        result[side+"_m"] = binary["score"]
        result[side+"_vote"] = vote[side]
        result[side+"_loc_truth"] = loc
        for k in ("none","score","pred","truth","state"):
            result[side+"_type_"+k] = typ[k] if typ else None
        if side == "V":
            located = alarm*int(vote[side] == loc) if loc else None
            result.update(hit=alarm,located=located,V_no_type=int(alarm and not typ),
                          type_correct=alarm*typ["correct"] if typ else None,
                          joint=located*typ["correct"] if loc and typ else None)
            for state in ("none","invalid","other"):
                result["v_"+state] = alarm*int(typ["state"] == state) if typ else None
        else:
            result.update(fp=alarm,n_position=alarm,n_type_wrong=alarm*(1-typ["correct"]),
                          n_concrete=alarm*int(typ["state"] == "other"),
                          n_invalid=alarm*int(typ["state"] == "invalid"))
            require(result["n_concrete"]+result["n_invalid"] == result["n_type_wrong"], "normal states")
    return result


def verify(r, p, exits, live, ref):
    s,i,arm,t = (r[k] for k in ("support","pair_id","arm","target"))
    for side,role in ROLE.items():
        key = s,i,side,arm
        e = exits[key]
        require(e["view_id"] == p[role]["view_id"] and e["support_view"] == p["support"][s] and
                all(e[k] == p[k] for k in ("product","batch","camera")) and
                float(e["g16"]) == r[side+"_g16"] and int(e["call"]) == r[side+"_binary"] and
                int(e[f"base{t}"]) == r[side+"_base"] and int(e[f"hit{t}"]) == r[side+"_alarm"],
                f"exit mismatch {key} at {t}")
        if t == TARGETS[-1]:
            exits.pop(key)
        if arm == "fixed28":
            z = live[s,i,role]
            require(z["support_view"] == p["support"][s] and z["view_id"] == p[role]["view_id"] and
                    int(z[f"original_t{t}"]) == r[side+"_alarm"], "live decision mismatch")
            if t == 10:
                compare = dict(binary_call="binary",type_call="type",query_blocks="blocks",
                               visual_rows="visual",text_rows="text",generated_tokens="generated",
                               bf16_ties="ties",library_changed="changes")
                require(all(int(z[k]) == r[side+"_"+v] for k,v in compare.items()), "live cost mismatch")
            else:
                live.pop((s,i,role))
    if t == 10:
        expected = ref.pop((s,i,arm))
        require(all(("" if r[k] is None else str(r[k])) == v for k,v in expected.items()),
                f"cascade outcomes mismatch {s} {i} {arm}")


def replay(root, cal, hashes):
    frozen = cal/"summary/geom-frozen"
    for name,expected in PIN.items():
        require(sha(read(cal/"summary"/name,hashes)) == expected, "X pin mismatch")
    pairs,x,old,prior,meta = inc_exit.source(root,frozen,hashes)
    manifest = meta["manifest"]
    pool,n = POOLS[manifest]
    require(len(pairs)==n and hashes[str(cal/"dataset/data/MANIFEST.sha256")] == X, "cohort")
    normals = native(cal,X,old,prior,hashes,True)
    answers = native(root,manifest,pairs,x,hashes)
    forced,checks,exits,live,ref,audit = references(root,manifest,pairs,answers,hashes)
    for folder in (frozen,root/"summary/geom-fuse",root/"summary/exit",root/"summary/diagnosis",
                   root/"summary/cascade",root/"summary/cascade-outcomes"):
        upstream = json.loads(read(folder/"audit.json",hashes))["inputs"]
        require(all(hashes[k]==v for k,v in upstream.items() if k in hashes), "source hash disagreement")
    require(Path(audit["root"]) == root and Path(audit["frozen"]) == frozen and
            audit["pairs"] == n and audit["schema"] == "e002-T4-v1", "exit source")
    products,batches = audit["products"],audit["batches"]
    require(len(products)==18 and len(batches)==n//180 and
            Counter((p["batch"],p["product"]) for p in pairs.values()) ==
            {(b,p):10 for b in batches for p in products}, "unbalanced cohort")
    data,folds = defaultdict(list),{}
    for j,s in enumerate(SUPPORTS):
        geom = dict(zip(sorted(old),prior[j,:,1,2]))
        for product in products:
            folds[s,product] = fit(s,product,old,normals,geom,batches,checks)
        for k,i in enumerate(sorted(pairs)):
            p = pairs[i]
            f = folds[s,p["product"]]
            g = dict(zip(ROLE,x[j,k,:,2]))
            vote = {r:forced[s,i,r] for r in ROLE}
            fields = dict(support=s,pair_id=i,support_view=p["support"][s],**{k:p[k] for k in META})
            for arm in ROUTES:
                raw = {r:answers[s,i,r,20 if arm == "all20" else 28] for r in ROLE}
                for t in TARGETS:
                    rec = dict(**fields,arm=arm,target=t,**assess(arm,t,f,g,raw,vote))
                    if arm in CONTROLS:
                        verify(rec,p,exits,live,ref)
                    data[t,s,arm].append(rec)
    require(not checks and not exits and not live and not ref, "unmatched controls")
    return pool,data,list(folds.values()),audit


def screen(report):
    """Point and percentile interval decisions for fixed_one minus fixed28."""
    metric = report["metric"]
    limit,op = {"hit":(-.02,">="),"hit_QS":(-.05,">="),"fp":(.01,"<="),
                "joint":(0,">="),"calls":(0,"<"),"input":(0,"<")}[metric]

    def meets(x):
        return bool(x >= limit if op == ">=" else x <= limit if op == "<=" else x < limit)

    ends = [meets(report[k]) for k in ("lo","hi")]
    return dict(**report, operator=op, limit=limit, point_meets=int(meets(report["contrast"])),
                interval="inside" if all(ends) else "crosses" if any(ends) else "outside")


def vectors(rows):
    out = {k:np.array([r[k] for r in rows],float) for k in METRICS if k not in ("hit_QS","hit_nonQS")}
    for k in COST:
        for side in ROLE:
            tag = side+"_"+k
            out[tag] = np.asarray([r[tag] for r in rows],float)
        out[k] = (out["V_"+k]+out["N_"+k])/2
    return out


def both(a,b):
    result = {}
    for k in METRICS:
        if k in ("hit_QS","hit_nonQS"):
            continue
        require(np.array_equal(np.isfinite(a[k]),np.isfinite(b[k])), "support eligibility mismatch")
        result[k] = (np.maximum if k=="fp" or k.startswith("n_") else np.minimum)(a[k],b[k])
    return result


def strata(base):
    groups = defaultdict(list)
    for j,r in enumerate(base):
        for axis in ("product","batch","V_type_none","N_type_none"):
            groups[axis,r[axis] or "missing"].append(j)
    return groups


def analyze(data,audit):
    base = data[10,"R1","fixed28"]
    keys = [(r["pair_id"],*(r[k] for k in META),r["N_type_none"],r["V_type_none"]) for r in base]
    products,idx = np.unique([r["product"] for r in base],return_inverse=True)
    weights = bootstrap(len(products),4000,42)
    require(products.tolist() == audit["products"] and sha(weights.tobytes()) == audit["weights_sha"],
            "bootstrap stream")
    qs = np.array([r["code"] == "QS" for r in base])
    groups = strata(base)
    tables = defaultdict(list)
    v = {}
    for key,records in data.items():
        require([(r["pair_id"],*(r[k] for k in META),r["N_type_none"],r["V_type_none"])
                 for r in records] == keys, "unpaired rows")
        v[key] = vectors(records)
    for t in TARGETS:
        for s in (*SUPPORTS,"both"):
            for arm in ROUTES:
                context = dict(target=t,support=s,arm=arm)
                if s == "both":
                    v[t,s,arm] = both(v[t,"R1",arm],v[t,"R2",arm])
                else:
                    records = data[t,s,arm]
                    totals = {}
                    for k in (*COST,"binary","type","ties","changes","fallback","no_type"):
                        for side in ROLE:
                            tag = side+"_"+k
                            if tag in records[0]:
                                totals[tag] = sum(r[tag] for r in records)
                    totals.update({k:totals["V_"+k]+totals["N_"+k] for k in COST})
                    tables["cost"].append(dict(**context,queries=len(records)*2,**totals,
                        **{"mean_"+k:totals[k]/(2*len(records)) for k in COST}))
                x = v[t,s,arm]
                x["hit_QS"] = np.where(qs,x["hit"],np.nan)
                x["hit_nonQS"] = np.where(~qs,x["hit"],np.nan)
                summary = context.copy()
                for k in METRICS:
                    summary[k] = int(np.nansum(x[k]))
                    summary[k+"_n"] = int(np.isfinite(x[k]).sum())
                tables["main"].append(summary)
            contrasts = [("fixed_one",ref) for ref in ROUTES if ref != "fixed_one"]
            for arm,ref in contrasts+[("all_one","all28"),("all_one","all_t")]:
                x,y = v[t,s,arm],v[t,s,ref]
                context = dict(target=t,support=s,arm=arm,reference=ref)
                for k in x:
                    report = dict(**context,metric=k,**paired(x[k],y[k],idx,weights))
                    tables["ci"].append(report)
                    if ref == "fixed28" and ((s == "both" and k == "joint") or
                            (s != "both" and k in {"calls","input","hit","hit_QS","fp"})):
                        tables["screen"].append(screen(report))
                if ref != "fixed28":
                    continue
                for (axis,level),ids in groups.items():
                    for k in x:
                        normal = k == "fp" or k.startswith("n_")
                        if axis.endswith("_none") and (k not in METRICS or normal != axis.startswith("N")):
                            continue
                        a,b = x[k][ids],y[k][ids]
                        n = int(np.isfinite(a).sum())
                        if n:
                            tables["strata"].append(dict(**context,metric=k,axis=axis,level=level,n=n,
                                value=float(np.nansum(a)),control=float(np.nansum(b)),
                                gained=float(np.nansum(np.maximum(a-b,0))),
                                lost=float(np.nansum(np.maximum(b-a,0)))))
                for j,row in enumerate(base):
                    changes = {k:int(x[k][j]-y[k][j]) for k in METRICS
                               if np.isfinite(x[k][j]) and x[k][j]!=y[k][j]}
                    if changes:
                        tables["changes"].append(dict(**context,**{k:row[k] for k in
                            ("pair_id",*META,"V_type_none","N_type_none")},**changes))
    return tables


def run(root,cal,out):
    started = now()
    require(not out.exists(), "use a new path")
    source = {f:digest(Path(__file__).with_name(f+".py")) for f in
              ("inc_one_call","inc_exit","inc_exit_stats","inc_geom_fuse","inc_fuse","inc_fuse_stats",
               "inc_guard_band_stats","inc_account","runlog","config","scoring")}
    source["test_inc_one_call"] = digest(Path(__file__).parents[1]/"tests/test_inc_one_call.py")
    hashes = {}
    pool,data,folds,prior = replay(root,cal,hashes)
    tables = analyze(data,prior)
    tables["folds"] = folds
    tables["cases"] = [r for records in data.values() for r in records]
    checks = {}
    for target in TARGETS:
        selected = [r for r in tables["screen"] if r["target"] == target]
        require(len(selected) == 11,"incomplete screening")
        checks[target] = dict(point_meets=all(r["point_meets"] for r in selected),
            interval_inside=all(r["interval"]=="inside" for r in selected),
            point_fail=[r["support"]+"/"+r["metric"] for r in selected if not r["point_meets"]],
            crossing=[r["support"]+"/"+r["metric"] for r in selected if r["interval"]=="crosses"])
    require(all(digest(k)==v for k,v in hashes.items()),"input changed during audit")
    out.mkdir(parents=True,exist_ok=False)
    outputs = {}
    for name,records in tables.items():
        path = out/(name+".csv")
        table(path,records)
        outputs[path.name] = digest(path)
    n = prior["pairs"]
    write_json(out/"audit.json",dict(schema="e002-T7-F10-v1",pool=pool,root=str(root),calibration=str(cal),
        started=started,finished=now(),cwd=str(Path.cwd()),command=shlex.join(sys.orig_argv),
        python=sys.version,numpy=np.__version__,environment={k:os.environ.get(k) for k in
        ("CUDA_VISIBLE_DEVICES","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")},
        source=source,inputs=hashes,sha=outputs,manifest=prior["manifest"],pairs=n,batches=prior["batches"],
        products=prior["products"],weights_sha=prior["weights_sha"],seed=42,draws=4000,checks=checks,
        records={name:len(v) for name,v in tables.items()},routes=ROUTES,order=ORDER,exit_checked=16*n,
        cascade_checked=4*n,cascade_outcomes_checked=8*n,controls=CONTROLS,
        design="Offline replay. Y exploratory, W pre-specified sensitivity. Primary fixed_one minus "
               "fixed28 at 10%, secondary 5%. No new calls or speed measurements. X only, same support, "
               "340 normals from 17 other products, population SD, full-call strict greater than cut. "
               "fixed* skips below X median g16.4. t is largest original concrete letter log score minus "
               "no-visible-defect log score. tg, mg, m20g sum z scores of t, m28, m20 respectively with "
               "g16.4. t is raw when alone. Missing t falls back to mg for tg, m for t. g16 only calls "
               "type on eligible alarms. Uncalled scores and answers are source values in cases.csv.",
        metrics="Type graded on original output after alarm, location by four votes on alarm. Missing "
                "questions excluded only from affected semantic denominators. All N alarms append a "
                "location. n_type_wrong includes invalid. both uses V intersection and N union. "
                "Paired fixed-gate product bootstrap, percentile 95%, fractions or per-image costs, "
                "no multiplicity correction. Gains/losses are positive/negative change magnitudes, "
                "including for errors. changes.csv records signed changes, blank means no change or "
                "ineligible. None-letter strata are side-specific. Costs per support at batch one, "
                "one independent prefill per actual call, input = text with template + both images, "
                "no cross-call reuse. Generated tokens separate. Blocks count per-query tower depth. "
                "Reference construction and lookup excluded. Overall costs in ci are per-pair means "
                "of V and N, with V_* and N_* costs also shown separately. fallback counts actual "
                "binary calls replacing missing types. The screen uses each support individually "
                "for detection, QS, false positives, calls and input, and both for joint."))
    print(pool,out,checks,outputs["cases.csv"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","calibration","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    run(args.root.resolve(),args.calibration.resolve(),args.out.resolve())
