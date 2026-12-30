"""Post-hoc CPU replay on Y/W. Swap the 16-row reference for 64 after T5's exit.
The H24/Global answer swaps are accounting checks, not candidate selection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
import shlex
import sys

import numpy as np

from . import inc_fuse as f, inc_geom_fuse as geom, inc_one_call as prior
from . import inc_guard_band_stats as stats
from .config import digest
from .inc_account import table
from .inc_fuse import TARGETS, read, require, sha
from .inc_fuse_stats import SUPPORTS, bootstrap
from .runlog import now, write_json
from .scoring import outcome

CORE, WIDE, TINY = "core12.pool", "core12.avg64", "late4.pool"
H, G = "late24.avg64", "q16.pool"
SHAPES = {CORE:(16,12), WIDE:(64,12), TINY:(16,4), H:(64,24), G:(16,72)}
ROUTES = dict(fixed76=WIDE, fixed28=CORE, all28=CORE, all76=WIDE, all20=TINY)
META = ("product","batch","camera","code","bin")
COST = ("binary","type","calls","visual","text","input","generated","blocks","ties","changes",
        "binary_invalid","type_invalid")
CHECK = ("fixed28","all28","all20")


def verify(row, expected, fields):
    for k in fields:
        value = "" if row[k] is None else str(row[k])
        require(value == expected[k], f"mismatch {k} {value!r} != {expected[k]!r}")


def native(root, pairs, manifest, hashes):
    """Replay grading directly on all five routes. Preserve literal text and decoding costs."""
    raw, audit = prior.rows(root,"short",manifest,hashes)
    require(Path(audit["source"]) == root/"dataset" and audit["n"] == len(pairs), "short pool")
    short = prior.index((r for r in raw if r["arm"].removesuffix(".r2") in SHAPES),"arm","pair_id")
    q = prior.questions(root,pairs,hashes)
    answers, signatures, templates = {}, {}, {}
    require(len(short)==10*len(pairs), "missing short cases")
    for filename, info in audit["shards"].items():
        path = Path(filename).resolve()
        require(path.is_relative_to(root/"work"), "foreign native file")
        meta = read(path.parents[1]/"provenance/native.json",hashes)
        job = json.loads(meta)
        if not SHAPES.keys() & set(job["arms"]):
            continue
        s = job["support"]
        require(s in SUPPORTS and not job["shift"] and job["manifest"]==manifest and
                Path(job["source"])==root/"dataset", "native source")
        blob = read(path,hashes)
        require(sha(blob)==info["sha256"], "native shard digest")
        fingerprint = sha(meta)
        for z in map(json.loads,blob.splitlines()):
            arm, i, side, kind = z["arm"],z["pair_id"],z["role"][0].upper(),z["kind"]
            if arm not in SHAPES:
                continue
            key = s,i,side,arm
            p = pairs[i]
            prompt = q[i,z["role"],kind]
            sel, inp, answer = z["selection"],z["input"],z["answer"]
            require(z["status"]=="passed" and z["fingerprint"]==fingerprint and answer["decode_ok"] and
                    z["support"]==s==sel["support"] and sel["support_view_id"]==p["support"][s] and
                    z["asked_id"]==prompt["question_id"] and z["body_sha256"]==sha(prompt["body"].encode()) and
                    all(z[k]==prompt[k] for k in ("product","camera","question_id","view_id","truth_letter",
                                                  "truth_semantic","defect_code")), "native provenance")
            require((inp["rows_ref"],inp["rows_query"])==SHAPES[arm] and
                    inp["length"]==inp["text_tokens"]+sum(SHAPES[arm]) and
                    answer["first_token"]==answer["ids"][0] and
                    len(answer["ids"])==answer["steps"]<=prompt["max_new_tokens"], "answer shape")
            sig = (sel["template_sha256"],inp["text_tokens"])
            require(templates.setdefault(prompt["body"],sig)==sig, "template changed")
            for part, n, cells, h in (("query",inp["rows_query"],"query_cells",slice(2,4)),
                                     ("ref",inp["rows_ref"],"ref_anchors",slice(0,2))):
                # Same length may use different selectors in general. Here sizes identify them.
                value = (sel[cells],sel["row_hashes"][h])
                require(len(value[0])==n and signatures.setdefault((s,i,side,part,n),value)==value,
                        f"unaligned {part} rows")
            r = short[arm+(".r2" if s=="R2" else ""),i]
            grade = outcome(prompt,answer,"first-token")
            tie = int(answer["bf16_tie"])
            changed = int(answer["library_token"]!=answer["first_token"])
            field = side+"_"+kind
            require((grade["parsed"] or "",prompt["truth_letter"],int(grade["correct"]),tie,changed)==
                    (r[field+"_pred"],r[field+"_truth"],int(r[field]),int(r[field+"_tie"]),
                     int(r[field+"_library_changed"])), "short vs native")
            require((*key,kind) not in answers, "duplicate answer")
            if kind=="binary":
                require(float(r[side.lower()])==z["scores"]["Yes"]-z["scores"]["No"], "binary margin")
            answers[(*key,kind)] = dict(text=inp["text_tokens"], generated=answer["steps"], ties=tie,
                                      changes=changed, valid=grade["valid"])
    require(len(answers)==len(q)*10, "incomplete native answer set")
    truth = {(s,i,side,28):(None,None,q.get((i,role,"location"),{}).get("truth_semantic"))
             for s in SUPPORTS for i in pairs for side,role in prior.ROLE.items()}
    return short, answers, truth


def decision(g, median, early, score, cut):
    call = int(not early or g>=median)
    return call, int(call and score>cut)


def assess(route, s, pid, t, short, answers, votes, truth, scores, med):
    arm = ROUTES[route]
    row = short[arm+(".r2" if s=="R2" else ""),pid]
    d = dict(target=t,support=s,pair_id=pid,arm=route,**{k:scores[k] for k in META})
    d.update(support_view=scores["support_view"],g16_median=med,cut=scores[f"t{t}"])
    for side in prior.ROLE:
        k = s,pid,side,arm
        score, g = float(scores[side.lower()]),float(scores["g16_"+side.lower()])
        call, alert = decision(g,med,route.startswith("fixed"),score,float(d["cut"]))
        # Only question availability after the alarm can affect type cost.
        typ = answers.get((*k,"type"))
        follow = alert*int(typ is not None)
        used = ([answers[(*k,"binary")]] if call else []) + ([typ] if follow else [])
        vis = sum(SHAPES[arm])*len(used)
        cost = {j:sum(a[j] for a in used) for j in ("text","generated","ties","changes")}
        cost.update(binary=call,type=follow,visual=vis,blocks=16+16*call,calls=len(used),
                    binary_invalid=call*int(not answers[(*k,'binary')]['valid']),
                    type_invalid=follow*int(typ is not None and not typ['valid']),
                    input=vis+cost["text"],g16=g,score=score,vote=votes[s,pid,side],
                    type_pred=row[side+"_type_pred"] if follow else "",type_truth=row[side+"_type_truth"])
        d.update({side+"_"+name:v for name,v in cost.items()})
        if side=="V":
            loc = truth[s,pid,side,28][2]
            ok = int(row["V_type"]) if typ else None
            located = alert*int(votes[s,pid,side]==loc) if loc else None
            d.update(hit=alert,V_no_type=alert-follow,V_loc_truth=loc,located=located,
                     type_correct=alert*ok if typ else None,joint=located*ok if typ and loc else None)
        else:
            require(typ is not None, "missing normal type")
            d.update(fp=alert,n_position=alert,n_type_wrong=alert*(1-int(row["N_type"])),
                     n_invalid=alert*int(not typ["valid"]))
    return d


def replay(root, hashes):
    pairs, groups, m = f.cohort(root/"dataset/data",hashes)
    pool,n = prior.POOLS[m]
    require(len(pairs)==n, "pool")
    short, answers, truth = native(root,pairs,m,hashes)
    votes, folds, exits, live, _, audit = prior.references(root,m,pairs,truth,hashes)
    require(Path(audit["root"])==root and audit["schema"]=="e002-T4-v1", "T5 root")
    frozen = Path(audit["frozen"])
    old, x = geom.restore(frozen,pairs,groups,[(s,k) for s in SUPPORTS for k in (*SHAPES,"g16")],hashes)
    require(hashes[str(frozen.parents[1]/"dataset/data/MANIFEST.sha256")]==prior.X, "X manifest")
    require(all(hashes[str(frozen/name)]==prior.PIN["geom-frozen/"+name] for name in ("inputs.csv","audit.json"))
            and len(old)==360, "X calibration changed")
    def rows(name):
        return prior.rows(root,name,m,hashes)[0]
    scores = prior.index((r for r in rows("geom-fuse") if r["policy"]=="frozen" and r["method"]=="m+g16"
                          and r["arm"] in SHAPES),"support","pair_id","arm")
    ref = prior.index((r for r in rows("cascade-outcomes") if r["arm"] in (*CHECK,"all76","global","h24")),
                      "support","pair_id","arm")
    guard = prior.index((r for r in rows("guard-band") if r["arm"] in CHECK),"support","pair_id","arm","target")
    require((len(scores),len(ref),len(guard),len(live))==(10*n,12*n,12*n,4*n),"misaligned endpoints")
    for name in ("exit","cascade","cascade-outcomes","diagnosis","geom-fuse","guard-band"):
        upstream = json.loads(read(root/"summary"/name/"audit.json",hashes))["inputs"]
        require(all(hashes[k]==v for k,v in upstream.items() if k in hashes), "upstream digest "+name)
    data = defaultdict(list)
    products = audit["products"]
    require(Counter((p["batch"],p["product"]) for p in pairs.values())==
            {(b,j):10 for b in audit["batches"] for j in products}, "unbalanced pool")
    for s in SUPPORTS:
        fit = {}
        for product in products:
            donor = [i for i in sorted(old) if old[i]["product"]!=product]
            require(len(donor)==340, "X donor size")
            for arm in SHAPES:
                matrix = np.array([[x[s,arm][i][1],x[s,"g16"][i][1]] for i in donor])
                _, cuts, mu, sd = geom.fit(matrix,matrix)
                med = float(np.median(matrix[:,1]))
                fit[product,arm] = cuts,mu,sd,med
            for b in audit["batches"]:
                fold = folds[s,product,b]
                require(fold["fit_sha"]==sha("\n".join(donor).encode()) and
                        med==float(fold["g16_median"]), "X median or fold")
        for i in sorted(pairs):
            p = pairs[i]
            for arm in SHAPES:
                r = scores[s,i,arm]
                cuts,mu,sd,med = fit[p["product"],arm]
                raw = short[arm+(".r2" if s=="R2" else ""),i]
                require(all(r[k]==p[k] for k in META) and all(raw[k]==p[k] for k in META if k!="batch")
                        and r["support_view"]==p["support"][s], "pairing")
                for side,event in (("v","hit"),("n","fp")):
                    g = float(exits[s,i,side.upper(),"fixed28"]["g16"])
                    value = ((np.array([float(raw[side]),g])-mu)/sd).sum()
                    require(float(r["g16_"+side])==g and float(r[side])==value and
                            all(float(r[key])==cut and int(r[event+key[1:]])==(value>cut)
                                for key,cut in cuts.items()), "frozen score")
            for t in TARGETS:
                for a,arm in ROUTES.items():
                    d = assess(a,s,i,t,short,answers,votes,truth,scores[s,i,arm],med)
                    for side,role in prior.ROLE.items():
                        z = live[s,i,role]
                        require(z["view_id"]==p[role]["view_id"] and z["support_view"]==p["support"][s] and
                                (not a.startswith("fixed") or int(z["binary_call"])==d[side+"_binary"]),
                                "T5 call mask")
                        if a=="fixed28":
                            require(int(z[f"original_t{t}"])==d["hit" if side=="V" else "fp"], "T5 live alert")
                            if t==10:
                                costs = ("binary_call","type_call","query_blocks","visual_rows","text_rows",
                                         "generated_tokens","bf16_ties","library_changed")
                                require(all(int(z[k])==d[side+"_"+j] for k,j in zip(costs,
                                        ("binary","type","blocks","visual","text","generated","ties","changes"))),
                                        "live T5 costs")
                    if a in CHECK:
                        verify(d,guard.pop((s,i,a,str(t))),(*stats.METRICS,*stats.COST))
                    if t==10 and a!="fixed76":
                        base = ref.pop((s,i,a))
                        verify(d,base,base)
                    data[t,s,a].append(d)
    require(not guard and len(ref)==4*n, "unchecked controls")
    return pool,m,audit,data,swaps(pairs,short,scores,votes,truth,ref),len(answers)


def swaps(pairs,short,scores,votes,truth,ref):
    """Always call H24; vary one post-alarm answer, without changing who was alerted."""
    cases = []
    for i in sorted(pairs):
        row = dict(pair_id=i,**{k:pairs[i][k] for k in META})
        for s in SUPPORTS:
            h,g = [short[a+(".r2" if s=="R2" else ""),i] for a in (H,G)]
            loc = truth[s,i,"V",28][2]
            vote = int(loc==votes[s,i,"V"])
            eligible = bool(loc and h["V_type_truth"])
            require(all(h[k]==g[k] for k in ("V_type_truth","V_location_truth")), "different menu labels")
            for a,name,r in ((H,"h24",h),(G,"global",g)):
                z = scores[s,i,a]
                hit,fp = int(z["hit10"]),int(z["fp10"])
                check = dict(hit=hit,fp=fp,joint=hit*vote*int(r["V_type"]) if eligible else None,
                             n_type_wrong=fp*(1-int(r["N_type"])))
                verify(check,ref.pop((s,i,name)),check)
            row.update({s+"_hit":int(scores[s,i,H]["hit10"]),s+"_vote":votes[s,i,"V"],s+"_truth":loc})
            for name,r in (("H",h),("G",g)):
                for k in ("V_type_pred","V_location_pred","V_type_truth","V_location_truth"):
                    row[s+"_"+name+"_"+k]=r[k]
            for name,r,position in (("HH",h,h),("HG",h,g),("HV",h,None),("GV",g,None)):
                point = vote if position is None else int(position["V_location"] or 0)
                row[s+"_"+name] = row[s+"_hit"]*int(r["V_type"])*point if eligible else None
        for name in ("HH","HG","HV","GV"):
            a,b = [row[s+"_"+name] for s in SUPPORTS]
            require((a is None)==(b is None), "swap eligibility")
            row[name] = a*b if a is not None else None
        cases.append(row)
    require(not ref, "unused H24 controls")
    summary = []
    for name,ctrl in (("HG","HH"),("HV","HG"),("HV","HH"),("GV","HV")):
        ok = [r for r in cases if r[name] is not None]
        summary.append(dict(support="both",target=10,arm=name,reference=ctrl,n=len(ok),
            value=sum(r[name] for r in ok),control=sum(r[ctrl] for r in ok),
            gained=sum(r[name]>r[ctrl] for r in ok),lost=sum(r[name]<r[ctrl] for r in ok)))
    return dict(swaps=summary,swap_cases=cases)


def analyze(data,audit):
    base = data[10,"R1","fixed28"]
    ids = [z["pair_id"] for z in base]
    products,group = np.unique([z["product"] for z in base],return_inverse=True)
    w = bootstrap(18,4000,42)
    require(products.tolist()==audit["products"] and sha(w.tobytes())==audit["weights_sha"], "draw stream")
    groups = stats.strata(base)
    qs = np.array([z["code"]=="QS" for z in base])
    tables, vectors = defaultdict(list), {}
    for t in TARGETS:
        for s in (*SUPPORTS,"both"):
            for a in ROUTES:
                ctx = dict(target=t,support=s,arm=a)
                if s=="both":
                    v = {k:stats.combine(vectors[t,"R1",a][k],vectors[t,"R2",a][k],k)
                         for k in stats.METRICS}
                else:
                    rows = data[t,s,a]
                    require([z["pair_id"] for z in rows]==ids, "unpaired rows")
                    v = stats.vectors(rows)
                    totals = {side+"_"+k:sum(r[side+"_"+k] for r in rows) for side in prior.ROLE for k in COST}
                    totals.update({k:totals["V_"+k]+totals["N_"+k] for k in COST})
                    total = 2*len(rows)
                    for k in ("input","text","generated"):
                        v[k+"_per_image"] = np.array([(r["V_"+k]+r["N_"+k])/2 for r in rows])
                    tables["cost"].append(dict(**ctx,queries=total,**totals,
                        mean_binary_rows=totals["binary"]*sum(SHAPES[ROUTES[a]])/total,
                        mean_total_rows=totals["visual"]/total,mean_input=totals["input"]/total,
                        mean_generated=totals["generated"]/total,mean_blocks=totals["blocks"]/total,
                        saved_N_binary=1-totals["N_binary"]/len(rows),saved_binary=1-totals["binary"]/total))
                    tables["cases"].extend(rows)
                v.update(hit_QS=np.where(qs,v["hit"],np.nan),hit_nonQS=np.where(qs,np.nan,v["hit"]),
                         miss_QS=np.where(qs,1-v["hit"],np.nan))
                vectors[t,s,a]=v
                summary = ctx.copy()
                for k in (*stats.METRICS,"hit_QS","miss_QS","hit_nonQS"):
                    summary[k]=int(np.nansum(v[k]))
                    summary[k+"_n"]=int(np.isfinite(v[k]).sum())
                tables["main"].append(summary)
            primary = vectors[t,s,"fixed76"]
            for a in CHECK+("all76",):
                ref = vectors[t,s,a]
                ctx = dict(target=t,support=s,arm="fixed76",reference=a)
                if a=="all76":
                    for k in stats.METRICS:
                        require(np.nanmax(primary[k]-ref[k])<=0, "exit created alarm")
                for k in (*stats.METRICS,"hit_QS","hit_nonQS","miss_QS","saved_binary","saved_N_binary",
                          "calls_per_image","rows_per_image","input_per_image","generated_per_image","blocks_per_image"):
                    if k not in primary:
                        continue
                    report = stats.paired(primary[k],ref[k],group,w)
                    tables["ci"].append(dict(**ctx,metric=k,**report))
                    if t==10 and s!="both" and a=="all76" and k in ("hit","hit_QS","saved_binary","saved_N_binary"):
                        limit = dict(hit=-.02,hit_QS=-.05,saved_binary=.20,saved_N_binary=.30)[k]
                        tables["screen"].append(dict(**ctx,metric=k,**report,min_delta=limit,
                            point_meets=int(report["contrast"]>=limit),risk=int(report["lo"]<limit)))
                if a in ("fixed28","all76"):
                    tables["strata"].extend(stats.group_rows(ctx,groups,primary,ref))
                for j,pid in enumerate(ids):
                    delta = {k:int(primary[k][j]-ref[k][j]) for k in stats.METRICS
                             if np.isfinite(primary[k][j]) and primary[k][j]!=ref[k][j]}
                    if delta:
                        tables["flips"].append(dict(**ctx,pair_id=pid,**{k:base[j][k] for k in META},**delta))
    return tables


def run(root,out):
    require(not out.exists() and out==root/"summary/exit76", "fresh summary/exit76 required")
    started = now()
    hashes = {}
    pool,m,audit,data,extra,n = replay(root,hashes)
    tables = analyze(data,audit)
    tables.update(extra)
    require(all(digest(p)==h for p,h in hashes.items()), "source changed during replay")
    names = ("inc_exit76","inc_one_call","inc_fuse","inc_fuse_stats","inc_geom_fuse",
             "inc_guard_band_stats","inc_account","runlog","config","scoring")
    sources = {name+".py":digest(Path(__file__).with_name(name+".py")) for name in names}
    sources["../tests/test_inc_exit76.py"] = digest(Path(__file__).parents[1]/"tests/test_inc_exit76.py")
    out.mkdir()
    checks = {}
    for key,records in tables.items():
        file = out/(key+".csv")
        table(file,records)
        checks[file.name]=digest(file)
    pairs = audit["pairs"]
    write_json(out/"audit.json",dict(schema="e002-T9-v1",command=shlex.join(sys.orig_argv),
        started=started,finished=now(),root=str(root),cwd=str(Path.cwd()),manifest=m,pool=pool,pairs=pairs,
        inputs=hashes,source=sources,sha=checks,numpy=np.__version__,seed=42,draws=4000,
        python=sys.version,host=platform.node(),frozen=audit["frozen"],batches=audit["batches"],
        thresholds=dict(saved_N_binary=.30,saved_binary=.20,hit=-.02,hit_QS=-.05),
        weights_sha=audit["weights_sha"],routes=ROUTES,shapes=SHAPES,native_answers=n,
        records={k:len(v) for k,v in tables.items()},call_mask_checked=4*pairs,live_cost_checked=4*pairs,
        cascade_outcomes_checked=12*pairs,guard_checked=12*pairs,
        scope="Post-hoc offline replay after exploratory inspection. X leave-product-out gates frozen. "
        "T5 actual call mask shared with fixed76. No new generation. 10% primary, 5% secondary. "
        "Both = V intersection and N union; miss_QS is complement of hit_QS. Missing QA excluded only "
        "from its metric. Normal wrong type includes invalid. All alarms carry a vote. Costs per one "
        "support include separate prefills and real generated lengths. Full g16/H16 for all, H24/G24 "
        "and merger for continuing requests. Support build excluded. No latency extrapolation. "
        "Score and vote columns on skipped images are counterfactual diagnostics. "
        "Only binary call masks are identical. Type call counts depend on alerts. "
        "Intervals are fixed-gate paired product bootstrap fractions; flips record arm minus reference. "
        "Swap audit: fixed H24 alarm at 10%; first letter H24 or Global type, second H24 or Global raw "
        "location or V external votes. No new position policy. Raw location would need a separate call."))
    print(out, {k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    run(args.root.resolve(),args.out.resolve())
