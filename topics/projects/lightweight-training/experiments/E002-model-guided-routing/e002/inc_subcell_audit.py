"""Rebuild both masks and the common subpatch pairs on CPU, then audit each host."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from statistics import mean, median

from .config import digest, YES, NO
from .inc_subcell import RAW, MAIN, DENSE
from .runlog import write_json
from .scoring import READINGS, binary_reading


def contrasts(m):
    """V-minus-N oriented intervention effects. No imputation for unmatched cells."""
    out = {}
    for arm in m["N"]:
        if arm != "base":
            insert = m["N"][arm]-m["N"]["base"]
            remove = m["V"]["base"]-m["V"][arm]
            out[arm] = dict(insert=insert,remove=remove,local=(insert+remove)/2)
    for target,control,label in (("target","sibling","main"),("dense_max","dense_min","dense")):
        if target in out:
            out[label] = {k:out[target][k]-out[control][k] for k in out[target]}
    return out


def dose_summary(info, h32, table):
    lookup = {4*c+j:i*4+j for i,c in enumerate(info["union"]) for j in range(4)}
    measures = {}
    for arm,indices in info["plans"].items():
        if arm=="base":
            continue
        values=dict(pixel=[info["rms"][str(i//4)][i%4] for i in indices])
        values.update({"h32_"+k:[v[lookup[i]] for i in indices] for k,v in h32.items()})
        for s in "NV":
            values.update({"merger_"+s+"_"+k:v for k,v in table[s][arm]["selection"]["merger_dose"].items()})
        measures[arm] = {k:mean(v) for k,v in values.items()}
    if "target" in measures:
        measures["main_gap"] = {k:v-measures["sibling"][k] for k,v in measures["target"].items()}
        for name, val in (("pixel",lambda j:info["rms"][str(j//4)][j%4]),
                          ("h32",lambda j:h32["rms"][lookup[j]])):
            measures["main_gap"][name+"_mae"] = mean(abs(val(i)-val(j)) for i,j,_ in info["pairs"])
    return measures


def check(ctx,pair,rows,cases,prior):
    pid,model=pair["pair_id"],ctx.model
    qs,info,px=ctx.prepare(pair)
    arms=info["plans"]
    table={s:{a:rows["subcell",model,pid,s,a] for a in arms} for s in "NV"}
    first=table["N"]["base"]["selection"]
    if "target" in arms:
        if ([x//4 for x in arms["target"]] != [x//4 for x in arms["sibling"]]
                or any(info["masses"][str(x//4)][x%4]<=0 for x in arms["target"])
                or any(info["masses"][str(x//4)][x%4]!=0 for x in arms["sibling"])):
            raise ValueError("untreated sibling not in same cell")
    for s in "NV":
        q=qs[s]
        for arm, row in table[s].items():
            a,sel=row["answer"],row["selection"]
            idx=arms[arm]
            active={j//4 for j in idx}
            ident=arm=="base" and (model=="qwen" or s=="N")
            if (row["provenance"]!=ctx.provenance or row["pair_info"]!=info or row["test"]!="subcell"
                    or row["model"]!=model or row["support"]!="R1" or row["variant"]!="base"
                    or any(row[k]!=q[k] for k in ("question_id","kind","pair_id","view_id","product","camera","role"))
                    or row["body_sha256"]!=sha256(q["body"].encode()).hexdigest()
                    or row["input"]!=ctx.base[q["question_id"]]["input"]
                    or sel["indices"]!=idx or sel["arm"]!=arm or sel["side"]!=s
                    or sel["hashes"]!=first["hashes"] or sel["h32_dose"]!=first["h32_dose"]
                    or sel["parent_identity"]!=ident or sel["clamp"]!=("N" if model=="ad" else "none")
                    or sel["matched_cell_equivalence"]!=(arm=="whole") or not sel["all_cell_equivalence"]
                    or sel["all_cell_sha"]!=table[s]["base"]["selection"]["all_cell_sha"]
                    or sel["changed_subpatch"]!=sorted(set(idx)&set(sel["changed_subpatch"]))
                    or sel["changed"]!=sorted(active&set(sel["changed"]))
                    or (sel["raw_sha"]!=first["hashes"]["z"][s])!=bool(sel["changed"])):
                raise ValueError(f"bad transplant {pid} {s} {arm}")
            for dose,n in ((sel["h32_dose"],4*len(info["union"])),(sel["merger_dose"],len(active))):
                if not all(len(v)==n and all(math.isfinite(y) for y in v) for v in dose.values()):
                    raise ValueError("bad dose")
            if not (a["ids"][0]==a["first_token"] and len(a["ids"])==a["steps"] and a["decode_ok"]
                    and 1<=a["steps"]<=q["max_new_tokens"] and (a["bf16_tie"] or a["first_token"]==a["library_token"])
                    and row["margin"]==row["scores"]["Yes"]-row["scores"]["No"] and math.isfinite(row["margin"])):
                raise ValueError("invalid answer")
            if ident:
                ctx.verify_identity(row)
            if pid in prior and arm=="base":
                joint=prior[pid]["effects"]["mask"]
                if row["margin"]!=joint["margins"][s*2] or binary_reading(a,"first-token")!=joint["first"][s*2]:
                    raise ValueError("graft changed")
            if "reused_from" in row:
                old=rows[tuple(row["reused_from"])]
                if (old["selection"]["raw_sha"]!=sel["raw_sha"] or old["selection"]["hashes"]!=sel["hashes"]
                        or old["answer"]!=a or old["scores"]!=row["scores"] or old["question_id"]!=row["question_id"]):
                    raise ValueError("reuse mismatch")
    m={s:{k:r["margin"] for k,r in t.items()} for s,t in table.items()}
    labels={s:{k:binary_reading(r["answer"],"first-token") for k,r in t.items()} for s,t in table.items()}
    case=cases.get(pid)
    tag=case["tag"] if case else "unknown"
    high=bool(case and min(float(case["cov_q16-global"]),float(case["cov_ad16"]))>.9)
    cohorts=ctx.sample.manifest.get("cohorts",{})
    deep=any(pid in cohorts.get(k,[]) for k in ("deep_1","deep_2"))
    priority=deep or tag=="reverse" or (high and tag=="ad_only14")
    return dict(pair_id=pid,product=pair["product"],camera=pair["camera"],tag=tag,area=info["area"],
                high=high,priority=priority,deep=deep,near=max(map(abs,info["direct"]["shift_cells"]))<=1,
                coverage=info["coverage"],unmatched=info["unmatched"],direct=info["direct"],defect=info["defect"],
                eligible=len(info["cells"]),dense=len(info["dense"]),uniform=len(info["uniform"]),
                matched_subpatches=len(info["pairs"]),frame=bool(info["frame_cells"]),margins=m,first=labels,
                effects=contrasts(m),doses=dose_summary(info,first["h32_dose"],table),
                ties=[s+"_"+k for s,t in table.items() for k,r in t.items() if r["answer"]["bf16_tie"]])


def summarize(items):
    def desc(x):
        return dict(n=len(x),median=median(x),mean=mean(x),positive=sum(v>0 for v in x)) if x else dict(n=0)
    result=dict(n=len(items),missing_main=sum(not r["eligible"] for r in items),
                missing_dense=sum(not r["dense"] for r in items),
                coverage=desc([r["coverage"].get("target",0.) for r in items]))
    for arm in (*MAIN,*DENSE,"main","dense"):
        data=[r for r in items if arm in r["effects"]]
        stats={k:desc([r["effects"][arm][k] for r in data]) for k in ("insert","remove","local")}
        stats["both_positive"]=sum(min(r["effects"][arm][k] for k in ("insert","remove"))>0 for r in data)
        if arm not in ("main","dense"):
            for s in "NV":
                stats[s]=dict(Counter(f"{r['first'][s]['base'] or 'invalid'}->{r['first'][s][arm] or 'invalid'}"
                                      for r in data))
        result[arm]=stats
    main=[r for r in items if r["eligible"]]
    if main:
        result["dose_target_minus_sibling"]={k:desc([r["doses"]["main_gap"][k] for r in main])
                                              for k in main[0]["doses"]["main_gap"]}
    return result


def audit(ctx,shards,output,casefile=None,graft=None):
    cases,prior,files,rows={},{},{},{}
    if casefile:
        with casefile.open() as f:
            cases={r["pair_id"]:r for r in csv.DictReader(f)}
        if any(p["pair_id"] not in cases or cases[p["pair_id"]]["question_id"]!=p["visible"]["view_id"]+"::binary"
               for p in ctx.pairs):
            raise ValueError("wrong cohort file")
    if graft:
        prior={r["pair_id"]:r for r in json.loads(graft.read_text())
               if r["clamp"]==("N" if ctx.model=="ad" else "none")}
        if not any(p["pair_id"] in prior for p in ctx.pairs):
            raise ValueError("no comparable graft cases")
    for shard in shards:
        path=shard.resolve()/"answers/subcell.jsonl"
        files[str(path)]=digest(path)
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                key=tuple(row["key"])
                if row["status"]!="passed" or key in rows:
                    raise ValueError(f"duplicate or failed {key}")
                rows[key]=row
    lines=[check(ctx,p,rows,cases,prior) for p in ctx.pairs]
    if len(rows)!=sum(2+6*int(r["eligible"]>0)+4*int(r["dense"]>0) for r in lines):
        raise ValueError("unexpected records")
    groups=defaultdict(list)
    for r in lines:
        flags=["all",r["tag"],r["area"],"priority" if r["priority"] else "remainder",
               "direct<=1" if r["near"] else "direct>1"]
        if r["deep"]:
            flags.append("deep")
        if r["high"] and r["tag"]=="ad_only14":
            flags.append("ad_only14_high")
        if r["coverage"].get("target",0.)>=.5:
            flags.append("target50")
            if r["near"]:
                flags.append("target50_near")
        for tag in flags:
            groups[tag].append(r)
    ans=[r["answer"] for r in rows.values()]
    summary=dict(model=ctx.model,pairs=len(lines),rows=len(rows),files=files,source=ctx.provenance,
                 audit_sha256=digest(__file__),cases_sha256=digest(casefile) if casefile else None,
                 graft_sha256=digest(graft) if graft else None,verified_graft_pairs=sum(r["pair_id"] in prior for r in lines),
                 bf16_ties=sum(a["bf16_tie"] for a in ans),
                 library_changes=sum(a["library_token"]!=a["first_token"] for a in ans),
                 invalid={tag:sum(binary_reading(a,tag) is None for a in ans) for tag in READINGS},
                 groups={g:summarize(v) for g,v in groups.items()})
    write_json(output/"summary"/f"subcell-{ctx.model}-pairs.json",lines)
    write_json(output/"summary"/f"subcell-{ctx.model}.json",summary)
    print(ctx.model,"verified",len(lines),"pairs",len(rows),"rows")
