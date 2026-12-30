"""Independent CPU endpoint, isolation, scope and semantic audits of inc_twin."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

from .config import digest
from .inc_relay_check import describe, require
from .inc_sem import NONE, groups, pair_list, parent_binary, prompts, records, same
from .inc_sem_check import semantic
from .inc_twin import inputs, metadata, choose, PARTS
from .runlog import write_json
from .scoring import READINGS, binary_reading

ORDERS = ("RC", "CR")
SOURCES = ("A", "B", "M")
MODES = ("free", "isolate", "early", "late")
ARMS = [("free", "N"), ("identity", "N")] + [(m,s) for m in MODES for s in SOURCES]


def compare_counts(info, label):
    require(len(info["changed"]) == len(info["max_abs"]) == 28 and
            all(0 <= c <= 100 and math.isfinite(v) and (v > 0) == (c > 0)
                for c,v in zip(info["changed"],info["max_abs"])), label)


def verify(g, q, variant, rows, parents):
    root = rows["RC","free","N"]
    hashes = root["selection"]["hashes"]
    start = root["selection"]["start"]
    require(hashes["carriers"]["R"] != hashes["carriers"]["C"]
            and len(set(hashes["heads"].values())) == 4 and start >= 676+476
            and start+200 < root["input"]["length"], "invalid carrier or prefix geometry")
    require(root["input"]["rows_query"] == root["input"]["rows_ref"] == 676, "wrong row count")
    if q["kind"] == "binary" and parents:
        require(same(root,parents[g["views"]["N"]]),"binary parent endpoint")
    for layout in ORDERS:
        normal = rows[layout,"free","N"]
        for mode, s in ARMS:
            row = rows[layout,mode,s]
            r = row["intervention"]
            ans = row["answer"]
            read = mode in ("early","late")
            recipient = "N" if read else s
            block = layout[int(mode == "late")] if read else None
            sel = dict(layout=layout, start=start, mode=mode, source=s, recipient=recipient,
                       band=[15,21] if read else None, hashes=hashes, block=block)
            label = str(row["key"])
            require(row["group"] == g and row["input"] == root["input"] and row["selection"] == sel
                    and row["test"] == "inc-twin" and row["support"] == "R1" and row["status"] == "passed"
                    and row["question_id"] == q["question_id"] and row["kind"] == q["kind"]
                    and row["variant"] == variant and row["menu"] == q["menu"] and "truth_letter" not in row
                    and row["body_sha256"] == sha256(q["body"].encode()).hexdigest(), "scope "+label)
            require(r["layers"] == 28 and r["decode_steps"] == ans["steps"]-1 and ans["decode_ok"]
                    and 1 <= len(ans["ids"]) == ans["steps"] <= q["max_new_tokens"]
                    and ans["first_token"] == ans["ids"][0]
                    and (ans["bf16_tie"] or ans["first_token"] == ans["library_token"])
                    and set(row["scores"]) == (set(q["menu"]) or {"Yes","No"})
                    and abs(sum(math.exp(v) for v in row["scores"].values())-1) < 1e-5, "answer "+label)
            if q["kind"] == "binary":
                require(row["margin"] == row["scores"]["Yes"]-row["scores"]["No"], "binary "+label)
            if mode == "identity":
                require(same(row,normal) and not any(r["changed"]), "identity "+label)
            if mode == "isolate":
                c = r["clamp"]
                compare_counts(c, "source clamp "+label)
                require(c["layers"] == 28 and c["decode_steps"] == r["decode_steps"] and not c["changed"][0]
                        and not any(r["early"]["count"]), "source non-target "+label)
            if read:
                require(not any(r["changed"][:14]+r["changed"][22:]), "scope "+label)
                require(len(r["changed"]) == len(r["max_abs"]) == 28
                        and all(0 <= n <= 200 and math.isfinite(d) and (n>0) == (d>0)
                                for n,d in zip(r["changed"],r["max_abs"])), "clamp "+label)
            for slot in ("early", "late"):
                info = r[slot]
                changes = info["count"]
                require(len(changes) == 28 and not changes[0] and all(0 <= v <= 100 for v in changes)
                        and len(info["band_sha"]) == 64 and math.isfinite(info["relative_norm"])
                        and (info["relative_norm"]>0) == any(changes[14:21]), "trace "+label)
                if read and mode == slot:
                    origin = "free" if mode == "early" else "isolate"
                    donor = rows[layout,origin,s]["intervention"][slot]
                    require(info["band_sha"] == donor["band_sha"] and
                            changes == [0]*14+donor["count"][14:21]+[0]*7, "donor replay "+label)
                elif read or s == "N" or (mode == "isolate" and slot == "early"):
                    require(not any(changes) and info["band_sha"] == normal["intervention"][slot]["band_sha"],
                            "non-target replay "+label)


def factorial(arms):
    """RC: R earlier, C later. CR: C earlier, R later. Positive favors C or the later slot."""
    c_late = arms["RC_late"] - arms["RC_early"]
    c_early = arms["CR_early"] - arms["CR_late"]
    return dict(C_minus_R=(c_late+c_early)/2, late_minus_early=(c_late-c_early)/2,
                C_minus_R_RC=c_late, C_minus_R_CR=c_early)


def result(rows, labels, prior):
    def call(row):
        if labels:
            return semantic(row, labels)
        a = row["answer"]
        return dict(ab=row["margin"], gate=row["margin"], actual=binary_reading(a,"first-token") or "invalid",
                    readings={mode:binary_reading(a,mode) for mode in READINGS})
    base = {l:call(rows[l,"free","N"]) for l in ORDERS}
    calls, signal, movement, gate, ties = {}, {}, {}, {}, {}
    for layout in ORDERS:
        for mode in MODES:
            key = layout+"_"+mode
            arm = {s:rows[layout,mode,s] for s in SOURCES}
            x = calls[key] = {s:call(row) for s,row in arm.items()}
            signal[key] = x["A"]["ab"]-x["B"]["ab"] if labels else (x["A"]["ab"]+x["B"]["ab"])/2 - x["M"]["ab"]
            gate[key] = {s:x[s]["gate"]-base[layout]["gate"] for s in SOURCES}
            ties[key] = [s for s, row in arm.items() if row["answer"]["bf16_tie"]]
            if mode in ("early","late"):
                movement[key] = {s:r["intervention"][mode]["relative_norm"] for s,r in arm.items()}
    comparison = None
    if prior is not None:
        if labels:
            require(prior["calls"]["N"] == base["RC"] and prior["labels"] == labels, "L3 choice endpoint")
            comparison = prior["delta"]
        else:
            require(prior["margins"]["N"] == base["RC"]["ab"], "L3 binary endpoint")
            m = prior["margins"]
            comparison = {tag:(m[p+"A"]+m[p+"B"])/2-m[p+"M"] for tag,p in (("fixed",""), ("relay","toN_"))}
    return dict(base=base, calls=calls, signal=signal, gate=gate, movement=movement, labels=labels,
                contrasts=factorial(signal), ties=ties, L3=comparison)


def summary(cases):
    if not cases:
        return dict(n=0)
    stats = lambda values: describe(values) if values else None
    report = dict(n=len(cases), signal={}, contrasts={}, gate={}, answer={}, relative_norm={})
    report["layout_change_N"] = sum(x["base"]["RC"]["actual"] != x["base"]["CR"]["actual"] for x in cases)
    report["layout_gate_N"] = stats([x["base"]["CR"]["gate"]-x["base"]["RC"]["gate"] for x in cases])
    for k in cases[0]["signal"]:
        report["signal"][k] = stats([x["signal"][k] for x in cases])
        report["gate"][k] = {s:stats([x["gate"][k][s] for x in cases]) for s in SOURCES}
        if k in cases[0]["movement"]:
            report["relative_norm"][k] = {s:stats([x["movement"][k][s] for x in cases]) for s in SOURCES}
        v = [x["calls"][k][s]["actual"] for x in cases for s in "AB"]
        if cases[0]["labels"]:
            report["answer"][k] = dict(n=len(v), correct=sum(
                x["calls"][k][s]["actual"] == x["labels"][i] for x in cases for i,s in enumerate("AB")),
                none=v.count(NONE), invalid=v.count("invalid"))
        else:
            report["answer"][k] = {s:dict(Counter(x["calls"][k][s]["actual"] for x in cases)) for s in SOURCES}
    for k in cases[0]["contrasts"]:
        report["contrasts"][k] = stats([x["contrasts"][k] for x in cases])
    if cases[0]["L3"]:
        report["L3"] = {k:stats([x["L3"][k] for x in cases]) for k in cases[0]["L3"]}
    return report


def aggregate(entries):
    results = {}
    paired = {}
    for key in sorted({job for e in entries for job in e["tasks"]}):
        group = [(min(g["group"]["coverage"].values()) >= .9, g["tasks"][key]) for g in entries if key in g["tasks"]]
        results[key] = dict(all=summary([x for _,x in group]),
                            high=summary([x for ok,x in group if ok]),
                            positive_prefix=summary([x for _,x in group if min(
                                x["signal"]["RC_free"],x["signal"]["CR_free"])>0]),
                            no_relay_ties=summary([x for _,x in group if not any(
                                x["ties"][k] for k in x["movement"])]))
    for kind in ("type", "location"):
        pairs = [(e["tasks"][kind+"/base"],e["tasks"][kind+"/shift"])
                 for e in entries if all(kind+"/"+v in e["tasks"] for v in ("base","shift"))]
        if pairs:
            paired[kind] = dict(n=len(pairs))
            for field in ("signal","contrasts"):
                paired[kind][field] = {k:dict(
                    positive=sum(min(a[field][k],b[field][k])>0 for a,b in pairs),
                    negative=sum(max(a[field][k],b[field][k])<0 for a,b in pairs))
                    for k in pairs[0][0][field]}
    return dict(by_task=results, both_menus=paired)


def audit(args):
    plans, questions = inputs(args.source, pair_list(args.pairs) if args.pairs else groups(args.source))
    meta = metadata(args.source)
    parent = parent_binary(args.source,plans)
    prior = {}
    if args.sem:
        full = json.loads(args.sem.read_text())
        require(full["status"] == "passed" and all(full["provenance"][k] == meta[k] for k in (
            "source","implementation","manifest","parent")), "L3 mismatch")
        prior = {item["group"]["pairs"][0]:item for item in full["cases"]}
    found, files, ties, unchanged = {}, {}, Counter(), Counter()
    for run in args.runs:
        path = run/"answers/twin.jsonl"
        shards = set()
        for row in records(path):
            k = tuple(row["key"])
            require(k not in found and all(row["provenance"][f] == v for f,v in meta.items()),"duplicate/stale key")
            require(choose(row["provenance"]["part"],k[1],k[2]),"wrong prompt subset")
            shards.add((row["provenance"]["part"],row["provenance"]["shard"]))
            found[k] = row
            a = row["answer"]
            ties["bf16"] += a["bf16_tie"]
            ties["library_changes"] += a["first_token"] != a["library_token"]
            if k[4] in ("early","late") and not any(row["intervention"][k[4]]["count"]):
                unchanged["/".join(k[3:])] += 1
        require(len(shards)==1, "empty or mixed shard")
        files[str(path)] = dict(sha256=digest(path), part_and_pairs=next(iter(shards)))
    wanted = {(pid,k,v,l,m,s) for pid,g in plans.items() for k,v,_ in prompts(g,questions)
              if choose(args.part,k,v) for l in ORDERS for m,s in ARMS}
    require(found.keys() == wanted and wanted, f"missing {len(wanted-found.keys())} extra {len(found.keys()-wanted)}")
    entries = []
    for pid,g in plans.items():
        tasks = {}
        for k,v,q in prompts(g,questions):
            if not choose(args.part,k,v):
                continue
            rows = {(l,m,s):found[pid,k,v,l,m,s] for l in ORDERS for m,s in ARMS}
            verify(g,q,v,rows,parent)
            base = None
            if prior:
                require(all(g[f] == val for f,val in prior[pid]["group"].items()),"wrong L3 group")
                base = prior[pid]["binary"] if k == "binary" else prior[pid]["choices"][k][v]
            tasks[k+"/"+v] = result(rows,g["kinds"].get(k),base)
        if tasks:
            entries.append(dict(group=g,tasks=tasks))
    return dict(status="passed",groups=len(entries),rows=len(found), provenance=meta, audit=digest(__file__),
                L3=digest(args.sem) if args.sem else None, files=files, ties=ties, unchanged=unchanged,
                definitions=dict(signal="choices: AB log margin on A minus B. Binary: mean A/B minus M.",
                                 C_minus_R="C vs R averaged over both fixed layouts",
                                 late_minus_early="later vs earlier slot averaged over both fixed layouts",
                                 high="both visible masks have >=90% of their area in retained source prefix",
                                 positive_prefix="A/B prefix signal positive in both free layouts",
                                 movement="Frobenius norm of donor minus N over layer inputs 15..21, divided by N norm",
                                 L3="unchanged original comparator and full raw input controls"),
                **aggregate(entries), cases=entries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--pairs",type=Path)
    p.add_argument("--sem",type=Path)
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--part",choices=PARTS,default="both")
    args=p.parse_args()
    require(args.out.suffix == ".json" and not args.out.resolve().is_relative_to(args.source.resolve())
            and args.out.resolve() not in [v.resolve() for v in (args.sem,args.pairs) if v], "unsafe summary path")
    report=audit(args)
    write_json(args.out,report)
    print("verified",report["groups"],"groups",report["rows"],"rows")


if __name__=="__main__":
    main()
