"""CPU-only audit and paired semantic comparisons, keeping both menu orders separate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path

from .inc_relay_check import describe, require
from .inc_sem import ARMS, BAND, NONE, SIDES, dataset, jobs, pair_list, parent_binary, prompts, provenance, records, same
from .runlog import write_json
from .config import digest
from .scoring import READINGS, binary_reading, parse

CONTRASTS = {"natural": ("trueA", "trueB"), "fixed": ("A", "B"), "relay": ("toN_A", "toN_B")}


def semantic(row, labels):
    menu = row["menu"]
    scores = {menu[k]: v for k, v in row["scores"].items()}
    gate = max(v for k, v in scores.items() if k != NONE) - scores[NONE]
    actual = menu.get(parse(row["kind"], row["answer"]["text"], menu), "invalid")
    return dict(ab=scores[labels[0]]-scores[labels[1]], gate=gate, actual=actual)


def validate(g, prompt, variant, rows, bases):
    require(set(rows) == set(ARMS), "missing semantic arms")
    q = prompt
    start = rows["N"]["selection"]["start"]
    hashes = rows["N"]["selection"]["hashes"]
    for arm, r in rows.items():
        replay = arm.startswith("toN_")
        s = arm[-1]
        raw = "N" if replay else s
        select = dict(raw=raw, compare=s if arm.startswith("true") else "N", trajectory=s if replay else None,
                      start=start, end=start+100, band=list(BAND) if replay else None, hashes=hashes)
        require(r["key"] == [g["pairs"][0], q["kind"], variant, arm] and r["status"] == "passed"
                and r["group"] == g and r["receiver_view"] == g["views"][raw] and r["selection"] == select
                and r["question_id"] == q["question_id"] and r["menu"] == q["menu"] and r["arm"] == arm
                and r["body_sha256"] == hashlib.sha256(q["body"].encode()).hexdigest()
                and r["input"] == rows["N"]["input"] and r["support"] == "R1" and r["kind"] == q["kind"]
                and r["input"]["rows_query"] == r["input"]["rows_ref"] == 676
                and start + 100 < r["input"]["length"] and "truth_letter" not in r, "receiver/menu mismatch "+arm)
        a, info = r["answer"], r["intervention"]
        require(set(r["scores"]) == (set(q["menu"]) or {"Yes","No"})
                and all(math.isfinite(v) for v in r["scores"].values())
                and abs(sum(math.exp(v) for v in r["scores"].values())-1) < 1e-5
                and info["layers"] == 28 and info["decode_steps"] == a["steps"]-1
                and 0 < len(a["ids"]) == a["steps"] <= q["max_new_tokens"] and a["decode_ok"]
                and a["first_token"] == a["ids"][0] and (a["library_token"] == a["first_token"] or a["bf16_tie"]),
                "bad scores or decoder "+arm)
        if q["kind"] == "binary":
            require(r["margin"] == r["scores"]["Yes"]-r["scores"]["No"], "binary margin")
            if bases and arm in ("N","trueA","trueB"):
                require(same(r,bases[g["views"][raw]]), "parent binary endpoint "+arm)
        if replay:
            diffs, changed = info["from_N"], info["changed"]
            require(len(diffs) == len(changed) == len(info["max_abs"]) == 28 and
                    all(0 <= v <= 100 for v in diffs+changed) and not any(diffs[:14]+diffs[21:])
                    and not any(changed[:14]+changed[22:]), "switch leak "+arm)
            if s == "N":
                require(not any(diffs+changed) and same(r,rows["N"]), "identity failure")


def choice(rows, labels):
    calls = {s: semantic(r, labels) for s, r in rows.items()}
    delta = {k: calls[a]["ab"]-calls[b]["ab"] for k,(a,b) in CONTRASTS.items()}
    changes = {}
    for arm in ("toN_A","toN_B","toN_M"):
        changes[arm] = dict(gate=calls[arm]["gate"]-calls["N"]["gate"],
                            ab=calls[arm]["ab"]-calls["N"]["ab"],
                            transition=calls["N"]["actual"]+"->"+calls[arm]["actual"])
    return dict(labels=labels, delta=delta, calls=calls, changes=changes,
                relay_tie=any(rows[k]["answer"]["bf16_tie"] for k in CONTRASTS["relay"]),
                ties=[s for s in ARMS if rows[s]["answer"]["bf16_tie"]])


def binary(rows):
    return dict(margins={s:r["margin"] for s,r in rows.items()},
                delta={s:rows["toN_"+s]["margin"]-rows["N"]["margin"] for s in ("A","B","M")},
                readings={reading:{s:binary_reading(r["answer"],reading) or "invalid" for s,r in rows.items()}
                          for reading in READINGS})


def summarize(entries):
    if not entries:
        return {"n":0}
    out = {"n":len(entries)}
    for name,(a,b) in CONTRASTS.items():
        out[name] = dict(delta=describe([x["delta"][name] for x in entries]),
                         correct=sum(x["calls"][arm]["actual"] == x["labels"][i]
                                     for x in entries for i,arm in enumerate((a,b))),
                         off_target=sum(x["calls"][arm]["actual"] == x["labels"][1-i]
                                        for x in entries for i,arm in enumerate((a,b))),
                         none=sum(x["calls"][arm]["actual"] == NONE for x in entries for arm in (a,b)),
                         invalid=sum(x["calls"][arm]["actual"] == "invalid" for x in entries for arm in (a,b)))
    out["gate"] = {s:describe([x["changes"]["toN_"+s]["gate"] for x in entries]) for s in ("A","B","M")}
    out["gate_AB_minus_M"] = describe([sum(x["changes"]["toN_"+s]["gate"] for s in "AB")/2
                                       -x["changes"]["toN_M"]["gate"] for x in entries])
    clean = [x["delta"]["relay"] for x in entries if not x["relay_tie"]]
    out["relay_no_ties"] = dict(n=len(clean),delta=describe(clean) if clean else None)
    positive = [x["delta"]["relay"] for x in entries if min(x["delta"]["natural"], x["delta"]["fixed"]) > 0]
    out["relay_given_positive_controls"] = dict(n=len(positive), delta=describe(positive) if positive else None)
    return out


def aggregate(cases, kind):
    cases = [x["choices"][kind] for x in cases if kind in x["choices"]]
    return dict(n=len(cases), base=summarize([x["base"] for x in cases]),
                shift=summarize([x["shift"] for x in cases]),
                both_positive={name:sum(min(x[v]["delta"][name] for v in x)>0 for x in cases) for name in CONTRASTS},
                both_negative={name:sum(max(x[v]["delta"][name] for v in x)<0 for x in cases) for name in CONTRASTS})


def audit(args):
    groups, questions = dataset(args.source)
    if args.pairs:
        groups = {pid:groups[pid] for pid in pair_list(args.pairs)}
    meta = provenance(args.source)
    bases = parent_binary(args.source, groups)
    data, files, ties, unchanged = {}, {}, Counter(), Counter()
    for run in args.runs:
        path = run/"answers/sem.jsonl"
        shard, hashes = set(), set()
        for r in records(path):
            key = tuple(r["key"])
            pid,k,v,a = key
            require(pid in groups and key not in data and all(r["provenance"][f] == y for f,y in meta.items()),
                    "unexpected/duplicate key or provenance mismatch")
            hashes.add(r["provenance"]["shard_sha256"])
            shard.add(pid)
            data[key] = r
            ties["ties"] += r["answer"]["bf16_tie"]
            ties["library_changes"] += r["answer"]["library_token"] != r["answer"]["first_token"]
            if a in ("toN_A","toN_B","toN_M") and not any(r["intervention"]["from_N"]):
                unchanged[a] += 1
        require(len(hashes) == 1 and all((p,k,v,s) in data for p in shard for k,v in jobs(groups[p]) for s in ARMS),
                "incomplete shard")
        files[str(path)] = dict(sha256=digest(path),pairs_sha256=hashes.pop(),groups=len(shard))
    require(set(data) == {(p,k,v,a) for p,g in groups.items() for k,v in jobs(g) for a in ARMS}, "coverage")
    cases = []
    for pid,g in groups.items():
        case = dict(group=g,choices=defaultdict(dict))
        for kind,variant,prompt in prompts(g,questions):
            rows = {a:data[pid,kind,variant,a] for a in ARMS}
            validate(g,prompt,variant,rows,bases)
            if kind == "binary":
                case["binary"] = binary(rows)
            else:
                case["choices"][kind][variant] = choice(rows,g["kinds"][kind])
        cases.append(case)
    result = {kind:aggregate(cases,kind) for kind in ("type","location")}
    result["binary"] = {s:dict(delta=describe([x["binary"]["delta"][s] for x in cases]),
                                first=dict(Counter(x["binary"]["readings"]["first-token"]["N"]+"->"+
                                                   x["binary"]["readings"]["first-token"]["toN_"+s] for x in cases)))
                        for s in ("A","B","M")}
    return dict(status="passed", groups=len(cases), rows=len(data), provenance=meta, files=files,
                definitions=dict(delta="(s(labelA)-s(labelB)) for donor A minus donor B on same prompt",
                                 gate="max non-none score minus none; changes from N",
                                 correct="actual answer equals donor label, diagnostic denominator 2n",
                                 M="second unrelated normal from same product, camera and R1",
                                 fixed="raw A and B with cmp_N at input", natural="paired A and B",
                                 relay="only comparator outputs at 15..21 switch in common N receiver"),
                overall=result, cases=cases, unchanged=unchanged, ties=ties)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,help="optional subset of group IDs")
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    path = args.out.resolve()
    require(args.source.resolve() not in path.parents and path.suffix == ".json"
            and (not args.pairs or path != args.pairs.resolve()), "unsafe output")
    result = audit(args)
    write_json(path,result)
    print(f"verified {result['groups']} groups / {result['rows']} rows")


if __name__ == "__main__":
    main()
