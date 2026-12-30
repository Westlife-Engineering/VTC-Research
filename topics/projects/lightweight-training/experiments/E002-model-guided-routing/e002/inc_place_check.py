"""P1 CPU audit. A positive drop means a relative shift toward the translated quadrant."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path

from .config import digest
from .inc_place import ARMS, AXES, QUADS, VARIANTS, eligible, evidence, flip, mapping, pair_list, questions, records, vote
from .inc_relay import same
from .inc_relay_check import require, describe
from .questions import NONE, reordered
from .runlog import write_json
from .scoring import parse


def check(rows, native, q, variant):
    prompt = q if variant == "base" else reordered(q)
    sel = native["selection"]
    cells = sel["query_cells"]
    require(set(rows) == set(ARMS), "missing arms")
    intact = rows["intact"]
    orig = intact["selection"]
    require(sorted(orig["ranked"]) == cells and vote(orig["ranked"]) == (orig["vote"],orig["votes"]), "vote")
    if variant == "base":
        require(same(intact,native) and orig["template"] == sel["template_sha256"]
                and orig["base_positions"] == sel["pos_sha256"], "native mismatch")
    for arm,row in rows.items():
        m = row["selection"]
        require(row["key"] == [q["question_id"],variant,arm] and row["status"] == "passed" and row["support"] == "R1"
                and row["asked_id"] == prompt["question_id"] and row["menu"] == prompt["menu"]
                and row["body_sha256"] == hashlib.sha256(prompt["body"].encode()).hexdigest()
                and row["input"]["query_index"] == native["input"]["query_index"]
                and row["input"]["rows_query"] == 24 and row["input"]["rows_ref"] == 64
                and row["input"] == intact["input"] and row["role"] == q["role"] and row["view_id"] == q["view_id"]
                and (arm == "intact" or ("truth_letter" not in row and "truth_semantic" not in row)), "prompt or slots")
        require(all(m[k] == v for k,v in mapping(cells,arm).items())
                and all(m[k] == orig[k] for k in ("ranked","votes","vote","template","base_positions","ref_query_hash"))
                and m["row_hashes"] == sel["row_hashes"] and m["R1"] == sel["support_view_id"] and m["cells"] == cells,
                "moved slot map")
        require((m["positions"] == orig["base_positions"]) == (m["changed_positions"] == 0)
                and (m["values"] == m["row_hashes"][2]) == (m["changed_values"] == 0), "unexpected hash")
        if arm == "support":
            require(m["values"] == m["ref_query_hash"], "wrong support rows")
        else:
            require(0 <= m["changed_values"] <= m["reordered"], "value changed outside permutation")
        ans = row["answer"]
        require(ans["first_token"] == ans["ids"][0] and ans["decode_ok"] and len(ans["ids"]) == ans["steps"]
                and (ans["bf16_tie"] or ans["library_token"] == ans["first_token"])
                and set(row["scores"]) == set(prompt["menu"]) and all(math.isfinite(x) for x in row["scores"].values())
                and abs(sum(math.exp(x) for x in row["scores"].values()) - 1) < 1e-5, "invalid trace")
        if arm.endswith("-sort") and not m["reordered"]:
            require(same(row,rows[arm[0]]), "identical permutation changed answer")


def reading(row):
    menu = row["menu"]
    scores = {menu[k]:v for k,v in row["scores"].items()}
    ans = row["answer"]
    rank1 = max(QUADS,key=scores.get)
    return dict(gate=scores[rank1]-scores[NONE], scores=scores, rank1=rank1,
                actual=menu.get(parse("location",ans["text"],menu),"invalid"),
                tie=ans["bf16_tie"], library_change=ans["first_token"] != ans["library_token"],
                reordered=row["selection"]["reordered"], moved=row["selection"]["moved"],
                changed_positions=row["selection"]["changed_positions"], changed_values=row["selection"]["changed_values"])


def contrast(base, shifted, label, axis):
    target = flip(label,axis)
    def pref(row):
        return row["scores"][label]-row["scores"][target]
    return dict(before=pref(base),after=pref(shifted),drop=pref(base)-pref(shifted),
                became_target=base["actual"] != target and shifted["actual"] == target,
                lost_target=base["actual"] == target and shifted["actual"] != target,
                from_label=base["actual"] == label and shifted["actual"] == target,
                reverse=base["actual"] == target and shifted["actual"] == label)


def summarize(cases,variant):
    if not cases:
        return dict(n=0)
    result = dict(n=len(cases))
    for role in ("visible","normal"):
        data = [c[variant][role] for c in cases]
        out = {}
        for arm in ARMS:
            axis = arm[0] if arm[0] in AXES else None
            base, rows = [x["intact"] for x in data], [x[arm] for x in data]
            stat = dict(gate=describe([r["gate"] for r in rows]),
                        gate_change=describe([r["gate"]-b["gate"] for r,b in zip(rows,base)]),
                        ties=sum(r["tie"] for r in rows),library_changes=sum(r["library_change"] for r in rows),
                        none=sum(r["actual"] == NONE for r in rows), invalid=sum(r["actual"] == "invalid" for r in rows),
                        reordered=sum(r["reordered"]>0 for r in rows),
                        transitions=dict(Counter(b["actual"]+"->"+r["actual"] for b,r in zip(base,rows))))
            for label in ("paired_quadrant",role+"_vote"):
                labels = [c[label] for c in cases]
                t = dict(original_label=sum(r["actual"]==l for r,l in zip(rows,labels)),
                         rank1_original=sum(r["rank1"]==l for r,l in zip(rows,labels)))
                if axis:
                    cs = [contrast(b,r,l,axis) for b,r,l in zip(base,rows,labels)]
                    t.update({k:describe([v[k] for v in cs]) for k in ("before","after","drop")})
                    t.update({k:sum(v[k] for v in cs) for k in ("became_target","lost_target","from_label","reverse")})
                    t["translated_label"] = sum(r["actual"] == flip(l,axis) for r,l in zip(rows,labels))
                    t["rank1_translated"] = sum(r["rank1"] == flip(l,axis) for r,l in zip(rows,labels))
                    if arm.endswith("-sort"):
                        t["order_drop"] = describe([contrast(x[axis],x[arm],l,axis)["drop"] for x,l in zip(data,labels)])
                stat[label] = t
            out[arm] = stat
        result[role] = out
    result["paired_drop"] = {arm: describe([
        contrast(c[variant]["visible"]["intact"],c[variant]["visible"][arm],c["paired_quadrant"],arm[0])["drop"]
        -contrast(c[variant]["normal"]["intact"],c[variant]["normal"][arm],c["paired_quadrant"],arm[0])["drop"]
        for c in cases]) for arm in ("x","y","x-sort","y-sort")}
    return result


def audit(args):
    ids = pair_list(args.pairs) if args.pairs else eligible(args.source)
    q = questions(args.source)
    native,meta = evidence(args.source,args.late,ids)
    files,data = {},defaultdict(dict)
    for run in args.runs:
        path = run/"answers/place.jsonl"
        shard,hashes,checks = set(),set(),0
        for row in records(path):
            p = row["pair_id"],row["role"],row["variant"]
            arm = row["arm"]
            require(row["pair_id"] in ids and arm not in data[p] and
                    all(row["provenance"][k] == v for k,v in meta.items()), "duplicate or provenance mismatch")
            hashes.add(row["provenance"]["shard"])
            shard.add(row["pair_id"])
            checks += arm=="intact" and row["variant"]=="base" and "reused_from" not in row
            data[p][arm] = row
        require(len(hashes)==1 and checks>=1 and all(len(data[pid,s,v]) == len(ARMS)
                for pid in shard for s in ("normal","visible") for v in VARIANTS), "incomplete or unwitnessed shard")
        files[str(path)] = dict(sha256=digest(path), pairs_sha256=hashes.pop(), witnesses=checks)
    require(len(data)==len(ids)*4, "missing or extra items")
    cases = []
    for pid in ids:
        vq = q[pid,"visible"]
        c = dict(pair_id=pid, product=vq["product"], camera=vq["camera"], area=vq["area_bin"],
                 paired_quadrant=vq["truth_semantic"])
        for variant in VARIANTS:
            c[variant] = {}
            for role in ("normal","visible"):
                rows = data[pid,role,variant]
                check(rows,native[pid,role],q[pid,role],variant)
                m = rows["intact"]["selection"]
                if variant=="base":
                    c[role+"_vote"] = m["vote"]
                    c[role+"_counts"] = m["votes"]
                require(c[role+"_vote"] == m["vote"], "vote drift")
                c[variant][role] = {a:reading(r) for a,r in rows.items()}
        cases.append(c)
    success = [x for x in cases if x["visible_vote"]==x["paired_quadrant"]]
    miss = [x for x in cases if x["visible_vote"]!=x["paired_quadrant"]]
    return dict(status="passed", pairs=len(ids), rows=len(ids)*4*len(ARMS), vote_correct=len(success),
                definitions=dict(paired_quadrant="Visible truth, also used on its paired normal solely as a control",
                                 drop="s(original)-s(translated) before minus after; positive follows translation",
                                 paired_drop="visible drop minus normal drop for same label pair",
                                 order_drop="additional drop from reordering rows after coordinate shift",
                                 gate="max quadrant score minus none", rank1="best non-none score",
                                 quality="Only intact input carries a task label; interventions are diagnostics."),
                files=files, provenance=meta, cases=cases,
                overall={v:summarize(cases,v) for v in VARIANTS},
                vote_hit={v:summarize(success,v) for v in VARIANTS},
                vote_miss={v:summarize(miss,v) for v in VARIANTS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source","late","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--pairs",type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.suffix==".json" and args.source.resolve() not in out.parents and args.late.resolve() not in out.parents
            and (not args.pairs or out!=args.pairs.resolve()),"unsafe output")
    result = audit(args)
    write_json(out,result)
    print(f"verified {result['pairs']} pairs / {result['rows']} rows, vote {result['vote_correct']}")


if __name__ == "__main__":
    main()
