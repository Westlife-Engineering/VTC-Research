"""CPU-only P3 audit. Aggregate log scores by semantics, not by menu letters."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
from statistics import mean

from .config import digest
from .inc_mirror import ARMS,MODES,VIEWS,QUADS,NATIVE,eligible,invert,label,signature,pair_list,vote
from .inc_place import records,questions
from .inc_relay import same
from .inc_relay_check import require,describe
from .questions import NONE
from .runlog import write_json
from .scoring import parse


def validate(rows,native,q):
    require(set(rows)==set(ARMS) and same(rows["I"],native),"native endpoint")
    orig=rows["I"]["selection"]
    cached=native["selection"]
    require(all(orig[k]==cached[k] for k in ("query_cells","ref_anchors","row_hashes","source_hash","pos_sha256","template_sha256")),
            "wrong native cells or positions")
    for a,row in rows.items():
        view="I" if a=="I" else a.split("-")[1]
        m=row["selection"]
        require(row["key"]==[q["question_id"],a] and row["status"]=="passed" and row["variant"]=="base"
                and row["menu"]==q["menu"] and row["support"]=="R1" and row["kind"]=="location"
                and row["body_sha256"]==native["body_sha256"] and row["view_id"]==q["view_id"]
                and (a=="I" or ("truth_semantic" not in row and "truth_letter" not in row)), "prompt or label")
        require(m["mode"]==a[0] and m["view"]==view and m["ref_id"]==cached["support_view_id"]
                and m["ref_anchors"]==orig["ref_anchors"] and m["source_hash"]==orig["source_hash"]
                and m["template_sha256"]==orig["template_sha256"] and row["input"]["rows_ref"]==64
                and row["input"]["rows_query"]==24 and m["row_hashes"][1]==orig["row_hashes"][1], "layout")
        c=m["query_cells"]
        require(c==sorted(set(m["ranked"])) and len(c)==24 and vote(m["ranked"])==(m["vote"],m["votes"])
                and [invert(i,view) for i in c]==m["source_cells"]
                and m["ref_source"]==[invert(i,view,8) for i in range(64)]
                and m["overlap"]==len(set(m["source_cells"])&set(orig["ranked"])), "geometry")
        offsets=[i-j for i,j in zip(row["input"]["query_index"],c)]
        require(len(offsets)==24 and len(set(offsets))==1 and offsets[0]==native["input"]["query_index"][0]-orig["query_cells"][0],
                "query position index")
        if a[0]!="c":
            require(m["ranked"]==[invert(i,view) for i in orig["ranked"]],"changed physical order")
        if a[0]=="a":
            require(m["query_pixels"]==orig["query_pixels"] and m["ref_pixels"]==orig["ref_pixels"],"a rerendered")
        if a[0]=="b":
            other=rows["a-"+view]["selection"]
            require(m["pos_sha256"]==other["pos_sha256"] and m["row_hashes"][3]==other["row_hashes"][3],"a/b alignment")
        if a[0]=="c":
            other=rows["b-"+view]["selection"]
            require(m["query_pixels"]==other["query_pixels"] and m["ref_pixels"]==other["ref_pixels"]
                    and m["row_hashes"][:2]==other["row_hashes"][:2],"b/c feature source")
            if m["overlap"]==24:
                require(m["row_hashes"]==other["row_hashes"] and same(row,rows["b-"+view]),"same query differs")
            d=m["residual"]
            require(all(len(x)==(64 if key=="ref_cos" else 24) and all(math.isfinite(n) for n in x)
                        for key,x in d.items()) and d["match_error"]==[max(abs(i//24-j//24),abs(i%24-j%24))
                         for i,j in zip(d["match"],d["expected"])],"mismatch residual")
        ans=row["answer"]
        require(set(row["scores"])==set(q["menu"]) and abs(sum(math.exp(x) for x in row["scores"].values())-1)<1e-5
                and ans["ids"][0]==ans["first_token"] and ans["steps"]==len(ans["ids"]) and ans["decode_ok"]
                and (ans["first_token"]==ans["library_token"] or ans["bf16_tie"]), "scores or decode")


def aggregate(scores,actual):
    aligned={q:mean(scores[v][label(q,v)] for v in VIEWS) for q in QUADS}
    best=max(QUADS,key=aligned.get)
    return dict(scores=aligned,forced=best,gated=best if actual in QUADS else actual)


def vote4(ranks):
    cells=[invert(ranks[v][i],v) for i in range(24) for v in VIEWS]
    result,counts=vote(cells)
    return dict(label=result,counts=counts)


def read(row):
    m=row["selection"]
    scores={row["menu"][letter]:v for letter,v in row["scores"].items()}
    answer=row["answer"]
    actual=row["menu"].get(parse("location",answer["text"],row["menu"]),"invalid")
    best=max(QUADS,key=scores.get)
    return dict(actual=actual,forced=best,scores=scores,gate=scores[best]-scores[NONE],
                vote=m["vote"],overlap=m["overlap"],tie=answer["bf16_tie"],
                library_changed=answer["first_token"]!=answer["library_token"])


def details(rows,truth):
    out={a:read(r) for a,r in rows.items()}
    for mode in MODES:
        ans={v:out["I" if v=="I" else mode+"-"+v] for v in VIEWS}
        out[mode]=aggregate({v:x["scores"] for v,x in ans.items()},out["I"]["actual"])
        for view in VIEWS[1:]:
            x=ans[view]
            target=label(truth,view)
            before,after=out["I"]["scores"],x["scores"]
            x.update(drop=(before[truth]-before[target])-(after[truth]-after[target]),
                     gate_change=x["gate"]-out["I"]["gate"],aligned=label(x["actual"],view),
                     aligned_forced=label(x["forced"],view),aligned_vote=label(x["vote"],view))
    out["vote4"]=vote4({v:rows["I" if v=="I" else "c-"+v]["selection"]["ranked"] for v in VIEWS})
    for view in VIEWS[1:]:
        d=rows["c-"+view]["selection"]["residual"]
        out["c-"+view]["residual"]=dict(query_cosine_distance=mean(d["query_cos"]),ref_cosine_distance=mean(d["ref_cos"]),
               dev_mae=mean(abs(i-j) for i,j in zip(d["dev"],d["dev0"])),match_chebyshev=mean(d["match_error"]),
               exact_match=sum(i==j and p==q for i,j,p,q in zip(d["match"],d["expected"],d["sub"],d["expected_sub"])))
    return out


def score(cases,side):
    data=[x[side] for x in cases]
    truth=[x["quadrant"] for x in cases]
    def stat(values,previous):
        return dict(counts=dict(Counter(values)),paired_label=sum(y==t for y,t in zip(values,truth)),
                    gained=sum(y==t and z!=t for y,z,t in zip(values,previous,truth)),
                    lost=sum(y!=t and z==t for y,z,t in zip(values,previous,truth)))
    def seq(a,k):
        return [x[a][k] for x in data]
    orig={k:seq("I",k) for k in ("actual","forced","vote")}
    out={"I":{k:stat(x,x) for k,x in orig.items()}}
    out["vote4"]=stat(seq("vote4","label"),orig["vote"])
    for mode in MODES:
        out[mode]=dict(forced=stat(seq(mode,"forced"),orig["forced"]),gated=stat(seq(mode,"gated"),orig["actual"]))
        for v in VIEWS[1:]:
            key=mode+"-"+v
            actual=seq(key,"actual")
            t=dict(drop=describe(seq(key,"drop")),gate_change=describe(seq(key,"gate_change")),
                   forced=stat(seq(key,"aligned_forced"),orig["forced"]),
                   aligned_actual=stat(seq(key,"aligned"),orig["actual"]),vote=stat(seq(key,"aligned_vote"),orig["vote"]),
                   raw_transition=dict(Counter(i+"->"+j for i,j in zip(orig["actual"],actual))),
                   follows=sum(i==q and j==label(q,v) for i,j,q in zip(orig["actual"],actual,truth)),
                   reverse=sum(j==q and i==label(q,v) for i,j,q in zip(orig["actual"],actual,truth)),
                   starts_at_label=sum(i==q for i,q in zip(orig["actual"],truth)),
                   stays_at_label=sum(i==j==q for i,j,q in zip(orig["actual"],actual,truth)))
            if mode=="c":
                t.update(overlap=describe(seq(key,"overlap")),residual={k:describe([x[key]["residual"][k] for x in data])
                                                                      for k in data[0][key]["residual"]})
            out[key]=t
    return out


def audit(args):
    ids=pair_list(args.pairs) if args.pairs else eligible(args.source)
    native,meta=signature(args.source,args.late,ids)
    q=questions(args.source)
    files,data={},defaultdict(dict)
    counts=Counter()
    for run in args.runs:
        path=run/"answers/mirror.jsonl"
        shard,hashes,witnesses=set(),set(),Counter()
        for row in records(path):
            k=row["pair_id"],row["role"]
            a=row["arm"]
            require(k in native and a not in data[k] and all(row["provenance"][x]==v for x,v in meta.items()),"duplicate or stale")
            shard.add(k[0])
            hashes.add(row["provenance"]["shard"])
            if a=="I" and "reused_from" not in row:
                require("pixels" in row["selection"]["query_pixels"], "witness missing pixels")
                witnesses[k[0]]+=1
            counts["reused"]+="reused_from" in row
            counts["generated"]+="reused_from" not in row
            counts["ties"]+=row["answer"]["bf16_tie"]
            counts["library_changed"]+=row["answer"]["first_token"]!=row["answer"]["library_token"]
            data[k][a]=row
        require(len(hashes)==1 and 2 in witnesses.values() and all(set(data[p,s])==set(ARMS)
                for p in shard for s in ("normal","visible")), "incomplete or unwitnessed shard")
        files[str(path)]=dict(sha256=digest(path),pairs_sha256=hashes.pop(),witnesses=dict(witnesses))
    require(set(data)==set(native),"missing data")
    cases=[]
    for pid in ids:
        x=q[pid,"visible"]
        c=dict(pair_id=pid,product=x["product"],camera=x["camera"],area=x["area_bin"],quadrant=x["truth_semantic"])
        for s in ("normal","visible"):
            validate(data[pid,s],native[pid,s],q[pid,s])
            c[s]=details(data[pid,s],c["quadrant"])
        for a in ARMS:
            n,v=[data[pid,s][a]["selection"] for s in ("normal","visible")]
            require(n["ref_pixels"]==v["ref_pixels"] and n["row_hashes"][:2]==v["row_hashes"][:2],"support mismatch")
        cases.append(c)
    diff={}
    for v in VIEWS[1:]:
        def d(x,mode):
            return x["visible"][mode+"-"+v]["drop"]-x["normal"][mode+"-"+v]["drop"]
        diff[v]={m:describe([d(x,m) for x in cases]) for m in MODES}
        for a,b in (("b","a"),("c","b")):
            diff[v][a+"-"+b]=describe([d(x,a)-d(x,b) for x in cases])
    return dict(status="passed",pairs=len(ids),rows=sum(map(len,data.values())),provenance=meta,files=files,counts=counts,
                definitions=dict(a="permuted merger outputs and pooled reference rows",
                                 b="flipped pixels, original mirrored set",c="flipped pixels, H24 reselected",
                                 drop="original vs transformed target log odds before minus after",
                                 paired_drop="visible drop minus normal drop using visible label pair",
                                 paired_label="matches original visible quadrant, diagnostic only on normals",
                                 gated="four-view semantic average when intact actual answer is a quadrant, else unchanged",
                                 forced="best non-none score. Four-view scores inverse-mapped before averaging.",
                                 vote4="96 inverse-mapped cells, ties by earliest rank then I,H,V,HV",
                                 quality="Only I is original single-view task quality"),
                overall={s:score(cases,s) for s in ("normal","visible")},paired_drop=diff,cases=cases)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","late","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--runs",nargs="+",type=Path,required=True)
    p.add_argument("--pairs",type=Path)
    args=p.parse_args()
    out=args.out.resolve()
    require(out.suffix==".json" and not any(x.resolve() in out.parents for x in (args.source,args.late))
            and (not args.pairs or out!=args.pairs.resolve()),"unsafe output")
    result=audit(args)
    write_json(out,result)
    print(f"verified {result['pairs']} pairs / {result['rows']} rows")


if __name__=="__main__":
    main()
