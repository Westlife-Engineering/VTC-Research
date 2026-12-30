"""Independent CPU audit of 64+24 to 56+32 native carrier experiment."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

from .config import digest
from .inc_relay_check import require, describe
from .inc_tail import ARMS, BAND, LAYOUTS, KEEP, PICK, SIDES, dataset, jobs, pair_list, prior, records, same
from .inc_sem_check import semantic
from .questions import NONE
from .runlog import write_json
from .scoring import READINGS,binary_reading

REPORT = (*LAYOUTS,"relay")


def validate(rows, group, prompt, old):
    require(set(rows)==set(ARMS), "missing tail arms")
    native = rows["original_N"]["selection"]
    ref_idx = native["ref_index"]
    require(len(ref_idx)==64 and len(set(ref_idx))==64 and
            len(set(i-j for i,j in zip(ref_idx,native["anchors"])))==1, "reference index")
    for arm,row in rows.items():
        mode,s = arm.split("_")
        replay = mode in ("relay","zero")
        slot = dict(relay="back",zero="front").get(mode,mode)
        raw = "N" if replay else s
        sel,info,ans = row["selection"],row["intervention"],row["answer"]
        x = rows["original_"+raw]
        source = x["selection"]
        base = rows[slot+"_N"]
        desc = base["selection"]
        require(row["group"]==group and row["receiver_view"]==group["views"][raw] and row["arm"]==arm
                and row["body_sha256"]==prompt["body_sha256"] and row["menu"]==prompt["menu"]
                and row["question_id"]==prompt["question_id"] and row["support"]=="R1"
                and row["status"]=="passed" and "truth_letter" not in row and "truth_semantic" not in row,
                "menu or receiver "+arm)
        orig = x["input"]["query_index"]
        require(sel["layout"]==slot and sel["raw"]==raw and sel["trajectory"]==(s if replay else None)
                and sel["band"]==(list(BAND) if replay else None) and len(orig)==24
                and sel["row_hashes"]==source["row_hashes"] and sel["template"]==native["template"]
                and sel["row_hashes"][:2]==native["row_hashes"][:2] and sel["anchors"]==native["anchors"]
                and sel["cells"]==source["cells"] and sel["visual_pos"]==source["visual_pos"]
                and len(set(i-j for i,j in zip(orig,sel["cells"])))==1
                and all(sel[k]==desc[k] for k in ("carrier","visual","carrier_hash","carrier_pos","ref_index")),
                "layout or source "+arm)
        if slot == "original":
            require(row["input"]["rows_ref"]==64 and row["input"]["rows_query"]==24,"64+24")
        else:
            ordered = [ref_idx[i] for i in PICK]
            expected = ordered+orig if slot=="front" else orig+ordered
            require(sel["ref_index"]==[ref_idx[i] for i in KEEP] and row["input"]["query_index"]==expected
                    and row["input"]["rows_ref"]==56 and row["input"]["rows_query"]==32
                    and row["input"]["length"]==x["input"]["length"]
                    and all(sel[k]==rows["front_N"]["selection"][k] for k in ("carrier_hash","carrier_pos")),
                    "56+32 or carrier changed")
        require(len(sel["visual"])==24 and len(sel["carrier"])==8 and
                (max(sel["visual"])<min(sel["carrier"]) if slot=="back" else max(sel["carrier"])<min(sel["visual"])),
                "order")
        if row["kind"]!="binary" and row["variant"]=="base" and mode=="original":
            original = old[group["views"][s],row["kind"]]
            require(original["selection"]["row_hashes"]==sel["row_hashes"] and
                    (s not in ("A","N") or same(row,original)), "native endpoint")
        diff = info["from_N"]
        require(info["layers"]==28 and info["decode_steps"]==ans["steps"]-1 and len(diff)==28 and not diff[0]
                and all(0<=v<=8 for v in diff) and ans["decode_ok"] and ans["first_token"]==ans["ids"][0]
                and 0<len(ans["ids"])==ans["steps"] and set(row["scores"])==(set(row["menu"]) or {"Yes","No"})
                and all(math.isfinite(v) for v in row["scores"].values())
                and abs(sum(math.exp(v) for v in row["scores"].values())-1)<1e-5, "decode or trace")
        if slot != "back":
            require(not any(diff) and info["sha256"]==base["intervention"]["sha256"], "reverse-causal leak")
        if replay:
            intended = rows[slot+"_"+s]["intervention"]["from_N"]
            require(diff==[d if 15<=i<=21 else 0 for i,d in enumerate(intended,1)] and
                    len(info["changed"])==28 and not any(info["changed"][:14]+info["changed"][22:])
                    and sel["pos"]==desc["pos"], "replay window")
            if mode=="zero" or s=="N":
                require(not any(info["changed"]) and same(row,base)
                        and info["sha256"]==base["intervention"]["sha256"], "identity")
        if row["kind"]=="binary":
            require(row["margin"]==row["scores"]["Yes"]-row["scores"]["No"], "binary margin")


def details(rows, labels):
    if labels is None:
        return {a:dict(margin=r["margin"],**{m:binary_reading(r["answer"],m) or "invalid" for m in READINGS})
                for a,r in rows.items()}
    calls = {a:semantic(r,labels) for a,r in rows.items()}
    delta = {mode:calls[mode+"_A"]["ab"]-calls[mode+"_B"]["ab"] for mode in REPORT}
    return dict(labels=labels,calls=calls,delta=delta,relay_tie=any(rows["relay_"+s]["answer"]["bf16_tie"] for s in "AB"))


def choice_stats(entries):
    if not entries:
        return dict(n=0)
    out = {}
    for mode in REPORT:
        seq = [e["calls"] for e in entries]
        d = [e["delta"][mode] for e in entries]
        def calls(s):
            return [x[mode+"_"+s] for x in seq]
        out[mode] = dict(delta=describe(d),
            gate_AB_minus_M=describe([(x[mode+"_A"]["gate"]+x[mode+"_B"]["gate"])/2-x[mode+"_M"]["gate"] for x in seq]),
            donor_agreement=sum(y["actual"]==e["labels"][i] for i,s in enumerate("AB") for e,y in zip(entries,calls(s))),
            other_donor=sum(y["actual"]==e["labels"][1-i] for i,s in enumerate("AB") for e,y in zip(entries,calls(s))),
            AB_none=sum(y["actual"]==NONE for s in "AB" for y in calls(s)),
            NM_none=sum(y["actual"]==NONE for s in "NM" for y in calls(s)),
            invalid=sum(y["actual"]=="invalid" for s in SIDES for y in calls(s)),
            denominator_per_role=2*len(entries))
        if mode in ("front","back"):
            swaps = Counter()
            for e in entries:
                for s,label in zip("ABNM",[*e["labels"],NONE,NONE]):
                    before,after = (e["calls"][k+"_"+s]["actual"]==label for k in ("original",mode))
                    swaps[("abnormal" if s in "AB" else "normal")+("/rescued" if after else "/lost")] += (before!=after)
            out[mode]["vs_original"] = dict(swaps)
    out["back_minus_front"] = describe([e["delta"]["back"]-e["delta"]["front"] for e in entries])
    out["relay_any_tie"] = sum(e["relay_tie"] for e in entries)
    return out


def summarize(cases):
    result = {}
    for kind in ("type","location"):
        items = [c[kind] for c in cases if kind in c]
        result[kind] = dict(n=len(items),both_positive={m:sum(all(z[v]["delta"][m]>0 for v in ("base","shift"))
                                                              for z in items) for m in REPORT},
                            **{v:choice_stats([c[v] for c in items]) for v in ("base","shift")})
    binary = [x["binary"] for x in cases]
    result["binary"] = {}
    for m in REPORT:
        a = {s:Counter(x[m+"_"+s]["first-token"] for x in binary) for s in SIDES}
        def difference(x):
            return (x[m+"_A"]["margin"]+x[m+"_B"]["margin"]-x[m+"_N"]["margin"]-x[m+"_M"]["margin"])/2
        result["binary"][m] = dict(first=a, AB_yes=sum(a[s]["Yes"] for s in "AB"),NM_yes=sum(a[s]["Yes"] for s in "NM"),
                                   denominator_per_role=2*len(binary), sep=describe([difference(x) for x in binary]))
    return result


def audit(args):
    groups,_ = dataset(args.source)
    if args.pairs:
        groups={pid:groups[pid] for pid in pair_list(args.pairs)}
    sem,old,meta = prior(args.source,args.prior,groups)
    data,files = defaultdict(dict),{}
    off,ties = Counter(),Counter()
    for run in args.runs:
        path = run/"answers/tail.jsonl"
        shard,hashes=set(),set()
        for row in records(path):
            p,k,v,a=row["key"]
            require((p,k,v) in sem and a not in data[p,k,v] and row["kind"]==k and row["variant"]==v
                    and all(row["provenance"][f]==w for f,w in meta.items()), "duplicate or stale record")
            data[p,k,v][a] = row
            shard.add(p)
            hashes.add(row["provenance"]["shard"])
            ties["bf16"] += row["answer"]["bf16_tie"]
            ties["library_changes"] += row["answer"]["first_token"]!=row["answer"]["library_token"]
            if a in ("relay_A","relay_B","relay_M") and not any(row["intervention"]["from_N"]):
                off[a]+=1
        require(len(hashes)==1 and all(set(data[p,k,v])==set(ARMS) for p in shard for k,v in jobs(groups[p])),
                "incomplete shard")
        files[str(path)]=dict(sha256=digest(path),pairs_sha256=hashes.pop(),groups=len(shard))
    require(set(data)==set(sem),"incomplete prompt coverage")
    cases=[]
    for pid,g in groups.items():
        case={"group":g}
        for k,v in jobs(g):
            rows=data[pid,k,v]
            validate(rows,g,sem[pid,k,v],old)
            value=details(rows,g["kinds"].get(k))
            if k=="binary":
                case[k]=value
            else:
                case.setdefault(k,{})[v]=value
        cases.append(case)
    return dict(status="passed",groups=len(cases),prompts=len(sem),rows=len(sem)*len(ARMS),files=files,
                provenance=meta,unchanged=off,ties=ties,overall=summarize(cases),cases=cases,
                definitions=dict(delta="s(label A) minus s(label B) for A minus B, common menu",
                                 gate="max non-none score minus none",sep="mean m(A,B) minus mean m(N,M)",
                                 role="AB visible donors, NM normal donors. Relay columns have N as sole raw query.",
                                 relay="Diagnostics only. Agreement with donor is not accuracy.",
                                 front="56+32 support readers before query",back="56+32 support readers after query"))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("source","prior","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--pairs",type=Path)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    args=parser.parse_args()
    out=args.out.resolve()
    require(out.suffix==".json" and args.source.resolve() not in out.parents and args.prior.resolve() not in out.parents
            and (not args.pairs or out!=args.pairs.resolve()), "unsafe output")
    result=audit(args)
    write_json(out,result)
    print(f"verified {result['groups']} groups / {result['rows']} rows")


if __name__=="__main__":
    main()
