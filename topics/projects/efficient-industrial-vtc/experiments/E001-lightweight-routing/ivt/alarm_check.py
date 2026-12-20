"""Supplemental punctuation and per-arm historical-threshold checks of frozen E006 outputs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from bank import historical_cutoff
from .alarms import compare, design, load, outputs
from .estimates import csv_write
from .ledger import verify

OLD = {"full","P61-160510-3","AP192-3"}


def shifts(a, b, images):
    """Count flips of actual generations and near-threshold score decisions separately."""
    assert [r["id"] for r in a] == [r["id"] for r in b] == [im["id"] for im in images]
    changes = [x["generated_ids"] != y["generated_ids"] for x,y in zip(a,b,strict=True)]
    x0,x1 = [outputs(rows, images, "period") for rows in (a,b)]
    flips = [u != v for u,v in zip(x0,x1,strict=True)]
    diff = []
    for x,y,im in zip(a,b,images,strict=True):
        cut = historical_cutoff("D", im["source"], im["category"], 576)
        if (x["s"]>cut) != (y["s"]>cut):
            diff.append(max(abs(x["s"]-cut),abs(y["s"]-cut)))
    return dict(n=len(a), generated_ids=sum(changes), period_changes=sum(flips),
                period_invalid_a=x0.count(None), period_invalid_b=x1.count(None),
                id_only=sum(c and not f for c,f in zip(changes,flips,strict=True)),
                common_changes=len(diff), common_near_both=sum(d<=.0001 for d in diff),
                max_cutoff_distance=max(diff,default=None))


def formats(rows,images):
    seq = [r["raw_response"].strip() for r in rows]
    period = outputs(rows,images,"period")
    zero = outputs(rows,images,"zero")
    counts = dict(yes_dot=seq.count("Yes."), no_dot=seq.count("No."),
                  other=sum(v not in ("Yes.","No.") for v in seq))
    return dict(n=len(seq), **counts, nt_min=min(r["nt"] for r in rows),
                nt_max=max(r["nt"] for r in rows), eos=sum(r["stop"]=="eos" for r in rows),
                period_invalid=period.count(None), strict_invalid=outputs(rows,images,"generated").count(None),
                period_zero_disagree=sum(u!=v for u,v in zip(period,zero,strict=True)))


def analyze(primary,out):
    request,state = verify(primary.parent)
    assert request["module"] == "alarms" and state["rc"]==0 and primary==primary.parent/"output"
    first,reverse = load()
    images,weights = design("legacy")
    summaries, paired, checks = [],[],[]
    for phase,rows in (("forward",first),("reverse",reverse)):
        for (column,pair),sides in rows.items():
            for name,obs in zip(("full",pair),sides,strict=True):
                summaries.append(dict(phase=phase,projection=column,pair=pair,side=name,**formats(obs,images)))
    with (primary/"binary-pairs.csv").open() as handle:
        for r in csv.DictReader(handle):
            if r["rule"] != "zero":
                continue
            col,ref,cand = r["projection"],r["ref"],r["candidate"]
            f,c = first[col,cand]
            baseline = f if ref=="full" else first[col,ref][1]
            rules = ["period","old"] if {ref,cand} <= OLD else ["period"]
            for rule in rules:
                delta = compare(baseline,c,images,weights,rule)
                paired.append(dict(projection=col,ref=ref,candidate=cand,rule=rule,**delta))
    with (primary/"binary-agreement.csv").open() as handle:
        for r in csv.DictReader(handle):
            check,col,pair,side = (r[k] for k in ("check","projection","pair","side"))
            idx = int(side!="full")
            if check=="reverse":
                a,b = first[col,pair][idx],reverse[col,pair][idx]
            elif check=="projection":
                a,b = first["last",pair][idx],first["all",pair][idx]
            else:
                assert check=="selector" and side.startswith("vs-") and pair.startswith(("vs_mean-","vs_fast-"))
                a,b = first[col,side][1],first[col,pair][1]
            entry = shifts(a,b,images)
            for k in ("n","generated_ids","common_changes"):
                assert int(r[k])==entry[k]
            checks.append(dict(check=check,projection=col,pair=pair,side=side,**entry))
    assert (len(summaries),len(paired),len(checks)) == (200,148,158)
    print("Format, pair, agreement counts",len(summaries),len(paired),len(checks))
    for name,rows in (("formats",summaries),("pairs",paired),("shifts",checks)):
        csv_write(out / (name+".csv"),rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("primary",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    analyze(args.primary,args.out)
