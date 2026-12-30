"""Score-only controls on pinned discovery features. Never emits a generated answer."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from .cohort import read_lines, view_key
from .config import run_dir, digest
from .features import TAPS
from .inc_parent import emit
from .inc_score import binary_stats
from .runlog import write_json


def at(x):
    return x.float().numpy().astype(np.float64,copy=False).reshape(576)


def standard(x):
    a,med,b = np.quantile(x,(.25,.5,.75))
    return (x - med) / max(b-a,1e-6)


def scores(data):
    x = {"h"+str(t):at(data["dev"][TAPS.index(t)]) for t in (8,16,24,32)}
    x["merger"] = at(data["merger_dev"])
    if "cmp_dev" in data:
        x["cmp"] = at(data["cmp_dev"])
    x["iqr"] = .5*(standard(x["h16"]) + standard(x["h24"]))
    return x


def summarize(x, k):
    assert x.shape == (576,) and np.isfinite(x).all()
    order = np.argsort(-x, kind="stable")[:k]
    quadrant = 2*(order//24 >= 12).astype(int)+(order%24 >= 12)
    # For a tie among quadrants, the top-ranked of the tied cells decides.
    votes = np.bincount(quadrant,minlength=4)
    sel = quadrant[votes[quadrant].argmax()]
    return float(x[order].mean()), ("upper-left","upper-right","lower-left","lower-right")[int(sel)], order


def evaluate(source, cache, cohort, models, support, target):
    root = run_dir()
    parent = Path(json.loads((root/"provenance/initial.json").read_bytes())["parent"])
    prior = json.loads((root/"provenance/parent-cache.json").read_bytes())
    pmap = {pair["pair_id"]:pair for pair in read_lines(source/"data/pairs.jsonl")}
    pairs = [pmap[pid] for pid in cohort]
    assert len(cohort) == len(set(cohort))
    location = {q["view_id"]:q["truth_semantic"] for q in read_lines(source/"data/questions.jsonl") if q["kind"]=="location"}
    items = {i["view_id"]:i for i in read_lines(source/"data/items.jsonl")}
    table = defaultdict(dict)
    hashes = {}
    products = np.asarray([p["product"] for p in pairs])
    for p in pairs:
        pid = p["pair_id"]
        for model in models:
            for side,s in (("normal","n"),("visible","v")):
                view = p[side]["view_id"]
                rel = Path("features" if support=="R1" else "features-r2")/model/(view_key(view)+".pt")
                fp = source/rel
                if not fp.exists() and cache:
                    fp = cache/rel
                hashes[str(fp)] = digest(fp)
                if fp.is_relative_to(parent):
                    assert hashes[str(fp)] == prior[str(fp.relative_to(parent))]
                f = torch.load(fp,weights_only=True,map_location="cpu")
                assert f["view_id"] == view and f["support_view_id"] == p["support"][support] and f["support"] == support
                if "manifest" in f:
                    assert f["manifest"] == digest(source/"data/MANIFEST.sha256") and f["image"] == items[view]["image_sha256"]
                for key,x in scores(f).items():
                    for k in (1,4,24):
                        name = f"{model}.{key}.{k}"
                        if support!="R1":
                            name += "."+support.lower()
                        a = table[name].setdefault(pid,dict(arm=name, pair_id=pid,product=p["product"],
                                                          camera=p["camera"],bin=p["visible"]["area_bin"]))
                        a[s],a[s+"_loc"],order = summarize(x,k)
                        if side=="visible":
                            cover = np.array(items[view]["coverage"]).reshape(576)
                            a.update(coverage=cover[order].sum()/cover.sum())
                            if view in location:
                                a["location_rank1"]=int(a[s+"_loc"]==location[view])
    reports, cases = [], []
    for arm, records in table.items():
        assert list(records)==list(cohort)
        pos, neg = [np.asarray([x[key] for x in records.values()]) for key in ("v","n")]
        report, decision = binary_stats(pos,neg,products)
        for i,x in enumerate(records.values()):
            x.update(D=x["v"]-x["n"],C=.5*(x["v"]+x["n"]),rank=int(x["v"]>x["n"]))
            for target_rate,(hit,fp,cut) in decision.items():
                x.update({f"hit{target_rate}":int(hit[i]), f"fp{target_rate}":int(fp[i]), f"t{target_rate}":cut[x["product"]]})
            if "location_rank1" in x:
                x["gated"]=x["location_rank1"]*x["hit10"]
            cases.append(x)
        valid=[c for c in records.values() if "location_rank1" in c]
        report.update(arm=arm,location_rank1=sum(z["location_rank1"] for z in valid),location_n=len(valid),
                      gated=sum(z["gated"] for z in valid),mean_coverage=float(np.mean([z["coverage"] for z in records.values()])))
        reports.append(report)
    emit(target/"cases.csv",cases)
    emit(target/"main.csv",reports)
    write_json(target/"audit.json",dict(source=str(source),support=support,manifest=digest(source/"data/MANIFEST.sha256"),
               scorer=digest(__file__),scores=digest(Path(__file__).with_name("inc_score.py")),hashes=hashes,
               tables={f:digest(target/f) for f in ("main.csv","cases.csv")}))
    print("Features",len(hashes),"score arms",len(table),"pairs",len(pairs))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--cohort",type=Path,required=True)
    parser.add_argument("--models",nargs="+",default=["qwen","ad"],choices=["qwen","ad"])
    parser.add_argument("--support",default="R1",choices=["R1","R2"])
    parser.add_argument("--tag",required=True)
    args=parser.parse_args()
    assert args.tag==Path(args.tag).name and args.tag not in (".","..")
    evaluate(args.source.resolve(),args.cache,json.loads(args.cohort.read_bytes()),args.models,
             args.support,run_dir()/"summary"/args.tag)
