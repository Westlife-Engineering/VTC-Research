"""P9/P10. Keep generated semantics apart from single-view location decisions.

For matched products, images, questions, supports and scores, report
(i) changes inside the native location gate, (ii) alarm then location,
(iii) alarm then type AND location correct. Each false positive receiving
a geometric quadrant is explicitly charged, even on a normal image.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path

import numpy as np

from .inc_cheapgeo import ORDER, plurality
from .inc_account import table
from .inc_fuse import cohort, read, require, sha
from .inc_views_check import QUADS
from .config import digest
from .scoring import NONE
from .runlog import write_json

GEOMETRY = (*[k+".4" for k in ORDER], "h24.24", "g24.1")
METHODS = ("m", "m+h16", "m+g16", "m+gg")
FEATURES = ("g16", "gg")
SIDES = {"N":"normal", "V":"visible"}
SUPS = ("R1","R2")


def rows(path, hashes):
    info = json.loads(read(path.with_name("audit.json"), hashes))
    raw = read(path, hashes)
    assert sha(raw) == info.get("sha", info.get("tables", {}))[path.name]
    return csv.DictReader(io.StringIO(raw.decode())), info


def controls(root, paths, arms, pairs, manifest, hashes):
    geos, original = {}, {}
    for tag in ("direct","direct2","g7direct1","g7direct2"):
        data, m = rows(root/f"summary/{tag}/cases.csv", hashes)
        sup = m["support"]
        assert sup in SUPS and m["manifest"] == manifest
        for row in data:
            name = row["arm"]
            assert name.endswith(".r2") == (sup == "R2") and name.startswith("qwen.")
            a = name.removesuffix(".r2").removeprefix("qwen.")
            if a not in GEOMETRY:
                continue
            pid = row["pair_id"]
            assert all(row[k]==pairs[pid][k] for k in ("product","camera","bin"))
            for side in SIDES:
                k = (sup, pid, side, a)
                pred = row[side.lower()+"_loc"]
                assert k not in geos and pred in QUADS
                geos[k] = pred
    assert len(geos)==4*len(pairs)*len(GEOMETRY)
    for file in paths:
        data, m = rows(file, hashes)
        assert m["manifest"] == manifest and Path(m["source"]) == root/"dataset"
        for row in data:
            arm = row["arm"].removesuffix(".r2")
            if arm not in arms:
                continue
            sup = "R2" if row["arm"].endswith(".r2") else "R1"
            pid = row["pair_id"]
            assert all(row[k]==pairs[pid][k] for k in ("product","camera","bin","code"))
            if row.get("N_location_truth") and row.get("v"):
                keys = ["v","n"]+[s+"_"+k for s in SIDES for k in
                        ("location", "location_truth", "location_pred", "type", "type_truth", "joint")]
                record = {k:row.get(k,"") for k in keys}
                assert original.setdefault((sup,pid,arm),record) == record
    assert len(original)==2*len(pairs)*len(arms)
    return original, geos


def answers(data, hashes, pairs):
    path = data/"questions.jsonl"
    expected = {b:a for a,b in (s.split() for s in read(data/"MANIFEST.sha256",hashes).decode().splitlines())}
    raw = read(path, hashes)
    assert sha(raw)==expected["questions.jsonl"]
    questions = {}
    for q in map(json.loads, raw.splitlines()):
        if q["kind"]!="location":
            continue
        k = (q["pair_id"],q["role"])
        p = pairs[k[0]]
        assert k not in questions and q["view_id"]==p[k[1]]["view_id"]
        assert set(q["menu"].values())==set((*QUADS,NONE)) and q["menu"][q["truth_letter"]]==q["truth_semantic"]
        assert (q["role"]=="normal") == (q["truth_semantic"]==NONE)
        questions[k] = q
    assert all((p,"normal") in questions for p in pairs)
    return questions


def orient(original, geos, questions, pairs):
    selected, proof = {}, []
    for (sup, pid, arm), ob in sorted(original.items()):
        for side, role in SIDES.items():
            q = questions.get((pid,role))
            if not q:
                assert side=="V" and ob[side+"_location_truth"]==""
                continue
            assert ob[side+"_location_truth"]==q["truth_letter"]
            actual = q["menu"].get(ob[side+"_location_pred"], "invalid")
            truth = q["truth_semantic"]
            assert (actual==truth) == bool(int(ob[side+"_location"]))
            g = {name:geos[sup,pid,side,name] for name in GEOMETRY}
            vote = plurality([g[name+".4"] for name in ORDER])
            proposed = dict(model=actual, h24=g["h24.24"], peak=g["g24.1"], vote=vote)
            pred = {k:v if actual in QUADS else actual for k,v in proposed.items()}
            assert role!="normal" or all((v==NONE)==(actual==NONE) for v in pred.values())
            rec = dict(support=sup,arm=arm,role=role,pair_id=pid,truth=truth,product=q["product"],
                       camera=q["camera"],area=q["area_bin"],code=q["defect_code"],batch=pairs[pid]["batch"],
                       actual=actual,forced=vote,**pred)
            proof.append(rec)
            selected[sup,pid,arm,side] = rec
    return selected, proof

def compare(ys, ref, products):
    change = np.asarray(ys,dtype=int)-np.asarray(ref,dtype=int)
    _, inv = np.unique(products,return_inverse=True)
    diffs = np.bincount(inv,weights=change).astype(int)
    counts = np.bincount(inv)
    n = len(diffs)
    assert n and len(products) == len(ys) == len(ref)
    draw = np.random.default_rng(42).integers(0,n,size=(4000,n))
    lo, hi = np.percentile(100*diffs[draw].sum(1)/counts[draw].sum(1),[2.5,97.5])
    return dict(n=len(ys),correct=sum(ys),ref_correct=sum(ref),saved=int((change==1).sum()),
                lost=int((change==-1).sum()),net=int(change.sum()),positive=int((diffs>0).sum()),
                negative=int((diffs<0).sum()),without_best=int(change.sum()-diffs.max()),
                pp=100*change.mean(),lo_pp=lo,hi_pp=hi)


def location_tables(proof):
    group = defaultdict(list)
    for x in proof:
        group[x["support"],x["role"],x["arm"]].append(x)
    for (sup,role,arm), zs in group.items():
        products = [x["product"] for x in zs]
        for name in ("model","vote","peak","h24","forced"):
            for ref in ("model","peak","h24"):
                hit = lambda a:[int(x["truth"]==x[a]) for x in zs]
                yield dict(support=sup,role=role,arm=arm,method=name,reference=ref,
                           **compare(hit(name), hit(ref), products))


def chain(fuse, arms, hashes, pairs, manifest, seen, original, selected):
    # Geometry-only detectors can output a quadrant without calling the decoder.
    raw, meta = rows(fuse/"cases.csv", hashes)
    assert meta["manifest"]==manifest
    for row in raw:
        arm, method = row["arm"], row["method"]
        if not ((arm=="geometry" and method in FEATURES) or (arm in arms and method in METHODS)):
            continue
        sup, pid, policy = row["support"], row["pair_id"], row["policy"]
        assert policy in ("batch","frozen") and row["support_view"]==pairs[pid]["support"][sup]
        key = (policy,sup,arm,method,pid)
        assert key not in seen
        seen.add(key)
        actual = arm!="geometry"
        src = arm if actual else arms[0]
        cue = selected.get((sup,pid,src,"V"))
        normal = selected[sup,pid,src,"N"]
        o = original[sup,pid,src]
        if actual:
            assert float(row["margin_v"])==float(o["v"]) and float(row["margin_n"])==float(o["n"])
        for rate in (10,5):
            alert,fp = [int(row[a+str(rate)]) for a in ("hit","fp")]
            assert alert == int(float(row["v"])>float(row["t"+str(rate)]))
            assert fp == int(float(row["n"])>float(row["t"+str(rate)]))
            outcome = dict(alarm=alert, fp=fp, fp_position=fp, fp_native=None, fp_invalid=None,
                           located=None, type_correct=None, raw_loc=None, gated_loc=None, raw_joint=None,
                           gated_joint=None, located_joint=None)
            if cue:
                outcome["located"] = int(alert and cue["forced"]==cue["truth"])
            if actual:
                outcome["fp_native"] = int(fp and normal["actual"] in QUADS)
                outcome["fp_invalid"] = int(fp and normal["actual"]=="invalid")
                if o["V_type_truth"]:
                    outcome["type_correct"] = alert*int(o["V_type"])
                if cue:
                    outcome.update(raw_loc=int(alert and cue["actual"]==cue["truth"]),
                                   gated_loc=int(alert and cue["vote"]==cue["truth"]))
                    if o["V_type_truth"]:
                        for k,which in (("raw","raw_loc"),("gated","gated_loc"),("located","located")):
                            outcome[k+"_joint"] = outcome[which]*int(o["V_type"])
                        assert outcome["raw_joint"] == alert*int(o["V_joint"])
            yield dict(policy=policy,support=sup,arm=arm,method=method,target=rate,
                       pair_id=pid,product=pairs[pid]["product"],batch=pairs[pid]["batch"],**outcome)


def summarize(cases):
    groups = defaultdict(list)
    for r in cases:
        groups[r["policy"],r["support"],r["arm"],r["method"],r["target"]].append(r)
    for (policy,sup,arm,m,t), rs in groups.items():
        result = dict(policy=policy,support=sup,arm=arm,method=m,target=t)
        for name in ("alarm","fp","fp_position","fp_native","fp_invalid","located","type_correct","raw_loc",
                     "gated_loc","raw_joint","gated_joint","located_joint"):
            valid = [z[name] for z in rs if z[name] is not None]
            result[name+"_n"] = len(valid)
            result[name] = sum(valid) if valid else None
        for name,ref in (("gated_loc","raw_loc"),("located","raw_loc"),("located_joint","raw_joint")):
            delta = [z[name]-z[ref] for z in rs if z[name] is not None and z[ref] is not None]
            result[name+"_saved"] = delta.count(1) if delta else None
            result[name+"_lost"] = delta.count(-1) if delta else None
        yield result

def run(root, cases, fuse, arms, out):
    require(arms and len(set(arms))==len(arms) and not out.exists(),"unique arms and fresh output required")
    hashes, seen = {}, set()
    data = root/"dataset/data"
    pairs, _, manifest = cohort(data, hashes)
    original, geo = controls(root,cases,arms,pairs,manifest,hashes)
    q = answers(data,hashes,pairs)
    selected, proof = orient(original,geo,q,pairs)
    assert len(proof)==len(q)*len(arms)*2
    decisions = list(chain(fuse, arms, hashes, pairs, manifest, seen, original, selected))
    policies = sorted({z["policy"] for z in decisions})
    assert "batch" in policies and len(seen)==len(policies)*2*len(pairs)*(len(arms)*len(METHODS)+len(FEATURES))
    out.mkdir(parents=True)
    for name, values in (("location",proof), ("changes",list(location_tables(proof))),
                         ("cases",decisions), ("main",list(summarize(decisions)))):
        table(out/(name+".csv"), values)
    write_json(out/"audit.json", dict(source=str(root/"dataset"), manifest=manifest, inputs=hashes,
               module=digest(__file__), arms=arms, policies=policies, pairs=len(pairs), questions=len(q),
               order=ORDER, gated="raw actual concrete option", transfer="quadrant after alarm, no location call",
               inference="one support, no answer from the other item, no target or condition on correctness",
               sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(proof),"location reads",len(decisions),"score-only decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root","fuse","out"):
        parser.add_argument("--"+field,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",required=True)
    parser.add_argument("--cases",type=Path,nargs="+",required=True)
    run(**vars(parser.parse_args()))
