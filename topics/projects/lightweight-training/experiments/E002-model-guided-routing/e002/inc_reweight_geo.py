"""P8. Does an extra orientation help when both arms get the same geometric votes?"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import digest
from .inc_cheapgeo import ORDER, plurality
from .inc_diagonal import choose, scores
from .inc_parent import emit
from .inc_score import load
from .inc_views_check import QUADS, VIEWS, decode, groups, stability
from .runlog import write_json
from .scoring import NONE


def options(x, proposed):
    c = Counter(proposed)
    result = {"vote.4": plurality(proposed)}
    for name, views in (("I", ("I",)), ("I-HV", ("I","HV"))):
        logits = scores(x, views)
        result[name] = choose(logits)
        for z in (1, 6):
            result[name+f".vote{4*z}"] = choose(logits, [z*c[q] for q in QUADS])
    return result


def contrasts(cases):
    index = {(z["question_id"],z["variant"],z["arm"]):z for z in cases}
    assert len(index) == len(cases)
    for head, rows in groups(cases, "role", "variant", "arm"):
        for key in ("forced", "gated"):
            y = np.array([r[key] == r["truth"] for r in rows], dtype=int)
            p, g = np.unique([r["product"] for r in rows],return_inverse=True)
            assert len(p) == 18
            draws = np.random.default_rng(42).integers(len(p),size=(4000,len(p)))
            den = np.bincount(g)[draws].sum(1)
            for ref in ("vote.4", "I.vote24", "I-HV.vote24", "I-HV+g24"):
                control = [index[r["question_id"],r["variant"],ref][key] == r["truth"] for r in rows]
                diff = y - control
                delta = np.bincount(g,weights=diff).astype(int)
                lo, hi = np.percentile(100*delta[draws].sum(1)/den,[2.5,97.5])
                yield dict(head, metric=key, reference=ref, n=len(y), correct=int(y.sum()),
                           gain=int((diff>0).sum()), loss=int((diff<0).sum()), net=int(diff.sum()),
                           positive=int((delta>0).sum()), negative=int((delta<0).sum()),
                           without_best=int(diff.sum()-delta.max()), pp=100*diff.mean(), lo_pp=lo, hi_pp=hi)


def run(root, out):
    assert not out.exists()
    reads, raw = {}, defaultdict(dict)
    views = root/"views"
    audit = load(views/"audit.json")
    assert audit["status"] == "passed"
    for tag in ("diagonal", "cheapgeo"):
        obj, path = load(root/tag/"audit.json"), root/tag/"cases.csv"
        assert digest(path) == obj["sha"]["cases.csv"]
        assert (obj["source"] == digest(views/"audit.json") if tag=="diagonal"
                else obj["sources"]["diagonal"] == digest(root/"diagonal/audit.json"))
    with (root/"cheapgeo/cases.csv").open() as stream:
        for z in csv.DictReader(stream):
            key = z["question_id"], z["variant"]
            assert (key, z["arm"]) not in reads
            reads[key,z["arm"]] = z
    for base, record in audit["shards"].items():
        path = Path(base)/"answers/views.jsonl"
        assert digest(path) == record["answers"]
        with path.open() as stream:
            for z in map(json.loads, stream):
                key = z["question_id"], z["variant"]
                assert key+(z["arm"],) == tuple(z["key"]) and z["arm"] not in raw[key]
                raw[key][z["arm"]] = decode(z)
    assert len(raw) == obj["questions"] and all(set(v) == set(VIEWS) for v in raw.values())
    cases = []
    for key, by in sorted(raw.items()):
        source = reads[key, "model"]
        x = {v:o["scores"] for v,o in by.items()}
        votes = [reads[key, k+".4"]["forced"] for k in ORDER]
        pred = options(x, votes)
        assert pred["I"] == source["forced"] and by["I"]["actual"] == source["raw"]
        assert pred["vote.4"] == reads[key,"vote.4"]["forced"]
        for arm in ("g24", "g24.1", "I-HV+g24", "mirrors+g24"):
            pred[arm] = reads[key,arm]["forced"]
        for arm, forced in pred.items():
            gated = NONE if source["raw"] == NONE else forced
            count = 4 if arm.startswith("mirrors") else 2 if arm.startswith("I-HV") else 1
            cases.append(dict(source,arm=arm,forced=forced,gated=gated,lm_calls=count,views=count,
                              correct=int(gated==source["truth"]), forced_correct=int(forced==source["truth"]),
                              proposals=votes))
    out.mkdir(parents=True)
    emit(out/"cases.csv", cases)
    emit(out/"main.csv", list(contrasts(cases)))
    emit(out/"stability.csv", [c for k in ("gated","forced") for c in stability(cases,"arm",k)])
    write_json(out/"audit.json", dict(sources={f:digest(root/f/"audit.json") for f in ("diagonal","views","cheapgeo")},
               reader=digest(__file__), order=ORDER, questions=len(raw), metric="score only, gate I",
               sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(raw), "questions", len(cases), "paired scores")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))
