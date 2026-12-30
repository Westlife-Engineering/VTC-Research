"""P7. Challenge two-view location scores with original-view geometry only."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from .config import digest
from .inc_parent import emit
from .inc_score import load
from .inc_views_check import QUADS, summarize, intervals, stability, REFS
from .runlog import write_json
from .scoring import NONE


ORDER = ("g24", "h24", "g16", "h16")
COUNTS = (1, 4, 24)


def plurality(ordered):
    """When tied, use the first tied proposal in the declared sequence."""
    assert len(ordered) == len(ORDER) and set(ordered) <= set(QUADS)
    counts = Counter(ordered)
    return max(ordered, key=counts.get)


def compare(root, out):
    assert not out.exists()
    hashes = {}

    def verified(tag, table="sha"):
        folder = root / tag
        log = folder / "audit.json"
        obj = load(log)
        path = folder / "cases.csv"
        assert digest(path) == obj[table]["cases.csv"]
        hashes[tag] = digest(log)
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        return obj, rows

    history, data = verified("diagonal")
    assert history["source"] == digest(root/"views/audit.json")
    geo, proof = {}, {}
    for tag in ("direct", "g7direct1"):
        obj, rows = verified(tag, "tables")
        assert obj["support"] == "R1"
        for k in ("source", "manifest", "support", "hashes"):
            assert proof.setdefault(k, obj[k]) == obj[k]
        for x in rows:
            _, signal, k = x["arm"].split(".")
            if signal not in ORDER or int(k) not in COUNTS:
                continue
            key = x["pair_id"], signal, int(k)
            assert key not in geo
            geo[key] = x
    assert len(geo) == 360*len(ORDER)*len(COUNTS)
    selected = [(r["question_id"], r["variant"]) for r in data if r["arm"] == "model"]
    assert history["questions"] == len(set(selected)) == len(selected)
    y = {(r["question_id"], r["variant"], r["arm"]): r for r in data}
    assert len(y) == len(data)
    results = []
    for qid, variant in selected:
        r = y[qid, variant, "model"]
        assert r["raw"] in (*QUADS, NONE)
        side = {"normal":"n_loc", "visible":"v_loc"}[r["role"]]
        pred = {arm:y[qid, variant, arm]["forced"]
                for arm in (*REFS[1:], "I-HV+g24", "model")}
        for k in COUNTS:
            loc = []
            for signal in ORDER:
                row = geo[r["pair_id"], signal, k]
                assert row["product"] == r["product"] and row["camera"] == r["camera"]
                loc.append(row[side])
                arm = signal if k == 24 else f"{signal}.{k}"
                assert pred.setdefault(arm, loc[-1]) == loc[-1]
            pred[f"vote.{k}"] = plurality(loc)
        for arm, answer in pred.items():
            gated = NONE if r["raw"] == NONE else answer
            if (qid, variant, arm) in y:
                assert y[qid, variant, arm]["gated"] == gated
            results.append(dict(r, arm=arm, forced=answer, gated=gated,
                                views=4 if arm.startswith("mirrors") else 2 if arm == "I-HV+g24" else 1,
                                lm_calls=4 if arm.startswith("mirrors") else 2 if arm == "I-HV+g24" else 1,
                                correct=int(gated == r["truth"]), forced_correct=int(answer == r["truth"])))
    products = list(summarize(results, "product"))
    tables = dict(cases=results, main=list(summarize(results)), products=products,
                  batches=list(summarize(results, "batch")), bootstrap=list(intervals(products)),
                  stability=[r for key in ("gated", "forced") for r in stability(results, "arm", key)])
    out.mkdir(parents=True)
    for k, values in tables.items():
        emit(out/(k+".csv"), values)
    write_json(out/"audit.json", dict(sources=hashes, questions=len(selected), reader=digest(__file__),
               order=ORDER, counts=COUNTS, gate="original native location non-none", manifest=proof["manifest"],
               sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(selected), "questions", len(results), "score-only decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    compare(**vars(parser.parse_args()))
