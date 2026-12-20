"""End-to-end cost of the unused soft branch, independent of any Full timing."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .agreement import differences
from .cutoff_check import crosscheck, load_replay
from .estimates import ci, csv_write, paired_latency, weighted_quantiles
from .spec import RUNS, read
from .tables import admit, design, first_completed, pair_rows


def contrasts(original, fast, owners, weights):
    """Difference of marginal medians in ms. Positive means less time without bisection."""
    a, b = (np.asarray(x, float) for x in (original, fast))
    obs = paired_latency(a, b, owners, weights)
    (a50,) = weighted_quantiles(a, owners, weights, q=(.5,))
    (b50,) = weighted_quantiles(b, owners, weights, q=(.5,))
    lo, hi = ci(a50-b50)
    return dict(original_p50=obs["full_p50"], fast_p50=obs["cand_p50"],
                delta_ms=obs["full_p50"]-obs["cand_p50"], lo_ms=lo, hi_ms=hi,
                paired_median_ms=np.median(a-b), ratio=obs["ratio"], ratio_lo=obs["ratio_lo"],
                ratio_hi=obs["ratio_hi"], original_p95=obs["full_p95"], fast_p95=obs["cand_p95"],
                tail_ratio=obs["tail_ratio"], tail_lo=obs["tail_lo"], tail_hi=obs["tail_hi"])


def changes(original, fast):
    assert [(r["id"],r["phase"]) for r in original] == [(r["id"],r["phase"]) for r in fast]
    metrics = differences(original,fast)
    assert not any(metrics[k] for k in ("input_hash","visual_hash","position_hash","selected_sha"))
    return dict(**metrics, vocab_changes=sum(x["first_hash"] != y["first_hash"]
                                             for x,y in zip(original,fast,strict=True)))


def repeated_changes(rows, prefix):
    """Within one implementation, detect flips shared by both arms across rounds."""
    a, b = rows[::2], rows[1::2]
    for first, second in zip(a, b, strict=True):
        assert (first["phase"], second["phase"]) == (0, 1)
        assert first["id"] == second["id"] and first["arm"] == second["arm"]
        assert first["slot"] != second["slot"]
    delta = differences(a,b)
    assert not any(delta[k] for k in ("input_hash","visual_hash","position_hash","selected_sha"))
    delta["vocab_changes"] = sum(x["first_hash"] != y["first_hash"] for x,y in zip(a,b,strict=True))
    return {prefix+"_reverse_"+k: v for k,v in delta.items()}


def wall(rows):
    return np.array([r["e2e"] for r in rows])


def analyze(out):
    groups, health = admit(["bisection"])
    assert len(groups) == 4
    first = first_completed(health)
    replay = load_replay(design("public")[0])
    overhead, detail = [], []
    for key,jobs in groups.items():
        assert key.dataset == "public" and not key.fixed and key.mode == "wall"
        assert key.candidate.startswith("vs-") and key.control == key.candidate.replace("vs-", "vs_fast-")
        fast, original, owners, weights, source = pair_rows(key,jobs)
        assert len(original) == len(fast) == 1472 and len(set(owners)) == 152
        crosscheck(replay,key.candidate,original)
        crosscheck(replay,key.control,fast)
        meta = dict(projection=key.projection,original=key.candidate,fast=key.control,k=original[0]["k"])
        initial = [first[j,0] for j in jobs]
        old_fast, old_original, *_ = pair_rows(key,[r["job"] for r in initial])
        original_delta = np.median(wall(old_original))-np.median(wall(old_fast))
        metrics = contrasts(wall(original),wall(fast),owners,weights)
        overhead.append(dict(**meta,images=152,questions=736,requests_per_side=len(original),
                             **metrics, **changes(original,fast), first_delta_ms=original_delta,
                             **repeated_changes(original,"original"), **repeated_changes(fast,"fast"),
                             first_flagged=sum(r["flagged"] for r in initial),
                             moves=sum(r["moved"] for r in initial),
                             original_nt=np.mean([r["nt"] for r in original]),
                             fast_nt=np.mean([r["nt"] for r in fast])))
        for job in jobs:
            request = read(RUNS/"jobs"/job/"request.json")
            for phase in (0,1):
                idx = [i for i,j in enumerate(source) if j == job and original[i]["phase"] == phase]
                x, y = ([rows[i] for i in idx] for rows in (original,fast))
                assert all(a["slot"] != b["slot"] for a,b in zip(x,y,strict=True))
                a50, b50 = np.median(wall(x)), np.median(wall(y))
                detail.append(dict(**meta,phase=phase,job=job,gpu=request["index"],block=request["args"][0],
                                   n=len(idx),original_first=sum(r["slot"]==0 for r in x),
                                   original_p50=a50,fast_p50=b50,delta_ms=a50-b50,**changes(x,y)))
    assert sum(r["n"] for r in detail)==4*1472 and len(detail)==32
    csv_write(out/"health.csv",health)
    csv_write(out/"overhead.csv",overhead)
    csv_write(out/"blocks.csv",detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    analyze(parser.parse_args().out)
