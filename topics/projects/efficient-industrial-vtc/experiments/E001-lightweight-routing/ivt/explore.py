"""Post-score checks on the frozen last-position MMAD answers. No new predictions."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from mmad import SOURCES, score
from .audit import public_jobs
from .downstream import Outcomes
from .endpoints import TITLES, assemble, bootstrap, reduce_stratum, strata_for
from .estimates import csv_write
from .ledger import verify
from .quality import ARMS, MANIFEST, MANIFEST_SHA, SHARDS
from .spec import SEED, read, sha

METHODS = ("uniform", "balanced", "norm", "vs", "div")
LABELS = (*TITLES, *score.ALL_QUESTION_ENDPOINTS, "Normal Yes", "Abnormal Yes")
FORMATS = ("bare", "period", "longer_one", "multiple", "invalid")


def contrasts():
    for suffix in ("-3", "-8"):
        arms = ["full", *(m + suffix for m in METHODS)]
        yield from combinations(arms, 2)
    for m in METHODS:
        yield m + "-3", m + "-8"


def classify(text, options):
    """Partition answers without consulting whether the final letter is correct."""
    if score.parse_fixed(text, options) is None:
        return "invalid"
    value = text.strip()
    if score.parse_strict(value, options) is not None:
        return "bare"
    if len(value) == 2 and value[1] == "." and score.parse_strict(value[0], options):
        return "period"
    if len(score.LETTERS_RE.findall(value)) > 1:
        return "multiple"
    return "longer_one"


def joined(primary):
    request, state = verify(primary.parent)
    assert request["module"] == "downstream" and state["rc"] == 0
    assert primary == primary.parent / "output" and sha(MANIFEST) == MANIFEST_SHA
    images, _, _ = score.load_manifest(MANIFEST)
    names = [("last", arm.name) for arm in ARMS]
    result = Outcomes(names, images)
    with (primary/"shards.csv").open() as f:
        shards = list(csv.DictReader(f))
    assert len(shards) == SHARDS == 96
    for i, (p, item) in enumerate(zip(public_jobs(), shards, strict=True)):
        assert (int(item["shard"]), item["run"]) == (i, p.name)
        assert sha(p/"exit.json") == item["exit_sha256"]
        state = read(p/"exit.json")
        ids = [q["id"] for im in images[i::SHARDS] for q in im["questions"]]
        for key in names:
            path = p / ("-".join(key) + ".jsonl.gz")
            assert [path.stat().st_size, sha(path)] == state["files"][path.name]
            for row, qid in zip(score.jsonl(path), ids, strict=True):
                assert row["id"] == qid
                result.add(key, row)
    assert result.hits.shape == (39670, 11)
    return result


def format_summary(results, primary):
    meta, hits, images = results.meta, results.hits, results.images
    with (primary/"quality.csv").open() as f:
        locked = {r["arm"]:r for r in csv.DictReader(f) if r["projection"] == "last"}
    rows = []
    for j, key in enumerate(results.names):
        arm = key[1]
        kinds = np.array([classify(results.text[key][i], q["options"])
                          for i,q in zip(meta["ids"], meta["questions"], strict=True)])
        correct = hits[:,j]
        bare = kinds == "bare"
        permitted = bare | (kinds == "period")
        format_hits = np.column_stack((correct, correct & bare, correct & permitted))
        raw = assemble(images, meta, format_hits)[:, :len(score.SLOTS)]
        pooled = np.mean([score.scores(raw[[i for i,im in enumerate(images) if im["source"] == s]].sum(axis=0))
                          for s in SOURCES], axis=0)
        macro = pooled.mean(axis=0)
        assert np.allclose(macro[:2], [float(locked[arm][k]) for k in ("mean","strict")],
                           rtol=0, atol=1e-6)
        assert (kinds == "invalid").sum() == int(locked[arm]["invalid"])
        for t, task in enumerate(TITLES):
            if task == "Average":
                mask, values = np.ones(len(correct),bool), macro
            else:
                mask, values = np.maximum(0,meta["slot"]-1) == t, pooled[t]
            counts = {name:int((mask & (kinds==name)).sum()) for name in FORMATS}
            assert sum(counts.values()) == mask.sum()
            gains = {name+"_correct":int((mask & correct & (kinds==name)).sum()) for name in FORMATS}
            assert gains["invalid_correct"] == 0 and sum(gains.values()) == (mask & correct).sum()
            rows.append(dict(arm=arm, task=task, n=int(mask.sum()), **counts, **gains,
                             main_pct=values[0], strict_pct=values[1], allow_period_pct=values[2]))
    return rows


def same_draw_yes(images, raw, meta, pred, grouped, estimates):
    """Construct the explicit Yes rates in the same draws as the three all-correct rates."""
    width = pred.shape[1]+1
    tallies = np.zeros((len(images),2,width), dtype=np.int32)
    for i in np.flatnonzero(meta["slot"] <= 1):
        options = meta["questions"][i]["options"]
        yes, = [j for j,v in enumerate(options) if v.strip().casefold().rstrip(".") == "yes"]
        vector = tallies[meta["owner"][i], meta["slot"][i]]
        assert vector[0] == 0
        vector[0], vector[1:] = 1, pred[i] == yes
    assert np.array_equal(tallies[:,:,:1],raw[:,:2,:1])
    start = len(score.SLOTS)
    data = np.concatenate((raw[:,start:start+3], tallies), axis=1)
    n = estimates.n
    sums = np.zeros((n, 5, width), dtype=float)
    rng = np.random.RandomState(SEED)
    for _, ids in sorted(strata_for(images).items()):
        subset = reduce_stratum(images, data, ids, grouped)
        m = len(subset)
        indices = rng.randint(0, m, size=(n, m))
        freq = np.bincount((indices + m*np.arange(n)[:,None]).ravel(), minlength=n*m).reshape(n,m)
        sums += (freq.astype(float) @ subset.reshape(m,-1)).reshape(n,5,width)
    def divide(x):
        assert (x[...,0] > 0).all()
        return 100*x[...,1:]/x[...,:1]
    point, draws = divide(data.sum(axis=0)), divide(sums)
    # This also checks image/normal/abnormal denominators and the resampling order.
    assert np.array_equal(point[:3], estimates.pooled[:3])
    assert np.array_equal(draws[:,:3], estimates.pooled_ci[:,:3])
    return (np.concatenate((estimates.macro, point),axis=0),
            np.concatenate((estimates.macro_ci, draws),axis=1))


def bands(point, draws):
    """Simultaneous normalised maximum-deviation bootstrap bands for one fixed family."""
    point, draws = np.asarray(point), np.asarray(draws)
    assert draws.ndim == 2 and point.shape == draws.shape[1:] and draws.shape[0] >= 2
    assert np.isfinite(draws).all() and np.isfinite(point).all()
    se = draws.std(axis=0, ddof=1)
    if np.any(se <= 0):
        raise ValueError("Constant resampled contrast requires separate handling")
    maxima = np.abs((draws - point) / se).max(axis=1)
    cutoff = float(np.quantile(maxima, .95, method="higher"))
    return np.quantile(draws,[.025,.975],axis=0), se, cutoff


def compare(results, grouped):
    images, meta = results.images, results.meta
    raw = assemble(images, meta, results.hits)
    base = bootstrap(images, raw, grouped=grouped)
    point, draws = same_draw_yes(images,raw,meta,results.pred,grouped,base)
    names = [a for col,a in results.names if col=="last"]
    assert len(names) == len(set(names)) == 11 and point.shape == (len(LABELS), len(names))
    matrix = [(ref,arm,t,names.index(ref),names.index(arm))
              for ref,arm in contrasts() for t in range(len(LABELS))]
    assert len(matrix) == len(set(matrix)) == 455
    diff = np.array([point[t,j]-point[t,i] for _,_,t,i,j in matrix])
    resampled = np.column_stack([draws[:,t,j]-draws[:,t,i] for _,_,t,i,j in matrix])
    (lo,hi), se, cutoff = bands(diff,resampled)
    for k,(ref,arm,t,i,j) in enumerate(matrix):
        yield dict(cluster="reference" if grouped else "query", ref=ref, arm=arm, endpoint=LABELS[t],
                   ref_pct=point[t,i], pct=point[t,j], delta_pp=diff[k], lo_pp=lo[k], hi_pp=hi[k],
                   se_pp=se[k], critical=cutoff, simultaneous_lo=diff[k]-se[k]*cutoff,
                   simultaneous_hi=diff[k]+se[k]*cutoff, family=len(matrix), draws=base.n)


def summarize(primary,out):
    result = joined(primary)
    formats = format_summary(result,primary)
    rows = [row for grouped in (False, True) for row in compare(result,grouped)]
    by_key = {(r["ref"],r["arm"],r["endpoint"]):r for r in rows if r["cluster"]=="query"}
    count=0
    with (primary/"contrasts.csv").open() as f:
        for item in csv.DictReader(f):
            if item["projection"] != "last" or item["ref_projection"] != "last":
                continue
            key = (item["ref"],item["arm"],item["endpoint"])
            if key not in by_key:
                continue
            for k in ("ref_pct","pct","delta_pp","lo_pp","hi_pp"):
                assert abs(float(item[k])-by_key[key][k]) < 1e-6
            count+=1
    assert count == 29*11, count
    print("Verified paired summaries",count,"contrasts",len(rows),"format rows",len(formats))
    csv_write(out/"formats.csv",formats)
    csv_write(out/"paired-family.csv",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("primary",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    summarize(args.primary,args.out)
