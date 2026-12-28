"""Post hoc DScale9 score-only decomposition of negative-class shifts."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np

from . import locks, score_io
from .locks import ROOT, REVISION, REAL, digest
from .score_io import check

PARENT = ROOT/"scores/dscale9-recheck-20261228T130033Z-gpu41-4de84ae8-e7c1-436c-b7cd-837ef1c4d70b"
SHA = "17db6507deaa06d3d3f1259f503fac6865bb6cd91f2076700e01259c4a422360"
PANEL = "6860040c1ed97086cbb070780263b47bc2d4f96f3d8d33daf243eb4d419ec9d2"
FIELDS = ("vis", "type", "loc")
STATES = ("normal", "invisible")
SEED, DRAWS = 20261228, 2000
ARCHES, STEPS, MODES = ("m512", "t320"), (672, 576), ("random", "matched")


def verified(path, sha):
    check(path.resolve() == path and digest(path) == sha, f"file identity {path}")
    return json.loads(path.read_bytes(), object_pairs_hook=score_io.unique_keys)


def alarm_score(p, q):
    # Preserve the greedy first answer, including the recorded winner of a tie.
    order = [q["option_ids"][a] for a in q["letters"]]
    z = np.array(p["logits"], float)
    check(set(order) == {"Yes", "No"} and order == p["option_order"] and z.shape == (2,)
          and np.isfinite(z).all() and p["pred"] in q["letters"]
          and z[q["letters"].index(p["pred"])] == max(z), "vis answer")
    return (int(q["option_ids"][p["pred"]] == "Yes"), z[order.index("Yes")]-z[order.index("No")])


def aligned(row, p, field, i, run, adapter):
    q = row["questions"][field]
    check(all(p[k] == row[k] for k in ("group_id", "object_id", "view_id", "support_view_ids"))
          and p["run_id"] == run and p["adapter"] == adapter and p["panel"] == "a6_recheck"
          and p["index"] == p["layout_id"] == i and p["route"] == ("global", "div", "pool")[i % 3]
          and (p["kq"], p["kr"], p["kextra"]) == (64, [16], 0) and p["field"] == field
          and p["question_id"] == q["question_id"] and p["target"] == q["target"]
          and p["prompt_sha256"] == hashlib.sha256(q["prompt"].encode()).hexdigest()
          and p["option_order"] == [q["option_ids"][a] for a in q["letters"]], "prediction alignment")


def load():
    parent = verified(PARENT/"summary.json", SHA)
    check(parent["stage"] == "recheck" and (parent["seed"], parent["draws"]) == (SEED, DRAWS)
          and digest(score_io.__file__) == parent["modules"]["score_io"], "parent protocol")
    for f in ("sources.csv", "comparisons.csv"):
        check(digest(PARENT/f) == parent["outputs"][f], "parent table "+f)
    path = ROOT/"manifests/a6_recheck.jsonl"
    files = []
    rows, questions, meta = score_io.load_manifest(path, FIELDS, files)
    check(files[0]["sha256"] == PANEL and len(questions) == 1728
          and len(rows) == meta["objects"] == meta["groups"] == 576, "recheck manifest")
    expected = {(a, t, m) for a in ARCHES for t in STEPS for m in MODES}
    arrays, proof = {}, []
    with (PARENT/"sources.csv").open() as f:
        for s in csv.DictReader(f):
            a, t, m = k = s["arch"], int(s["step"]), s["mode"]
            if k not in expected:
                continue
            d = ROOT/"runs"/s["run"]
            cfg = verified(d/"config.json", s["config"])
            evidence = verified(d/"evidence.json", s["evidence"])
            check(k not in arrays and s["label"] == cfg["label"] == f"DScale9-recheck-{m}-{a}-{t}"
                  and s["stage"] == cfg["fit_stage"] == "recheck" and s["reused"] == "0"
                  and cfg["manifests"] == {str(path): PANEL} and cfg["panels"] == ["a6_recheck"]
                  and cfg["init_sha256"] == s["checkpoint_sha256"]
                  and (cfg["arch"], cfg["fit_step"], cfg["balance_mode"]) == k
                  and (cfg["model_revision"], cfg["dataset_revision"]) == (REVISION, REAL),
                  "endpoint identity")
            pred = list(score_io.read_jsonl(d/"pred.jsonl", proof))
            check(proof[-1]["sha256"] == evidence["pred.jsonl"]["sha256"]
                  and len(pred) == len(questions), "prediction digest or coverage")
            for j, p in enumerate(pred):
                aligned(rows[j//3], p, FIELDS[j % 3], j//3, d.name, cfg["adapter"])
            arrays[k] = np.asarray([alarm_score(p, row["questions"]["vis"])
                                    for p, row in zip(pred[::3], rows, strict=True)]).T
    check(arrays.keys() == expected, "missing endpoint")
    states = np.array([r["visibility"] for r in rows])
    products, index = np.unique([r["category"] for r in rows], return_inverse=True)
    n, i, v = (np.bincount(index[states == s], minlength=len(products)) for s in (*STATES, "visible"))
    check(len(products) == 24 and np.all(v == 12) and np.all(i+n == 12) and n.sum() == i.sum() == 144
          and np.count_nonzero(i) == 17 and np.all(n > 0), "negative support")
    return states, index, products, arrays, proof


def resample(n):
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    return np.vstack([np.ones(n), draws])


def decompose(counts, sums, reps, anchor=None):
    """Rows N,I. Apply the same product multiplicities to both states and arms."""
    check(counts.shape == sums.shape and np.all(counts.sum(axis=0) > 0)
          and np.all(sums[counts == 0] == 0), "unsupported cell")
    pooled = sums.sum(axis=0)/counts.sum(axis=0)
    mass = reps @ counts.T
    check(np.all(mass > 0), "empty state draw")
    n, i = ((reps @ sums.T)/mass).T
    cn, ci = ((reps @ (counts*pooled).T)/mass).T
    rn, ri = ((reps @ (sums-counts*pooled).T)/mass).T
    check(np.allclose(i-n, ci-cn+ri-rn, rtol=0, atol=1e-12), "reconstruction")
    result = dict(normal=n, invisible=i, gap=i-n, composition=ci-cn, within=ri-rn)
    # Sensitivity check. Use a disjoint set of visible objects to estimate each shift.
    if anchor is not None:
        check(anchor.shape == pooled.shape and np.isfinite(anchor).all(), "visible anchor")
        vn, vi = ((reps @ (counts*anchor).T)/mass).T
        result.update(visible_composition=vi-vn, visible_residual=i-n-(vi-vn))
    return result


def rank(x, y, reps):
    """Equal product cells. Same-product multiplicity m, distinct products m_p*m_q."""
    matrix = np.array([[(np.sign(a[:, None]-b).mean()+1)/2 for b in y] for a in x])
    same = (reps @ matrix.diagonal()) / reps.sum(1)
    np.fill_diagonal(matrix, 0.)
    size = reps.sum(1)**2-(reps**2).sum(1)
    check(np.all(size > 0), "empty across-product draw")
    across = ((reps @ matrix)*reps).sum(1)/size
    return dict(same=same, across=across)


def analyze(states, index, products, before, after):
    masks = {s:[(index == j) & (states == s) for j in range(len(products))]
             for s in (*STATES, "visible")}
    counts = np.array([[mask.sum() for mask in masks[s]] for s in STATES])
    both = np.flatnonzero(counts.min(0) > 0)
    reps, shared = resample(len(products)), resample(len(both))
    delta = after-before
    results = []

    def add(metric, scope, term, vec, **extra):
        low, high = np.quantile(vec[1:], [.025, .975])
        results.append(dict(metric=metric, scope=scope, term=term, delta=vec[0], lo=low, hi=high,
                            **extra))

    for metric, values in zip(("alarm", "score"), delta, strict=True):
        sums = np.array([[values[mask].sum() for mask in masks[s]] for s in STATES])
        anchor = None
        if metric == "score":
            anchor = np.array([values[mask].mean() for mask in masks["visible"]])
        for term, vec in decompose(counts, sums, reps, anchor).items():
            add(metric, "all", term, vec)
        n, i = sums[:, both]/counts[:, both]
        for term, x in (("normal", n), ("invisible", i), ("gap", i-n)):
            add(metric, "equal", term, shared @ x/len(both),
                positive=int((x > 0).sum()), negative=int((x < 0).sum()))
    single = np.setdiff1d(np.arange(len(products)), both)
    if single.size:
        score = np.array([delta[1, masks["normal"][j]].mean() for j in single])
        add("score", "single", "normal", resample(len(single)) @ score/len(single),
            positive=int((score > 0).sum()), negative=int((score < 0).sum()))
    for scope, ids in (("all", np.arange(len(products))), ("both", both), ("single", single)):
        for s in STATES:
            keep = (states == s) & np.isin(index, ids)
            if not keep.any():
                continue
            x = delta[0, keep]
            results.append(dict(metric="flips", scope=scope, term=s, n=len(x),
                                random=int(before[0, keep].sum()), matched=int(after[0, keep].sum()),
                                up=int((x > 0).sum()), down=int((x < 0).sum()), delta=int(x.sum())))
    for left, right in (("visible", "normal"), ("visible", "invisible"), ("invisible", "normal")):
        def groups(z, state):
            return [z[masks[state][j]] for j in both]
        r, m = [rank(groups(z, left), groups(z, right), shared) for z in (before[1], after[1])]
        for term in r:
            add(left+"_vs_"+right, "equal", term, m[term]-r[term],
                random=r[term][0], matched=m[term][0])
    return results


def verify_flips(records, comparisons):
    for row in records:
        if row["scope"] != "all" or row["metric"] != "flips":
            continue
        ref, = (r for r in comparisons if r["arch"] == row["arch"] and r["metric"] == "vis_alarm"
                and r["subset"] == row["term"] and r["contrast"] == "matched_minus_random"
                and r["policy"] == ("672" if row["step"] == 672 else "chosen"))
        effect, = (r for r in records if r["arch"] == row["arch"] and r["step"] == row["step"]
                   and r["scope"] == "all" and r["metric"] == "alarm" and r["term"] == row["term"])
        check(all(int(ref[k]) == row[k] for k in ("up", "down", "n"))
              and np.allclose([float(ref[k]) for k in ("before", "after", "delta", "lo", "hi")],
                              [row["random"]/row["n"], row["matched"]/row["n"],
                               effect["delta"], effect["lo"], effect["hi"]], rtol=0, atol=1e-13),
              "parent alarm transitions or intervals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and out.parent == ROOT/"scores"
          and out.name.startswith("negative-mix-") and out.resolve() == out and not out.exists(),
          "fresh CPU score directory")
    locks.disk()
    start = datetime.now(timezone.utc).isoformat()
    states, index, products, arrays, proof = load()
    records = []
    for a in ARCHES:
        for t in STEPS:
            block = analyze(states, index, products, *(arrays[a, t, m] for m in MODES))
            records.extend(dict(arch=a, step=t, **r) for r in block)
    with (PARENT/"comparisons.csv").open() as f:
        verify_flips(records, list(csv.DictReader(f)))
    out.mkdir()
    table = out/"negative_mix.csv"
    with table.open("x") as f:
        writer = csv.DictWriter(f, fieldnames="arch step metric scope term delta lo hi n random matched up down positive negative".split(),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    coverage = {str(p):{s:int(((states == s) & (index == j)).sum()) for s in (*STATES, "visible")}
                for j, p in enumerate(products)}
    summary = dict(run=out.name, kind="score-only", parent=str(PARENT), parent_sha256=SHA,
                   panel=PANEL, model=REVISION, dataset=REAL, seed=SEED, draws=DRAWS,
                   start=start, end=datetime.now(timezone.utc).isoformat(), command=sys.orig_argv,
                   host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)), gpu_hours=0,
                   python=sys.version, numpy=np.__version__, predictions=proof, coverage=coverage,
                   modules={Path(f).name:digest(f) for f in
                            (__file__, "tests/test_negative_mix.py", locks.__file__, score_io.__file__)},
                   outputs={table.name:digest(table)}, parent_alarm_replay="passed")
    path = out/"summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(out, digest(path), digest(table))


if __name__ == "__main__":
    main()
