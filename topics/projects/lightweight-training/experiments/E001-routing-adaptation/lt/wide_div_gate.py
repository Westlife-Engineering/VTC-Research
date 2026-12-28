"""B7. Decide with physical wide indices before opening the paired predictions."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from tokenizers import Tokenizer
import torch

from . import network_rank as nr
from .control_score import read, stable
from .locks import ROOT, digest
from .routes import Routes
from .score_io import check

vs = nr.vs
EXP = Path(__file__).resolve().parents[1]
PLAN = "07b6d77788930da94f9320f899e796ea487df1eb9921747c07ab8ecba4dad7d7"
A6C = ROOT/"scores/a6c-deployment-20261228T073541Z-gpu41-d7f1a675-ef09-4aa8-a8a0-ab4e1bc34bbb"
RECEIPT = "8d68e1d0cca90a20ce7063601ccdf9ce56e312c0601ba1cf462375269fe7400b"
REPEAT = dict(m128=288, m512=288, m1536=192, t320=192)
KS = (16, 64)
ARMS = ("wide", "div")
SEED, DRAWS = 20261228, 2000


def edges(idx):
    chosen = set(idx)
    check(len(chosen) == len(idx) and all(type(i) is int and 0 <= i < 256 for i in idx), "grid")
    return sum((i % 16 < 15 and i+1 in chosen) + (i+16 in chosen) for i in chosen)


def decide(idx, cutoff):
    return "wide" if edges(idx) >= cutoff else "div"


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
        f.write("\n")


def manifests():
    files = []
    warm = nr.warm_manifest(ROOT)
    panels = nr.load_panels(ROOT/"manifests", nr.PANELS, 1, files)
    dev = panels["dev1"] + panels["dev2"]
    check(all(Counter(r["visibility"] for r in part) == dict(visible=96, normal=48, invisible=48)
              for part in panels.values()) and all(r["role"] == "design" for r in dev), "design")
    for field, ref in (("group_id","support_group_ids"), ("view_id","support_view_ids"),
                       ("image_sha256","support_sha256s")):
        ids = {r[field] for r in warm + dev}
        check(len(ids) == len(warm + dev) and ids.isdisjoint(r[ref][0] for r in warm + dev)
              and {r[ref][0] for r in warm}.isdisjoint(r[ref][0] for r in dev), "split "+field)
    return warm, dev, panels, files


@torch.no_grad()
def calibrate(warm):
    data, refs = [], {}
    for row in warm:
        q, qid, qh = vs.cached(ROOT, row["view_id"], row["image_sha256"], [16])
        key = row["support_view_ids"][0], row["support_sha256s"][0]
        if key not in refs:
            refs[key] = vs.cached(ROOT, *key, [16])
        ref, rid, rh = refs[key]
        routes = Routes(q, [ref])
        counts = [edges(routes.route("wide", k)["idx"].tolist()) for k in KS]
        data.append(dict(query=qid, sha256=qh, ref=rid, ref_sha256=rh, edges=counts))
    cuts = {k: float(np.median([r["edges"][j] for r in data])) for j, k in enumerate(KS)}
    return data, cuts


def endpoints():
    check(digest(A6C/"summary.json") == RECEIPT, "A6c receipt")
    old = read(A6C/"summary.json")
    wanted = {(a, p, s, k) for a in REPEAT for k in KS
              for p, s in [("original", 384), ("repeat", REPEAT[a])]}
    runs = []
    for run in old["runs"]:
        key = tuple(run[f] for f in ("arch", "phase", "step", "k"))
        if key in wanted:
            wanted.remove(key)
            runs.append(run)
    check(not wanted and len({r["run_id"] for r in runs}) == 16, "endpoint coverage")
    return old, runs


def physical(dev, runs, expected):
    """Validate all deployed layouts, without opening any answers or model scores."""
    trace = defaultdict(dict)
    for r in runs:
        d = ROOT/"runs"/r["run_id"]
        check(digest(d/"layouts.jsonl.gz") == r["hashes"]["layouts.jsonl.gz"]
              and digest(d/"config.json") == r["config"], "layout receipt")
        c = read(d/"config.json")
        k = r["k"]
        check(c["k"] == k and c["panels"] == list(nr.PANELS) and set(ARMS) <= set(c["routes"]),
              "layout scope")
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for i, row in enumerate(dev):
                vid = row["view_id"]
                for j, route in enumerate(c["routes"]):
                    t = vs.rs.parse(next(stream))
                    check((t["view_id"], t["route"], t["id"]) == (vid, route, i*len(c["routes"])+j),
                          "layout order")
                    if route in ARMS:
                        ref, q = t["slots"]
                        vs.validate_slot(ref, "pool", 16, vid, trace, None)
                        vs.validate_slot(q, route, k, vid, trace, None)
                        stable(trace["support"], row["support_view_ids"][0], ref, "support")
                        stable(trace["query"], (k,route,vid), q, "deployed query")
                        stable(trace["pos"], (k,route,vid), t["positions"], "positions")
            check(not stream.read(), "layout tail")
    for key in ("query", "support"):
        check(nr.trace_hash(trace[key]) == expected[key], "A6c "+key)
    return trace["query"]


def decisions(dev, query, cuts):
    records = []
    for row in dev:
        vid = row["view_id"]
        for k in KS:
            idx = query[k, "wide", vid]["idx"]
            records.append(dict(view_id=vid, k=k, idx=idx, edges=edges(idx), route=decide(idx,cuts[k])))
    return records


def freeze(out):
    started = time.monotonic()
    check(digest(EXP/"records/WIDE-DIV-GATE.md") == PLAN, "pre-registration")
    out.mkdir()
    warm, dev, _, files = manifests()
    old, runs = endpoints()
    query = physical(dev, runs, old["trace"])
    print("A6c layouts verified", flush=True)
    data, cuts = calibrate(warm)
    save(out/"warm.json", data)
    save(out/"decisions.json", decisions(dev, query, cuts))
    save(out/"frozen.json", dict(plan=PLAN, receipt=RECEIPT, warm=nr.WARM, files=files, cuts=cuts,
                                  outputs={f:digest(out/f) for f in ("warm.json","decisions.json")},
                                  elapsed=time.monotonic()-started))
    print("frozen", cuts, digest(out/"frozen.json"), flush=True)


def permutations(choice, n, draws=DRAWS):
    rng = np.random.default_rng(SEED)
    return np.column_stack([rng.permuted(np.tile(v, (draws, 1)), axis=1)
                            for v in (choice[:n], choice[n:])])


def contrast(wide, div, choice, shuffled, groups):
    actual = np.where(choice, wide, div)
    reverse = np.where(choice, div, wide)
    null = np.where(shuffled, wide, div).sum(axis=1)
    contrasts = np.column_stack([actual-wide, actual-div])
    boot = nr.bootstrap(contrasts, groups, DRAWS, SEED)
    result = dict(n=len(wide), choose_wide=choice.sum(), wide=wide.sum(), div=div.sum(),
                  actual=actual.sum(), reverse=reverse.sum(), union=np.maximum(wide,div).sum(),
                  shuffled_mean=null.mean(), shuffled_lo=np.quantile(null,.025),
                  shuffled_hi=np.quantile(null,.975))
    for j, arm in enumerate(ARMS):
        result[arm+"_up"] = (contrasts[:,j] > 0).sum()
        result[arm+"_down"] = (contrasts[:,j] < 0).sum()
        result[arm+"_lo"], result[arm+"_hi"] = np.quantile(boot[:,j], [.025, .975])
    return result


def summarize(dev, n, raw, run, choice, shuffled, baseline):
    status = np.array([row["visibility"] for row in dev])
    products = np.array([row["category"] for row in dev])
    obs = {a:[nr.observation(row, raw[a]) for row in dev] for a in ARMS}
    cell = {f:run[f] for f in ("arch","k","phase","step")}
    ids = np.arange(len(dev))
    for panel, part in (("pooled", ids), ("dev1", ids[:n]), ("dev2", ids[n:])):
        for subset, metrics in (("visible", ("singles","vis_alarm","type_hit","loc_hit")),
                                ("normal", ("vis_alarm",)), ("invisible", ("vis_alarm",)),
                                ("all", ("singles",))):
            ii = part if subset == "all" else part[status[part] == subset]
            x = [np.array([[obs[a][i][m] for i in ii] for a in ARMS]) for m in metrics]
            for m, (wide, div) in zip(metrics, x, strict=True):
                stats = contrast(wide, div, choice[ii], shuffled[:,ii], products[ii])
                for arm in ARMS:
                    key = panel, m, subset, run["arch"], run["phase"], str(run["step"]), str(run["k"]), arm
                    check(baseline[key] == (len(ii), stats[arm]), "A6c controls "+str(key))
                yield dict(**cell, panel=panel, subset=subset, metric=m, **stats)


def replay(out):
    started = time.monotonic()
    old, runs = endpoints()
    _, dev, panels, files = manifests()
    frozen = read(out/"frozen.json")
    check(frozen["plan"] == PLAN and frozen["receipt"] == RECEIPT and frozen["files"] == files
          and frozen["warm"] == nr.WARM
          and all(digest(out/f) == h for f,h in frozen["outputs"].items()), "frozen evidence")
    table = read(out/"decisions.json")
    query = physical(dev, runs, old["trace"])
    cuts = {k:float(np.median([r["edges"][j] for r in read(out/"warm.json")])) for j,k in enumerate(KS)}
    check(all(cuts[k] == frozen["cuts"][str(k)] for k in KS)
          and table == decisions(dev, query, cuts), "decision drift")
    n = len(panels["dev1"])
    choices = {k:np.array([r["route"] == "wide" for r in table if r["k"] == k]) for k in KS}
    null = {k:permutations(v,n) for k,v in choices.items()}
    check(digest(A6C/"counts.csv") == old["outputs"]["counts.csv"], "A6c counts")
    with (A6C/"counts.csv").open() as f:
        fields = ("panel","metric","subset","arch","phase","step","k","route")
        baseline = {tuple(r[s] for s in fields):(int(r["n"]),int(r["count"]))
                    for r in csv.DictReader(f) if r["count"]}
    check(digest(vs.fo.TOKENIZER) == old["tokenizer"] == vs.rs.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(vs.fo.TOKENIZER))
    trace, results = defaultdict(dict), []
    for run in runs:
        d = ROOT/"runs"/run["run_id"]
        c, _, proof = vs.registered(d, ROOT, EXP)
        job = d, c, proof, c["adapter"], list(ARMS)
        raw, audit = vs.ingest(job, ROOT, panels, files, tok, trace, None)
        check(all(audit[key] == run[key] for key in audit), "A6c evidence")
        k = run["k"]
        results.extend(summarize(dev, n, raw, run, choices[k], null[k], baseline))
        print(run["label"], "replayed", flush=True)
    check(all(nr.trace_hash(trace[key]) == h for key,h in old["trace"].items()), "layout hashes")
    check(len(results) == 16*3*7, "score grid")
    with (out/"effects.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    sources = {str(p.relative_to(EXP)):digest(p) for p in (EXP/"lt").glob("*.py")
               if p.stem in {"wide_div_gate","network_rank","selector_audit","control_score",
                             "routes","routes_map","score","score_io","resolution","host","field_order",
                             "reference_score","locks"}}
    save(out/"summary.json", dict(frozen=digest(out/"frozen.json"), results=digest(out/"effects.csv"),
        plan=PLAN, a6c=str(A6C), receipt=RECEIPT, files=files, parents=runs, trace=old["trace"],
        sources=sources, command=sys.orig_argv, seed=SEED, draws=DRAWS, numpy=np.__version__,
        torch=torch.__version__, cpu=sorted(os.sched_getaffinity(0)), elapsed=time.monotonic()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    check(path.resolve().parent == ROOT/"scores" and path.name.startswith("b7-")
          and os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU score path")
    freeze(path)
    replay(path)
