"""A13d. Paired CPU readout for four frozen midpoints on dev1 and dev2 only."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import specialist_blend as sb, specialist_routes as sr
from .control_score import read, stable
from .dispatch import EXP
from .locks import ROOT, digest
from .score_io import check

GRID = tuple((a, m) for a in sr.NETS for m in ("base", "slow"))
HOST = ("model_revision", "dataset_revision", "precision", "attention", "side", "template_sha256")


def deployment(arch, mode, run, sources, meta):
    """Bind both specialist parents and the actual injected model, independently of the init path."""
    d = ROOT / "runs" / run
    c, res, proof = sr.vs.registered(d, ROOT, EXP)
    check(c["label"] == sb.label(arch, mode) and c["arch"] == arch and c["mode"] == mode
          and c["panels"] == ["dev1", "dev2"] and c["routes"] == list(sr.ROUTES)
          and c["manifests"] == sr.MANIFESTS and c["k"] == 16, "blend assignment")
    _, info = sb.validate(c)
    stable(meta["configuration"], sb.SPEC, sr.nt.planned(EXP, c, sb.SPEC), "configuration")
    card = read(EXP / "results/runs" / (run + ".json"))
    parents = [sources[arch, route, mode, 192] for route in sr.ROUTES]
    check([p["run"] for p in parents] == c["parents"] == card["parent_run_ids"],
          "specialist parent runs")
    check([info[r] for r in sr.ROUTES] == parents, "ingredient mismatch")
    check(res["blend"] == c["blend"] == info and
          info["weights"] == res["weights"] == card["acceptance"]["weights"] and
          info["weights"] not in {p["weights"] for p in sources.values()}, "blend weights")
    check(sr.nr.definitions(c, True) == meta["definitions"] and
          c["env_hash"] == meta["runs"][0]["protocol"]["env_hash"] and
          (res["processed"], res["cache_hits"], res["cache_writes"]) == (384, 768, 0),
          "host, environment or cache")
    return (d, c, proof, c["adapter"], list(sr.ROUTES)), info


def verify_layout(trace, meta):
    """Each new run alone must reproduce the entire fixed-control trace."""
    layout = {name: sr.nr.trace_hash(trace[name]) for name in ("query", "position", "support")}
    host = meta["runs"][0]["protocol"]
    check(len(trace["query"]) == 768 and len(trace["position"]) == 3072 and
          layout == meta["trace"] and trace["host"] == {k: host[k] for k in HOST},
          "fixed-control layout or host mismatch")


def collect():
    check(digest(EXP / "records/SPECIALIST-BLEND.md") == sb.PLAN and
          digest(sr.st.TRAIN_DIR / "summary.json") == sb.RECEIPT, "plan or training receipt")
    plan = sr.prepare(None)
    _, sources, specs, lock = plan
    check(lock is None and set(specs) == {"a13-dev-fixed"} and len(sources) == 10, "fixed controls")
    spec = sb.spec()
    labels = {sb.label(a, m) for a, m in GRID}
    check(read(EXP / "configs" / (sb.SPEC + ".json")) == spec and len(spec["jobs"]) == 4 and
          {job["label"] for job in spec["jobs"]} == labels, "blend job grid")
    ids = sr.rd.fd.registrations(dict.fromkeys(labels, sb.SPEC))
    panels, obs, _, meta, _ = sr.collect(*plan)
    check(meta["choice"] is None and meta["training_receipt"] == sb.RECEIPT, "training drift")
    rows = panels["dev1"] + panels["dev2"]
    tok = sr.fit_read.tokenizer()
    for arch, mode in GRID:
        name = sb.label(arch, mode)
        job, info = deployment(arch, mode, ids[name], sources, meta)
        trace = defaultdict(dict)
        raw, run = sr.vs.ingest(job, ROOT, panels, meta["files"], tok, trace, None)
        verify_layout(trace, meta)
        check(run["batches"] == [4] and run["protocol"]["weights"] == info["weights"] and
              set(raw) == set(sr.ROUTES), "blend B4, weights or routes")
        for route, pred in raw.items():
            obs[arch, "mean", mode, 192, route] = [sr.observe(row, pred) for row in rows]
        meta["runs"].append(dict(**run, arch=arch, mode=mode, step=192, train="mean",
                                parents=job[1]["parents"], blend=info))
        print(name, run["run_id"], "verified", flush=True)
    runs = meta["runs"]
    check(len(runs) == len({r["run_id"] for r in runs}) ==
          len({r["protocol"]["weights"] for r in runs}) == 14, "physical models")
    endpoints = []
    for r in runs:
        a, train, m, step = (r[k] for k in ("arch", "train", "mode", "step"))
        parents = [sources[a, t, m, step] for t in (sr.ROUTES if train == "mean" else (train,))]
        endpoints.append(dict(arch=a, train=train, mode=m, step=step, label=r["label"],
                              run=r["run_id"], weights=r["protocol"]["weights"],
                              parent_runs="|".join(p["run"] for p in parents),
                              parent_sha256="|".join(p["sha256"] for p in parents)))
    meta.update(blend_plan=sb.PLAN, groups=len(rows), panel=dict(groups=len(rows)))
    return panels, obs, endpoints, meta


def contrasts(values, binary):
    """Average the two paired differences on each item before resampling products."""
    for arch, mode in GRID:
        def arms(train):
            return np.column_stack([values[arch, t, mode, 192, r] if t != "shared" else
                                    values[arch, "shared", "start", 0, r]
                                    for t, r in zip(train, sr.ROUTES, strict=True)])
        mean = arms(("mean", "mean"))
        for ref, train in (("specialist", sr.ROUTES), ("opposite", sr.ROUTES[::-1]),
                           ("start", ("shared", "shared"))):
            control = arms(train)
            for name, columns in (("wide", [0]), ("div", [1]), ("both", [0, 1])):
                before, after = control[:, columns], mean[:, columns]
                change = after - before
                delta = change.mean(axis=1)
                row = dict(arch=arch, mode=mode, route=name, reference=ref,
                           before=float(before.mean()), after=float(after.mean()), delta=float(delta.mean()),
                           up=int((delta > 0).sum()) if binary else None,
                           down=int((delta < 0).sum()) if binary else None,
                           pairs=change.size, pair_up=int((change > 0).sum()) if binary else None,
                           pair_down=int((change < 0).sum()) if binary else None)
                yield row, delta


def dominance(effects):
    """Check the same fixed specialist on both deployments, using strict point differences."""
    table = {(r["panel"], r["arch"], r["mode"], r["route"], r["reference"]): r["delta"]
             for r in effects if (r["metric"], r["subset"]) == ("singles", "visible")}
    for panel in ("pooled", "dev1", "dev2"):
        for arch, mode in GRID:
            for train in sr.ROUTES:
                w, d = [table[panel, arch, mode, r, "specialist" if train == r else "opposite"]
                        for r in sr.ROUTES]
                yield dict(panel=panel, arch=arch, mode=mode, fixed_train=train,
                           wide_delta=w, div_delta=d, fixed_ahead_both=int(max(w, d) < 0),
                           mean_ahead_both=int(min(w, d) > 0))


def analyze(panels, obs, draws=sr.fc.DRAWS, seed=sr.fc.SEED):
    check(set(panels) == {"dev1", "dev2"} and all(
        Counter(r["visibility"] for r in part) == dict(visible=96, normal=48, invisible=48)
        for part in panels.values()), "development scope")
    rows = panels["dev1"] + panels["dev2"]
    check(len({r["group_id"] for r in rows}) == 384, "duplicate item")
    expected = {(a, t, m, 192, r) for a, m in GRID for t in (*sr.ROUTES, "mean") for r in sr.ROUTES}
    expected.update((a, "shared", "start", 0, r) for a in sr.NETS for r in sr.ROUTES)
    check(set(obs) == expected and all(len(v) == len(rows) for v in obs.values()), "deployment coverage")
    status = np.array([r["visibility"] for r in rows])
    products = np.array([r["category"] for r in rows])
    counts, effects = [], []
    idx = np.arange(len(rows))
    for panel, ids in (("pooled", idx), ("dev1", idx[:192]), ("dev2", idx[192:])):
        for metric, subset, ii in sr.measures(status, ids):
            if metric == "auc":  # Only decomposable per-item metrics enter this comparison.
                continue
            binary = metric != "ce" and not metric.endswith("_ce")
            values = {key: np.array([items[i][metric] for i in ii], float) for key, items in obs.items()}
            x = np.column_stack(list(values.values()))
            check(np.isfinite(x).all() and (np.isin(x, [0, 1]).all() if binary else (x >= 0).all()),
                  "invalid metric " + metric)
            meta = dict(panel=panel, metric=metric, subset=subset, n=len(ii), k=16,
                        products=len(set(products[ii])), draws=draws)
            changes, deltas = zip(*contrasts(values, binary), strict=True)
            matrix = np.column_stack([x, *deltas])
            reps = sr.nr.bootstrap(matrix, products[ii], draws, seed)
            check(reps is not None and reps.shape == (draws, matrix.shape[1]), "product resampling")
            lo, hi = np.quantile(reps, [.025, .975], axis=0)
            for j, ((a, t, m, step, r), v) in enumerate(values.items()):
                counts.append(dict(**meta, arch=a, train=t, mode=m, step=step, route=r,
                                   value=v.mean(), lo=lo[j], hi=hi[j], count=int(v.sum()) if binary else None))
            for j, entry in enumerate(changes, len(values)):
                effects.append(dict(**meta, **entry, lo=lo[j], hi=hi[j]))
    primary = [r for r in effects if (r["panel"], r["metric"], r["subset"], r["reference"], r["route"])
               == ("pooled", "singles", "visible", "specialist", "both")]
    check(len(primary) == 4 and all(r["products"] == 24 and r["n"] == 192 for r in primary),
          "primary coverage")
    return dict(primary=primary, effects=effects, counts=counts, dominance=list(dominance(effects)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    out = cli.parse_args().out
    start = time.monotonic()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and set(os.sched_getaffinity(0)) <= {32, 33},
          "CPU allocation")
    check(out.parent == ROOT / "scores" and out.resolve() == out and not out.exists()
          and not out.is_symlink(), "fresh scores directory")
    panels, obs, endpoints, meta = collect()
    tables = analyze(panels, obs)
    tables["endpoints"] = endpoints
    source = {n: digest(Path(__file__).with_name(n + ".py")) for n in (
        "specialist_blend_score", "specialist_blend", "specialist_routes", "specialist_train",
        "tune_exchange", "recipe_deployment", "fit_deployment", "network_rank", "network_tune",
        "selector_audit", "control_score", "field_order", "score_io", "score", "locks", "dispatch")}
    arms = [dict(arch=a, train=t, mode=m, step=step, route=r, k=16, kq=16, kr=[16],
                 invalid=sum(item["invalid"] for item in items), greedy_conflicts=0)
            for (a, t, m, step, r), items in obs.items()]
    sr.vs.save(out, tables, dict(**meta, source=source, arms=arms, numpy=np.__version__,
        command=[sys.executable, "-B", "-m", "lt.specialist_blend_score", *sys.argv[1:]],
        bootstrap=sr.fc.DRAWS, seed=sr.fc.SEED, elapsed=time.monotonic()-start))
    print(out, digest(out / "summary.json"))


if __name__ == "__main__":
    main()
