"""V7f. Bidirectional mean shift within one V3 trajectory, holding late C fixed."""
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import exchange_validity as ev, projection_shift as ps, temporal_mean as tm
from . import tune_exchange as tx
from .locks import ROOT, digest
from .records import EXP, labels, new, read
from .score_io import FIELDS, check, load_predictions
from .tune_path_eval import DEV, expect, receipt
from .worker import put

V5 = ROOT/"scores/tune-exchange-score-20261228T072430Z-da8a393e-3c37-4987-9219-3de234c50caf/summary.json"
LOCK = "3d8df5e97e2c46278e89b952fa7021efbaee3d6ba74507bac2d28bf9474724fd"
MEAN = "7ba93c17b74cb9190765e8a3a9495e5016bdea8ae38b953833b83e7d1d899dde"
SPEC = EXP/"configs/v7f-dev.json"
COMMON = {k:v for k,v in tx.COMMON.items() if k != "tune_exchange"}
COMMON.update(temporal_shift="V7f", shift_plan=tm.PLAN, shift_source=MEAN, v5_sha256=LOCK)
ORIGIN = {"plus":"LL", "minus":"EL"}
ARMS = ("LL", "EL", *ORIGIN)
PAIRS = (("EL","LL"), ("plus","LL"), ("plus","EL"), ("minus","EL"), ("minus","LL"))


def baseline(feature, cell):
    check(digest(V5) == LOCK, "V5 endpoint lock")
    r, = [r for r in read(V5)["runs"] if (r["tag"], r["feature"], r["cell"]) ==
          (tm.TAG, feature, cell)]
    return r


def config(feature, mode):
    check(feature in tm.FEATURES and mode in ORIGIN, "V7f feature or mode")
    source = tx.native(tm.TAG, feature)
    m, c = (source[k] for k in ORIGIN[mode])
    return dict(label=f"V7f-{feature}-{mode}", adapter=f"v7f_{feature}_{mode}", feature=feature,
        shift_mode=mode, init=m["init"], init_sha256=m["init_sha256"],
        content_init=c["init"], content_sha256=c["init_sha256"],
        parents=[Path(m["init"]).parent.name, baseline(feature,"LL")["run_id"],
                 baseline(feature,"EL")["run_id"]])


def spec():
    return dict(batch="V7f.dev", reserve_gib=8, common=COMMON,
                jobs=[config(f, m) for f in tm.FEATURES for m in ORIGIN])


def validate(c):
    job = config(c["feature"], c["shift_mode"])
    expected = {**COMMON, **tx.DEFAULTS, **job}
    expect(c, **expected)
    check(set(c) <= set(expected) | tx.RUNTIME, "extra V7f option")
    tm.plan()
    tm.load(c["feature"], MEAN)
    check(read(SPEC) == spec(), "V7f grid")
    if "source_dir" in c:
        d = Path(c["source_dir"])
        check(d.resolve() == d and d.parent == ROOT/"provenance"
              and digest(d/"sha256.json") == c["source_hash"], "worker snapshot")
        idx = read(d/"sha256.json")
        # The dispatcher may extend worker.py for other branches after this run.
        check(idx["lt/worker.py"] == digest(d/"lt/worker.py"), "worker digest")
        for rel in ("configs/v7f-dev.json", "lt/temporal_mean.py", "lt/temporal_shift.py",
                    "lt/projection_mean.py", "lt/tune_exchange.py", "lt/learn.py", "lt/evidence.py"):
            check(idx[rel] == digest(d/rel) == digest(EXP/rel), "V7f snapshot " + rel)


def intervene(states, mode, d):
    check(mode in ORIGIN, "unknown shift mode")
    w = tx.compose(states, ORIGIN[mode])
    b = w["up.bias"]
    check(d.shape == b.shape and b.dtype == d.dtype == torch.float32
          and torch.isfinite(d).all() and d.norm() > 0, "invalid shift")
    w["up.bias"] = b+d if mode == "plus" else b-d
    return w


def build(states, feature, mode, d):
    w = intervene(states, mode, d)
    model = tx.instantiate(w, feature)
    base, m, content = map(tx.state_hash, tx.split(w))
    return model, dict(feature=feature, mode=mode, origin=ORIGIN[mode], mean=MEAN,
                       weights=tx.learn.model_hash(model), base=base, map=m, content=content)


@torch.no_grad()
def exercise(states, f, d):
    rng = torch.Generator().manual_seed(712)
    z = torch.randn(64, 3584, generator=rng)
    extra = torch.randn(64, 1289, generator=rng)
    extra[:, 8] = 0
    extra[::16, 8] = 1
    hashes, errors = {}, {}
    for mode, cell in ORIGIN.items():
        ref, info = tx.build(states, f, cell)
        expect(baseline(f, cell), info=info)
        model, changed = build(states, f, mode, d)
        check({k for k, x in ref.state_dict().items() if not torch.equal(x, model.state_dict()[k])}
              == {"up.bias"}, "unexpected weight changes")
        expected = ref(z, extra) + (d if mode == "plus" else -d)
        errors[mode] = (model(z, extra) - expected).abs().max().item()
        check(errors[mode] < 1e-5, "FP32 replay error")
        hashes[cell], hashes[mode] = info, changed
    check(len({v["weights"] for v in hashes.values()}) == 4
          and len({v["content"] for v in hashes.values()}) == 1, "distinct M and fixed C")
    return hashes, errors


@torch.no_grad()
def evaluate(host, rows, c, out, start):
    validate(c)
    check(len(rows) == 384 and all(r["role"] == "design" and r["support_role"] == "bank"
                                  for r in rows), "development only")
    f = c["feature"]
    states = tx.load_states(tx.native(tm.TAG, f), tm.TAG, f)
    model, info = build(states, f, c["shift_mode"], tm.load(f, MEAN))
    put(out, "temporal.json", info)
    result = tx.replay(host, rows, c, out, start, model.to(host.device), info["weights"])
    check(result["processed"] == 384 and host.writes == 0 and host.hits == 768, "cache only")
    return dict(result, temporal=info)


def parents(f, panels):
    ends = tx.native(tm.TAG, f)
    arms, records = {}, {}
    for cell in ("LL","EL"):
        r = baseline(f, cell)
        path = ROOT/"runs"/r["run_id"]
        expected = {k:v for k,v in r.items() if k not in ("run_id", "label", "receipt")}
        arm, record = tx.read_eval(path, r["label"], expected, ends[cell[0]], panels)
        check(record == r, "V5 receipt mismatch")
        arms[cell], records[cell] = arm, record
    for dev in panels:
        check(all(ends["E"][dev][k] == ends["L"][dev][k] for k in ("shared", "extra")),
              "endpoint geometry")
    return arms, records


def shifted(f, mode, info, panels):
    label = config(f, mode)["label"]
    path, = labels(label)
    files, h = receipt(path, "eval", label)
    c, result = tx.tp.ta.common(path, "eval", f)
    validate(c)
    expect(result, processed=384, predictions=1536, layouts=384, panels={d:768 for d in DEV},
           weights=info["weights"], temporal=info, cache_hits=768, cache_writes=0)
    check(read(path/"temporal.json") == info, "active V7f intervention")
    for name in ("temporal.json", "layouts.jsonl.gz", *("panel-"+d+".jsonl" for d in DEV)):
        expect(files[name], sha256=digest(path/name))
    endpoint = tx.native(tm.TAG, f)["L"]
    predictions = {}
    for dev, (rows, qs) in panels.items():
        shared, extra = tx.tp.ta.layout(path, f, dev, rows)
        expect(endpoint[dev], shared=shared, extra=extra)
        data = load_predictions([path/("panel-"+dev+".jsonl")], qs, [])
        key = c["adapter"], "quad"
        check(set(data) == {key} and list(data[key]) == list(qs), "prediction order")
        for j, (qid, (row, _, q)) in enumerate(qs.items()):
            p = data[key][qid]
            expect(p, run_id=path.name, object_id=row["object_id"], kq=64, kr=[16], kextra=0,
                   option_order=[q["option_ids"][k] for k in q["letters"]],
                   layout_id=j//4+192*DEV.index(dev))
            if p["pred"] in q["letters"]:
                check(p["logits"][q["letters"].index(p["pred"])] == max(p["logits"]),
                      "nonmaximal answer")
        predictions[dev] = data[key]
    return predictions, dict(run_id=path.name, label=label, receipt=h, info=info,
                             config=digest(path/"config.json"), parents=c["parents"])


def effects(dev, f, rows, arms, draws=2000):
    check(set(arms) == set(ARMS), "missing V7f arm")
    groups = np.array([r["group_id"] for r in rows])
    check(len(groups) == len(set(groups)), "duplicate workpiece")
    state = np.array([r["visibility"] for r in rows])
    values = [[ev.measure(r, arms[k], Counter()) for k in ARMS] for r in rows]
    ids = np.array([[[arms[k][r["questions"][field]["question_id"]]["first_id"]
                      for field in FIELDS[:3]] for k in ARMS] for r in rows])
    check(ids.dtype.kind in "iu" and (ids >= 0).all(), "invalid first symbol")
    seed = ps.DRAW_SEED
    for subset in ("all", *ev.BASE):
        mask = np.ones(len(rows), bool) if subset == "all" else state == subset
        metrics = ["valid", "vis_valid", "vis_alarm", "menu_alarm", "actual", "menu"]
        if subset == "visible":
            metrics.append("strict_attrs")
        if subset == "all":
            metrics.append("auc")
        for metric in metrics:
            if metric == "auc":
                x, = [v for name, _, v in tx.tp.metrics(rows, {k:arms[k] for k in ARMS})
                      if name == "auc"]
                means, reps = tx.tp.auc_replicates(x, state == "visible", groups, draws, seed)
            else:
                x = np.asarray([[v[metric] for v in row] for row in values], dtype=float)[mask]
                check(np.isin(x, (0,1)).all(), "nonbinary indicator")
                means, reps = x.mean(0), tx.tp.bootstrap(x, groups[mask], draws, seed)
            check(reps is not None, "insufficient resamples")
            for arm, base in PAIRS:
                i, b = ARMS.index(arm), ARMS.index(base)
                change = x[:,i] - x[:,b]
                before, after = means[b], means[i]
                up = down = mismatch = None
                if metric != "auc":
                    before, after = int(x[:,b].sum()), int(x[:,i].sum())
                    up, down = int((change > 0).sum()), int((change < 0).sum())
                    mismatch = up + down
                yield dict(dev=dev, feature=f, subset=subset, metric=metric, arm=arm, base=base,
                    n=len(x), before=before, after=after, up=up, down=down, mismatch=mismatch,
                    first_id_mismatch=int(np.any(ids[mask,i] != ids[mask,b], axis=1).sum()),
                    delta=means[i]-means[b], **tx.tp.interval(reps[:,i]-reps[:,b]))


def run(dest=None, export=False):
    tm.plan()
    panels = {}
    for dev in DEV:
        _, rows, qs, _ = tx.tp.ta.datasets(ROOT, dev)
        panels[dev] = rows, qs
    check(len({r["group_id"] for rows,_ in panels.values() for r in rows}) == 384, "dev overlap")
    results, runs, errors = [], {}, {}
    for f in tm.FEATURES:
        states = tx.load_states(tx.native(tm.TAG, f), tm.TAG, f)
        hashes, errors[f] = exercise(states, f, tm.load(f, MEAN))
        arms, runs[f] = parents(f, panels)
        if dest:
            for mode in ORIGIN:
                arms[mode], runs[f][mode] = shifted(f, mode, hashes[mode], panels)
            for dev, (rows, _) in panels.items():
                results.extend(effects(dev, f, rows, {k:a[dev] for k,a in arms.items()}))
    print("FP32 replay max errors", errors, flush=True)
    if export and not SPEC.exists():
        new(SPEC, spec())
    if export or dest:
        for job in spec()["jobs"]:
            validate({**COMMON, **tx.DEFAULTS, **job})
        print(SPEC, digest(SPEC))
    if dest:
        dest.mkdir()
        path = dest/"effects.csv"
        with path.open("x") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
        new(dest/"summary.json", dict(command=sys.orig_argv, plan=tm.PLAN, v4=tx.LOCK, v5=LOCK,
            mean=MEAN, config=digest(SPEC), seed=ps.DRAW_SEED, draws=2000, runs=runs,
            synthetic_max_error=errors, outputs={path.name:digest(path)},
            modules={k:digest(EXP/"lt"/(k+".py")) for k in ("temporal_mean", "temporal_shift",
                "tune_exchange", "projection_mean", "projection_shift", "exchange_validity",
                "score_io", "score", "score_compare", "tune_path_eval")}))
        print(dest, digest(dest/"summary.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--write-configs", action="store_true")
    group.add_argument("--out", type=Path)
    a = p.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU audit only")
    if a.out:
        check(a.out.resolve() == a.out and a.out.parent == ROOT/"scores"
              and a.out.name.startswith("v7f-") and not a.out.exists(), "fresh score directory")
    run(a.out, a.write_configs)


if __name__ == "__main__":
    main()
