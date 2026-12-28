"""V5. Exchange both projections within a single frozen V4 training trajectory."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import learn
from . import tune_path_eval as tp
from .evidence import Comparison
from .host import Adapter
from .locks import ROOT, REVISION, REAL, digest
from .score_io import FIELDS, check, load_predictions
from .tune_prefix import state_hash
from .worker import put

V4 = ROOT/"scores/tune-path-full-20261228T063834Z-5dc2fc45-7c61-49e2-90a3-8f7607bbcc62"
LOCK = "ca7f432e33a5c67142b4b9a9c8491327d8c584805f44fb2d177a74dda5ea9b6b"
TAGS = ("V3-mixed", "V3-fresh", "V3-repeat", "V2-fresh")
STEP = {"E":144, "L":192}
CELLS = ("EE", "LE", "EL", "LL")
MAP = ("down.weight", "down.bias", "up.weight", "up.bias")
BASE = tuple("base."+name for name in MAP)
CONTENT = ("content_down.weight", "content_down.bias", "content_up.weight")
COMMON = dict(action="eval", arch="m512", routes=["quad"], panels=list(tp.DEV),
              k=64, require_cache=True, deterministic=True, micro_eval=4,
              tune_exchange="v5-map-content")
DEFAULTS = dict(seed=42, side=448, taps=[16], slots=[0], ref_k=[16], start=0, stop=None,
                stride=1, fields=list(FIELDS), precision="BF16 host / FP32 adapter",
                attention="sdpa", model_revision=REVISION, dataset_revision=REAL,
                manifests={str(ROOT/"manifests"/(d+".jsonl")):tp.ta.LOCKS[d] for d in tp.DEV})
RUNTIME = {"soft_limit", "source_dir", "source_hash", "env_hash", "timeout_seconds", "commit"}


def native(tag, feature):
    check(tag in TAGS and feature in tp.FEATURES, "out-of-scope training path")
    path = V4/"summary.json"
    check(digest(path) == LOCK, "V4 summary")
    rows = tp.read(path)["arms"]
    endpoints = {}
    for key, step in STEP.items():
        match, = [r for r in rows if [tag, feature, step] in r["keys"]]
        endpoints[key] = match
    check(Path(endpoints["E"]["init"]).parent == Path(endpoints["L"]["init"]).parent,
          "mixed trajectories")
    return endpoints


def job(tag, feature, cell, native_rows):
    check(cell in ("EL", "LE"), "only crossed arms require inference")
    m, c = (native_rows[k] for k in cell)
    return dict(label=f"V5-{tag.lower()}-{feature}-{cell}",
                adapter=f"v5_{tag.lower().replace('-', '_')}_{feature}_{cell.lower()}",
                exchange_path=tag, feature=feature, exchange_cell=cell,
                init=m["init"], init_sha256=m["init_sha256"],
                content_init=c["init"], content_sha256=c["init_sha256"], v4_sha256=LOCK,
                parents=[Path(m["init"]).parent.name, native_rows["E"]["run_id"],
                         native_rows["L"]["run_id"]])


def validate(c):
    tag, f, cell = c["exchange_path"], c["feature"], c["exchange_cell"]
    endpoints = native(tag, f)
    expected = {**COMMON, **DEFAULTS, **job(tag, f, cell, endpoints)}
    tp.expect(c, **expected)
    check(set(c) <= set(expected) | RUNTIME, "unplanned intervention")
    return endpoints


def split(weights):
    check(set(weights) == set(BASE+MAP+CONTENT), "unexpected parameter set")
    return tuple({k:weights[k] for k in group} for group in (BASE, MAP, CONTENT))


def compose(states, cell):
    check(cell in CELLS, "invalid cell")
    base, m, _ = split(states[cell[0]])
    other, _, content = split(states[cell[1]])
    check(all(torch.equal(base[k], other[k]) for k in BASE), "base changed")
    return {**base, **m, **content}


def instantiate(weights, feature):
    model = Comparison(Adapter("m512"), feature)
    check(all(w.dtype == torch.float32 and torch.isfinite(w).all() for w in weights.values()),
          "expected finite FP32 adapter")
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval()


def load_states(endpoints, tag, feature):
    directory = Path(endpoints["E"]["init"]).parent
    check(directory.parent == ROOT/"runs", "training directory")
    files, evidence = tp.receipt(directory, "train", tag+"-"+feature)
    cfg, result = tp.ta.ea.passed(directory, "train")
    tp.expect(cfg, label=tag+"-"+feature, init_sha256=tp.ta.A1, feature=feature, routes=["quad"],
              k=64, fields=list(FIELDS[:3]), objects_per_step=8, lr=.001)
    states = {}
    for letter, arm in endpoints.items():
        path = directory / f"step-{STEP[letter]:05d}.pt"
        tp.expect(arm, train_receipt=evidence, init=str(path), init_sha256=digest(path))
        tp.expect(files[path.name], sha256=arm["init_sha256"])
        state = torch.load(path, map_location="cpu", weights_only=False)
        tp.expect(state, step=STEP[letter], arch="m512+"+feature, stream=result["stream"])
        states[letter] = state["weights"]
        model = instantiate(compose(states, letter*2), feature)
        check(learn.model_hash(model) == arm["weights"], "native checkpoint identity")
    for group in (MAP, CONTENT):
        check(any(not torch.equal(states["E"][k], states["L"][k]) for k in group), "unchanged branch")
    return states


def build(states, feature, cell):
    weights = compose(states, cell)
    model = instantiate(weights, feature)
    hashes = dict(zip(("base", "map", "content"), map(state_hash, split(weights)), strict=True))
    return model, dict(cell=cell, weights=learn.model_hash(model), **hashes)


def replay(host, rows, c, out, start, model, weights):
    """Single-job scope only. The ordinary evaluation loop owns packing and predictions."""
    original = learn.frozen_init
    check(not model.training and not any(p.requires_grad for p in model.parameters())
          and learn.model_hash(model) == weights, "expected frozen intervention")
    calls = 0

    def initializer(config, target):
        nonlocal calls
        check(calls == 0 and config is c and target is host, "wrong initializer call")
        calls += 1
        return model

    try:
        with patch.object(learn, "frozen_init", initializer):
            result = learn.evaluate(host, rows, c, out, start)
    finally:
        check(learn.frozen_init is original, "initializer not restored")
    check(calls == 1 and result["weights"] == weights == learn.model_hash(model),
          "missing initializer or weight drift")
    return result


@torch.no_grad()
def evaluate(host, rows, c, out, start):
    endpoints = validate(c)
    check(len(rows) == 384 and all(r["role"] == "design" and r["support_role"] == "bank"
                                   for r in rows), "development only")
    states = load_states(endpoints, c["exchange_path"], c["feature"])
    model, info = build(states, c["feature"], c["exchange_cell"])
    put(out, "exchange.json", info)
    result = replay(host, rows, c, out, start, model.to(host.device), info["weights"])
    check(host.writes == 0 and host.hits == 2*result["processed"], "cached pair required")
    return dict(result, exchange=info)


@torch.no_grad()
def exercise(states, feature):
    """Use fake adapter inputs, no images, tower, text, or decoder."""
    rng = torch.Generator().manual_seed(42)
    z = torch.randn(64, 3584, generator=rng)
    extra = torch.randn(64, 1289, generator=rng)
    extra[:,8] = 0
    extra[::16,8] = 1
    outputs, info = {}, {}
    for cell in CELLS:
        model, info[cell] = build(states, feature, cell)
        outputs[cell] = model(z, extra)
        check(torch.isfinite(outputs[cell]).all(), "synthetic output")
        versions = [info[cell][key] for key in ("base","map","content")]
        check(len(set(versions)) == 3, "branch hashes")
    check(len({r["weights"] for r in info.values()}) == 4, "four distinct models")
    for cell in CELLS:
        check(info[cell]["base"] == info["EE"]["base"] and
              info[cell]["map"] == info[cell[0]*2]["map"] and
              info[cell]["content"] == info[cell[1]*2]["content"], "source selection")
    outside = extra[:,8] == 0
    for m in STEP:
        a,b = (outputs[m+k] for k in STEP)
        check(torch.equal(a[outside], b[outside]) and not torch.equal(a[~outside], b[~outside]),
              "content mask")
    check(not torch.equal(outputs["LE"][outside], outputs["EE"][outside]), "map did not change")
    residual = ((outputs["LL"]-outputs["EL"])-(outputs["LE"]-outputs["EE"])).abs().max().item()
    check(residual < 1e-5, "nonadditive adapter response")
    return info, residual


def read_eval(path, label, expected, arm, panels):
    """Validate either the original native endpoint or a new exchanged run."""
    files, h = tp.receipt(path, "eval", label)
    c, result = tp.ta.common(path, "eval", expected["feature"])
    if "tune_exchange" in c:
        validate(c)
        tp.expect(result, exchange=expected["info"])
        tp.expect(files["exchange.json"], sha256=digest(path/"exchange.json"))
        check(tp.read(path/"exchange.json") == expected["info"], "exchange receipt")
    else:
        check(expected["cell"] in ("EE", "LL") and arm["evidence"] == h, "native V4 run")
    tp.expect(c, label=label, panels=list(tp.DEV), fields=list(FIELDS), micro_eval=4,
              adapter=expected["adapter"], init=expected["init"], init_sha256=expected["init_sha256"])
    tp.expect(result, processed=384, predictions=1536, layouts=384, panels={d:768 for d in tp.DEV},
              cache_hits=768, cache_writes=0, weights=expected["info"]["weights"])
    tp.expect(files["layouts.jsonl.gz"], sha256=digest(path/"layouts.jsonl.gz"))
    predictions = {}
    for dev, (rows, qs) in panels.items():
        name = "panel-"+dev+".jsonl"
        tp.expect(files[name], sha256=digest(path/name))
        data = load_predictions([path/name], qs, [])
        key = c["adapter"], "quad"
        check(set(data) == {key} and list(data[key]) == list(qs), "prediction order")
        for i,(qid,(row,_,q)) in enumerate(qs.items()):
            pred = data[key][qid]
            tp.expect(pred, run_id=path.name, object_id=row["object_id"], kq=64, kr=[16], kextra=0,
                      option_order=[q["option_ids"][k] for k in q["letters"]],
                      layout_id=i//4 + 192*tp.DEV.index(dev))
            if pred["pred"] in q["letters"]:
                check(pred["logits"][q["letters"].index(pred["pred"])] == max(pred["logits"]),
                      "greedy conflict")
        shared, extra = tp.ta.layout(path, expected["feature"], dev, rows)
        tp.expect(arm[dev], shared=shared, extra=extra)
        predictions[dev] = data[key]
    return predictions, dict(run_id=path.name, label=label, receipt=h, **expected)


# Indices follow EE, LE, EL, LL. Letter 1 is map and letter 2 is content.
EFFECTS = dict(native=[3,0], map_at_E=[1,0], map_at_L=[3,2],
               content_at_E=[2,0], content_at_L=[3,1], interaction=[3,2,1,0])


def scores(dev, rows, tag, f, arms, draws=2000):
    check(set(arms) == set(CELLS), "incomplete factorial")
    check(len(rows) == len({r["group_id"] for r in rows}), "duplicate workpiece")
    pos = np.array([r["visibility"] == "visible" for r in rows])
    seed = 20261228 + tp.DEV.index(dev)
    for metric, mask, values in tp.metrics(rows, {k:arms[k] for k in CELLS}):
        for unit in ("group_id","category"):
            groups = np.asarray([r[unit] for r in rows])[mask]
            if metric == "auc":
                means, reps = tp.auc_replicates(values, pos, groups, draws, seed)
            else:
                means, reps = values.mean(0), tp.bootstrap(values, groups, draws, seed)
            check(reps is not None, "no resamples")
            head = dict(dev=dev, tag=tag, feature=f, metric=metric, unit=unit, n=len(groups),
                        clusters=len(set(groups)), draws=len(reps), **dict(zip(CELLS,means)))
            for name, ids in EFFECTS.items():
                up = down = None
                if len(ids) == 2 and metric != "auc":
                    d = tp.difference(values,ids)
                    up,down = int((d>0).sum()), int((d<0).sum())
                yield dict(**head, contrast=name, delta=tp.difference(means,ids), up=up,
                           down=down, **tp.interval(tp.difference(reps,ids)))


def run(out, score, tags):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __debug__, "CPU audit only")
    check(out.resolve().parent == (ROOT/"scores").resolve() and
          out.name.startswith("tune-exchange-"), "dedicated scores directory")
    check(tags and len(set(tags)) == len(tags), "duplicate paths")
    out.mkdir()
    panels = {}
    for d in tp.DEV:
        _,rows,qs,_ = tp.ta.datasets(ROOT, d)
        panels[d] = rows,qs
    check(len({r["group_id"] for rows,_ in panels.values() for r in rows}) == 384, "panel overlap")
    jobs, receipts, probes, results = [], [], [], []
    for tag in tags:
        for f in tp.FEATURES:
            endpoints = native(tag,f)
            info,error = exercise(load_states(endpoints, tag, f), f)
            probes.append(dict(tag=tag, feature=f, cells=info, max_error=error))
            arms = {}
            for cell in CELLS:
                m = endpoints[cell[0]]
                if cell in ("EE", "LL"):
                    path, label, adapter = ROOT/"runs"/m["run_id"], m["label"], m["adapter"]
                else:
                    j = job(tag,f,cell,endpoints)
                    validate({**COMMON, **DEFAULTS, **j})
                    jobs.append(j)
                    if not score:
                        continue
                    label, adapter = j["label"], j["adapter"]
                    path, = tp.labels(label)
                expect = dict(feature=f, tag=tag, cell=cell, info=info[cell], adapter=adapter,
                              init=m["init"], init_sha256=m["init_sha256"])
                arms[cell], record = read_eval(path,label,expect,m,panels)
                receipts.append(record)
            for d,(rows,_) in panels.items():
                check(endpoints["E"][d]["shared"] == endpoints["L"][d]["shared"]
                      and endpoints["E"][d]["extra"] == endpoints["L"][d]["extra"], "native layout")
                if score:
                    results.extend(scores(d,rows,tag,f,{cell:p[d] for cell,p in arms.items()}))
            print(tag, f, error, flush=True)
    check(len({p["cells"]["EE"]["base"] for p in probes}) == 1, "inconsistent A1")
    put(out,"spec.json",dict(batch="V5", common=COMMON, jobs=jobs))
    outputs = {"spec.json":digest(out/"spec.json")}
    if score:
        with (out/"paired.csv").open("x") as h:
            w = csv.DictWriter(h, fieldnames=list(results[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(results)
        outputs["paired.csv"] = digest(out/"paired.csv")
    sources = {p.name:digest(p) for p in Path(__file__).parent.glob("*.py")
               if "lt."+p.stem in sys.modules or p == Path(__file__)}
    put(out,"summary.json",dict(command=sys.orig_argv, v4=LOCK, tags=tags, score=score,
        affinity=sorted(os.sched_getaffinity(0)), python=sys.version, torch=torch.__version__,
        numpy=np.__version__, probes=probes, runs=receipts, outputs=outputs, sources=sources))
    print(out, digest(out/"summary.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--tags", choices=TAGS, nargs="+", default=list(TAGS))
    args = parser.parse_args()
    run(args.out, args.score, args.tags)
