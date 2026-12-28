"""DScale5e. Export the six average jobs, or score against accepted DScale5 rechecks."""
import argparse
import math
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from . import average_probe as ap, fit_choice as fc, fit_read as fr, large_choice as lc
from . import large_horizon as horizon, scale_choice as sc, scale_ranking as sr, view_choice
from .average_probe import CELLS, END, PANEL, SCALE, SELECT, SPEC, STEPS
from .exposure_audit import expect, read
from .locks import REAL, REVISION, ROOT, digest, disk
from .records import EXP, REGISTER, new, stamp
from .schedule_train import identical
from .score_io import check
from .tail_probe import modules

AVG = "average"
POLICIES = ("1152", "chosen", "1056")


def geometry(job):
    """Check deployed FP32 means independently, then compare flattened Adapter tensors."""
    model, states = ap.derive(*ap.inputs(job))
    check(ap.model_hash(model) == job["average_weights"], "geometry model")
    squared = [[] for _ in range(4)]
    count = 0
    for key, tensor in model.state_dict().items():
        if not tensor.is_floating_point():
            continue
        mean = tensor.numpy()
        x = np.stack([s[key].numpy() for s in states]).astype(np.float64)
        check(np.array_equal(x.mean(axis=0).astype(mean.dtype), mean), "independent average "+key)
        count += mean.size
        for terms, source in zip(squared[:3], x, strict=True):
            terms.append(float(np.square(source-mean).sum()))
        squared[3].append(float(np.square(x[-1]-x[0]).sum()))
    labels = ("avg_to_960", "avg_to_1056", "avg_to_1152", "end_to_960")
    return dict(arch=job["arch"], mode=job["large_arm"], parameters=count,
                **{k:math.sqrt(math.fsum(v)) for k,v in zip(labels,squared,strict=True)})


def history(tmp, path, sha, points):
    """Replay only accepted recheck runs. The published selection receipt fixes every comparator."""
    horizon.accepted(path, sha)
    receipt = read(SELECT/lc.RECEIPT)
    cells = lc.endpoints(receipt["decisions"])
    controls = {(a,m,z):cells[a,m,z] for a,m,_ in CELLS for z in POLICIES}
    keys = set(controls.values())
    check(len(keys) == 16 and all(k[1] in lc.ARMS and k[2] in STEPS for k in keys), "DScale5 controls")
    locks = {}
    scale = sc.audit_receipt(SCALE/sc.RECEIPT)
    old, sources, _, cost = lc.collect(SCALE/sc.RECEIPT, scale, points, locks, SELECT/lc.RECEIPT)
    check(lc.weights_of(sources) == {(a,m,t):h for a,m,t,h in receipt["selected_weights"]},
          "DScale5 recheck weights")
    rows, w = sc.cohort("recheck")
    for name, items in (("sources",sources), ("cost",cost), ("metrics",horizon.metrics(rows,old)),
                        ("comparisons",lc.paired(old,rows,receipt["decisions"],w))):
        fc.save(tmp, name, items)
        file = name+".csv"
        check(digest(tmp/file) == digest(path/file), "DScale5 replay mismatch "+file)
    return (rows, locks, controls, {k:old[k] for k in sorted(keys)},
            [r for r in sources if (r["arch"],r["mode"],r["step"]) in keys])


def evidence(meta, job=None):
    d = ap.ts.run_dir(meta["run"])
    c, files = fr.receipt(d, "eval")
    reg = REGISTER/(d.name+".json")
    rec, req, end, r = map(read, (reg, d/"request.json", d/"exit.json", d/"result.json"))
    step = meta["step"]
    src = ap.ts.run_dir(meta["parent"])/f"step-{step:05d}.pt"
    check(src.resolve() == src == Path(c["init"]) and src.parent.name in c["parents"]
          and c["manifests"] == ap.HOST["manifests"] and c["env_hash"] == ap.ts.ft.ENV,
          "DScale5e parent or panel")
    # For averages, init identifies the final input. The reported model is the derived Adapter.
    terminal = meta["weights"] if job is None else job["average_sources"][-1]["model"]
    check(fr.weight(src, c["fit_owner"], meta["arch"], step) == (terminal, meta["checkpoint_sha256"]),
          "terminal source digest")
    if job is not None:
        expect(r, average_sources=job["average_sources"], weights=job["average_weights"], fit_probe=ap.VERSION)
    expect(rec, run_id=d.name, label=meta["label"], parent_run_ids=c["parents"], git_commit=c["commit"],
           experiment_id="E001", model_revision=REVISION, dataset_revision=REAL,
           snapshot_uri=c["source_dir"], working_tree_hash=c["source_hash"], environment=c["env_hash"],
           command=req["command"], split=[PANEL], gpu_hours=end["gpu_hours"])
    expect(rec["hardware"], host="gpu41", uuid=req["state"]["uuid"], device="NVIDIA GeForce RTX 3090")
    expect(r, counts={PANEL:576}, predictions=1728, cache_hits=1152, cache_writes=0,
           checkpoint=step, weights=meta["weights"])
    check(0 < r["wall_s"] < end["seconds"] < 1740 and math.isclose(rec["gpu_hours"]*3600,end["seconds"])
          and 0 < r["peak_bytes"] <= r["peak_reserved"], "DScale5e cost")
    row = dict(meta, mode=meta["phase"], reused=int(job is None), artifact=str(d),
               method="single" if job is None else AVG, input_steps=str(step) if job is None else "+".join(map(str,STEPS)),
               train_label=c["fit_owner"], train_evidence=digest(src.parent/"evidence.json"),
               register=digest(reg), predictions_sha256=files["pred.jsonl"]["sha256"],
               layouts_sha256=files["layouts.jsonl.gz"]["sha256"], uuid=rec["hardware"]["uuid"],
               gpu_hours=rec["gpu_hours"], gpu_s=end["seconds"], worker_s=r["wall_s"],
               peak_bytes=r["peak_bytes"], peak_reserved=r["peak_reserved"])
    row["last_source_sha256"] = row.pop("checkpoint_sha256")
    return row


def collect(tmp, path, sha, points, spec):
    rows, locks, controls, data, original = history(tmp, path, sha, points)
    sources = [evidence(r) for r in original]
    reader = SimpleNamespace(PROBE=ap, source=lc.source)
    runs = view_choice.jobs([job["label"] for job in spec["jobs"]])
    for k, job, d in zip(CELLS, spec["jobs"], runs, strict=True):
        a,m,_ = k
        # The B3 reader checks file provenance against init and the evaluated model independently.
        point = dict(points[k], model=job["average_weights"])
        arrays, meta = view_choice.new_run(d, "recheck", k, locks, None, point, study=reader)
        data[a,m,AVG] = arrays[PANEL]
        sources.append(evidence(meta, job))
        print(meta["label"], d.name, "verified", flush=True)
    check(len(sources) == 22 and sum(r["reused"] for r in sources) == 16
          and all(len({r[k] for r in sources}) == 22 for k in ("run","weights")), "DScale5e coverage")
    return rows, controls, data, sources, fr.sha([locks[r["view_id"]] for r in rows])


def paired(data, rows, controls):
    check(controls.keys() == {(a,m,z) for a,m,_ in CELLS for z in POLICIES} and
          all(key[:2] == (a,m) and key[2] in STEPS and (z == "chosen" or str(key[2]) == z)
              for (a,m,z),key in controls.items()), "DScale5e comparator")
    check(data.keys() == set(controls.values()) | {(a,m,AVG) for a,m,_ in CELLS}, "DScale5e grid")
    states, _ = sr.panel(rows)
    weights = fc.product_matrix([r["category"] for r in rows])
    fields = [(k,"all") for k in ("ce","vis_ce","type_ce","loc_ce")]
    fields += [("singles","visible")] + [("vis_alarm",s) for s in ("visible","normal","invisible")]
    out = []
    for field, subset in fields:
        binary = subset != "all"
        keep = states == subset if binary else np.ones(len(rows),bool)
        w = weights[:,keep]
        check(len(w) == fc.DRAWS and (w.sum(axis=1)>0).all(), "empty product draw")
        w /= w.sum(axis=1,keepdims=True)
        # Non-menu replies are neither correct negatives nor alarms. Use strict hits for reversals.
        hit_field = "vis_hit" if field == "vis_alarm" else field
        values, hits = {}, {}
        for k, arrays in data.items():
            for target, name in ((values,field), (hits,hit_field)):
                x = np.asarray(arrays[name],float)
                check(x.shape == states.shape and np.isfinite(x).all() and (x>=0).all()
                      and (not binary or np.isin(x,[0.,1.]).all()), "invalid metric "+name)
                target[k] = x[keep]
        for z in POLICIES:
            for a,m,_ in CELLS:
                old, avg = controls[a,m,z], (a,m,AVG)
                delta = values[avg]-values[old]
                lo, hi = fc.ci(w@delta)
                change = hits[avg]-hits[old]
                out.append(dict(arch=a, mode=m, contrast="average_minus_"+z, before_step=old[2],
                                metric=field, subset=subset, n=int(keep.sum()),
                                before=float(values[old].mean()), after=float(values[avg].mean()),
                                delta=float(delta.mean()), lo=lo, hi=hi, draws=len(w),
                                up=int((delta>0).sum()) if binary else None,
                                down=int((delta<0).sum()) if binary else None,
                                corrected=int((change>0).sum()) if binary else None,
                                regressed=int((change<0).sum()) if binary else None))
    return out


def score(out, path, sha, spec, points, start):
    with TemporaryDirectory(prefix="dscale5e-", dir=ROOT/"tmp") as tmp:
        rows, controls, data, sources, trace = collect(Path(tmp), path, sha, points, spec)
        d = Path(tmp)/"tables"
        d.mkdir()
        metrics = [dict(arch=a, mode=m, method=AVG if t == AVG else "single",
                        step=END if t == AVG else t, **fc.line(rows,arr,PANEL,"all"))
                   for (a,m,t),arr in data.items()]
        for name, items in (("sources",sources), ("metrics",metrics), ("comparisons",paired(data,rows,controls)),
                            ("geometry",[geometry(job) for job in spec["jobs"]])):
            fc.save(d, name, items)
        new(d/"summary.json", dict(
            kind="score-only", stage="recheck", version=ap.VERSION, run=out.name, command=sys.orig_argv,
            start=start, end=stamp(), host=socket.gethostname(), cpus=sorted(os.sched_getaffinity(0)),
            python=sys.version, numpy=np.__version__, gpu_hours=0, model=REVISION, dataset=REAL, env=ap.ts.ft.ENV,
            config=digest(EXP/SPEC), release=spec["common"], recheck=str(path), recheck_sha256=sha,
            panel=lc.fp.LOCK[PANEL], input_trace=trace, objects=len(rows), products=24, average_steps=STEPS,
            query_tokens=64, reference_tokens=16, draws=fc.DRAWS, seed=fc.SEED,
            added_recheck_gpu_hours=math.fsum(r["gpu_hours"] for r in sources if not r["reused"]),
            reused_recheck_gpu_hours=math.fsum(r["gpu_hours"] for r in sources if r["reused"]),
            modules={**lc.modules(), **modules(("large_horizon","horizon_probe","tail_probe","tail_seeds",
                                                "scale_ranking","late_average","average_probe")),
                     "test_late_average":digest(EXP/"tests/test_late_average.py")},
            outputs={p.name:digest(p) for p in d.iterdir()}))
        check(not out.exists(), "new output")
        d.rename(out)
    print(out, digest(out/"summary.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-configs", action="store_true")
    action.add_argument("--out", type=Path)
    cli.add_argument("--recheck", type=Path)
    cli.add_argument("--recheck-sha")
    args = cli.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "" and (fc.DRAWS,fc.SEED) == (2000,20261228),
          "DScale5e CPU and draws")
    start = stamp()
    disk()
    config = EXP/SPEC
    if args.write_configs:
        check(args.recheck is None and args.recheck_sha is None and not config.exists(), "new config only")
        spec, _ = ap.grid()
        for job in spec["jobs"]:
            expect(ap.lp.parent_snapshot({**ap.HOST, **job}), model=job["average_sources"][-1]["model"])
        new(config, spec)
        print(config, digest(config))
    else:
        out = args.out
        check(out.parent == ROOT/"scores" and out.name.startswith("dscale5e-") and out.resolve() == out
              and not out.exists(), "fresh DScale5e score directory")
        spec, points = ap.grid()
        check(args.recheck is not None and args.recheck_sha and identical(read(config),spec),
              "DScale5 recheck, SHA and unchanged DScale5e config required")
        score(out, args.recheck, args.recheck_sha, spec, points, start)


if __name__ == "__main__":
    main()
