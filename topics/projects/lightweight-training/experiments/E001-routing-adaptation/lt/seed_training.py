"""A9. Verify saved initialization, matched exposures and optimizer state, without predictions."""
import argparse
from functools import lru_cache
import importlib.util
import os
from pathlib import Path
import sys

import torch

from . import fit_training as ft, rate_training as rt
from .exposure_audit import read, expect
from .fit_choice import save
from .fit_probe import source
from .learn import model_hash
from .locks import ROOT, digest
from .records import RUNS, EXP, new
from .schedule_train import identical
from .score_io import check
from .tune_prefix import state_hash

NETS = ("m512", "t320", "m1536")
MODES = ("original", "repeat")
NEW = (17, 2026)
SEEDS = (42, *NEW)
STEPS = (96, 192, 288, 384)
LOCK = ROOT/"scores/a9-prereg"
PLAN = "c5364308af583e72eb3ffafbb202b68df1d669b882930c6d93a3087c354089fe"
CONFIGS = {"a9-train-17.json":"78a5fdcdf8b969f17a2620f42ac7a8743ab6bb32ccce72e68afb47b9fcc587f2",
           "a9-train-2026.json":"3dcbebe7bc449acd008254c3e7d93c7ce59f2d21c1062affcb91b8d1b92d6108"}


def owner(arch, mode, seed):
    check(arch in NETS and mode in MODES and type(seed) is int and seed in SEEDS, "training cell")
    return source(arch, mode, 384) if seed == 42 else f"A9-{mode}-{arch}-{seed}"


def roster():
    for name, h in {"SEED-REPLAY.md": PLAN, **CONFIGS}.items():
        path = LOCK/name
        check(path.resolve() == path and digest(path) == h, "A9 preregistration "+name)
    jobs, parents = {}, {}
    for seed in NEW:
        spec = read(LOCK/f"a9-train-{seed}.json")
        for row in spec["jobs"]:
            job = dict(spec["common"], **row)
            a = job["arch"]
            mode = "repeat" if job["epochs"] == 4 else "original"
            name = owner(a, mode, seed)
            expect(job, label=name, seed=seed, save_steps=list(STEPS), require_cache=True)
            rid, = job["parents"]
            check(parents.setdefault(owner(a, mode, 42), rid) == rid and name not in jobs,
                  "training roster")
            jobs[name] = job
    check(len(jobs) == 12 and len(parents) == 6, "training grid")
    return parents, jobs


def validate(c, job):
    """A9 differs from the A6 verifier's recipe only in seed and save grid."""
    expect(c, timeout_seconds=1740)
    check(0 < c["soft_limit"] <= 1580, "soft limit")
    parents = list(job["parents"])
    if "resume" in c:
        parents.append(Path(c["resume"]).parent.name)
    check(("resume" in c) == ("resume_sha256" in c) and
          identical({k:c.get(k) for k in job}, dict(job, parents=parents)), "A9 recipe")
    mode = "repeat" if job["epochs"] == 4 else "original"
    panel = job["panels"][0]
    expected = dict(model_revision=ft.REVISION, dataset_revision=ft.REAL, env_hash=ft.ENV,
                    precision="BF16 host / FP32 adapter", attention="sdpa", start=0, stop=None,
                    stride=1, side=448, taps=[16], slots=[0], ref_k=[16],
                    manifests={str(ROOT/"manifests"/(panel+".jsonl")):ft.LOCKS[panel]})
    extras = {"commit","source_dir","source_hash","timeout_seconds","soft_limit"}
    if "resume" in c:
        extras |= {"resume","resume_sha256"}
    check(set(c) == expected.keys() | job.keys() | extras and
          identical({k:c[k] for k in expected}, expected), "unexpected training options")
    check(owner(c["arch"], mode, c["seed"]) == c["label"], "wrong owner")
    return panel, [0, *STEPS]


@lru_cache(None)
def verifier():
    # As in rate_training, isolate the study-specific config gate from other studies.
    check(digest(ft.__file__) == rt.AUDIT_SHA, "A6 verifier changed")
    spec = importlib.util.spec_from_file_location("lt._seed_audit", ft.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    jobs = roster()[1]

    def config(c, label, arch, mode):
        check(label == owner(arch, mode, c["seed"]) == c["label"], "audit cell")
        return validate(c, jobs[label])
    module.config = config
    return module


@lru_cache(None)
def initial(arch, seed):
    # The worker reseeds just before constructing the adapter on CPU.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return model_hash(ft.Adapter(arch))


def coverage(rows):
    refs = {r["support_view_ids"][0] for r in rows}
    groups = {r["support_group_ids"][0] for r in rows}
    check(len(refs) == 120 and len(groups) == 24 and
          not groups.intersection(r["group_id"] for r in rows), "reference coverage")
    return dict(ref_views=len(refs), ref_objects=len(groups),
                query_views=len({r["view_id"] for r in rows}),
                query_groups=len({r["group_id"] for r in rows}))


def inspect(name, rid, panels, job):
    d = RUNS/rid
    seed = 42 if job is None else job["seed"]
    if job is None:
        arch, mode = ft.cases(False)[name]
        audit = ft
    else:
        arch, mode = job["arch"], name.split("-")[1]
        audit = verifier()
        for part in ft.chain(d):
            c = read(part/"config.json")
            validate(c, job)
            src = Path(c["source_dir"])
            key = f"configs/a9-train-{seed}.json"
            check(digest(src/key) == read(src/"sha256.json")[key] == CONFIGS[Path(key).name],
                  "A9 training source")
            rt.check_training_code(src)
    r, steps, segments = audit.inspect_run(d, name, arch, mode, panels)
    cold = name == "A2-original"
    cost = rt.costs(name, r, steps, not cold)
    if cold:
        expect(cost, cache_hits=4770, cache_writes=1098)
    check(r["saved"][0]["weights"] == initial(arch, seed), "initialization replay "+name)
    counts = coverage(panels[r["panel"]])
    check(counts["query_groups"] == counts["query_views"] == r["unique"], "training views")
    updates = state_hash([{k:s[k] for k in ft.METRICS} for s in steps])
    r.update(seed=seed, updates=updates, cost=dict(cost, mode=mode, seed=seed, cold=int(cold),
             presentations=r["presentations"], labels=r["labels"], unique_labels=r["unique_labels"],
             inputs=r["inputs"], updates=updates, **counts))
    for s in steps:
        s.update(seed=seed, mode=mode, arch=arch)
    for s in segments:
        s.update(seed=seed, unique_questions=3*s["unique_to_date"],
                 total_presentations=8*s["end"], total_questions=24*s["end"])
    return r, steps, [s for s in segments if s["presentations"] == 768]


def compare(reports, seeds=SEEDS):
    historical = {k:v for k,v in reports.items() if v["seed"] == 42}
    ft.compare(historical)  # covers A1, and only the actual common saves of A2 and A6
    for a in NETS:
        for seed in seeds:
            orig, repeat = (reports[owner(a,m,seed)] for m in MODES)
            for k in ("first_ce", "prefix_inputs", "prefix_ce", "prefix_updates"):
                check(orig[k] == repeat[k], f"{a}/{seed} prefix {k}")
            for t in (0, 96):
                for key in ("weights", "opt", "scheduler"):
                    check(orig["saved"][t][key] == repeat["saved"][t][key], f"{a}/{seed}/{t} {key}")
            check(orig["updates"] != repeat["updates"], "identical divergent updates")
        for m in MODES:
            group = [reports[owner(a,m,s)] for s in seeds]
            for k in ("inputs", "first_ce", "label_counts", "stream", "prefix_inputs"):
                check(len({r[k] for r in group}) == 1, "cross-seed "+k)
            for k in ("updates", "prefix_updates"):
                check(len({r[k] for r in group}) == len(seeds), "duplicate "+k)
            for t in (0,*STEPS):
                check(len({r["saved"][t]["weights"] for r in group}) == len(seeds),
                      "duplicate seed weights")


def modules():
    return {k:digest(Path(__file__).with_name(k+".py")) for k in
            ("seed_training","rate_training","fit_training","host","learn","tune_prefix","schedule_train")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--preflight", action="store_true")
    g.add_argument("--runs", nargs=12)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    check(out.parent == ROOT/"scores" and out.resolve() == out and not out.exists(), "fresh scores path")
    check(digest(ROOT/"provenance/model.json") == ft.HOST and
          digest(ROOT/"provenance/pip.freeze") == ft.ENV, "model and environment")
    parents, jobs = roster()
    for name,rid in list(parents.items()):
        arch = ft.cases(False)[name][0]
        first = read(RUNS/rid/"config.json")["parents"][0]
        check(parents.setdefault("A1-"+arch, first) == first, "shared A1")
    if not args.preflight:
        ids = args.runs or [d.name for d in ft.registered(jobs)]
        parents.update(rt.assigned(ids, jobs))
    reports, steps, segments = {}, [], []
    panels = ft.training()
    for name, rid in parents.items():
        print("verifying", name, rid, flush=True)
        reports[name], by_step, by_segment = inspect(name, rid, panels, jobs.get(name))
        steps.extend(by_step)
        segments.extend(by_segment)
    compare(reports, (42,) if args.preflight else SEEDS)
    costs = [r["cost"] for r in reports.values()]
    hours = {k:sum(c["gpu_hours"] for c in costs if c["label"].startswith(v))
             for k,v in (("shared","A1-"),("historic",("A2-","A6-")),("new","A9-"))}
    out.mkdir()
    for key, rows in (("steps",steps),("segments",segments),("costs",costs)):
        save(out,key,rows)
    new(out/"summary.json", dict(preflight=args.preflight, argv=sys.argv, modules=modules(),
        preregistration=PLAN, configs=CONFIGS, runs=reports, gpu_hours=hours, model=ft.HOST,
        env=ft.ENV, manifests={n:ft.LOCKS[n] for n in panels},
        outputs={p.name:digest(p) for p in out.iterdir()}))
    print(out,digest(out/"summary.json"))


if __name__ == "__main__":
    main()
