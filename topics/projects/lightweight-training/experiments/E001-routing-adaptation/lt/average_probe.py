"""DScale5e. One Adapter per DScale5 trajectory, averaged before B3 evaluation."""
from functools import lru_cache
from pathlib import Path

import torch

from . import horizon_probe as hp, large_choice as lc, large_probe as lp, tail_seeds as ts
from .exposure_audit import expect, read
from .horizon_probe import SCALE, SCALE_SHA, SELECT, SELECT_SHA
from .host import Adapter
from .learn import model_hash
from .locks import ROOT, digest
from .records import EXP
from .schedule_train import identical
from .score_io import check
from .tail_probe import HOST, PANEL, modules

VERSION = "average-recheck-v1"
SPEC = "configs/average-recheck.json"
PLAN = "a47c3b6f8128ee07f62f425ff2eaf4d6a9e195db20893b52e3f97182947d5e71"
STEPS = (960, 1056, 1152)
END = STEPS[-1]
CELLS = [(a, m, END) for a in lc.NETS for m in lc.ARMS]


@torch.no_grad()
def average(states):
    check(len(states) == len(STEPS) and states[0] and
          all(list(s) == list(states[0]) for s in states), "average state keys")
    result = {}
    for key, ref in states[0].items():
        values = [s[key] for s in states]
        check(all(torch.is_tensor(v) and v.device.type == "cpu" and v.shape == ref.shape
                  and v.dtype == ref.dtype for v in values), "average shape or dtype "+key)
        if ref.is_floating_point():
            total = torch.zeros_like(ref, dtype=torch.float64)
            for v in values:
                total.add_(v)
            result[key] = total.div_(len(values)).to(ref.dtype)
            check(torch.isfinite(result[key]).all(), "nonfinite average "+key)
        else:
            check(all(identical(v, ref) for v in values), "nonfloating mismatch "+key)
            result[key] = ref.clone()
    return result


def derive(arch, run, stream, sources):
    """Load pinned training files on CPU. Only state_dict entries enter the mean."""
    check(tuple(t for t, _, _ in sources) == STEPS, "average steps")
    d = ts.run_dir(run)
    states = []
    with torch.random.fork_rng(devices=[]):
        model = Adapter(arch)
    expected = model.state_dict()
    for step, file_hash, weights in sources:
        path = d/f"step-{step:05d}.pt"
        check(path.resolve() == path and digest(path) == file_hash, "average checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=False)
        expect(state, arch=arch, step=step, stream=stream)
        params = state["weights"]
        check(list(params) == list(expected) and all(p.shape == expected[k].shape and
              p.dtype == expected[k].dtype for k, p in params.items()), "adapter schema")
        model.load_state_dict(params, strict=True)
        check(model_hash(model) == weights, "source model digest")
        states.append(params)
        del state
    model.load_state_dict(average(states), strict=True)
    return model.eval().requires_grad_(False), states


@lru_cache(maxsize=6)
def derived_hash(arch, run, stream, sources):
    # One CPU derivation per unique input tuple per process. Inference reloads its own files.
    model, _ = derive(arch, run, stream, sources)
    return model_hash(model)


def inputs(c):
    run, = c["parents"]
    return (c["arch"], run, c["average_stream"],
            tuple((r["step"], r["sha256"], r["model"]) for r in c["average_sources"]))


def plan(stage, arch, arm, step):
    check(stage == "recheck" and type(step) is int and (arch, arm, step) in CELLS, "DScale5e scope")
    job = lp.plan(stage, arch, arm, step)
    del job["large_probe"]
    return dict(job, label=f"DScale5e-recheck-{arm}-{arch}", average_probe=True,
                adapter=f"dscale5e_{arm}_{arch}_avg960_1056_1152")


def release(choice, branches, common):
    points = {}
    for a, m, t, file_hash in choice["candidate_weights"]:
        owner = f"DScale3-new-{a}" if m == lc.BASE else f"DScale5-{m}-{a}"
        point = branches[owner]["evidence"]["checkpoints"][str(t)]
        check(point["candidate"] is True and point["file"] == file_hash and (a,m,t) not in points,
              "candidate mismatch")
        points[a,m,t] = point
    check(points.keys() == set(lc.candidates()) and lc.STEPS[-3:] == STEPS, "DScale5 grid")
    jobs = []
    for a, m, end in CELLS:
        job = plan("recheck", a, m, end)
        branch = branches[job["fit_owner"]]
        expect(branch["summary"], label=job["fit_owner"], arch=a, panel=f"large_{m}_3840", full_steps=end)
        audit = branch["evidence"]
        parent = points[a, lc.BASE, 672]
        expect(audit["prefix"], parent=parent["run"], checkpoint=parent["file"], weights=parent["model"], step=672)
        last = points[a,m,end]
        run = last["run"]
        refs = []
        for t in STEPS:
            point = points[a,m,t]
            check(point["run"] == run and any(seg["run"] == run and seg["first"] <= t <= seg["last"]
                  for seg in audit["segments"]), "different training segment")
            expect(audit["prefixes"][str(t)], events=8*t, questions=24*t, ref_tokens=384*t,
                   query_tokens=1536*t, objects=5376+2*(t-672) if m == "newnormal" else 5376,
                   images=5376 if m == "replay" else 8*t)
            refs.append(dict(step=t, sha256=point["file"], model=point["model"]))
        # The dispatcher's init identifies the terminal source file, never the derived weights.
        init = ts.run_dir(run)/f"step-{end:05d}.pt"
        job.update(parents=[run], init=str(init), init_sha256=last["file"],
                   average_stream=audit["stream"], average_sources=refs)
        jobs.append(job)
    check(len({j["parents"][0] for j in jobs}) == 6 and
          all(len({r[f] for j in jobs for r in j["average_sources"]}) == 18 for f in ("sha256", "model")),
          "duplicate sources")
    for job in jobs:
        job["average_weights"] = derived_hash(*inputs(job))
    check(len({j["average_weights"] for j in jobs}) == 6, "duplicate averages")
    return dict(batch="DScale5e.recheck", reserve_gib=8, common=common, jobs=jobs), points


def grid():
    for directory in (ROOT/"scores/dscale5e-prereg", EXP/"records"):
        path = directory/"LATE-AVERAGE.md"
        check(path.resolve() == path and digest(path) == PLAN, "DScale5e preregistration")
    check(digest(SELECT/"summary.json") == SELECT_SHA and digest(SCALE/"summary.json") == SCALE_SHA,
          "DScale5 or DScale3 selection")
    check(digest(ROOT/"provenance/model.json") == ts.ft.HOST and
          digest(ROOT/"provenance/pip.freeze") == ts.ft.ENV, "DScale5e host")
    choice = lc.audit_receipt(SELECT/lc.RECEIPT, SCALE/lc.sc.RECEIPT)
    common = dict(average_plan=PLAN, large_selection=str(SELECT), large_selection_sha256=SELECT_SHA,
                  scale_selection=str(SCALE), scale_selection_sha256=SCALE_SHA,
                  large_choice_sha256=digest(SELECT/lc.RECEIPT), scale_choice_sha256=choice["scale_choices"])
    return release(choice, read(SELECT/"branches.json"), common)


def validate(c, spec):
    jobs = {j["label"]:j for j in spec["jobs"]}
    check(c["label"] in jobs, "unreleased DScale5e label")
    expected = {**HOST, **spec["common"], **jobs[c["label"]]}
    check(c.keys() == expected.keys() | ts.META and identical({k:c[k] for k in expected}, expected)
          and type(c["soft_limit"]) in (int,float) and 0 < c["soft_limit"] <= 1580, "DScale5e config")


def precheck(c):
    check(__debug__ and c.get("average_probe") is True and c.get("action") == "eval", "DScale5e eval")
    spec, _ = grid()
    validate(c, spec)
    src = Path(c["source_dir"])
    check(identical(read(src/SPEC), spec) and identical(read(EXP/SPEC), spec), "DScale5e grid drift")
    code = {**lc.modules(), **modules(("average_probe", "horizon_probe", "tail_probe", "tail_seeds"))}
    ts.source(c, {SPEC:digest(EXP/SPEC), **{f"lt/{k}.py":v for k,v in code.items()}})
    expect(lp.parent_snapshot(c), model=c["average_sources"][-1]["model"])


def check_lock(c, rows):
    # Preserve the DScale5c manifest, slot, panel balance and role checks.
    probe = ts.private(hp)
    probe.precheck = precheck
    return probe.check_lock(c, rows)


def frozen_init(c, host):
    model, _ = derive(*inputs(c))
    model.to(host.device)
    check(model_hash(model) == c["average_weights"], "wrong average on device")
    return model


def evaluate(host, rows, c, out, start):
    probe = ts.private(lp)
    probe.check_lock = check_lock
    probe.frozen_init = frozen_init
    probe.VERSION = VERSION
    result = probe.evaluate(host, rows, c, out, start)
    check(result["weights"] == c["average_weights"], "DScale5e loaded weights")
    return dict(result, average_sources=c["average_sources"])
