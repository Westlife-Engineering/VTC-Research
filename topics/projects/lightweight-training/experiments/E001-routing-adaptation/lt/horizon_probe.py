"""DScale5c. Release exactly two replay checkpoints at the shared horizon."""
import math
from pathlib import Path

from . import data, fit_probe as fp, large_choice as lc, large_probe as lp, tail_seeds as ts
from .exposure_audit import expect, read
from .large_choice import ARMS, NETS, STEPS
from .locks import ROOT, digest
from .records import EXP
from .schedule_train import identical
from .score_io import check
from .tail_probe import HOST, PANEL, modules

VERSION = "horizon-recheck-v1"
SPEC = "configs/horizon-recheck.json"
PLAN = "5c5515d32cd3cf26dd0f54d06270766a667b231c493e1cfa1eb6d65f37ce5b11"
SELECT = ROOT/"scores/dscale5-select-20261228T104352Z-gpu41-914041a4-a68f-4a46-9d1d-f48107df2f8e"
SELECT_SHA = "f76b6b89df7a2fc49040f759c937bf3603c8ce4c6644c7b897a446132c3993df"
SCALE = ROOT/"scores/dscale3-select-20261228T083421Z-gpu41-d9a4e6ae-99ad-4583-be10-d8eb74d4111c"
SCALE_SHA = "a9c8b65bbb091bd8aa055b7c48bcd6a62145b0ee81ed930e149911943b129830"
STEP = 960
CELLS = [(a,"replay",STEP) for a in NETS]
REUSED = [(a,m,STEP) for a in NETS for m in ("camera","newnormal")]


def horizon(grid):
    """Six equally weighted terms per time, counting each actual parent once per network."""
    values = {}
    for r in grid:
        a,m,t = r["arch"],r["mode"],r["step"]
        key = a,m,t
        check(key not in values and type(t) is int and math.isfinite(r["ce"]) and r["ce"] >= 0,
              "duplicate or invalid selection cell")
        values[key] = r["ce"]
    check(values.keys() == {(a,m,t) for a in NETS for m in ARMS for t in STEPS}, "selection grid")
    curve = []
    for t in STEPS:
        if t == STEPS[0]:
            check(all(len({values[a,m,t] for m in ARMS}) == 1 for a in NETS), "shared 672 parent")
        means = {a:math.fsum(values[a,m,t] for m in ARMS)/len(ARMS) for a in NETS}
        curve.append(dict(step=t, physical=2 if t == STEPS[0] else 6, **means,
                          ce=math.fsum(values[a,m,t] for a in NETS for m in ARMS)/6))
    best = {k:min(curve,key=lambda r:(r[k],r["step"]))["step"] for k in (*NETS,"ce")}
    return curve,best


def plan(stage,arch,arm,step):
    check(stage == "recheck" and type(step) is int and (arch,arm,step) in CELLS, "DScale5c fixed replay")
    job = lp.plan(stage,arch,arm,step)
    del job["large_probe"]
    return dict(job,label=f"DScale5c-recheck-replay-{arch}-{STEP}",horizon_probe=True)


def release(choice,branches,common):
    curve,best = horizon(choice["grid"])
    check(set(best.values()) == {STEP}, "shared horizon changed")
    old = {tuple(k) for k in choice["required"] if k[2] == STEP}
    chosen = {(r["arch"],r["mode"],r["step"]) for r in choice["decisions"] if r["step"] == STEP}
    check(old == chosen == set(REUSED), "wrong DScale5 overlap")
    points = {}
    for a,m,t,h in choice["candidate_weights"]:
        owner = f"DScale3-new-{a}" if m == lc.BASE else f"DScale5-{m}-{a}"
        evidence = branches[owner]["evidence"]
        point = evidence["checkpoints"][str(t)]
        check(point["candidate"] is True and point["file"] == h, "candidate drift")
        points[a,m,t] = point
        if t == STEP:
            parent = branches[f"DScale3-new-{a}"]["evidence"]["checkpoints"]["672"]
            expect(evidence["prefix"],parent=parent["run"],checkpoint=parent["file"],weights=parent["model"],step=672)
            expect(evidence["prefixes"][str(t)],events=7680,questions=23040,ref_tokens=368640,
                   query_tokens=1474560,objects=5952 if m == "newnormal" else 5376,
                   images=5376 if m == "replay" else 7680)
    check(points.keys() == set(lc.candidates()) and
          all(len({points[k][field] for k in CELLS+REUSED}) == 6 for field in ("model","file","run")),
          "missing or duplicate endpoint")
    jobs = []
    for k in CELLS:
        point = points[k]
        init = ts.run_dir(point["run"])/f"step-{STEP:05d}.pt"
        jobs.append(dict(plan("recheck",*k),parents=[init.parent.name],init=str(init),
                         init_sha256=point["file"],horizon_weights=point["model"]))
    return dict(batch="DScale5c.recheck",common=common,jobs=jobs),points,curve


def grid():
    frozen = ROOT/"scores/dscale5c-prereg/LARGE-HORIZON.md"
    check(frozen.resolve() == frozen and digest(frozen) == PLAN and
          (EXP/"records/LARGE-HORIZON.md").read_bytes().startswith(frozen.read_bytes()), "DScale5c plan")
    check(digest(SELECT/"summary.json") == SELECT_SHA and digest(SCALE/"summary.json") == SCALE_SHA,
          "DScale5 or DScale3 selection")
    check(digest(ROOT/"provenance/model.json") == ts.ft.HOST and
          digest(ROOT/"provenance/pip.freeze") == ts.ft.ENV, "DScale5c host")
    choice = lc.audit_receipt(SELECT/lc.RECEIPT,SCALE/lc.sc.RECEIPT)
    common = dict(horizon_plan=PLAN,large_selection=str(SELECT),large_selection_sha256=SELECT_SHA,
                  scale_selection=str(SCALE),scale_selection_sha256=SCALE_SHA,
                  large_choice_sha256=digest(SELECT/lc.RECEIPT),scale_choice_sha256=choice["scale_choices"])
    return release(choice,read(SELECT/"branches.json"),common)


def validate(c,spec):
    jobs = {j["label"]:j for j in spec["jobs"]}
    check(c["label"] in jobs, "unreleased DScale5c endpoint")
    expected = {**HOST,**spec["common"],**jobs[c["label"]]}
    check(c.keys() == expected.keys() | ts.META and identical({k:c[k] for k in expected},expected)
          and type(c["soft_limit"]) in (int,float) and 0 < c["soft_limit"] <= 1580,
          "DScale5c protocol or checkpoint")


def precheck(c):
    check(__debug__ and c.get("horizon_probe") is True and c.get("action") == "eval", "DScale5c eval")
    spec,_,_ = grid()
    validate(c,spec)
    src = Path(c["source_dir"])
    check(identical(read(src/SPEC),spec) and identical(read(EXP/SPEC),spec), "DScale5c grid drift")
    code = {**lc.modules(),**modules(("horizon_probe","tail_probe","tail_seeds"))}
    ts.source(c,{SPEC:digest(EXP/SPEC),**{f"lt/{k}.py":v for k,v in code.items()}})
    expect(lp.parent_snapshot(c),model=c["horizon_weights"])


def check_lock(c,rows):
    # Same balance, role, support, and order checks as DScale5, with a separate admission list.
    probe = ts.private(lp)
    probe.precheck = precheck
    tags = probe.check_lock(c,rows)
    path, = c["manifests"]
    check(digest(path) == fp.LOCK[PANEL] and len({r["category"] for r in rows}) == 24, "DScale5c panel")
    raw = data.load_rows(path)
    if not identical(rows,raw):
        # The CPU scorer materializes only support slot zero.
        for row in raw:
            for k in ("supports","support_view_ids","support_group_ids"):
                row[k] = row[k][:1]
        check(identical(rows,raw), "DScale5c rows")
    return tags


def evaluate(host,rows,c,out,start):
    probe = ts.private(lp)
    probe.check_lock = check_lock
    probe.VERSION = VERSION
    result = probe.evaluate(host,rows,c,out,start)
    check(result["weights"] == c["horizon_weights"], "DScale5c loaded weights")
    return result
