"""DScale10. Release only the fixed step-672 endpoints to the A6 B3 recheck."""
from pathlib import Path

from . import data, fit_probe as fp, scale_probe as sp, scale_ranking as sr, tail_seeds as ts
from . import tilt_train as tt
from .exposure_audit import expect, read
from .locks import ROOT, digest
from .records import EXP
from .schedule_train import identical
from .score_io import check
from .tail_probe import HOST, PANEL, modules

VERSION = "tilt-recheck-v1"
PLAN = "db24062fe248cfc8e063d300a05d89dfbb39d759fc36b50900872bca5c2ec8c9"
SPEC = "configs/tilt-recheck.json"
TRAINING = ROOT/"scores/dscale10-training"
MODES = ("soften", "sharpen")
STEP = 672
CELLS = [(a,m,STEP) for a in sp.NETS for m in MODES]


def plan(stage, arch, mode, step):
    check(stage == "recheck" and type(step) is int and (arch,mode,step) in CELLS,
          "DScale10 fixed endpoint")
    return dict(action="eval", label=f"DScale10-recheck-{mode}-{arch}-{step}", arch=arch,
                adapter=f"dscale10_{mode}_{arch}_{step}", tilt_probe=True, tilt_mode=mode,
                fit_step=step, fit_stage=stage, fit_owner=f"DScale10-{mode}-{arch}",
                panels=[PANEL], fields=list(fp.SINGLES), k=64, deterministic=True,
                require_cache=True, routes=list(fp.ROUTES), micro_eval=3, seed=42)


def release(reports, common):
    jobs = []
    for a,m,t in CELLS:
        job = plan("recheck",a,m,t)
        report = reports[job["fit_owner"]]
        expect(report, label=job["fit_owner"], arch=a, mode=m)
        saved = report["saved"]
        init = ts.run_dir(saved["run"])/f"step-{t:05d}.pt"
        jobs.append(dict(job, parents=[init.parent.name], init=str(init), init_sha256=saved["file"],
                         tilt_weights=saved["model"]))
    check(set(reports) == {j["fit_owner"] for j in jobs} and
          all(len({j[k] for j in jobs}) == 4 for k in ("init","init_sha256","tilt_weights")),
          "DScale10 duplicate or extra training endpoint")
    return dict(batch="DScale10.recheck", common=common, jobs=jobs)


def grid():
    for base in (EXP/"records", ROOT/"scores/dscale10-prereg"):
        file = base/"TILT-EVAL.md"
        check(file.resolve() == file and digest(file) == PLAN, "DScale10 preregistration")
    check(digest(ROOT/"provenance/model.json") == ts.ft.HOST and
          digest(ROOT/"provenance/pip.freeze") == ts.ft.ENV, "DScale10 host")
    check(digest(sr.RECHECK/"summary.json") == sr.SHA and
          digest(sr.CHOICE) == read(sr.RECHECK/"summary.json")["choice"], "DScale3 receipt")
    reports = tt.accepted(path=TRAINING)
    common = dict(tilt_plan=PLAN, tilt_training=str(TRAINING),
                  tilt_training_sha256=digest(TRAINING/"summary.json"),
                  scale_recheck_sha256=sr.SHA, scale_choice_sha256=digest(sr.CHOICE))
    return release(reports,common), reports


def validate(c, spec):
    job, = (j for j in spec["jobs"] if j["label"] == c["label"])
    expected = {**HOST, **spec["common"], **job}
    check(c.keys() == expected.keys() | ts.META and identical({k:c[k] for k in expected}, expected)
          and type(c["soft_limit"]) in (int,float) and 0 < c["soft_limit"] <= 1580,
          "DScale10 protocol or checkpoint")


def precheck(c):
    check(__debug__ and c.get("tilt_probe") is True and c.get("action") == "eval", "DScale10 eval")
    spec,_ = grid()
    validate(c,spec)
    src = Path(c["source_dir"])
    check(identical(read(src/SPEC),spec) and identical(read(EXP/SPEC),spec), "DScale10 snapshot grid")
    tt.source(c,True)
    code = modules(("tilt_probe","scale_probe","fit_probe","tail_probe","rate_probe"))
    hashes = read(src/"sha256.json")
    for path,h in {SPEC:digest(EXP/SPEC), **{f"lt/{k}.py":h for k,h in code.items()}}.items():
        check(digest(src/path) == hashes[path] == h, "DScale10 source "+path)


def check_lock(c, rows):
    # The worker receives all stored supports. The CPU parser keeps only slot zero.
    probe = ts.private(sp)
    probe.precheck = precheck
    tags = probe.check_lock(c,rows)
    path, = c["manifests"]
    check(digest(path) == fp.LOCK[PANEL] and len({r["category"] for r in rows}) == 24,
          "DScale10 recheck panel")
    raw = data.load_rows(path)
    if not identical(rows,raw):
        for row in raw:
            for key in ("support_view_ids","support_group_ids","supports"):
                row[key] = row[key][:1]
        check(identical(rows,raw), "DScale10 recheck rows")
    return tags


def worker():
    # Keep DScale3's computation intact and isolate admission from other studies.
    probe = ts.private(sp)
    probe.check_lock = check_lock
    probe.VERSION = VERSION
    return probe


def evaluate(host, rows, c, out, start):
    result = worker().evaluate(host,rows,c,out,start)
    check(result["weights"] == c["tilt_weights"], "DScale10 loaded weights")
    return result
