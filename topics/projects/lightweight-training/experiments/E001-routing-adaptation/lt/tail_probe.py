"""A14. Admit just the four fixed step-384 suffixes to A6's B3 recheck."""
from pathlib import Path
import re

from . import data, fit_probe as fp, fit_read as fr, rate_probe as rp
from . import seed_probe as sp, seed_training as st, tail_seeds as ts
from .exposure_audit import expect, read
from .locks import ROOT, digest
from .records import EXP, REGISTER
from .schedule_train import identical
from .score_io import check

VERSION = "tail-recheck-v1"
SPEC = "configs/a14-recheck.json"
PLAN = "844e2169f058897318843b501cc6cf0962bd87d1e88bb09bf110e2b4fc67ae07"
PANEL = fp.HOLD["recheck"]
HOST = dict(ts.HOST, manifests=rp.expected("recheck"))
CELLS = [(a,s) for s in (17,2026) for a in ("m512","t320")]
A8_MODULES = ("fit_probe","fit_read","fit_choice","rate_probe","rate_grid","schedule_choice")


def plan(stage, arch, mode, step, seed):
    check(stage == "recheck" and mode == "tail_cosine" and type(step) is type(seed) is int
          and step == 384 and (arch,seed) in CELLS, "A14 fixed endpoint")
    return dict(action="eval", label=f"A14-recheck-{arch}-{seed}", arch=arch, seed=seed,
                adapter=f"a14_tail_{arch}_{seed}", tail_probe=True, fit_step=step,
                fit_stage=stage, fit_owner=f"A14-tail-{arch}-{seed}", panels=[PANEL],
                fields=list(fp.SINGLES), k=64, deterministic=True, require_cache=True,
                routes=list(fp.ROUTES), micro_eval=3)


def modules(names):
    return {k:digest(Path(__file__).with_name(k+".py")) for k in names}


def summary(path, files):
    file = path/"summary.json"
    check(path.parent == ROOT/"scores" and file.resolve() == file, "receipt location")
    report = read(file)
    outputs = report["outputs"]
    check(set(outputs) == set(files) and all((path/f).resolve() == path/f and digest(path/f) == h
          for f,h in outputs.items()), "receipt outputs "+path.name)
    return report


def a8_acceptance(path):
    r = summary(path, ("metrics.csv","sources.csv","comparisons.csv"))
    expect(r, stage="recheck", version=rp.VERSION, modules=modules(A8_MODULES),
           draws=2000, seed=20261228)
    check(all(re.fullmatch("[0-9a-f]{64}",r[key]) for key in ("choice","a6")), "A8 release")
    return r


def training(path):
    r = summary(path, ("steps.csv","costs.csv"))
    expect(r, config=digest(EXP/ts.SPEC), a8={a:list(v) for a,v in ts.A8.items()},
           script=digest(ts.__file__), model=ts.ft.HOST, env=ts.ft.ENV, manifest=ts.ft.LOCKS[ts.PANEL],
           modules={**st.modules(),"supervision_ledger":digest(ts.sl.__file__)})
    parent = Path(r["a9"])
    controls = ts.load_a9(parent)
    recipes = ts.grid(parent,controls)
    check(digest(parent/"summary.json") == r["a9_sha256"] and identical(read(EXP/ts.SPEC),recipes),
          "A9 training or fork changed")
    jobs = ts.recipes(recipes)
    check(set(r["reports"]) == set(jobs) == {f"A14-tail-{a}-{s}" for a,s in CELLS}, "A14 coverage")
    for name,report in r["reports"].items():
        a,s = jobs[name]["arch"],jobs[name]["seed"]
        expect(report,label=name,arch=a,seed=s,candidate_step=384)
        expect(report["suffix"], events=768,objects=768,questions=2304,qids=2304,
               query_tokens=147456,ref_tokens=36864)
        expect(report["full_exposure"], events=3072,objects=3072,questions=9216,qids=9216)
        owner = st.owner(a,"original",s)
        saved = controls[owner]["saved"]
        ref = saved["384"]
        expect(report, prefix=saved["288"], control=dict(label=owner,run=ref["run"],
                                                       file=ref["file"],model=ref["weights"]))
        for part in report["runs"]:
            d = ts.run_dir(part["run"])
            expect(part, register=digest(REGISTER/(d.name+".json")), evidence=digest(d/"evidence.json"))
        final = report["saved"]["384"]
        expect(final, label=name,run=report["runs"][-1]["run"])
        d = ts.run_dir(final["run"])
        config,evidence = fr.receipt(d,"train")
        ts.exact(config,jobs[name])
        expect(read(d/"result.json"),step=384,total_steps=384,model_hash=final["model"])
        pt = d/"step-00384.pt"
        check(pt.resolve()==pt and final["file"]==evidence[pt.name]["sha256"]==digest(pt)
              and final["model"]!=ref["weights"], "A14 checkpoint")
    return r


def grid(path, a8):
    for base in (EXP/"records", ROOT/"scores/a14-prereg"):
        file = base/"TAIL-SEEDS-EVAL.md"
        check(file.resolve()==file and digest(file)==PLAN, "A14 preregistration")
    check(digest(ROOT/"provenance/model.json")==ts.ft.HOST and
          digest(ROOT/"provenance/pip.freeze")==ts.ft.ENV, "A14 host")
    a8_acceptance(a8)
    r = training(path)
    common = dict(tail_training=str(path),tail_training_sha256=digest(path/"summary.json"),
                  a8_recheck=str(a8),a8_recheck_sha256=digest(a8/"summary.json"),tail_plan=PLAN)
    jobs = []
    for a,s in CELLS:
        p = plan("recheck",a,"tail_cosine",384,s)
        point = r["reports"][p["fit_owner"]]["saved"]["384"]
        init = ts.run_dir(point["run"])/"step-00384.pt"
        jobs.append(dict(p, parents=[init.parent.name],init=str(init),init_sha256=point["file"],
                         tail_weights=point["model"]))
    for key in ("init","init_sha256","tail_weights"):
        check(len({j[key] for j in jobs})==4, "duplicate A14 endpoint")
    return dict(batch="A14.recheck",common=common,jobs=jobs),r


def validate(c,spec):
    jobs = {j["label"]:j for j in spec["jobs"]}
    check(c["label"] in jobs, "unreleased A14 label")
    expected = {**HOST,**spec["common"],**jobs[c["label"]]}
    check(set(c)==expected.keys()|ts.META and identical({k:c[k] for k in expected},expected)
          and type(c["soft_limit"]) in (int,float) and 0<c["soft_limit"]<=1580,
          "A14 protocol or checkpoint")


def precheck(c):
    check(__debug__ and c.get("tail_probe") is True and c.get("action")=="eval", "A14 eval")
    spec,_ = grid(Path(c["tail_training"]),Path(c["a8_recheck"]))
    validate(c,spec)
    src = Path(c["source_dir"])
    check(identical(read(src/SPEC),spec), "A14 snapshot grid")
    ts.source(c,{SPEC:digest(EXP/SPEC),ts.SPEC:digest(EXP/ts.SPEC),
                 **{f"lt/{k}.py":h for k,h in modules(("tail_probe","tail_seeds","seed_probe",
                                                      "fit_probe","rate_probe")).items()}})


def check_lock(c,rows):
    # Keep the A9 role, balance and support isolation checks.
    probe = ts.private(sp)
    probe.precheck = precheck
    tags = probe.check_lock(c,rows)
    path, = c["manifests"]
    check(digest(path)==fp.LOCK[PANEL] and len({r["category"] for r in rows})==24, "A14 recheck panel")
    raw = data.load_rows(path)
    # The CPU reader materializes exactly one support, the worker loads every stored slot.
    if not identical(rows,raw):
        for row in raw:
            for key in ("support_view_ids","support_group_ids","supports"):
                row[key] = row[key][:1]
        check(identical(rows,raw), "A14 recheck rows")
    return tags


def evaluate(host, rows, c, out, start):
    # Bind the narrower gate and receipt to a private copy. No global worker patch.
    probe = ts.private(sp)
    probe.check_lock = check_lock
    probe.VERSION = VERSION
    result = probe.evaluate(host,rows,c,out,start)
    check(result["weights"]==c["tail_weights"], "wrong A14 weights loaded")
    return result
