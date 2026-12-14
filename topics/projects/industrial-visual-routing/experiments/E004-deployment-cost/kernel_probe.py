"""Launch a new PID after the last independent timing suite. Never feed results into latency tables."""

from __future__ import annotations
from pathlib import Path
import os, sys, argparse, shutil, shlex, csv
from shared.evidence import verify_config, idrun, tasks, raw_rows, R, load, digest, atomic, IND, spec
from shared.driver import iso, inventory, newrun, dispatch, output, DEADLINE
from shared.holdout import check_seal
from sdpa import apply_backend, ADD, design
from load_control import review, LENGTHS, RULE


def fixed_cases(bench, files):
    info = load(bench / "complete.json")
    assert info["config"] == digest(bench / "config.json")
    decision = bench / "outputs/decisions.csv"
    assert digest(decision) == info["outputs"]["outputs/decisions.csv"]["sha"]
    files[str(decision.relative_to(R))] = digest(decision)
    with decision.open() as f:
        active = [
            d
            for d in csv.DictReader(f)
            if d["arm"] == "C" and d["fixed"] == "16" and d["included"] == "1"
        ]
    assert len(active) == 2 and {t["task"] for t in active} == {"reading", "defect"}
    cases = []
    for d in sorted(active, key=lambda x: x["task"]):
        assert d["status"] == "clean"
        run = R / d["run"]
        p = next(p for j, p in tasks(run) if j["name"] == d["job"])
        files[str(p.relative_to(R))] = digest(p)
        rows = [r for r in raw_rows(p) if not r["warm"] and r["fixed"] == 16]
        assert len(rows) == 400
        for l in ("D", "C"):
            visits = [r for r in rows if r["arm"] == l]
            ref = visits[0]
            assert len(visits) == 200 and all(
                ref["id"] == r["id"] and r["generated_ids"] == ref["generated_ids"] for r in visits
            )
            cases.append(
                dict(
                    task=d["task"],
                    id=ref["id"],
                    arm=l,
                    sha=ref["sha"],
                    source=ref["source"],
                    prefix=ref["generated_ids"][:4],
                )
            )
    return cases


def configure(args):
    check_seal()
    assert load(ADD)["protocol"] == design()
    bs = ["bench3", "bench7", "split3", "split7"]
    parents = [idrun(k) for k in bs + ["sd" + z for z in bs]]
    for d in parents:
        p = d / "outputs/summary.json"
        assert digest(p) == load(d / "complete.json")["outputs"]["outputs/summary.json"]["sha"]
        assert not load(p)["pending"]
    primary = idrun(("sd" if args.backend == "sdpa" else "") + "bench" + args.scale[0])
    previous = R / load(primary / "config.json")["parents"][1]
    proto = verify_config(previous)
    assert proto["backend"] == args.backend and proto["scale"] == args.scale
    files = {"inputs/backend-protocol.json": digest(ADD)}
    cases = fixed_cases(primary, files)
    controls = [idrun(t) for t in args.after]
    assert len(controls) == len(set(controls)) >= 2
    for control in controls:
        resolved = verify_config(control)
        assert resolved["kind"] == "host_control"
        for path in [control / "config.json", control / "complete.json", control / "attempt-01/4.json"]:
            files[str(path.relative_to(R))] = digest(path)
    assert {load(r / "config.json")["backend"] for r in controls} == {"sdpa", "eager"}
    listed = {p.parent for p in R.glob("20*/config.json") if load(p).get("kind") == "host_control"}
    assert listed == set(controls)
    files[str(RULE.relative_to(R))] = digest(RULE)
    for b in ("eager", "sdpa"):
        subset = [c for c in controls if load(c / "config.json")["backend"] == b]
        _, ok, _ = review(b, subset)
        assert set(ok) == set(LENGTHS)
    run = newrun(args.tag)
    home = run / "snapshot/bench"
    home.mkdir()
    for script in Path(os.environ["E4"]).glob("*.py"):
        shutil.copy2(script, home / script.name)
    kind = {}
    if args.backend == "sdpa":
        kind["engine_patch"] = apply_backend(run)
    cfg = dict(
        tag=args.tag,
        run_id=run.name,
        kind="profile",
        worker="bench.kernel_worker",
        backend=args.backend,
        command=shlex.join(sys.orig_argv),
        base=output("git", "rev-parse", "HEAD"),
        created=iso(),
        deadline=DEADLINE,
        parents=[p.name for p in parents + controls],
        host_runs=[p.name for p in controls],
        arms={l: spec(l).dump() for l in ("D", "C")},
        jobs=[dict(name="probe", cases=cases, labels=["D", "C"], predictions=len(cases))],
        scope="dispatch and trace topology only. Forced four IDs, warm control, no application timing",
        **{
            k: proto[k]
            for k in ("scale", "model", "model_dir", "interpreter", "seed", "dtype", "batch")
        },
        **kind,
        **inventory(run, IND),
    )
    cfg["files"].update(files)
    for key in ("shared/engine.py", "shared/routing.py", "bench/measure.py"):
        assert cfg["code"][key] == proto["code"][key]
    atomic(run / "config.json", cfg)
    return run


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("scale", choices=["3B", "7B"])
    cli.add_argument("backend", choices=["eager", "sdpa"])
    cli.add_argument("--after", nargs="+", required=True)
    p = cli.parse_args()
    run = configure(p)
    print(iso(), run, flush=True)
    dispatch(run, 1)
