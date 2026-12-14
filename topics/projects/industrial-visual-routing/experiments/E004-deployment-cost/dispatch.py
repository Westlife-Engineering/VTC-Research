"""Freeze paired timings and run on idle UUIDs. Quality workers must finish first."""

from shared.driver import *
from pathlib import Path
from collections import Counter
import itertools, shutil


def paired(j, candidate, part, suite, table):
    base = table["real"][part]
    labels = ["D", candidate]
    protocols = []
    if suite == "main":
        for n in (0, 1, 16, 64):
            for phase in range(2):
                protocols.append(dict(fixed=n, phase=phase, warm=10 if n == 0 else 20, count=100))
    else:
        protocols.append(dict(fixed=0, phase=0, warm=10, count=100))
    return dict(
        name=f"{j:03}-{part}-{candidate}",
        labels=labels,
        task=part,
        protocols=protocols,
        predictions=2 * sum(p["warm"] + p["count"] for p in protocols),
        cohort="real",
    )


def configure_timing(tag, scale, suite, parents, candidates):
    p = R / "inputs/timing.json"
    table = load(p)
    if suite != "iso":
        from shared.holdout import check_seal, LOCK

        fixed = check_seal()
        assert digest(p) == fixed["inputs"]["inputs/timing.json"]
        allowed = TIME3 if scale == "3B" else TIME7 + fixed["protocol"]["iso"]["timing"]
        assert set(candidates) <= set(allowed)
        print("verified frozen timing inputs", digest(LOCK), candidates, flush=True)
    ts = []
    if suite == "iso":
        assert scale == "7B"
        labels = [zlabel(x) for x in SIZES] + ["V", "Q", "C"]
        # Eight disjoint blocks, 6+6 matched dev IDs per block.
        for g in range(8):
            ts.append(
                dict(
                    name=f"iso-{g}",
                    labels=labels,
                    group=g,
                    predictions=(10 + 24) * len(labels),
                    cohort="iso",
                )
            )
    else:
        for part in ("reading", "defect"):
            for label in candidates:
                ts.append(paired(len(ts), label, part, suite, table))
    run = newrun(tag)
    folder = run / "snapshot/bench"
    folder.mkdir()
    for f in Path(os.environ["E4"]).glob("*.py"):
        shutil.copy2(f, folder / f.name)
    cfg = dict(
        kind="timing",
        suite=suite,
        scale=scale,
        model=REV[scale],
        model_dir=str(MODELS[scale]),
        interpreter=os.environ["PY"],
        backend="eager",
        dtype="bfloat16",
        batch=1,
        seed=42,
        jobs=ts,
        arms={l: spec(l).dump() for t in ts for l in t["labels"]},
        tag=tag,
        parents=[(R / (x + "-id")).read_text().strip() for x in parents],
        worker="bench.measure",
        run_id=run.name,
        created=iso(),
        deadline=DEADLINE,
        command=shlex.join(sys.orig_argv),
        base=output("git", "rev-parse", "HEAD"),
        **inventory(run, IND),
    )
    cfg["files"]["inputs/timing.json"] = digest(p)
    if suite != "iso":
        cfg["files"]["inputs/industrial-lock.json"] = digest(LOCK)
        cfg["files"]["inputs/TRODO.review.json"] = digest(R / "inputs/TRODO.review.json")
    atomic(run / "config.json", cfg)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("scale", choices=["7B", "3B"])
    parser.add_argument("suite", choices=["iso", "main", "segments"])
    parser.add_argument("--parents", nargs="+", required=True)
    parser.add_argument("--extras", nargs="*", default=[])
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--devices", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    candidates = list(dict.fromkeys((TIME7 if args.scale == "7B" else TIME3) + args.extras))
    candidates.remove("D")
    if args.only:
        assert set(args.only) <= set(candidates)
        candidates = args.only
    run = configure_timing(args.tag, args.scale, args.suite, args.parents, candidates)
    print(iso(), run, flush=True)
    dispatch(run, args.devices)
