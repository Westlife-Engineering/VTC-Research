"""Single equal-time decision on paired dev medians, before industrial holdout."""

from shared.evidence import *
from shared.statistics_utils import *
import sys


def choose(values, target):
    err = {x: values[zlabel(x)] / values[target] - 1 for x in SIZES}
    closest = min(SIZES, key=lambda x: (abs(err[x]), x))
    if abs(err[closest]) <= 0.05:
        return [closest], err, "within-5%"
    adjacent = list(zip(SIZES, SIZES[1:]))
    brackets = [(a, b) for a, b in adjacent if err[a] * err[b] <= 0]
    sides = min(brackets or adjacent, key=lambda pair: sum(abs(err[x]) for x in pair))
    return list(sides), err, "bracket" if brackets else "outside"


def main():
    dest = Path(sys.argv[1])
    runs = parentruns()
    queue = sorted(r for r in runs if load(r / "config.json").get("suite") == "iso")
    run = queue[-1]
    cfg = verify_config(run)
    picked = {}
    log = []
    for r in queue:
        data = verify_config(r)
        assert all(
            data[k] == cfg[k]
            for k in ("scale", "arms", "model", "files", "jobs", "dtype", "batch", "backend")
        )
        for j, p in tasks(r):
            rows = list(raw_rows(p))
            bad = [
                i for i, v in enumerate(rows) if (v["before"]["reasons"] | v["after"]["reasons"]) & 232
            ]
            assert len(rows) == j["predictions"] and all(
                v["before"]["pids"] == v["after"]["pids"] == [v["pid"]] for v in rows
            )
            job = j["name"]
            use = not bad and job not in picked
            if use:
                picked[job] = (j, p, r.name)
            log.append(
                dict(
                    run=r.name,
                    job=job,
                    uuid=rows[0]["gpu"],
                    flagged=len(bad),
                    warm_flags=sum(rows[i]["warm"] for i in bad),
                    first_flag=bad[0] if bad else None,
                    accepted=int(use),
                )
            )
    write(dest / "isoblocks.csv", log)
    assert len(picked) == 8, (
        "need clean blocks",
        sorted(set(j["name"] for j in cfg["jobs"]) - set(picked)),
    )
    records = []
    order = {}
    for j, path, _ in picked.values():
        raw = list(raw_rows(path))
        assert len(raw) == j["predictions"]
        ids = defaultdict(list)
        for x in raw:
            assert x["before"]["pids"] == x["after"]["pids"] == [x["pid"]]
            assert not (x["before"]["reasons"] & 232 or x["after"]["reasons"] & 232), x["before"]
            if x["warm"]:
                continue
            k = (x["arm"], x["id"])
            assert order.setdefault(k, x["generated_ids"]) == x["generated_ids"]
            ids[x["phase"]].append(k)
            records.append(x)
        assert ids[0] == ids[1][::-1]
    assert len(records) == 1920 and len(order) == 960
    opts = ["V", "Q", "C"]
    intervals = []
    near = []
    extra = set()
    for task in ("all", "reading", "defect"):
        rows = [r for r in records if task == "all" or r["task"] == task]
        for group in ["all"] + sorted({r["job"] for r in rows}):
            sub = [r for r in rows if group == "all" or r["job"] == group]
            by = defaultdict(list)
            for r in sub:
                by[r["arm"]].append(r["ttft"])
            med = {a: float(np.median(v)) for a, v in by.items()}
            for arm, v in by.items():
                intervals.append(
                    dict(
                        task=task,
                        block=group,
                        arm=arm,
                        n=len(v),
                        median=med[arm],
                        p95=np.percentile(v, 95),
                        mean=np.mean(v),
                        devices=len({r["gpu"] for r in sub}),
                    )
                )
            for target in opts:
                sel, err, rule = choose(med, target)
                for side in sel:
                    if group == "all" and task == "all":
                        extra.add(zlabel(side))
                    near.append(
                        dict(
                            task=task,
                            block=group,
                            target=target,
                            side=side,
                            rule=rule,
                            target_ttft=med[target],
                            size_ttft=med[zlabel(side)],
                            relative_error=err[side],
                        )
                    )
    write(dest / "iso_summary.csv", intervals)
    write(dest / "selection.csv", near)
    extras = sorted(extra - {"D", "Z", "Z308"})
    quality = sorted(extra - {"D", "Z", "Z308"})
    timing = sorted(extra - {"D", "Z"})
    lock = dict(
        run=run.name,
        blocks={k: v[2] for k, v in picked.items()},
        block_hash=digest(dest / "isoblocks.csv"),
        config=digest(run / "config.json"),
        receipt=digest(run / "complete.json"),
        table=digest(dest / "selection.csv"),
        selection=[x for x in near if x["task"] == x["block"] == "all"],
        rule="pooled median TTFT, equally many requests per task on each matched GPU, then nearest side; both neighbours outside tolerance",
        extras=quality,
        timing=timing,
    )
    atomic(dest / "decision.json", lock)
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
