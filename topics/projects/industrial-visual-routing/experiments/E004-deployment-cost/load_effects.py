"""Same-UUID sensitivity to project concurrency. Single-worker runs never feed main cells."""

from __future__ import annotations
import bisect, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from shared.evidence import R, idrun, digest, load, parentruns, atomic
from shared.ledger import telemetry
from shared.statistics_utils import write, ci
from timing_results import timed_resamples
from audit_timing import rows, checked
from load_control import BASE, CARD, LENGTHS, RULE, review


def environment(run, backend, mode, length, batch, monitor, times):
    # Count project workers at requests and peer-card activity only at observed telemetry times.
    receipts = [load(p) for p in sorted(run.glob("attempt-??/[0-7].json"))]
    expected = {"original": 8, "alone": 1}[mode]
    assert len(receipts) == expected
    assert all(r["exit_code"] == 0 and r["config_sha"] == digest(run / "config.json") for r in receipts)
    assert len({a["uuid"] for a in receipts}) == expected
    if mode == "original":
        keys = load(RULE)["protocol"]["controls"][BASE[backend]]["overlapping"]
        assert all(digest(R / f) == h for f, h in keys.items())
        receipts = [load(R / f) for f in keys]
    device = CARD[1]
    snaps = []
    alive = []
    for r in batch:
        assert r["gpu"] == device and not r["warm"]
        a, b = r["before"]["utc"], r["after"]["utc"]
        current = [u["uuid"] for u in receipts if u["start"] <= a and b <= u["end"]]
        assert device in current and len(current) == len(set(current)) <= 8
        alive.append(len(current))
        lo = bisect.bisect_left(times[device], a)
        hi = bisect.bisect_right(times[device], b)
        snaps.extend(monitor[device][lo:hi])
    assert snaps and len({k[0] for k in snaps}) == len(snaps) and min(alive) > 0
    peers = []
    occupied = []
    for k in snaps:
        visits = []
        for d in times:
            if d == device:
                continue
            t = times[d]
            i = bisect.bisect_left(t, k[0])
            options = monitor[d][max(i - 1, 0) : i + 1]
            if not options:
                break
            near = min(options, key=lambda v: abs(v[0] - k[0]))
            if abs(near[0] - k[0]) <= 0.5:
                visits.append(near)
        if len(visits) == 7:
            peers.append(sum(v[3] > 0 for v in visits))
            occupied.append(sum(v[2] >= 1024 for v in visits))
    assert len(peers) >= 0.95 * len(snaps)
    return dict(
        backend=backend,
        mode=mode,
        fixed=length,
        run=run.name,
        uuid=device,
        pid=batch[0]["pid"],
        requests=len(batch),
        concurrent_workers_min=min(alive),
        concurrent_workers_max=max(alive),
        concurrent_workers_mean=np.mean(alive),
        all_eight=sum(v == 8 for v in alive),
        load_mean=np.mean([r["after"]["load1"] for r in batch]),
        post_util_mean=np.mean([r["after"]["utilization"] for r in batch]),
        samples=len(snaps),
        util_mean=np.mean([k[3] for k in snaps]),
        temperature_mean=np.mean([k[4] for k in snaps]),
        power_mean=np.mean([k[5] for k in snaps]),
        sm_mean=np.mean([k[6] for k in snaps]),
        peer_obs=len(peers),
        active_peers_mean=np.mean(peers),
        active_peers_max=max(peers),
        peers_using_1GiB_mean=np.mean(occupied),
        all_peers_idle=sum(z == 0 for z in peers),
    )


def contrasts(backend, n, baseline, single, refs):
    def ordered(group, arm):
        return sorted(
            (r for r in group if r["arm"] == arm), key=lambda x: (x["id"], x["phase"], x["iteration"])
        )

    parts = [ordered(g, a) for g in (baseline, single) for a in ("D", "C")]
    assert all(len(g) == 200 for g in parts)
    for group in zip(*parts, strict=True):
        assert len({(r["id"], r["phase"], r["iteration"], r["fixed"]) for r in group}) == 1
    resamples = np.arange(200)[None, :] if n else timed_resamples(baseline, refs)
    for metric in ("ttft", "decision", "e2e", "tpot"):
        arrays = [np.array([r[metric] for r in g], float) for g in parts]
        assert all(np.all(v > 0) for v in arrays)
        a, b, c, d = [np.median(v[resamples], axis=1) for v in arrays]
        tails = [np.quantile(v, 0.95) for v in arrays]
        for offset, (arm, x, y) in enumerate((("D", a, c), ("C", b, d), ("C/D", b / a, d / c))):
            delta = y / x - 1
            item = dict(
                backend=backend,
                fixed=n,
                metric=metric,
                arm=arm,
                original=x[0],
                alone=y[0],
                rel_change=delta[0],
                calls_per_arm=200,
                images=1 if n else 100,
            )
            if offset < 2:
                item.update(p95_original=tails[offset], p95_alone=tails[2 + offset])
            if not n:
                v = ci(delta)
                assert v["valid_reps"] == 2000
                item.update(low=v["low"], high=v["high"])
            yield item


def main():
    dest = Path(sys.argv[1])
    cfg = load(dest.parent / "config.json")
    path = R / "telemetry.csv"
    assert digest(path) == cfg["files"][str(path)]
    monitor = telemetry(path)
    times = {k: [v[0] for v in block] for k, block in monitor.items()}
    first, second, *attempts = parentruns()
    assert first == idrun("bench3") and second == idrun("sdbench3")
    seen = defaultdict(list)
    for run in attempts:
        b = load(run / "config.json")["backend"]
        assert b in BASE
        seen[b].append(run)
    assert set(seen) == set(BASE)
    decisions = []
    meta = []
    measures = []
    for backend, history in zip(BASE, (first, second), strict=True):
        official = {
            (r["tag"], int(r["fixed"])): r
            for r in rows(history, "decisions")
            if r["task"] == "defect" and r["arm"] == "C" and r["included"] == "1"
        }
        targets = {k: r for k, r in official.items() if k[1] in LENGTHS}
        assert len(targets) == 3 and all(
            tag == BASE[backend] and r["uuid"] == CARD[1] for (tag, n), r in targets.items()
        )
        score = R / load(history / "config.json")["parents"][0]
        references = load(checked(score, "reference.json"))
        original, alone, ledger = review(backend, seen[backend])
        assert sorted(alone) == sorted(LENGTHS)
        decisions.extend(dict(backend=backend, **row) for row in ledger)
        for n in LENGTHS:
            solo = next(r for r in ledger if r["fixed"] == n and r["included"])
            batches = []
            for mode, block, tag in [
                ("original", original[n], BASE[backend]),
                ("alone", alone[n], solo["tag"]),
            ]:
                batch = [r for r in block if not r["warm"]]
                assert len(batch) == 400
                meta.append(environment(idrun(tag), backend, mode, n, batch, monitor, times))
                batches.append(batch)
            measures.extend(contrasts(backend, n, *batches, references))
    assert len(meta) == 12 and len(measures) == 72
    write(dest / "environment.csv", meta)
    write(dest / "effects.csv", measures)
    write(dest / "decisions.csv", decisions)
    atomic(
        dest / "summary.json",
        dict(
            probe="3B, defect C and D, post-hoc one-worker repeat",
            uuid=CARD[1],
            parents=[p.name for p in attempts],
            accepted_per_condition=2400,
            warm_per_condition=400,
            prediction_mismatches=0,
            rejected_pairs=sum(1 - r["included"] for r in decisions),
            effects=len(measures),
            host_plan=digest(RULE),
            telemetry=digest(path),
            formal_table_updates=0,
        ),
    )


if __name__ == "__main__":
    main()
