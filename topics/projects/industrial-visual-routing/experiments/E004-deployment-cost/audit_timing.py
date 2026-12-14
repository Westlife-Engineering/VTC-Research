"""Rebuild timing tables from the underlying trials in an independent CPU process.

No timing, selection, plotting or scoring module is imported. A mismatch includes
the file and the exact key. Counter and instantaneous rejects include warm-ups.
"""

import csv, gzip, hashlib, json, math, os, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE = Path(os.environ["R"])
VERIFIED = Counter()
PROOFS = []
PIDS = defaultdict(set)
COST = {}
ATOMS = ["process", "vision", "routing", "lm", "projection"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for data in iter(lambda: fp.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def load(p):
    with p.open() as stream:
        return json.load(stream)


def checked(run, file):
    done = load(run / "complete.json")
    assert sha(run / "config.json") == done["config"]
    info = done["outputs"]["outputs/" + file]
    p = run / "outputs" / file
    assert info["bytes"] == p.stat().st_size and info["sha"] == sha(p)
    return p


def parents(run):
    return [BASE / n for n in load(run / "config.json")["parents"]]


def rows(run, table):
    with checked(run, table + ".csv").open() as f:
        return list(csv.DictReader(f))


class Index:
    def __init__(self, run, table, fields):
        self.name = table
        self.cells = {}
        for record in rows(run, table):
            key = tuple(str(record[k]) for k in fields)
            assert key not in self.cells, (table, key)
            self.cells[key] = record
        self.size = len(self.cells)

    def compare(self, key, **expected):
        row = self.cells.pop(tuple(map(str, key)))
        for k, v in expected.items():
            if isinstance(v, str):
                ok = row[k] == v
            elif v is None:
                ok = row[k] in ("", "NA")
            else:
                ok = math.isclose(float(row[k]), float(v), rel_tol=1e-9, abs_tol=2e-8)
            assert ok, (self.name, key, k, row[k], v)
            VERIFIED["cells"] += 1
        VERIFIED[self.name] += 1

    def finish(self):
        assert not self.cells, (self.name, len(self.cells), next(iter(self.cells)))


def percentile(x, p):
    # Type 7 by hand, including singletons
    z = sorted(x)
    k = (len(z) - 1) * p
    a, b = math.floor(k), math.ceil(k)
    return z[a] + (k - a) * (z[b] - z[a])


def moments(x):
    x = [v for v in x if v is not None]
    if not x:
        return dict(n=0)
    return dict(
        n=len(x),
        minimum=min(x),
        maximum=max(x),
        mean=statistics.fmean(x),
        median=statistics.median(x),
        sd=statistics.pstdev(x),
        p05=percentile(x, 0.05),
        p95=percentile(x, 0.95),
    )


def raw(run):
    cfg = load(run / "config.json")
    done = load(run / "complete.json")
    assert sha(run / "config.json") == done["config"]
    markers = {r["key"]: r["sha"] for r in done["shards"]}
    assert len(cfg["jobs"]) == len(markers)
    for job in cfg["jobs"]:
        label = job["name"]
        mark = run / "outputs" / (label + ".done")
        assert markers.pop(label) == sha(mark)
        m = load(mark)
        path = mark.with_suffix(".jsonl.gz")
        assert sha(path) == m["sha"] and path.stat().st_size == m["bytes"]
        events = defaultdict(list)
        with gzip.open(path, "rt") as fp:
            for line in fp:
                d = json.loads(line)
                events[d["fixed"]].append(d)
        assert sum(map(len, events.values())) == m["count"] == job["predictions"]
        for n, chunk in events.items():
            yield cfg, job, m, n, chunk
    assert not markers


def ci_draw(ordered, cohort):
    groups = defaultdict(list)
    for j, item in enumerate(ordered):
        ref = cohort[item]["D"]
        k = ref["source"], ref["category"] if ref["source"] == "TRODO" else ref["truth"]
        groups[k].append(j)
    # Matrix over subjects. Keep the same order of strata and PCG stream
    # as preregistered, use a separate indexing strategy for the two visits.
    rng = np.random.default_rng(42)
    draws = np.empty((2000, len(ordered)), dtype=int)
    for k in sorted(groups):
        pos = groups[k]
        draws[:, pos] = np.take(pos, rng.integers(0, len(pos), size=(2000, len(pos))))
    return draws


def pairs(tables, meta, scale, byarm, mets, cohort):
    task, candidate, n, scope = meta
    dd, cc = byarm["D"], byarm[candidate]

    def enroll(seq):
        grouped = {(r["id"], r["phase"], r["iteration"]): r for r in seq}
        assert len(grouped) == len(seq)
        return grouped

    d, c = map(enroll, (dd, cc))
    assert d.keys() == c.keys()
    assert all(c[t]["order"] != d[t]["order"] and c[t]["gpu"] == d[t]["gpu"] for t in d)
    ids = sorted({t[0] for t in d})
    out = dict(
        requests_per_arm=len(d),
        ids=len(ids),
        longer=sum(c[t]["nt"] > d[t]["nt"] for t in d),
        shorter=sum(c[t]["nt"] < d[t]["nt"] for t in d),
    )
    if not n:
        draws = ci_draw(ids, cohort)
    for key in mets:
        X, Y = ([r[key] for r in seq if r[key] is not None] for seq in (dd, cc))
        if not X or not Y:
            continue
        rx, ry = map(statistics.median, (X, Y))
        val = ry / rx
        phase = []
        for z in (0, 1):
            a, b = [
                statistics.median(r[key] for r in seq if r["phase"] == z and r[key] is not None)
                for seq in (dd, cc)
            ]
            phase.append(b / a)
        changes = [c[t][key] - d[t][key] for t in d if c[t][key] is not None and d[t][key] is not None]
        f = dict(
            n=len(d),
            paired=len(changes),
            candidate=ry,
            dense=rx,
            ms=ry - rx,
            ratio=val,
            speedup=1 / val,
            mean_ratio=statistics.fmean(Y) / statistics.fmean(X),
            p95_ratio=percentile(Y, 0.95) / percentile(X, 0.95),
            forward=phase[0],
            reverse=phase[1],
            order_gap=abs(phase[0] - phase[1]),
            faster_calls=sum(i < 0 for i in changes),
            paired_median_ms=statistics.median(changes) if changes else None,
            both_phases_faster=int(all(i < 1 for i in phase)),
            both_phases_slower=int(all(i > 1 for i in phase)),
        )
        if not n and key != "tpot":
            medians = []
            for mapping in (d, c):
                values = sorted((k[0], k[1], r[key]) for k, r in mapping.items())
                assert [(i, z) for i, z, _ in values] == [(i, z) for i in ids for z in (0, 1)]
                arr = np.asarray([v for _, _, v in values]).reshape(len(ids), 2)
                medians.append(np.median(arr[draws], axis=(1, 2)))
            x, y = medians
            f.update(
                low=percentile(y / x, 0.025),
                high=percentile(y / x, 0.975),
                delta_low=percentile(y - x, 0.025),
                delta_high=percentile(y - x, 0.975),
                reps=2000,
            )
            VERIFIED["bootstrap_ratios"] += 1
        tables["timing_pairs"].compare(meta + (key,), **f)
        out.update(
            {
                key + "_" + a: f[a]
                for a in [
                    "candidate",
                    "dense",
                    "ms",
                    "ratio",
                    "speedup",
                    "p95_ratio",
                    "forward",
                    "reverse",
                ]
            }
        )
    for k in ["peak", "reserved", "nvml", "cache_prompt", "cache_final"]:
        a, b = [max(r[k] for r in seq) for seq in (dd, cc)]
        out.update({k + "_dense": a, k + "_candidate": b, k + "_ratio": b / a})
    tables["fixed" if n else "natural"].compare(meta, **out)
    if not n:
        COST[(scale, task, candidate, scope)] = out


def scores(tables, scale, suite, meta, sub, cohort):
    task, arm, n, scope = meta
    grouped = (
        {"segments": sub}
        if suite == "segments"
        else {
            "both": sub,
            "forward": [r for r in sub if r["phase"] == 0],
            "reverse": [r for r in sub if r["phase"] == 1],
        }
    )
    mets = ["ttft", "e2e", "tpot"] + (["decision"] if task == "defect" else [])
    for name, entries in grouped.items():
        for l in ["D", arm]:
            z = [r for r in entries if r["arm"] == l]
            header = meta + (name, l)
            for k in mets:
                tables["distribution"].compare(header + (k,), **moments([r[k] for r in z]))
            seq = [a["nt"] for a in z]
            m = dict(
                calls=len(z),
                ids=len({r["id"] for r in z}),
                generated=sum(seq),
                mean_nt=statistics.mean(seq),
                min_nt=min(seq),
                max_nt=max(seq),
                empty=sum(not r["raw"].strip() for r in z),
                truncated=sum(r["stop"] == "limit" for r in z),
                kept=z[0]["index"],
                visual=z[0]["visual"],
                min_text=min(r["text"] for r in z),
                max_text=max(r["text"] for r in z),
            )
            for k in ("peak", "reserved", "nvml", "cache_final", "cache_prompt"):
                samp = [r[k] for r in z]
                m.update({k + "_max": max(samp), k + "_median": statistics.median(samp)})
            tables["memory"].compare(header, **m)
            if suite == "segments":
                for clock in ("wall", "event"):
                    stages = []
                    for r in z:
                        v = r[clock + "_parts"].copy()
                        v["unassigned"] = v["ttft"] - math.fsum(v[k] for k in ATOMS)
                        stages.append(v)
                    for k in stages[0]:
                        tables["segments"].compare(
                            meta + (l, clock, k), **moments([v[k] for v in stages])
                        )
    if suite == "main":
        byarm = {l: [r for r in sub if r["arm"] == l] for l in ("D", arm)}
        pairs(tables, meta, scale, byarm, mets, cohort)


def audit(run, scale, suite):
    anchor, *rawruns = parents(run)
    cohort = load(checked(anchor, "reference.json"))["cases"]
    keys = "task arm fixed scope".split()
    fields = {
        "decisions": ["tag"] + keys[:3],
        "memory": keys + ["phase", "measured"],
        "distribution": keys + ["phase", "measured", "metric"],
    }
    if suite == "main":
        fields.update(natural=keys, fixed=keys, timing_pairs=keys + ["metric"])
    else:
        fields["segments"] = keys + ["measured", "clock", "stage"]
    tables = {name: Index(run, name, cols) for name, cols in fields.items()}
    accepted = set()
    expected = set()
    for ir, record in enumerate(rawruns):
        for config, job, done, n, chunk in raw(record):
            assert config["suite"] == suite and config["scale"] == scale
            task = job["task"]
            arm = job["labels"][1]
            k = task, arm, n
            if ir == 0:
                expected.add(k)
            assert k in expected
            flags = 0
            for sample in chunk:
                assert sample["gpu"] == done["uuid"] and sample["pid"] == done["pid"]
                states = [sample["before"], sample["after"]]
                assert all(r["pids"] == [sample["pid"]] for r in states)
                flags += int(any(w["reasons"] & 232 for w in states))
                a = cohort[sample["id"]][sample["arm"]]
                assert a["first_id"] == sample["first_id"] and a["sha"] == sample["sha"]
                if not n:
                    assert a["generated_ids"] == sample["generated_ids"]
                elif n:
                    assert len(sample["generated_ids"]) == n
                width = 57344 if scale == "7B" else 36864
                assert sample["cache_final"] == width * (
                    sample["index"] + sample["text"] + sample["nt"] - 1
                )
                assert (suite == "main") == ("wall_parts" not in sample)
            PIDS[suite].add((done["uuid"], done["pid"]))
            counters = sum(
                done["counters_after"][f] - done["counters_before"][f]
                for f in ("sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")
            )
            use = int(not (flags or counters) and k not in accepted)
            tables["decisions"].compare(
                (config["tag"],) + k,
                included=use,
                flags=flags,
                job_thermal_counter_us=counters,
                pid=done["pid"],
                uuid=done["uuid"],
                n=len(chunk),
            )
            VERIFIED["trials"] += len(chunk)
            if not use:
                VERIFIED["excluded"] += len(chunk)
                continue
            accepted.add(k)
            active = [r for r in chunk if not r["warm"]]
            assert len(active) == (400 if suite == "main" else 200)
            VERIFIED["timed"] += len(active)
            scores(tables, scale, suite, k + ("pooled",), active, cohort)
            if task == "defect" and not n:
                for src, count in (("KSDD2", 32), ("MVTec", 34), ("VisA", 34)):
                    subset = [r for r in active if r["source"] == src]
                    assert len(subset) == len(active) * count // 100
                    scores(tables, scale, suite, k + (src,), subset, cohort)
    assert accepted == expected and len(accepted) == (14 if scale == "7B" else 4) * 2 * (
        4 if suite == "main" else 1
    )
    for t in tables.values():
        t.finish()
    PROOFS.append(
        dict(
            run=run.name,
            scale=scale,
            suite=suite,
            accepted=len(accepted),
            sha256=sha(run / "complete.json"),
        )
    )
    print(PROOFS[-1], flush=True)


def fronts(run):
    points = defaultdict(list)
    for p in rows(run, "points"):
        key = tuple(p[k] for k in ("scale", "source", "scope"))
        task = "reading" if key[1] == "TRODO" else "defect"
        arm = p["arm"]
        for name in ["ttft", "e2e", "peak"] + ([] if task == "reading" else ["decision"]):
            ratio = 1 if arm == "D" else COST[key[0], task, arm, key[2]][name + "_ratio"]
            assert math.isclose(ratio, float(p[name]), rel_tol=1e-9)
        points[key].append(p)
    assert len(points) == 14
    table = Index(run, "fronts", ["scale", "source", "scope", "metric"])
    for key, ps in points.items():
        assert len(set(p["arm"] for p in ps)) == len(ps) == (15 if key[0] == "7B" else 5)
        for axis in ["ttft", "e2e", "peak", "joint"] + ([] if key[1] == "TRODO" else ["decision"]):
            dims = ["ttft", "e2e", "peak"] if axis == "joint" else [axis]
            # Direct array test in minimization coordinates.
            mat = np.array([[-float(p["score"]), *(float(p[k]) for k in dims)] for p in ps])
            good = []
            for i, p in enumerate(ps):
                idx = np.flatnonzero((mat <= mat[i]).all(1) & (mat < mat[i]).any(1))
                assert set(p["dominators_" + axis].split()) == {ps[j]["arm"] for j in idx}
                assert bool(int(p["efficient_" + axis])) == (not len(idx))
                if not len(idx):
                    good.append(p)
                VERIFIED["efficiency"] += 1
            good.sort(key=lambda r: float(r["score"]))
            table.compare(key + (axis,), efficient=" ".join(r["arm"] for r in good))
    table.finish()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.mkdir(exist_ok=True, parents=True)
    (combined,) = [BASE / n for n in os.environ["PARENTS"].split(",")]
    q7, b7, p7, q3, b3, p3 = parents(combined)
    for b, s in ((b7, "7B"), (b3, "3B")):
        audit(b, s, "main")
    for p, s in ((p7, "7B"), (p3, "3B")):
        audit(p, s, "segments")
    assert not PIDS["main"] & PIDS["segments"]
    fronts(combined)
    assert VERIFIED["timed"] == 36 * (4 * 400 + 200)
    record = dict(
        rebuilt=VERIFIED,
        proofs=PROOFS,
        main_pids=len(PIDS["main"]),
        segment_pids=len(PIDS["segments"]),
        bootstrap="paired 2000 stratified subjects seed 42, TTFT E2E decision",
        mismatches=0,
        fronts=sha(combined / "complete.json"),
    )
    (path / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)
