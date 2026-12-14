"""CPU evidence pass. Verify every paired configuration before writing scored units."""

from __future__ import annotations
from shared.evidence import *
from shared.scoring import *
from collections import defaultdict, Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from transformers import AutoTokenizer
from s2prune.allocation import build_coarse_regions
from decimal import Decimal
from pathlib import Path
import sys, os, gzip, json, time, itertools


@lru_cache(None)
def tokenizer(scale):
    return AutoTokenizer.from_pretrained(MODELS[scale], local_files_only=True)


@lru_cache(32768)
def detok(scale, ids):
    return tokenizer(scale).decode(list(ids), skip_special_tokens=True)


@lru_cache(None)
def area_map():
    rmap = np.full((24, 24), -1, dtype=int)
    for j, (y0, y1, x0, x1) in enumerate(build_coarse_regions(24, 24, 9, 9)):
        rmap[y0:y1, x0:x1] = j
    assert rmap.min() == 0 and rmap.max() == 80
    return rmap.ravel().tolist()


def textured(pairs):
    response = pairs["C"]["raw_complexity"]
    hot = set(sorted(range(81), key=lambda i: (-response[i], i))[:9])
    return {i for i, q in enumerate(area_map()) if q in hot}


def check_unit(arms, s, scale, labels, blocks):
    assert set(arms) == set(labels) and len(arms) == len(labels)
    assert not any(k in (GEOMETRY + ORACLE + DIAG + ["Wrong"]) for k in arms)
    assert len({r["mapping"]["input_hash"] for r in arms.values() if r["n"] == 576}) == 1
    for l, r in arms.items():
        assert detok(scale, tuple(r["generated_ids"])) == r["raw"]
        a = spec(l)
        if a.mode in M3:
            chosen = blocks[s["id"]][l[0] + str((a.k - 144) // 12)]
            assert r["blocks"] == chosen and r["focus"] == [
                24 * (4 * (j // 6) + y) + 4 * (j % 6) + x
                for j in chosen
                for y in range(4)
                for x in range(4)
            ]
        if l == "U":
            assert r["selected"] == [i for i in range(576) if i % 3 == 2 * ((i // 24) % 2)]
        if a.mode == "R":
            assert r["region_budgets"] == arms["C"]["region_budgets"]
        if a.mode == "B":
            assert set(r["region_budgets"]) == ({2, 3} if l == "B" else {2})
        if a.mode == "N":
            assert all(v == 1.0 for v in r["relevance"])
        if a.mode == "Q":
            rel = r["relevance"]
            assert len(rel) == a.n and min(rel) >= 0.0 and max(rel) <= 1.0 + 1e-6
        if a.mode in ("N", "Q", "V"):
            assert len(r["pivots"]) == a.k and np.isfinite(r["pivots"]).all()


def outcome(s, r, threshold):
    entry = {
        k: r[k] for k in ("id", "source", "scale", "arm", "k", "n", "raw", "nt", "stop", "kv_bytes")
    }
    entry.update(group=s["group_id"], category=s["category"], gold=s["gold"], split=s["split"])
    if s["source"] == "TRODO":
        entry.update(reading(r), numeric=s["numeric"])
        if s["gold"] is not None and entry["valid"]:
            val = entry["prediction"]
            entry.update(
                digits_ok=int(val.replace(".", "") == s["gold"].replace(".", "")),
                point_only=int(val.replace(".", "") == s["gold"].replace(".", "") and val != s["gold"]),
                zero_suffix=int(val == s["gold"] + ".0"),
            )
    else:
        entry.update(defect(r))
        if threshold:
            t = threshold[s["category"], r["arm"]]
            d = threshold[s["category"], "D"]
            pred = int(r["s"] > t)
            transfer = int(r["s"] > d)
            entry.update(
                threshold=t,
                alarm=pred,
                ok=int(pred == s["gold"]),
                at_dense=transfer,
                at_dense_ok=int(transfer == s["gold"]),
            )
    if s["split"] == "test" and (s["source"] == "TRODO" or s["gold"]):
        entry.update(coverage(s, r))
        if "coverage" in entry and s["source"] == "TRODO":
            native = set(r.get("focus", r["selected"]))
            entry["by_char"] = [sparse_fraction(native, v) for v in s["char_maps"]]
    return entry


def score(args):
    run, d, dest, parent = args
    cfg = verify_config(run)
    scale = cfg["scale"]
    kind = cfg["kind"]
    assert kind in ("cal", "test")
    expected = prepared(d, kind)
    blocks = load(R / f"inputs/{d}.blocks.json")
    checks = defaultdict(Counter)
    cals = defaultdict(list)
    threshold = {}
    stored = []
    if kind == "test" and d in DEF:
        p = parent / "outputs" / f"{d}.thresholds.json"
        assert digest(p) == load(parent / "complete.json")["outputs"][str(p.relative_to(parent))]["sha"]
        nt = load(p)
        assert nt["scale"] == scale and nt["source"] == d
        threshold = {(r["category"], r["arm"]): r["threshold"] for r in nt["data"]}
        assert len(threshold) == len(nt["data"])
    labels = next(j["labels"] for j in cfg["jobs"] if j["source"] == d)
    assert len(labels) == len(set(labels))
    path = dest / f"{d}.jsonl.gz"
    with gzip.open(path, "wt", compresslevel=1) as fp:
        for i, (s, pairs) in enumerate(groups(run, d)):
            assert s["split"] == kind
            check_unit(pairs, s, scale, labels, blocks)
            hot = textured(pairs)
            for l, r in pairs.items():
                entry = outcome(s, r, threshold)
                if r["n"] == 576:
                    fine = r.get("focus", r["selected"])
                    entry.update(
                        hot_area=len(hot) / 576, hot_share=len(hot.intersection(fine)) / len(fine)
                    )
                if kind == "cal":
                    cals[s["category"], l].append((s, r["s"]))
                c = checks[l]
                c["n"] += 1
                c["nt"] += r["nt"]
                c["empty"] += int(not r["raw"].strip())
                c["invalid"] += int(not entry["valid"])
                c["cap"] += int(r["stop"] == "limit")
                c["negative_steps"] += int(r.get("negative_steps", 0))
                c["degenerate_steps"] += int(r.get("degenerate_steps", 0))
                if not entry["valid"] or r.get("negative_steps") or r.get("degenerate_steps"):
                    stored.append(
                        dict(
                            arm=l,
                            id=s["id"],
                            issue=entry["invalid"] or "DPP step",
                            ids=r["generated_ids"],
                        )
                    )
                fp.write(
                    json.dumps(entry, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
                )
            if i % 200 == 0:
                print(d, i, len(expected), time.time(), flush=True)
    assert all(x["n"] == len(expected) for x in checks.values()) and set(checks) == set(labels)
    assert sum(1 for _ in raw_rows(path)) == len(expected) * len(labels)
    atomic(
        dest / f"{d}.checks.json",
        dict(
            scale=scale,
            source=d,
            kind=kind,
            arms=dict(checks),
            issues=stored,
            raw=run.name,
            config=digest(run / "config.json"),
            manifest=digest(manifest(d)),
            scored=digest(path),
        ),
    )
    if kind == "cal":
        results = []
        for (c, l), a in sorted(cals.items()):
            rows, values = zip(*a, strict=True)
            t = calibrate(rows, values)
            n = len(values)
            rank = (n * 95 + 99) // 100
            fp_count = sum(x > t for x in values)
            assert fp_count <= n - rank
            results.append(
                dict(
                    scale=scale,
                    source=d,
                    category=c,
                    arm=l,
                    n=n,
                    rank=rank,
                    threshold=t,
                    alarm_count=fp_count,
                    rate=fp_count / n,
                    ties=sum(x == t for x in values),
                )
            )
        assert len(results) == len({s["category"] for s in expected}) * len(labels)
        atomic(
            dest / f"{d}.thresholds.json",
            dict(scale=scale, source=d, rule="strict > order statistic ceil(0.95n)", data=results),
        )
        write(dest / f"{d}.thresholds.csv", results)
    print("accepted", d, len(expected), len(checks), len(stored), flush=True)
    return sum(a["n"] for a in checks.values())


def main():
    dest = Path(sys.argv[1])
    parents = parentruns()
    run = parents[0]
    cfg = verify_config(run)
    parent = parents[1] if cfg["kind"] == "test" else None
    ds = sorted({j["source"] for j in cfg["jobs"]})
    with ProcessPoolExecutor(max_workers=4) as pool:
        totals = list(pool.map(score, [(run, d, dest, parent) for d in ds]))
    assert sum(totals) == load(run / "complete.json")["predictions"]
    atomic(dest / "counts.json", dict(sources=dict(zip(ds, totals, strict=True)), accepted=sum(totals)))


if __name__ == "__main__":
    main()
