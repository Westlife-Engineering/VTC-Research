"""E005 frozen inputs, grid and dispatch. Only Python stdlib required."""
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / "E003-industrial-quality/results/assets.lock.json"
LOCK_SHA = "bff4c6217e488ce30c491f58a0f8d4233f4acc5d863db6be9bb84c0ca38d7589"
DATASETS = ("KSDD2", "VisA", "MVTec")
GRID = (0., .1, .25, .5, 1., 2., 4.)
TUNED = ("ST", "DY", "SP")
VISUAL = "A_max"  # Offline score only, never a model job or tuning candidate.
PROMPT = "Does this image show a defective product or surface? Answer yes or no only."


def require(check, msg):
    if not check:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashfile(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def version():
    names = ("protocol.py", "selector.py", "worker.py", "evaluate.py")
    return sha((LOCK_SHA + "".join(hashfile(HERE / f) for f in names)).encode())


def identity(dataset, phase, freeze_path=None):
    freeze = hashfile(freeze_path) if freeze_path else "-"
    return sha(f"{version()}|{dataset}|{phase}|{freeze}".encode())


def rank(s):
    return sha(("42|E005|" + s["group_id"]).encode()), s["id"]


def partition(rows):
    """Only pure-normal dev groups can supply the bank. Quarantine stays excluded."""
    seen, groups, by_pixel = set(), defaultdict(list), {}
    for r in rows:
        require(r["id"] not in seen, "duplicate image")
        seen.add(r["id"])
        if r["split"] == "quarantined":
            continue
        require(r["split"] in ("dev", "cal", "test") and r["gold"] in (0, 1), "bad label/split")
        require(r["official"] == ("test" if r["split"] == "test" else "train"), "official leakage")
        require(r["split"] != "cal" or not r["gold"], "positive calibration")
        g = r["group_id"]
        require(by_pixel.setdefault(r["pixel_sha"], g) == g, "pixel duplicate across groups")
        groups[g].append(r)
    candidates = defaultdict(list)
    for members in groups.values():
        require(len({(r["category"], r["split"]) for r in members}) == 1, "group leakage")
        if members[0]["split"] == "dev" and not any(r["gold"] for r in members):
            candidates[members[0]["category"]].append(min(members, key=rank))
    banks = {c: sorted(pool, key=rank)[:32] for c, pool in candidates.items()}
    occupied = {r["group_id"] for pool in banks.values() for r in pool}
    query = [s for g, items in groups.items() if g not in occupied for s in items]
    require(all(s["category"] in banks for s in query), "missing product bank")
    return banks, sorted(query, key=lambda s: (s["category"], *rank(s)))


def jobs(dataset, phase, part=0, parts=1):
    require(dataset in DATASETS and phase in ("smoke", "dev", "cal", "test"), "unsupported job")
    require(phase in ("cal", "test") or dataset == "KSDD2", "tune on KSDD2 only")
    require(0 <= part < parts, "bad shard")
    require(hashfile(LOCK) == LOCK_SHA, "wrong asset lock")
    meta = json.loads(LOCK.read_bytes())["data"][dataset]
    manifest = Path(os.environ["R"]) / "inputs" / (dataset + ".json")
    require(hashfile(manifest) == meta["sha256"], "manifest drift")
    rows = json.loads(manifest.read_bytes())
    require(all(r["source"] == dataset and r["prompt"] == PROMPT and
                r["revision"] == meta["revision"] for r in rows), "input contract")
    banks, query = partition(rows)
    expected = {"KSDD2": (1, 32), "VisA": (12, 384), "MVTec": (15, 460)}
    require((len(banks), sum(map(len, banks.values()))) == expected[dataset], "bank size")
    query = [r for r in query if r["split"] == ("dev" if phase == "smoke" else phase)]
    require(len(query) == (631 if phase in ("smoke", "dev") else meta["splits"][phase]), "row count")
    if phase == "smoke":
        query = [r for y in (0, 1) for r in [s for s in query if s["gold"] == y][:8]]
        require(len(query) == 16, "short smoke")
    return banks, [r for r in query if int(rank(r)[0], 16) % parts == part]


def arms(phase, freeze_path=None):
    result = {m: (m, 0.) for m in ("D", "V", "AN")}
    if phase in ("smoke", "dev"):
        require(not freeze_path, "no fitted configuration on dev")
        for m in TUNED:
            for v in ((0., 1.) if phase == "smoke" else GRID[1:]):
                result[f"{m}@{v:g}"] = (m, v)
    else:
        require(phase in ("cal", "test") and freeze_path, "need dev freeze")
        cfg = json.loads(Path(freeze_path).read_bytes())
        require(cfg["protocol"] == identity("KSDD2", "dev"), "stale freeze")
        for m in TUNED:
            curve = cfg["curves"][m]
            require(cfg["chosen"][m] == choose(curve), "selection drift")
            result[m] = (m, cfg["chosen"][m])
        if cfg["chosen"]["ST"] != cfg["chosen"]["DY"]:
            result["ST_match"] = ("ST", cfg["chosen"]["DY"])
    return result


def choose(curve):
    """Within 0.5 percentage points of best AUROC, maximize worst adjacent value."""
    require(len(curve) == len(GRID) and all(0 <= x <= 1 for x in curve), "bad AUROC")
    options = [i for i, x in enumerate(curve) if max(curve) - x <= .005 + 1e-12]
    return GRID[max(options, key=lambda i: (min(curve[max(0, i-1):i+2]), curve[i], -i))]


def check_cuts(dataset, freeze_path, cuts_path):
    require(cuts_path and freeze_path, "test requires frozen development and calibration")
    raw = Path(cuts_path).read_bytes()
    report = json.loads(raw)
    bank, rows = jobs(dataset, "cal")
    labels = arms("cal", freeze_path)
    require(report["protocol"] == identity(dataset, "cal", freeze_path)
            and report["images"] == len(rows) and set(report["cuts"]) == set(bank)
            and set(report["banks"]) == set(bank), "wrong calibration")
    for cat, cuts in report["cuts"].items():
        n = sum(r["category"] == cat for r in rows)
        require(set(cuts) == set(labels) | {VISUAL} and all(c["n"] == n and math.isfinite(c["value"])
                and 0 < c["ties"] <= n and 0 <= c["fp"] <= n // 20 for c in cuts.values()),
                "invalid cal thresholds")
    return sha(raw)
