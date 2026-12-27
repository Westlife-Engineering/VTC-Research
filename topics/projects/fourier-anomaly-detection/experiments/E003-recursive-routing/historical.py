"""Read-only E006 regression on verified E003 A/calibration IDs. CPU only.

Inputs follow runio.rows, even when only a subset of a role is supplied. The
score matrix follows E005 query order, not JSON object key order. Historical
mixed-partition containers are hashed as opaque bytes. Never deserialize a
prediction or access an array element until its ID is on the positive list.
"""
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = Path.home() / "vtc-runs/fourier-anomaly-detection/E003-recursive-routing/manifests"
E006 = HERE.parents[2] / "industrial-visual-routing/experiments/E006-diversity-anomaly-suppression"
OLD = Path.home() / "VTC-Research-routing-E006/.tmp/e006"
EFF = OLD / "efficiency/20261219T102510Z-gpu41-38cc2040e3424603922029a4fa7b4865"
EXEC_SHA = "55bd214e2da6c9d7160c7112dad287d0527753b81e1d1bae556334c23a165341"
REPLAY_SHA = "cacac6f669c97df27dfc82ded8c1ae0502e552e406a4873e433384d175f9ade0"
LOCK_SHA = "f5b8a9cf714217b91d8785e3502b909f80a236503e2044a1b4fc9e137fe6147c"
ORDER_KEYS = ("source", "split", "id", "category", "group_id", "sha256", "pixel_sha", "revision")
P61 = "P61-160510"
ARMS = ("Full", "AP192", P61)
ROUTE = ("branch", "action", "x", "maps_sha")
# E006 writes compact sorted-key JSON with plain ASCII paths. No nested id field.
ID = re.compile(rb'"id":"([^"\\]+)"')


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, expected, size=None):
    raw = Path(path).read_bytes()
    require((size is None or size == len(raw)) and digest(raw) == expected, f"bad digest: {path}")
    return raw


def allowed(rows):
    lock = json.loads(checked(HERE / "configs/split/lock.json", LOCK_SHA))
    roles = {r["role"] for r in rows}
    require(roles and roles <= {"A", "calibration"}, "sealed or unknown role")
    wanted = {r["id"]: r for r in rows}
    require(len(wanted) == len(rows), "duplicate sample")
    found = {}
    for role in sorted(roles):
        path = DATA / (role + ".jsonl")
        meta = lock["files"][path.name]
        for line in checked(path, meta["sha256"], meta["bytes"]).splitlines():
            item = json.loads(line)
            sid = item["id"]
            if sid in wanted:
                require(sid not in found and item["role"] == role and
                        all(wanted[sid].get(k) == v for k, v in item.items()), "sample identity drift")
                found[sid] = item
    require(found.keys() == wanted.keys(), "ID outside A/calibration")
    return found, lock


def matching(lines, wanted):
    """Inspect only the ASCII ID before decoding the selected JSON lines."""
    seen = set()
    for line in lines:
        field = ID.search(line)
        require(field is not None, "missing historical ID")
        sid = field[1].decode("ascii")
        if sid not in wanted:
            continue
        require(sid not in seen, "repeated observation")
        seen.add(sid)
        obs = json.loads(line)
        require(obs["id"] == sid, "observation ID mismatch")
        yield sid, obs
    require(seen == set(wanted), "missing observations")


def observations(wanted):
    replay = json.loads(checked(EFF / "replay.json", REPLAY_SHA))
    ptr = replay["files"]["observations.jsonl.gz"]
    raw = checked(ptr["path"], ptr["sha256"], ptr["bytes"])
    selected = {}
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as src:
        for sid, obs in matching(src, wanted):
            row = wanted[sid]
            require(obs["group"] == row["group_id"] and obs["gold"] == row["label"]
                    and obs["micro"] == row["tiny"] and obs["split"] == row["split"]
                    and obs["product"] == row["dataset"] + "/" + row["product"], "replay identity")
            route = obs["arms"][P61]
            branch, x = route["branch"], route["x"]
            require(branch in ("L", "B", "U") and
                    ((type(x) is int and 0 <= x <= 178) if branch == "U" else x is None),
                    "bad P61 disagreement count")
            selected[sid] = {"Full": {"score": obs["arms"]["D"]["s"]},
                             P61: dict(score=route["s"], branch=branch, x=x, action=route["action"],
                                       maps_sha=obs["maps_sha"])}
    return selected, ptr["sha256"]


def verify_raw(rec, sample, seal, ap, maps_sha):
    """E006 stage6.audit_one saved the AP192 output and four original maps."""
    sid = sample["id"]
    require(rec["id"] == sid and Path(rec["path"]).is_relative_to(OLD / "runs" / seal["run"]),
            "wrong raw sample")
    raw = checked(rec["path"], rec["sha"], rec["nbytes"])
    row = json.loads(gzip.decompress(raw))
    require(row["fingerprint"] == rec["fingerprint"] and row["stamp"] == seal["stamp"]
            and row["image"] == sample["sha256"] and row["run"] == seal["run"]
            and all(row[k] == sample[k] for k in ("source", "split", "id", "category", "group_id")),
            "raw identity drift")
    out = row["outputs"]["AP192"]
    require(ap == out["s"] == out["yes"] - out["no"], "AP192 matrix/raw drift")
    packets = [row["signals"][k] for k in ("a0", "a2_block8", "a2_block16", "a2_block24")]
    require(all(v["dtype"] == "<f4" for v in packets), "raw map dtype")
    parts = [base64.b64decode(v["data"], validate=True) for v in packets]
    require(all(len(p) == 576 * 4 for p in parts) and digest(b"".join(parts)) == maps_sha,
            "historical P61 map digest drift")


def historical_scores(rows):
    """Verify matrix provenance and cross-check only authorized IDs against replay and raw files."""
    wanted, lock = allowed(rows)
    selected, obs_sha = observations(wanted)
    files = json.loads(checked(E006 / "results/execution.json", EXEC_SHA))["files"]
    sources = dict(execution=EXEC_SHA, replay=REPLAY_SHA, observations=obs_sha, split=LOCK_SHA)
    phases = defaultdict(set)
    for sid, row in wanted.items():
        phases[row["dataset"], row["split"]].add(sid)
    for (ds, phase), ids in sorted(phases.items()):
        tag = f"{phase}-{ds}"
        ptr = files[tag]
        receipt = json.loads(checked(ptr["uri"].removeprefix("ssh://gpu41"), ptr["sha256"]))
        run = receipt["run_id"]
        base = Path("runs") / run

        def member(name):
            relative = base / name
            size, h = receipt["members"][str(relative)]
            return checked(OLD / relative, h, size)

        seal = json.loads(member("accepted.json"))
        require(receipt["tag"] == tag == seal["tag"] and seal["run"] == run and
                seal["datasets"] == [ds] and seal["phase"] == phase, "wrong E006 receipt")
        index, scores = member("index.json"), member("scores.npy")
        require(digest(index) == seal["index_sha256"] and digest(scores) == seal["scores_sha256"],
                "E006 index/score hash mismatch")
        index = json.loads(index)
        # Reconstruct E005 protocol.rank independently from the original source inventory.
        src = json.loads(checked(Path(lock["source"]) / (ds + ".json"), lock["datasets"][ds]["input_sha256"]))
        ordered = sorted((r for r in src if r["split"] == phase),
                         key=lambda r: (r["category"], digest(("42|E005|" + r["group_id"]).encode()), r["id"]))
        keys = [[r[k] for k in ORDER_KEYS] for r in ordered]
        require(digest(json.dumps(keys, separators=(",", ":")).encode()) == seal["order"]
                and len(ordered) == seal["images"] == len(index)
                and {r["id"] for r in ordered} == index.keys() and ids <= index.keys(), "E005 order drift")
        columns = seal["arms"]
        matrix = np.load(OLD / base / "scores.npy", mmap_mode="r", allow_pickle=False)
        require(matrix.dtype == np.float64 and matrix.shape == (len(ordered), 64)
                and len(set(columns)) == len(columns) == 64, "E006 matrix contract")
        full, ap = columns.index("D"), columns.index("AP192")
        for pos, sample in enumerate(ordered):
            sid = sample["id"]
            if sid not in ids:
                continue
            require(all(sample[k] == wanted[sid][k] for k in ORDER_KEYS), "sample order identity")
            prior = selected[sid]
            require(matrix[pos, full] == prior["Full"]["score"], "Full matrix/replay drift")
            value = float(matrix[pos, ap])
            verify_raw(index[sid], sample, seal, value, prior[P61]["maps_sha"])
            prior["AP192"] = {"score": value}
            require(all(math.isfinite(r["score"]) for r in prior.values()), "invalid historical score")
        sources[tag] = dict(run=run, evidence=ptr["sha256"], index=seal["index_sha256"],
                            scores=seal["scores_sha256"], checked=len(ids))
    return selected, sources


def compare(rows, predictions):
    """Compare exact values on every supplied row for each present anchor.

    An absent arm is omitted. Incomplete, duplicate, or unverified identity
    raises ValueError. An empty comparison reports ok=None. Examples are
    limited to the first three mismatched IDs per arm.
    """
    rows = list(rows)
    ids = {r["id"] for r in rows}
    require(len(ids) == len(rows) and all(r["role"] in {"A", "calibration"} for r in rows),
            "duplicate or sealed input")
    jobs = defaultdict(dict)
    for p in predictions:
        key = p["arm"]
        if key not in ARMS:
            continue
        sid = p["id"]
        require(sid in ids and sid not in jobs[key], "foreign or repeated prediction")
        require(type(p["score"]) in (float, int) and math.isfinite(p["score"]), "invalid predicted score")
        item = {"score": p["score"]}
        if key == P61:
            require(set(ROUTE) <= p.keys(), "missing route data")
            item.update({field: p[field] for field in ROUTE})
        jobs[key][sid] = item
    require(all(samples.keys() == ids for samples in jobs.values()), "missing predictions")
    expected, sources = historical_scores(rows) if jobs else ({}, {})
    summaries = {}
    for arm, samples in sorted(jobs.items()):
        counts = Counter()
        examples = []
        worst = 0.
        bad = 0
        for row in rows:
            sid = row["id"]
            actual, prior = samples[sid], expected[sid][arm]
            worst = max(worst, abs(actual["score"] - prior["score"]))
            diff = {k: [prior[k], v] for k, v in actual.items()
                    if v != prior[k] or (k == "x" and type(v) is not type(prior[k]))}
            if diff:
                bad += 1
                counts.update(diff.keys())
                if len(examples) < 3:
                    examples.append(dict(id=sid, historical_vs_current=diff))
        summaries[arm] = dict(checked=len(samples), mismatches=bad, max_abs_error=worst,
                              fields=dict(counts), examples=examples)
    errors = sum(v["mismatches"] for v in summaries.values())
    return dict(ok=(errors == 0) if summaries else None, checked=len(summaries) * len(rows),
                mismatches=errors, max_abs_error=max((v["max_abs_error"] for v in summaries.values()), default=None),
                arms=summaries, sources=sources)
