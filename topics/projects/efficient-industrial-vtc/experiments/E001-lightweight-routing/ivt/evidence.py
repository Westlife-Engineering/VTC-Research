"""Recover paired timing blocks; adjudicate health without ranking answer quality or speed."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import math

from .ablate import data_name, matrix as extensions
from .audit import check_result, verify_job
from .interruption import receipt
from .spec import BANKS, RUNS, digest, put, read
from .timing import ALL, REJECT, THERMAL, groups, pairs, prompts

FAMILIES = ("primary", "historical", "legacy", "segments", "cal", "high", *extensions(), "implicit", "bisection")
MATCH = "causal-match.implicit.all.8"
MATCH_SPEC = ["ablate", "cal-implicit", "uniform-8", "all", "wall", "1"]


@lru_cache(None)
def index():
    entries = {}
    for group in FAMILIES:
        path = RUNS / "matrix" / (group + ".json")
        if group == "bisection":
            from .bisection import requests
            tasks = requests()
            if path.exists():
                assert read(path) == tasks
        else:
            tasks = read(path)
        for key, args in tasks.items():
            assert key not in entries
            entries[key] = (group, args)
    # The first implicit block stays in the evidence. An independent companion
    # is needed only for the one explicit length transferred to another GPU.
    match = RUNS / "matrix/causal-match.json"
    if match.exists():
        assert read(match) == {MATCH: MATCH_SPEC}
        assert entries["causal.implicit.all.8"][1][:6] == MATCH_SPEC
        entries[MATCH] = ("causal", MATCH_SPEC)
    return entries


def roots(tag):
    # Retries preserve the exact arm, device-independent protocol and the root tag.
    return tag.split("~")[0]


def catalogue():
    by_key = defaultdict(list)
    incomplete = []
    for folder in sorted((RUNS / "jobs").iterdir()):
        if not (folder / "request.json").exists():
            continue
        req = read(folder / "request.json")
        if req["mode"] not in ("timing", "ablate", "implicit", "bisection") or roots(req.get("tag") or "") not in index():
            continue
        tag = roots(req["tag"])
        family, expected = index()[tag]
        args = req["args"]
        assert req["mode"] == expected[0] and args[:4] == expected[1:5] and set(args[4:]) <= set(expected[5:])
        target = receipt(folder)
        if not target.exists():
            incomplete.append(dict(tag=tag, job=folder.name, status="active"))
            continue
        outcome = read(target)
        assert outcome["run_id"] == req["run_id"] == folder.name
        if outcome["rc"] != 0:
            status = "interrupted" if outcome["rc"] is None else "failed"
            incomplete.append(dict(tag=tag, job=folder.name, status=status))
            for length in args[4:]:
                by_key[tag, length].append(dict(tag=tag, family=family, job=folder.name, length=int(length),
                                                gpu=req["index"], clean=False, alerts=None, thermal_us=None,
                                                phase=req["tag"], start=req["start"], rc=outcome["rc"]))
            continue
        summary = read(folder / "summary.json")
        assert summary["gpu"] == req["device"]
        for length in args[4:]:
            health = read(folder / ("health-" + length + ".json"))
            assert summary["status"][length] == health
            assert all(v >= 0 and v == health["end"][k] - health["begin"][k]
                       for k, v in health["delta"].items())
            clean = not health["warnings"] and not any(health["delta"][key] for key in THERMAL)
            assert bool(clean) == health["clean"]
            masks = Counter(mask for _, mask in health["warnings"])
            assert all(m and (m & REJECT) == m for m in masks)
            by_key[tag, length].append(dict(tag=tag, family=family, job=folder.name, length=int(length),
                                            gpu=req["index"], clean=clean, alerts=len(health["warnings"]),
                                            thermal_us=sum(health["delta"][key] for key in THERMAL),
                                            phase=req["tag"], start=req["start"], rc=0,
                                            alert_masks="|".join(f"{m}={masks[m]}" for m in sorted(masks)),
                                            **{k+"_us":health["delta"][k] for k in THERMAL}))
    for recs in by_key.values():
        recs.sort(key=lambda r: (r["start"], r["job"]))
    return by_key, incomplete


def coverage(families=FAMILIES):
    records, incomplete = catalogue()
    ledger, missing, chosen = [], {}, {}
    for tag, (family, args) in index().items():
        if family not in families:
            continue
        for length in args[5:]:
            bucket = records.get((tag, length), [])
            qualified = next((x for x in bucket if x["clean"]), None)
            for rec in bucket:
                ledger.append(dict(**rec, accepted=rec is qualified))
            if qualified:
                chosen[tag, int(length)] = qualified["job"]
            else:
                missing[tag, int(length)] = bucket
    return chosen, ledger, missing, incomplete


def retry_request(families, label, require_finished=True, projection=None):
    """Retry exactly the unaccepted lengths after an earlier wave is complete."""
    if projection not in (None,"last","all"):
        raise ValueError("unknown projection")

    def selected(tag):
        family, spec = index()[tag]
        return family in families and (projection is None or spec[3] == projection)

    chosen, ledger, missing, incomplete = coverage(families)
    assert not [r for r in incomplete if selected(r["tag"]) and r["status"] == "active"]
    todo, parents = {}, {}
    for (tag, length), old in missing.items():
        if not selected(tag):
            continue
        if not old and require_finished:
            raise ValueError(f"missing completed attempt for {tag} {length}")
        key = f"{tag}~{label}"
        todo.setdefault(key, index()[tag][1][:5]).append(str(length))
        parents.setdefault(key, {})[str(length)] = [r["job"] for r in old]
    put(RUNS / "matrix" / (label + ".json"), todo)
    put(RUNS / "matrix" / (label + ".parents.json"), parents)
    return todo


@lru_cache(maxsize=10)
def samples(dataset):
    return groups(data_name(dataset))


def check_segments(arm, parts, route):
    required = {"preprocess", "vision", "embed", "compact", "prefill", "projection", "decode", "residual"}
    if arm.divisor > 1:
        required.add("select")
    if arm.method in BANKS:
        required.update(("features", "bank_transfer", "patch_search"))
        assert route["method"] == arm.method
        if arm.method != "AP192":
            required.update(("merger_search", "risk"))
            required.update(("window_transfer", "window") if route["branch"] == "B"
                            else ("neighbors", "residual_gram"))
    assert set(parts) == required, (arm, required.symmetric_difference(parts))


def audit_timing(folder):
    """Rebuild all expected positions, paired directions, lengths, and the rejection decision."""
    req = verify_job(folder, read(folder / "request.json")["mode"])
    dataset, candidate, projection, suite, *lengths = req["args"]
    protocol = read(folder / "protocol.json")
    assert [protocol[k] for k in ("dataset", "candidate", "projection", "suite")] == req["args"][:4]
    assert protocol["lengths"] == list(map(int, lengths))
    sample_groups = samples(dataset)
    assert protocol["groups_hash"] == digest(sample_groups)
    assert protocol["edge"] == (1024 if dataset == "high" else 672)
    for name, rows in zip(("timed", "warm"), sample_groups, strict=True):
        assert protocol[name] == [x[1] for x in prompts(rows, name == "warm")]
    state = read(folder / "summary.json")
    count, previous = 0, 0.0
    expected_arms, identity = {}, {}
    with gzip.open(folder / "timing.jsonl.gz", "rt") as raw:
        for length in protocol["lengths"]:
            warnings = []
            for phase in range(1 if suite == "segments" else 2):
                for expected, arm, item in pairs(ALL[candidate], length, phase, sample_groups):
                    if req["mode"] == "bisection" and arm.method == "full":
                        arm = ALL[candidate.replace("vs-", "vs_fast-")]
                    r = json.loads(next(raw))
                    img, qid, text, options = item
                    assert r["image_id"] == img["id"] and r["id"] == qid
                    assert r["arm"] == arm.name and r["projection"] == projection
                    assert all(r[k] == v for k, v in expected.items())
                    assert r["before"]["pid"] == r["after"]["pid"] == state["pid"]
                    assert r["before"]["utc"] <= r["after"]["utc"]
                    stamps = r["stamp"]
                    assert previous < stamps["begin"] < stamps["first"] <= stamps["end"]
                    previous = stamps["end"]
                    assert r["ttft"] == 1000 * (stamps["first"] - stamps["begin"])
                    assert r["e2e"] == 1000 * (stamps["end"] - stamps["begin"])
                    assert 0 < r["start_alloc"] <= r["peak"] <= r["reserved"]
                    assert r["peak"] - r["start_alloc"] == r["transient"]
                    flags = (r["before"]["reasons"] | r["after"]["reasons"]) & REJECT
                    if flags:
                        warnings.append([count, flags])
                    if suite == "segments":
                        check_segments(arm, r["parts"], r["route"])
                        assert abs(sum(r["parts"].values()) - r["e2e"]) < 1e-5
                        assert all(math.isfinite(x) and x >= -1e-5 for x in r["parts"].values())
                    else:
                        assert "parts" not in r
                    if arm.method != "resize":
                        assert r["n"] == (1369 if dataset == "high" else 576)
                    check_result(r, text, options, arm.count(r["n"]),
                                 public=dataset.startswith("public"), fixed=length,
                                 resize=arm.method == "resize",
                                 place=range(r["k"]) if arm.method == "prefix" else None)
                    vis_key = (r["image_id"], arm.name)
                    fingerprint = r["visual_hash"], r["selected_sha"]
                    assert expected_arms.setdefault(vis_key, fingerprint) == fingerprint
                    key = (qid, arm.name)
                    same = (r["input_hash"], r["position_hash"], r["pre_position_hash"])
                    assert identity.setdefault(key, same) == same
                    count += 1
            assert state["status"][str(length)]["warnings"] == warnings
        assert next(raw, None) is None
    assert count == state["rows"]
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("families", nargs="*")
    p.add_argument("--retry")
    p.add_argument("--retry-projection", choices=("last","all"))
    p.add_argument("--include-incomplete", action="store_true")
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    selected = a.families or FAMILIES
    if not set(selected) <= set(FAMILIES):
        p.error("Unknown family")
    if a.retry_projection and not a.retry:
        p.error("--retry-projection requires --retry")
    ok, recs, gaps, incomplete = coverage(selected)
    print("accepted", len(ok), "unmeasured", sum(not v for v in gaps.values()),
          "pending replacement", sum(bool(v) for v in gaps.values()),
          "by GPU", Counter((r["gpu"], r["clean"]) for r in recs))
    if a.audit:
        print("verified requests", sum(audit_timing(RUNS / "jobs" / x)
                                       for x in sorted({r["job"] for r in recs if r["rc"] == 0})))
    if a.retry:
        jobs = retry_request(selected, a.retry, not a.include_incomplete, a.retry_projection)
        print("retry", len(jobs))
