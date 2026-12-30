"""CPU audit of B4 calibration, matching, dose controls and native replay.

Use alongside inc_score for the standard shard, prompt and metric checks.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from . import inc_shrink as b4
from .cohort import read_lines
from .config import digest
from .inc_parent import emit
from .inc_score import join, load
from .runlog import write_json
from .scoring import READINGS


def check_bank(bank):
    paths = dict(bank["paths"])
    for name in ("parent", "source", "index", "cache", "audit"):
        if paths[name]:
            paths[name] = Path(paths[name])
    assert bank == b4.prepare(**paths), "source, P fold, donor or cache drift"
    for row in bank["rows"].values():
        others = [r["values"] for r in bank["calibration"].values() if r["product"] != row["product"]]
        assert len(others) == 170
        for x, rank, got in zip(row["values"], zip(*others), row["p"]):
            assert got == (sum(v < x for v in rank) + sum(v <= x for v in rank)) / 340


def geometry(sel, entry, donor, seed, mode, sha):
    info = sel["expression"]
    cells = sorted(entry["cells"])
    assert sel["query_cells"] == cells and len(cells) == len(set(cells)) == b4.K
    assert sel["ref_anchors"] == [24*i+j for i in range(0, 24, 3) for j in range(0, 24, 3)]
    assert info["bank_sha"] == sha and info["mode"] == mode
    assert sel["source_hash"] == entry["sha"]
    for k in ("rank", "p", "matched", "source", "theta", "perm", "angle", "actual", "norm_error", "changed"):
        assert len(info[k]) == b4.K
    rank = [entry["cells"].index(c) for c in cells]
    assert info["rank"] == rank
    p = [donor["p"][i] if mode == "donor" else entry["p"][i] for i in rank]
    assert info["p"] == ([.5]*b4.K if mode == "fixed" else p)
    matched = info["matched"]
    assert all(0 <= m < 576 and abs(m//24-c//24) <= 1 and abs(m%24-c%24) <= 1 for c, m in zip(cells, matched))
    assert info["source"] == (b4.wrong_sources(matched, seed) if mode == "wrong" else matched)
    assert all(0 <= t <= math.pi+1e-6 for t in info["theta"])
    cap = [min(math.pi/12, t/2) for t in info["theta"]]
    nominal = [(1-p)*m for p, m in zip(info["p"], cap)]
    perm = info["perm"]
    assert sorted(perm) == list(range(b4.K))
    if mode == "permute":
        assert perm == b4.redistribute(nominal, cap)
    else:
        assert perm == list(range(b4.K))
    expected = [0.]*b4.K if mode == "native" else [nominal[i] for i in perm]
    assert info["angle"] == expected
    assert all(0 <= d <= m for d, m in zip(expected, cap))
    assert all(d > 0 or not changed for d, changed in zip(expected, info["changed"]))
    assert all(0 <= e < .01 for e in info["norm_error"])
    errors = [abs(a-d) for a, d in zip(info["actual"], expected)]
    assert all(0 <= a and e < .01 for a, e in zip(info["actual"], errors))
    return dict(changed=sum(info["changed"]), dose_zero=expected.count(0),
                dose_nonzero_static=sum(a > 0 and not c for a, c in zip(expected, info["changed"])),
                source_moved=sum(a != b for a, b in zip(matched, info["source"])),
                planned_sum=sum(expected), actual_sum=sum(info["actual"]), max_angle_error=max(errors),
                max_norm_error=max(info["norm_error"]))


def matched_control(expr, primary):
    """Compare measured BF16 doses to the paired shrink case after undoing the shuffle."""
    assert expr["matched"] == primary["matched"] and expr["theta"] == primary["theta"]
    expected, actual = expr["angle"], expr["actual"]
    difference = sum(abs(a-b) for a, b in zip(actual, primary["actual"]))
    if expr["mode"] in ("wrong", "permute", "shrink"):
        perm = expr["perm"]
        assert expected == [primary["angle"][j] for j in perm]
        residual = max(abs(a-primary["actual"][j]) for a, j in zip(actual, perm))
        assert residual < .02
    else:
        residual = None
    return dict(l1_vs_shrink=difference, aligned_max_error=residual,
                planned_moved=sum(a != b for a, b in zip(expected, primary["angle"])))


def audit(root, waves, bank, baseline_cases, out):
    frozen = load(bank)
    check_bank(frozen)
    sha = digest(bank)
    src = Path(frozen["paths"]["source"])
    support = frozen["paths"]["support"]
    questions = {q["question_id"]: q for q in read_lines(src/"data/questions.jsonl")}
    seeds = {i["view_id"]: i["resized_sha256"] for i in read_lines(src/"data/items.jsonl")}
    old_arm = "k24.avg64" + (".r2" if support == "R2" else "")
    with baseline_cases.open() as f:
        old = [r for r in csv.DictReader(f) if r["arm"] == old_arm]
    baseline = {r["pair_id"]: r for r in old}
    assert len(baseline) == len(old) == len(frozen["rows"])//2
    grouped, files = defaultdict(dict), {}
    for wave in waves:
        queue = load(root/f"config/{wave}.queue.json")
        snap = root/f"provenance/{wave}/source.json"
        assert queue["source_hash"] == digest(snap)
        assert load(snap)["files"]["e002/inc_shrink.py"] == frozen["module"]
        for job in queue["jobs"]:
            cmd = job["cmd"]
            if cmd[0] != "e002.inc_shrink" or Path(cmd[cmd.index("--bank")+1]).resolve() != bank.resolve():
                continue
            shard = Path(job["run"])
            assert load(shard/"logs/latest.json")["passed"]
            path = shard/"answers/native.jsonl"
            files[str(path)] = digest(path)
            meta = shard/"provenance/native.json"
            sig = digest(meta)
            config = load(meta)
            assert config["routes"] == frozen["module"] and config["support"] == support
            pids = set(load(shard/"pairs.json"))
            assert digest(shard/"pairs.json") == job["pairs_sha256"]
            pending = {(a, qid) for a in config["arms"] for qid, q in questions.items()
                       if q["pair_id"] in pids and q["kind"] in config["kinds"]}
            for line in path.open():
                row = json.loads(line)
                qid, arm = row["question_id"], row["arm"]
                pending.remove((arm, qid))
                assert arm in b4.ARMS and row["support"] == support and row["fingerprint"] == sig
                assert row["variant"] == ("shift" if config["shift"] else "base" if support == "R1" else "r2")
                key = (row["variant"], qid)
                mode = arm[len(b4.PREFIX):]
                assert mode not in grouped[key]
                grouped[key][mode] = row
            assert not pending
    cases, replay = [], 0
    for (variant, qid), group in grouped.items():
        assert "shrink" in group
        control = group["shrink"]["selection"]
        vid = questions[qid]["view_id"]
        entry = frozen["rows"][vid]
        donor = frozen["rows"][entry["donor"]]
        for mode, row in group.items():
            pred = join(row, questions[qid])
            sel = row["selection"]
            for k in ("ref_anchors", "query_cells", "template_sha256", "pos_sha256", "support_view_id"):
                assert sel[k] == control[k]
            assert all(sel["row_hashes"][j] == control["row_hashes"][j] for j in (0, 1, 3))
            geo = geometry(sel, entry, donor, seeds[vid], mode, sha)
            geo.update(matched_control(sel["expression"], control["expression"]))
            if mode == "native" and row["kind"] == "binary":
                expected = baseline[row["pair_id"]]
                side = "n" if row["role"] == "normal" else "v"
                assert float(expected[side]) == pred["m"]
                assert expected[side.upper()+"_binary_pred"] == (pred["pred"] or "")
                replay += 1
            cases.append(dict(question=qid, pair=row["pair_id"], variant=variant, role=row["role"],
                              kind=row["kind"], mode=mode, invalid=pred["invalid"], tie=pred["tie"],
                              **{k+"_invalid": pred.get(k) is None if row["kind"] == "binary" else None
                                 for k in READINGS}, **geo))
    assert cases
    report = []
    for group in sorted({(c["mode"], c["kind"], c["role"], c["variant"]) for c in cases}):
        mode, kind, role, variant = group
        rows = [c for c in cases if (c["mode"], c["kind"], c["role"], c["variant"]) == group]
        rec = dict(mode=mode, kind=kind, role=role, variant=variant, n=len(rows))
        for k in rows[0]:
            if k in ("question", "pair", "mode", "kind", "role", "variant") or rows[0][k] is None:
                continue
            rec[k] = (max if "max_" in k else sum)(c[k] for c in rows)
        report.append(rec)
    emit(out/"geometry.csv", cases)
    emit(out/"summary.csv", report)
    write_json(out/"audit.json", dict(files=files, bank=sha, module=digest(__file__), baseline=digest(baseline_cases),
               native_binary_replayed=replay, rows=len(cases), waves=waves,
               tables={p: digest(out/p) for p in ("geometry.csv", "summary.csv")}))
    print("checked", len(cases), "native binary replay", replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bank", "baseline-cases", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--waves", nargs="+", required=True)
    audit(**vars(parser.parse_args()))
