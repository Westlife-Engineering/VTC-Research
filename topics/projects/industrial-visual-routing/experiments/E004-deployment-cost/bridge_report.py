"""Locate a backend effect with fixed masks and a crossed visual versus language control."""

from __future__ import annotations
import json, math, gzip, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from shared.evidence import (
    R,
    load,
    digest,
    atomic,
    tasks,
    parentruns,
    raw_rows,
    verify_config,
    prepared,
)
from shared.scoring import calibrate, reading, defect, rank_scores, HALF
from shared.statistics_utils import ci, ratio, weights, write, read, transfer
from shared.holdout import config_hash
from timing_anchor import verified_file
from sdpa import check_backend
from bridge import cases, LOCKFILE


AXES = ("EE", "ES", "SE", "SS")
PAIRS = [("EE", "SS"), ("EE", "ES"), ("SE", "SS"), ("EE", "SE"), ("ES", "SS")]
BACKENDS = {"E": "eager", "S": "sdpa"}


def dense(source, ids):
    """Select on the explicit arm and canonical ID, checking the parent shard digest first."""
    seen = {}
    for job, path in tasks(source):
        wanted = set(job["ids"]) & ids
        if not wanted:
            continue
        assert "D" in job["labels"]
        with gzip.open(path, "rb") as fp:
            for b in fp:
                if b'"arm":"D"' not in b:
                    continue
                r = json.loads(b)
                if r["arm"] == "D" and r["id"] in wanted:
                    key = r["id"]
                    assert key not in seen and r["k"] == r["n"] == 576
                    seen[key] = r
    assert seen.keys() == ids
    return seen


def read_controls(path, scale, b, score):
    cfg = verify_config(path)
    assert (
        cfg["kind"] == "backend_diagnostic" and cfg["backend"] == BACKENDS[b] and cfg["scale"] == scale
    )
    if b == "S":
        check_backend(path, cfg)
    assert cfg["parents"][1] == score.name
    lock = load(LOCKFILE)["protocol"]
    assert digest(LOCKFILE) == cfg["files"]["inputs/drift-checks.json"]
    for key, f in [
        ("worker", "bridge_worker.py"),
        ("dispatch", "bridge.py"),
        ("declaration", "DRIFT.md"),
    ]:
        assert digest(path / "snapshot/bench" / f) == lock[key]
    jobs = cases(scale)
    assert cfg["jobs"] == jobs and config_hash(jobs) == lock["jobs"][scale]
    rows = {}
    for j, p in tasks(path):
        for x, i in zip(raw_rows(p), j["ids"], strict=True):
            assert (
                x["id"] == i and x["language"] == cfg["backend"] and x["arm"] == "D" and i not in rows
            )
            assert x["scale"] == scale and x["split"] == j["split"] and x["source"] == j["source"]
            assert ("native" in x) == (i in j["native"]) and ("cross" in x) == j["cross"]
            rows[i] = x
    assert len(rows) == sum(t["predictions"] for t in jobs)
    return rows


def inspect(scale, tagged, score, output):
    controls = {b: read_controls(tagged[b], scale, b, score) for b in ("E", "S")}
    ids = set(controls["E"])
    assert ids == controls["S"].keys()
    raw = load(score / "config.json")["parents"]
    native = defaultdict(list)
    crossed = {}
    for b, idx in (("E", 2), ("S", 0)):
        original = {}
        for i, split in enumerate(["cal", "test"]):
            use = {k for k, r in controls[b].items() if r["split"] == split}
            if not use:
                continue
            path = R / raw[idx + i]
            cfg = verify_config(path)
            assert cfg["scale"] == scale and cfg["backend"] == BACKENDS[b]
            original.update(dense(path, use))
        assert ids == original.keys()
        for k, r in controls[b].items():
            raw_result = original[k]
            assert all(
                raw_result[key] == r[key] for key in ("id", "source", "gold", "split", "mapping")
            )
            assert raw_result["image"] == r["sha"] and r["group"] == raw_result["group_id"]
            if "native" in r:
                n = r["native"]
                assert n["layers"] == {"7B": 28, "3B": 36}[scale]
                assert all(raw_result[key] == v for key, v in n["active"].items())
                four = n["four"]
                assert four["prediction"] == n["active"] and four["equal_kv_layers"] == n["layers"]
                assert four["max_logit_diff"] == 0 and not four["implicit"]
                native[b, "all"].append(n)
                native[b, r["source"]].append(n)
            if "cross" in r:
                alt = {"S": "E", "E": "S"}[b]
                assert r["other_visual"] == controls[alt][k]["mapping"]["visual_hash"]
                t = crossed.setdefault(k, {})
                t[b + b] = {key: raw_result[key] for key in r["cross"]}
                t[alt + b] = r["cross"]
        print(scale, b, len(original), "checked", flush=True)
        del original
    for (b, src), block in sorted(native.items()):
        this = [r["two"] for r in block]
        diffs = [r["max_logit_diff"] for r in this]
        used = sum(r["implicit"] for r in this)
        pairs = [(r["active"], r["two"]["prediction"]) for r in block]
        decisions = [abs(x["s"] - y["s"]) for x, y in pairs if "s" in x]
        output["native"].append(
            dict(
                scale=scale,
                backend=BACKENDS[b],
                source=src,
                n=len(block),
                four_identical=len(block),
                implicit=used,
                all_logits_equal=sum(t == 0 for t in diffs),
                all_kv_equal=sum(
                    r["equal_kv_layers"] == n["layers"] for r, n in zip(this, block, strict=True)
                ),
                max_logit_abs=max(diffs),
                median_max_abs=np.median(diffs),
                first_changed=sum(x["first_id"] != y["first_id"] for x, y in pairs),
                ids_changed=sum(x["generated_ids"] != y["generated_ids"] for x, y in pairs),
                candidate_images=len(decisions),
                s_changed=sum(x > 0 for x in decisions),
                s_max_abs=max(decisions, default=""),
            )
        )
        if src == "all":
            assert len(block) == 220
    assert len(crossed) == (4608 if scale == "7B" else 0)
    assert all(set(v) == set(AXES) for v in crossed.values())
    return crossed


def classify(g, row):
    a = row["raw"].translate(HALF).strip()
    if row["ok"]:
        return "exact"
    if a == g + ".":
        return "trailing_point"
    if a == g + ".0":
        return "extra_dot_zero"
    if row["numeric_ok"]:
        return "other_equal_value"
    if row["valid"]:
        return "other_valid"
    return "other_invalid"


def transcription(samples, rows, w, output, private):
    verified = np.array([s["gold"] is not None for s in samples])
    assert verified.sum() == 1662 and len(samples) == 1936
    states = {}
    draws = defaultdict(dict)
    binary = defaultdict(dict)
    for tag in AXES:
        pred = []
        for s in samples:
            r = rows[s["id"]][tag]
            q = reading(dict(**r, gold=s["gold"], numeric=s["numeric"]))
            private[s["id"]][tag] = q
            if s["gold"] is not None:
                q["digits"] = int(q["prediction"].replace(".", "") == s["gold"].replace(".", ""))
                q["trailing"] = int(r["raw"].translate(HALF).strip() == s["gold"] + ".")
                q["dot_zero"] = int(r["raw"].translate(HALF).strip() == s["gold"] + ".0")
                q["state"] = classify(s["gold"], dict(**r, **q))
            pred.append(q)
        v = [x for x in pred if "ok" in x]
        states[tag] = np.asarray([z["state"] for z in v])
        for name, key in [
            ("exact", "ok"),
            ("numeric", "numeric_ok"),
            ("digit_exact", "digits"),
            ("valid", "valid"),
            ("trailing_point", "trailing"),
            ("extra_dot_zero", "dot_zero"),
        ]:
            mask = verified if name not in ("numeric", "valid") else np.ones(len(pred), bool)
            a = np.array([z[key] for z in (v if mask is verified else pred)], bool)
            binary[name][tag] = a
            draws[name][tag] = ratio(w[:, mask] @ a, w[:, mask].sum(axis=1))
        draws["cer"][tag] = ratio(
            w[:, verified] @ np.array([z["edits"] for z in v]),
            w[:, verified] @ np.array([z["chars"] for z in v]),
        )
        assert sum(z["chars"] for z in v) == 9463
    marks = sorted(set(x for v in states.values() for x in v))
    dot = np.array(["." in s["gold"] for s in samples if s["gold"] is not None])
    for a, b in PAIRS:
        for label, mask in [("all", np.ones_like(dot)), ("point", dot), ("integer", ~dot)]:
            for x in marks:
                for y in marks:
                    n = int((mask & (states[a] == x) & (states[b] == y)).sum())
                    if n:
                        output["transcription"].append(
                            dict(
                                reference=a,
                                candidate=b,
                                scope=label,
                                total=int(mask.sum()),
                                before=x,
                                after=y,
                                images=n,
                            )
                        )
    return draws, binary


def defect_scores(normal, samples, rows, w, output, private):
    draws = defaultdict(dict)
    binary = defaultdict(dict)
    y = np.array([s["gold"] for s in samples], bool)
    assert len(y) == 1004 and y.sum() == 110 and len(normal) == 1668
    for tag in AXES:

        def values(persons):
            result = []
            for s in persons:
                p = defect(dict(rows[s["id"]][tag], gold=s["gold"]))
                private[s["id"]][tag] = p
                result.append(p["s"])
            return np.array(result)

        cal = values(normal)
        test = values(samples)
        cut = calibrate(normal, cal)
        alarm = test > cut
        for s, a in zip(samples, alarm, strict=True):
            private[s["id"]][tag].update(alarm=int(a), threshold=cut)
        binary["recall"][tag] = alarm[y]
        binary["fpr"][tag] = alarm[~y]
        draws["recall"][tag] = ratio(w @ (alarm & y), w @ y)
        draws["fpr"][tag] = ratio(w @ (alarm & ~y), w @ ~y)
        draws["auroc"][tag], draws["ap"][tag] = rank_scores(y, test, w)
        assert math.isclose(draws["auroc"][tag][0], roc_auc_score(y, test))
        assert math.isclose(draws["ap"][tag][0], average_precision_score(y, test))
        output["operating"].append(
            dict(
                path=tag,
                cal=len(cal),
                threshold=repr(float(cut)),
                threshold_hex=float(cut).hex(),
                ties=int(sum(cal == cut)),
                cal_alarms=int(sum(cal > cut)),
                positive=int(y.sum()),
                negative=int(sum(~y)),
                tp=int(sum(alarm & y)),
                fp=int(sum(alarm & ~y)),
            )
        )
    return draws, binary


def summarize(d, results, ref, output):
    draws, binary = results
    n = dict(
        exact=1662,
        numeric=1936,
        valid=1936,
        digit_exact=1662,
        cer=9463,
        trailing_point=1662,
        extra_dot_zero=1662,
        auroc=1004,
        ap=1004,
        recall=110,
        fpr=894,
    )
    for m, z in draws.items():
        assert set(z) == set(AXES)
        meta = dict(source=d, metric=m, denominator=n[m], unit="characters" if m == "cer" else "images")
        if (d, m) in ref:
            for k, b in BACKENDS.items():
                assert math.isclose(z[k + k][0], float(ref[d, m][b]), abs_tol=1e-10)
        for k in AXES:
            cnt = {"count": int(binary[m][k].sum())} if m in binary else {}
            output["quality"].append(dict(**meta, path=k, **cnt, **ci(z[k])))
        for a, b in PAIRS:
            output["contrasts"].append(dict(**meta, contrast=b + "-" + a, **ci(z[b] - z[a])))
            if m in binary:
                t = transfer(binary[m][a], binary[m][b])
                assert t["n"] == n[m]
                output["moves"].append(
                    dict(
                        **meta,
                        reference=a,
                        candidate=b,
                        off=t["loss"],
                        on=t["gain"],
                        both_on=t["both_right"],
                        both_off=t["both_wrong"],
                    )
                )
        output["contrasts"].append(
            dict(**meta, contrast="SS-SE-ES+EE", **ci(z["SS"] - z["SE"] - z["ES"] + z["EE"]))
        )


def figures_of_merit(crossed, score, output, private):
    tables = read(verified_file(score, "quality.csv"))
    ref = {(r["source"], r["metric"]): r for r in tables if r["arm"] == "D"}
    todo = prepared("TRODO", "test")
    normal = prepared("KSDD2", "cal")
    test = prepared("KSDD2", "test")
    assert {x["id"] for x in todo + normal + test} == crossed.keys()
    summarize("TRODO", transcription(todo, crossed, weights(todo), output, private), ref, output)
    summarize(
        "KSDD2", defect_scores(normal, test, crossed, weights(test), output, private), ref, output
    )
    assert len(private) == 4608 and all(set(p) == set(AXES) for p in private.values())


def main():
    dest = Path(sys.argv[1])
    e3, s3, e7, s7, score3, score7 = parentruns()
    output = defaultdict(list)
    assert not inspect("3B", dict(E=e3, S=s3), score3, output)
    crossed = inspect("7B", dict(E=e7, S=s7), score7, output)
    private = defaultdict(dict)
    figures_of_merit(crossed, score7, output, private)
    with gzip.open(dest / "samples.jsonl.gz", "wt", encoding="utf-8") as f:
        for k, v in sorted(private.items()):
            f.write(
                json.dumps(
                    dict(id=k, methods=v), ensure_ascii=False, allow_nan=False, separators=(",", ":")
                )
                + "\n"
            )
    assert len(output["quality"]) == 44 and len(output["contrasts"]) == 66
    assert all(r["valid_reps"] == 2000 for k in ("quality", "contrasts") for r in output[k])
    assert len(output["native"]) == 20
    for key, records in output.items():
        write(dest / (key + ".csv"), records)
    atomic(
        dest / "summary.json",
        dict(
            tables={k: len(v) for k, v in output.items()},
            protocol=digest(LOCKFILE),
            native_checks=880,
            crossed_predictions=9216,
            format_verified=1662,
            input_mismatches=0,
            tower_mismatches=0,
            explicit_disagreements=0,
            scale_crossed="7B",
            scope="untimed exploratory dense-only controls",
            seed=42,
            draws=2000,
        ),
    )


if __name__ == "__main__":
    main()
