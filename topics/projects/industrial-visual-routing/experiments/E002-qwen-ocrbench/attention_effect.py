"""Reproduce each total and compare backend shifts on matched OCRBench image groups."""

from __future__ import annotations
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from attention_check import verify
from shared.evidence import R, R2, prepared, groups, load, digest, atomic, parentruns, verify_config
from shared.public_stats import ocr_scorer
from shared.statistics_utils import weights, read, write, ci, transfer
from analysis_core import verified_file


def collect(run, scorer, samples):
    cfg = verify_config(run)
    tag = cfg["tag"]
    assert load(scorer / "config.json")["parents"] == [run.name]
    table = read(verified_file(scorer, tag + "_items.csv"))
    scores = {(r["arm"], r["id"]): r for r in table}
    assert len(table) == len(scores) == 5000
    meters = {r["arm"]: r for r in read(verified_file(scorer, tag + "_scores.csv"))}
    assert len(meters) == len(R2)
    rows = {a: {} for a in R2}
    for s, arms in groups(run, "OCRBench"):
        assert set(arms) == set(R2)
        for a, r in arms.items():
            chk = scores.pop((a, s["id"]))
            assert (int(chk["nt"]), chk["stop"]) == (r["nt"], r["stop"])
            z = ocr_scorer()(s, [r["raw"]])["ocrbench_accuracy"]["score"]
            assert z in (0, 1) and int(chk["score"]) == z
            assert r["id"] not in rows[a]
            rows[a][r["id"]] = dict(r, correct=z)
    assert not scores
    answer = {}
    for a in R2:
        rec = meters[a]
        ordered = [rows[a][s["id"]] for s in samples]
        assert len(ordered) == len(rows[a]) == int(rec["n"]) == 1000
        assert sum(r["correct"] for r in ordered) == float(rec["points"])
        assert int(rec["groups"]) == 930
        assert int(rec["empty"]) == sum(not r["raw"].strip() for r in ordered)
        answer[a] = ordered
    return answer, meters


def delta(arr, w):
    d = ci(1000 * (w @ arr) / w.sum(axis=1))
    assert d["valid_reps"] == 2000 and abs(d["value"] - sum(arr)) < 1e-9
    return d


def compare(samples, data):
    weights_matrix = weights(samples)
    assert len({s["group_id"] for s in samples}) == 930
    series = {}
    info = []
    splits = []
    for a in R2:
        (left, x), (right, y) = [(pred[a], meta[a]) for pred, meta in data]
        assert x["paper"] == y["paper"]
        v = np.array([r["correct"] for r in left])
        u = np.array([r["correct"] for r in right])
        series[a] = u - v
        stat = Counter()
        overlaps = []
        for s, l, r in zip(samples, left, right, strict=True):
            assert l["id"] == r["id"] == s["id"] and l["group_id"] == r["group_id"] == s["group_id"]
            assert all(
                r[k] == l[k]
                for k in (
                    "gold",
                    "image",
                    "arm",
                    "split",
                    "scale",
                    "source",
                    "kv_shape",
                    "kv_bytes",
                    "layer_lengths",
                )
            )
            first = {k: v for k, v in l["mapping"].items() if k != "visual_hash"}
            second = {k: v for k, v in r["mapping"].items() if k != "visual_hash"}
            assert first == second
            assert r.get("query_ids") == l.get("query_ids")
            stat["visual_changed"] += r["mapping"]["visual_hash"] != l["mapping"]["visual_hash"]
            stat["ids_changed"] += l["generated_ids"] != r["generated_ids"]
            stat["raw_changed"] += l["raw"] != r["raw"]
            stat["first_changed"] += l["first_id"] != r["first_id"]
            stat["selected_changed"] += l["selected"] != r["selected"]
            stat["positions_changed"] += l["position_hash"] != r["position_hash"]
            if l["selected"] == r["selected"]:
                assert l["position_hash"] == r["position_hash"]
            ls = set(l["selected"])
            rs = set(r["selected"])
            overlaps.append(len(ls & rs) / len(ls | rs))
        move = transfer(v, u)
        assert move["gain"] - move["loss"] == int(u.sum() - v.sum())
        item = dict(
            arm=a,
            paper=int(x["paper"]),
            eager=int(v.sum()),
            sdpa=int(u.sum()),
            gap_eager=int(x["local_minus_paper"]),
            gap_sdpa=int(y["local_minus_paper"]),
            mean_nt_eager=float(x["mean_generated"]),
            mean_nt_sdpa=float(y["mean_generated"]),
            mean_jaccard=np.mean(overlaps),
            **stat,
            **move,
        )
        for label, z in [("total", series[a]), ("vs_D", series[a] - series["O_D"])]:
            for metric, value in delta(z, weights_matrix).items():
                item[label + "_" + metric] = value
        info.append(item)
        for cat in sorted({s["category"] for s in samples}):
            mask = np.asarray([s["category"] == cat for s in samples])
            splits.append(
                dict(
                    arm=a,
                    category=cat,
                    eager=int(v[mask].sum()),
                    sdpa=int(u[mask].sum()),
                    **transfer(v[mask], u[mask]),
                )
            )
    assert all(row["selected_changed"] == 0 for row in info if row["arm"] == "O_D")
    return info, splits


def main():
    dest = Path(sys.argv[1])
    first, second, base, new = parentruns()
    check = verify(second, False)
    raw = verify_config(first)
    assert raw["jobs"] == check["jobs"] and check["parents"][0] == first.name
    probe = R / check["parents"][1]
    controls = verify(probe, True)
    samples = prepared("OCRBench", "full")
    paired = [collect(first, base, samples), collect(second, new, samples)]
    observations = paired[1][0]
    for r in controls:
        z = next(x for x in observations[r["arm"]] if x["id"] == r["id"])
        assert r["actual_ids"] == z["generated_ids"] and r["input_hash"] == z["mapping"]["input_hash"]
    info, splits = compare(samples, paired)
    write(dest / "attention_shift.csv", info)
    write(dest / "category_shift.csv", splits)
    atomic(
        dest / "summary.json",
        dict(
            baseline=first.name,
            new=second.name,
            controls=len(controls),
            raw_scores_verified=10000,
            subjects=1000,
            groups=930,
            bootstrap=2000,
            seed=42,
            protocol=digest(R / "inputs/r2-backend.json"),
            prompt_or_geometry_mismatches=0,
            probe_disagreements=0,
            non_primary=True,
        ),
    )


if __name__ == "__main__":
    main()
