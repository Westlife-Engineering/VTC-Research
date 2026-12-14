"""Recheck development interventions by image, keeping the pre-audit interventions distinct."""

from __future__ import annotations
from shared.evidence import *
from shared.scoring import *
from copy import deepcopy
from pathlib import Path
from itertools import combinations
import sys


def contrasts(rows, tag, cohort, source, live, ref, out, reference, changed):
    keys = sorted(live.keys() & ref.keys())
    exp = live[keys[0]]["arm"]
    control = ref[keys[0]]["arm"]
    oracle = exp in ORACLE
    if cohort == "stable_labels":
        keys = [k for k in keys if k not in changed]
    if cohort == "steep":
        keys = [k for k in keys if max(rows[k]["size"]) / min(rows[k]["size"]) >= 2]
    if cohort == "regular":
        keys = [k for k in keys if max(rows[k]["size"]) / min(rows[k]["size"]) < 2]
    if cohort in ("analog", "digital"):
        keys = [k for k in keys if rows[k]["category"] == cohort]
    if not keys:
        return
    count = len(keys)
    if oracle:
        keys = [k for k in keys if live[k]["eligible"]]
        assert all(live[k]["failure"] == "" for k in keys)
    if not keys:
        return
    members = [rows[k] for k in keys]
    w = weights(members)
    den = w.sum(1)
    x = [live[k] for k in keys]
    y = [ref[k] for k in keys]
    length = sum(len(s["gold"]) for s in members) if source == "TRODO" else None

    def vector(items, k):
        return np.array([a[k] for a in items], float)

    def scores(items):
        val = {}
        for name in (
            "ok",
            "numeric_ok",
            "point_only",
            "valid",
            "coverage",
            "union_coverage",
            "s",
            "natural_yes",
        ):
            if all(name in r for r in items):
                val[name] = ratio(w @ vector(items, name), den)
        if source == "TRODO":
            val["CER"] = ratio(w @ vector(items, "edits"), w @ vector(items, "chars"))
        else:
            truth = np.array([s["gold"] for s in members], bool)
            answer = vector(items, "natural_yes")
            if truth.any():
                val["natural_tpr"] = ratio(w @ (answer * truth), w @ truth)
            if (~truth).any():
                val["natural_fpr"] = ratio(w @ (answer * ~truth), w @ ~truth)
            if truth.any() and (~truth).any():
                val["AUROC"], val["AP"] = rank_scores(truth, vector(items, "s"), w)
        return val

    a, b = map(scores, [x, y])
    for k in sorted(a.keys() & b.keys()):
        key = "numeric_ok" if k == "numeric_ok" else "ok"
        out.append(
            dict(
                scale=tag,
                source=source,
                cohort=cohort,
                arm=exp,
                reference=control,
                metric=k,
                chars=length,
                excluded=count - len(keys),
                groups=len({v["group_id"] for v in members}),
                replaced_mean=float(np.mean([r["eligible"] for r in x])) if oracle else None,
                value_arm=a[k][0],
                value_ref=b[k][0],
                **ci(a[k] - b[k]),
                **transfer(vector(y, key), vector(x, key)),
            )
        )
    if cohort == "all" and oracle and control.endswith("random"):
        for i, j, k in zip(x, y, keys, strict=True):
            assert i["eligible"] == j["eligible"]
            reference.append(
                dict(
                    source=source,
                    id=k,
                    group=rows[k]["group_id"],
                    arm=exp,
                    replaced=i["eligible"],
                    review_changed=int(k in changed),
                    base_ok=j["ok"],
                    oracle_ok=i["ok"],
                    first=j["raw"],
                    second=i["raw"],
                    coverage_delta=i["coverage"] - j["coverage"],
                )
            )


def main():
    dest = Path(sys.argv[1])
    dev7, dev3, geometry, earlier = parentruns()
    comparisons = []
    interventions = []
    answers = []
    audit = load(R / "inputs/TRODO.review.json")["by_id"]
    baseline = earlier / "outputs/dev_items.csv"
    assert (
        digest(baseline) == load(earlier / "complete.json")["outputs"]["outputs/dev_items.csv"]["sha"]
    )
    previous = {(r["scale"], r["id"], r["arm"]): r for r in read(baseline)}
    changed = {i for i, record in audit.items() if record["changes"]}
    for scale, runs in [("7B", [dev7]), ("3B", [dev3, geometry])]:
        for source in ("TRODO", "KSDD2"):
            rows = prepared(source, "pilot")
            if source == "TRODO":
                rows = reviewed_trodo(rows)
                assert sum(r["id"] in changed for r in rows) == 2
            table = {s["id"]: s for s in rows}
            by = defaultdict(dict)
            for run in runs:
                if not any(j["source"] == source for j in verify_config(run)["jobs"]):
                    continue
                for original, arms in groups(run, source):
                    sid = original["id"]
                    s = table[sid]
                    for label, row in arms.items():
                        assert row["scale"] == scale and sid not in by[label]
                        before = previous[scale, sid, label]
                        assert row["raw"] == before["raw"] and row["stop"] == before["stop"]
                        if source == "TRODO":
                            result = reading(dict(row, gold=s["gold"]))
                            if original["gold"] == s["gold"]:
                                for k in ("ok", "edits", "numeric_ok", "chars"):
                                    assert result[k] == int(before[k])
                            result["point_only"] = int(
                                result["prediction"].replace(".", "") == s["gold"].replace(".", "")
                                and not result["ok"]
                            )
                        else:
                            result = defect(row)
                            result["ok"] = result["natural"]
                            assert result["ok"] == int(before["ok"])
                        cov = coverage(s, row)
                        if label in ORACLE:
                            removed = list(row["removed"])
                            orig = arms[label[0]]["selected"]
                            assert all(j not in orig for j in row["added"])
                            assert set(row["selected"]) == (set(orig) - set(removed)) | set(
                                row["added"]
                            )
                            if sid not in changed:
                                assert not (set(removed) & set(s["target"][0]))
                        by[label][sid] = dict(
                            arm=label,
                            id=sid,
                            source=source,
                            scale=scale,
                            raw=row["raw"],
                            eligible=row.get("eligible", 0),
                            failure=row.get("exclude", ""),
                            changed=int(sid in changed),
                            **result,
                            **cov,
                        )
            for l, r in by.items():
                answers.extend(r.values())
            pairs = [(l, "D") for l in by if l != "D"]
            pairs.extend((l + "target", l + "random") for l in ("V", "C"))
            pairs.extend((l + x, l) for l in ("V", "C") for x in ["target", "random"])
            pairs += [
                ("HiPad", "Pad"),
                ("HiPad", "Hi"),
                ("C", "B"),
                ("C", "L"),
                ("Q", "N"),
                ("C128g9", "C128"),
                ("B128g9", "B128"),
                ("C128g9", "B128g9"),
                ("C128g9", "C"),
                ("B128g9", "B"),
                ("Qneg", "Q"),
                ("Qcompact", "Q"),
            ]
            for a, b in pairs:
                if not (a in by and b in by):
                    continue
                sub = ["all"]
                if source == "TRODO":
                    sub += ["stable_labels", "analog", "digital"]
                if a in GEOMETRY:
                    sub += ["regular", "steep"]
                for cohort in sub:
                    contrasts(
                        table, scale, cohort, source, by[a], by[b], comparisons, interventions, changed
                    )
    write(dest / "corrected_dev.csv", comparisons)
    write(dest / "diagnostic_ids.csv", interventions)
    write(dest / "sensitivity_rows.csv", answers)
    print(len(answers), len(comparisons), len(interventions))


if __name__ == "__main__":
    main()
