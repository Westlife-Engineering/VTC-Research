"""Strict-display failure partition and annotation sensitivity, never a replacement scorer."""

from __future__ import annotations
from analysis_core import *
import sys, re
from decimal import Decimal
from factors import PRIMARY

BUCKETS = ("exact", "limit", "empty", "format", "number_equal", "point_only", "wrong_digits")


def bucket(r):
    if r["ok"]:
        return "exact"
    if not r["valid"]:
        return r["invalid"]
    if r["numeric_ok"]:
        return "number_equal"
    return "point_only" if r["point_only"] else "wrong_digits"


def secondary(r):
    gold = r["gold"]
    p = r["prediction"]
    z = r["raw"].strip().translate(HALF)
    point_fit = bool(p) and ("." in p) == ("." in gold)
    fraction_fit = point_fit and len(p.partition(".")[-1]) == len(gold.partition(".")[-1])
    shape = fraction_fit and len(p) == len(gold)
    assert (not r["ok"]) or shape
    return dict(
        valid_integer=int(bool(p) and "." not in p),
        valid_decimal=int(bool(p) and "." in p),
        point_presence_fit=int(point_fit),
        fraction_length_fit=int(fraction_fit),
        full_shape_fit=int(shape),
        wrong_given_shape=int(shape and not r["ok"]),
        invalid_digits_period=int(r["invalid"] == "format" and bool(re.fullmatch(r"[0-9]+[.]", z))),
        failed_final_period=int(r["invalid"] == "format" and z == gold + "."),
        invalid_final_period=int(not p and z == gold + "."),
        invalid_first_line=int(not p and bool(z) and z.splitlines()[0] == gold),
        valid_suffix_point_zero=int(r.get("zero_suffix", 0)),
        dropped_leading_only=int(bool(p) and p != gold and p == (gold.lstrip("0") or "0")),
        valid_equal=int(bool(p) and p != gold and Decimal(p) == Decimal(gold)),
        point_only_all=int(r.get("point_only", 0)),
        no_decimal_even_if_invalid=r["point_missing"],
        no_decimal_when_valid=int(r["point_missing"] and r["valid"]),
        both_places_disagree=int(r["point_shift_left"] and r["point_shift"]),
        matched_digits=int(r.get("digits_ok", 0)),
    )


def lost_as(record):
    """Post hoc count of the failed side of a strict gain/loss. Never rescore it."""
    if not record["gold"]:
        return "unused"
    if record["ok"]:
        return "exact"
    z = record["raw"].strip().translate(HALF)
    if record["invalid"] == "format" and z == record["gold"] + ".":
        return "final_period"
    if record.get("zero_suffix"):
        return "dot_zero"
    if record.get("point_only"):
        return "same_digits"
    if record.get("numeric_ok"):
        return "other_equal_value"
    return "remaining"


def failure_moves(arms, targets, scale, pairs, w):
    categories = ["final_period", "dot_zero", "same_digits", "other_equal_value", "remaining"]
    tags = {a: np.array(list(map(lost_as, q))) for a, q in arms.items()}
    out = []
    v = w @ targets
    for a, b in pairs:
        correct = tags[a] == "exact"
        ref = tags[b] == "exact"
        assert np.array_equal(correct, column(arms[a], "ok").astype(bool))
        assert np.array_equal(ref, column(arms[b], "ok").astype(bool))
        summary = transfer(ref[targets], correct[targets])
        gains = losses = 0
        for k in categories + ["final_period_or_dot_zero"]:
            if k == "final_period_or_dot_zero":
                change = np.isin(tags[b], categories[:2]) & correct
                regress = np.isin(tags[a], categories[:2]) & ref
            else:
                change = (tags[b] == k) & correct
                regress = (tags[a] == k) & ref
                gains += int(change.sum())
                losses += int(regress.sum())
            assert not (change & regress).any()
            group = ratio(w @ (change.astype(int) - regress.astype(int)), v)
            out.append(
                dict(
                    scale=scale,
                    arm=a,
                    reference=b,
                    failed_side=k,
                    n=summary["n"],
                    total_gain=summary["gain"],
                    total_loss=summary["loss"],
                    gain=int(change.sum()),
                    loss=int(regress.sum()),
                    **ci(group),
                )
            )
        assert gains == summary["gain"] and losses == summary["loss"]
    return out


def unedited(s, record):
    return record["prediction"] == s["gold"]


def cohort_summary(samples, arms, scale):
    d = "TRODO"
    by = defaultdict(list)
    masks = strata_cohort(samples)
    source = {r["id"]: r for r in load(manifest(d)) if r["split"] == "test"}
    corrected = {s["id"] for s in samples if s["gold"] != source[s["id"]]["gold"]}
    assert len(corrected) == 7
    targets = masks["verified"]
    cohorts = {
        k: masks[k]
        for k in (
            "verified",
            "point",
            "no_point",
            "analog",
            "digital",
            "leading",
            "short",
            "mid",
            "tall",
            "point_cross",
            "point_inside",
            "exclude_wheel_audit",
            "unflagged_clusters",
            "small_clusters",
            "excluding_dev_values",
        )
    }
    cohorts.update(
        no_point=masks["no_point"],
        digital_no_point=masks["digital"] & masks["no_point"],
        analog_leading=masks["analog"] & masks["leading"],
        analog_other=masks["analog"] & ~masks["leading"],
    )
    assert np.all(masks["digital"][masks["point"]])
    assert cohorts["digital_no_point"].sum() == 933
    assert cohorts["analog_leading"].sum() == 472 and cohorts["analog_other"].sum() == 65
    w = weights(samples)
    true = column(arms["D"], "ok")
    cmp = [x for x in PRIMARY if x[0] in arms] + [(l, "D") for l in arms if l != "D"]
    for l, rows in arms.items():
        current = column(rows, "ok")
        old = np.asarray([int(unedited(source[x["id"]], x)) if x["gold"] else 0 for x in rows])
        mask = np.asarray([x["id"] in corrected for x in rows])
        orig_edits = np.array(
            [edit(source[x["id"]]["gold"], x["prediction"]) if x["gold"] else 0 for x in rows]
        )
        chars_old = sum(len(y["gold"] or "") for y in source.values())
        edits = column(rows, "edits")
        shifted = [r for r in rows if r["id"] in corrected]
        audit = dict(
            scale=scale,
            arm=l,
            verified=int(targets.sum()),
            before=int(old.sum()),
            after=int(current.sum()),
            old_edits=int(orig_edits.sum()),
            new_edits=int(edits.sum()),
            old_chars=chars_old,
            new_chars=int(column(rows, "chars").sum()),
            old_CER=orig_edits.sum() / chars_old,
            new_CER=edits.sum() / column(rows, "chars").sum(),
            **transfer(old[mask], current[mask]),
        )
        assert len(shifted) == audit["n"] == 7
        by["label_sensitivity"].append(audit)
        labels = np.array([bucket(r) if r["gold"] else "numeric_only" for r in rows])
        assert set(labels) <= {"numeric_only", *BUCKETS}
        attr = [secondary(r) if r["gold"] else {} for r in rows]
        for name, m in cohorts.items():
            if not m.any():
                continue
            count = {k: int((labels[m] == k).sum()) for k in BUCKETS}
            n = int(m.sum())
            assert sum(count.values()) == n
            fields = Counter()
            for j in np.flatnonzero(m):
                fields.update(attr[j])
            assert fields["full_shape_fit"] == fields["wrong_given_shape"] + count["exact"]
            assert (
                fields["valid_integer"] + fields["valid_decimal"]
                == n - count["format"] - count["limit"] - count["empty"]
            )
            if name in (
                "point",
                "no_point",
                "analog_leading",
                "analog_other",
                "digital_no_point",
            ) and l in MAIN + ["Z616", "UP", "UD", "LP", "LD"]:
                idx = np.flatnonzero(m)
                mat = np.array(
                    [
                        [
                            int(rows[j]["valid"]),
                            attr[j]["point_presence_fit"],
                            attr[j]["fraction_length_fit"],
                            attr[j]["full_shape_fit"],
                            int(rows[j]["ok"]),
                        ]
                        for j in idx
                    ]
                )
                assert (mat[:, :-1] >= mat[:, 1:]).all()
                subset = w[:, idx]
                means = ratio(subset @ mat, subset.sum(1)[:, None])
                for t, field in enumerate(
                    ["valid", "point_presence_fit", "fraction_length_fit", "full_shape_fit", "exact"]
                ):
                    by["form_compatibility"].append(
                        dict(
                            scale=scale,
                            arm=l,
                            slice=name,
                            metric=field,
                            n=n,
                            retained=int(mat[:, t].sum()),
                            **ci(means[:, t]),
                        )
                    )
            rec = dict(
                scale=scale,
                arm=l,
                slice=name,
                n=n,
                groups=len({rows[i]["group"] for i in np.flatnonzero(m)}),
                total_edits=int(edits[m].sum()),
                invalid_edits=int(edits[m & (column(rows, "valid") == 0)].sum()),
                **count,
                **fields,
            )
            for typ, ref in (("lost", true.astype(bool)), ("shared_failure", ~true.astype(bool))):
                for k in BUCKETS[1:]:
                    rec[typ + "_" + k] = int((m & ref & (labels == k)).sum())
            by["errors"].append(rec)
        if spec(l).n == 576:
            pt = column(rows, "point_coverage")
            hit = column(rows, "all_hit")
            coverage = column(rows, "coverage")
            missed = column(rows, "object_missed")
            for group, m in [
                ("all_chars_touched", targets & (hit == 1)),
                ("some_char_missed", targets & (hit == 0)),
                ("high_area", targets & (coverage >= 0.75)),
                ("all_except_point", masks["point"] & (pt <= 1e-8) & (missed == 1)),
                ("point_missed", masks["point"] & (pt <= 1e-8)),
                ("point_hit", masks["point"] & (pt > 1e-8)),
                ("point_half", masks["point"] & (pt >= 0.5 - 1e-8)),
            ]:
                if not m.any():
                    continue
                rec = dict(
                    scale=scale,
                    arm=l,
                    slice=group,
                    **transfer(true[m], current[m]),
                    points=int(masks["point"][m].sum()),
                    valid=int(column(rows, "valid")[m].sum()),
                    missing=int(column(rows, "point_missing")[m].sum()),
                    shift=int(column(rows, "point_shift")[m].sum()),
                    numeric=int(column(rows, "numeric_ok")[m].sum()),
                    mean_coverage=float(coverage[m].mean()),
                )
                by["hits"].append(rec)
            if l in MAIN + M3:
                for part, m in [
                    ("verified", targets),
                    ("leading", masks["leading"]),
                    ("point", masks["point"]),
                ]:
                    cells = defaultdict(list)
                    for i in np.where(m)[0]:
                        for j, z in enumerate(rows[i]["by_char"]):
                            symbol = rows[i]["gold"][j]
                            role = (
                                "decimal"
                                if symbol == "."
                                else "first_zero"
                                if j == 0 and symbol == "0"
                                else "other_digit"
                            )
                            cells[role].append(z)
                    for role, v in cells.items():
                        by["symbol_coverage"].append(
                            dict(
                                scale=scale,
                                arm=l,
                                slice=part,
                                role=role,
                                n=len(v),
                                mean=np.mean(v),
                                zero=sum(z <= 1e-8 for z in v),
                                half=sum(z >= 0.5 - 1e-8 for z in v),
                            )
                        )
    extra = [(l, "Z616") for l in ("A", "L", "C", "Q", "V") if "Z616" in arms]
    by["syntax_moves"] = failure_moves(arms, targets, scale, cmp + extra, w)
    for a, b in cmp:
        for name in ("point", "leading", "analog", "digital", "verified"):
            m = cohorts[name]
            den = w @ m
            new, ref = arms[a], arms[b]
            for key in (
                "point_missing",
                "point_only",
                "valid",
                "point_shift",
                "digits_ok",
                "point_spurious",
                "leading_dropped",
            ):
                if key in ("point_missing", "point_shift") and name != "point":
                    continue
                if key == "leading_dropped" and name != "leading":
                    continue
                if key == "point_spurious" and name == "point":
                    continue
                cond = m if key != "point_spurious" else m & masks["no_point"]
                if not cond.any():
                    continue
                va = column(new, key)
                vb = column(ref, key)
                vals = ratio(w @ ((va - vb) * cond), w @ cond)
                by["symptom_delta"].append(
                    dict(
                        scale=scale,
                        arm=a,
                        reference=b,
                        slice=name,
                        metric=key,
                        n=int(cond.sum()),
                        arm_count=int(va[cond].sum()),
                        reference_count=int(vb[cond].sum()),
                        **ci(vals),
                    )
                )
    return by


def main():
    dest = Path(sys.argv[1])
    tables = defaultdict(list)
    for run in parentruns():
        ss, arms = derived(run, "TRODO")
        scale = arms["D"][0]["scale"]
        for k, tab in cohort_summary(ss, arms, scale).items():
            tables[k].extend(tab)
    for k, tab in tables.items():
        write(dest / (k + ".csv"), tab)
    atomic(
        dest / "summary.json",
        dict(
            tables={k: len(v) for k, v in tables.items()}, rule=list(BUCKETS), seed=42, replicates=2000
        ),
    )


if __name__ == "__main__":
    main()
