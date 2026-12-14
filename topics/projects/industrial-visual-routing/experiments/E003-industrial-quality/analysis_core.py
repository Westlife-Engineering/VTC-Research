"""Within-library and paired estimands, fixed before using industrial test labels."""

from __future__ import annotations
from shared.scoring import *
from shared.evidence import *
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations


def verified_file(run, name):
    assert digest(run / "config.json") == load(run / "complete.json")["config"]
    key = "outputs/" + name
    desc = load(run / "complete.json")["outputs"][key]
    p = run / key
    assert p.stat().st_size == desc["bytes"] and digest(p) == desc["sha"]
    return p


def derived(run, d):
    checks = load(verified_file(run, d + ".checks.json"))
    assert checks["source"] == d and checks["manifest"] == digest(manifest(d))
    samples = prepared(d, checks["kind"])
    path = verified_file(run, d + ".jsonl.gz")
    assert checks["scored"] == digest(path)
    index = defaultdict(dict)
    for r in raw_rows(path):
        q = index[r["arm"]]
        assert r["id"] not in q
        q[r["id"]] = r
    arms = {}
    assert set(index) == set(checks["arms"])
    for l, a in index.items():
        assert len(a) == len(samples) == checks["arms"][l]["n"]
        rows = []
        for s in samples:
            r = a[s["id"]]
            assert (s["gold"], s["group_id"], s["category"], s["split"], s["source"]) == (
                r["gold"],
                r["group"],
                r["category"],
                r["split"],
                r["source"],
            )
            assert checks["scale"] == r["scale"] and spec(l).k == r["k"]
            rows.append(r)
        arms[l] = rows
    return samples, arms


def column(rows, name, default=0):
    return np.array([r.get(name, default) for r in rows], dtype=np.float64)


def summary_coverage(rows):
    rows = [r for r in rows if "coverage" in r]
    if not rows:
        return {}
    vals = lambda f: column(rows, f)
    total = int(vals("object_count").sum())
    flags = [r["point_coverage"] for r in rows if "point_coverage" in r]
    result = dict(
        target_images=len(rows),
        coverage=vals("coverage").mean(),
        zero=(vals("hit") == 0).mean(),
        half=vals("half").mean(),
        fine=vals("fine").mean(),
        background=vals("bg").mean(),
        target_share=vals("target_share").mean(),
        area_lift=vals("lift").mean(),
        cell_lift=vals("cell_lift").mean(),
        union_coverage=vals("union_coverage").mean() if "union_coverage" in rows[0] else None,
        overlapped=int(vals("box_overlap").sum()) if "box_overlap" in rows[0] else None,
        other_slots=vals("slots").mean(),
        objects=total,
        object_coverage=vals("object_sum").sum() / total,
        object_zero=vals("object_missed").sum() / total,
        object_half=vals("object_half").sum() / total,
        all_hit=vals("all_hit").mean(),
        point_coverage=np.mean(flags) if flags else None,
        point_zero=np.mean(np.asarray(flags) == 0) if flags else None,
    )
    return result


def hot(rows):
    if "hot_share" not in rows[0]:
        return {}
    area = column(rows, "hot_area")
    share = column(rows, "hot_share")
    return dict(hot_share=share.mean(), hot_area=area.mean(), hot_lift=(share / area).mean())


def cross(target):
    return len({i // 96 * 6 + i % 24 // 4 for i, v in zip(*target, strict=True) if v > 1.0e-8}) >= 2


def crosses(s):
    if not s["gold"]:
        return False
    targets = s["char_maps"] if s["source"] == "TRODO" else [x["grid"] for x in s["components"]]
    return any(cross(t) for t in targets)


def slices(samples):
    def check(fn):
        return np.asarray([bool(fn(s)) for s in samples])

    if samples[0]["source"] == "TRODO":
        ok = check(lambda s: s["gold"] is not None)
        pts = check(lambda s: s.get("point", False))
        border = check(crosses)
        return dict(
            verified=ok,
            analog=ok & check(lambda s: s["category"] == "analog"),
            digital=ok & check(lambda s: s["category"] == "digital"),
            short=ok & check(lambda s: s.get("char_height_672", 0) < 14),
            mid=ok & check(lambda s: 14 <= s.get("char_height_672", 0) < 28),
            tall=ok & check(lambda s: s.get("char_height_672", 0) >= 28),
            point=pts,
            no_point=ok & ~pts,
            leading=check(lambda s: s.get("leading")),
            no_leading=ok & check(lambda s: not s.get("leading")),
            cross_block=border,
            same_block=ok & ~border,
            point_cross=check(lambda s: s.get("point") and cross(s["char_maps"][s["gold"].index(".")])),
            point_inside=check(
                lambda s: s.get("point") and not cross(s["char_maps"][s["gold"].index(".")])
            ),
            intact=ok & check(lambda s: not s["eoi_appended"]),
            repaired=ok & check(lambda s: s["eoi_appended"]),
        )
    y = check(lambda s: s["gold"])
    cross_block = check(crosses)
    scratch = check(
        lambda s: s["gold"]
        and (
            "scratch" in s["subtype"]
            or any(max(c["xywh_area"][2:4]) >= 3 * min(c["xywh_area"][2:4]) for c in s["components"])
        )
    )
    return dict(
        positive=y,
        normal=~y,
        micro=check(lambda s: s.get("micro")),
        larger=y & check(lambda s: not s.get("micro")),
        low_contrast=check(lambda s: s.get("contrast_bin") == "low"),
        medium_contrast=check(lambda s: s.get("contrast_bin") == "medium"),
        high_contrast=check(lambda s: s.get("contrast_bin") == "high"),
        unknown_contrast=check(lambda s: s.get("contrast_bin") == "NA"),
        micro_low=check(lambda s: s.get("micro") and s["contrast_bin"] == "low"),
        high_texture=~y & check(lambda s: s["texture"] == "high"),
        low_texture=~y & check(lambda s: s["texture"] == "low"),
        middle_texture=~y & check(lambda s: s["texture"] == "middle"),
        highlight=~y & check(lambda s: s["bright"]),
        other_brightness=~y & check(lambda s: not s["bright"]),
        cross_block=cross_block,
        same_block=y & ~cross_block,
        scratch_proxy=scratch,
        scratch_cross=scratch & cross_block,
        scratch_inside=scratch & ~cross_block,
    )


def contrasts(labels):
    arms = set(labels)
    wanted = []
    for l in labels:
        if l != "D":
            wanted.append((l, "D"))
    for k in ("", "128"):
        for a, b in [
            ("C", "B"),
            ("C", "L"),
            ("C", "A"),
            ("Q", "N"),
            ("L", "B"),
            ("L", "A"),
            ("Q", "V"),
            ("V", "N"),
            ("C", "V"),
            ("C", "Q"),
            ("C", "N"),
            ("C", "U"),
            ("V", "U"),
            ("Q", "U"),
            ("L", "U"),
            ("B", "A"),
            ("V", "A"),
        ]:
            wanted.append((a + k, b + k))
    for k in ("", "252"):
        for a, b in [
            ("UD", "UP"),
            ("LD", "LP"),
            ("LP", "UP"),
            ("LD", "UD"),
            ("LP", "C"),
            ("LD", "C"),
            ("UP", "U"),
            ("UD", "U"),
        ]:
            wanted.append((a + k, b + k))
    for a in M4:
        wanted.append((a, "C"))
    for a in ("C", "Q", "N", "V", "A", "B", "L"):
        wanted += [(a + "128", a), (a + "64", a), (a + "128", "Z308")]
    for l in ("C", "V", "Q", "L", "FastV", "A", "B", "N", "LP", "LD", "UP", "UD", "U"):
        wanted += [(l, z) for z in labels if z.startswith("Z")]
    for l in ("C", "V", "Q"):
        wanted.append(("FastV", l))
    for a in ("UP", "UD", "LP", "LD"):
        wanted.extend([(a + "252", "Z448"), (a + "252", a)])
    return list(dict.fromkeys((a, b) for a, b in wanted if a in arms and b in arms and a != b))


def is_primary(a, b):
    return (a, b) in {("C", "B"), ("C", "L"), ("Q", "N"), ("UD", "UP"), ("LD", "LP")}


def ci_rows(scores, pairs, keys):
    results = []
    for a, b in pairs:
        for name, x in scores[a].items():
            if name not in scores[b]:
                continue
            y = scores[b][name]
            results.append(
                dict(
                    **keys,
                    arm=a,
                    reference=b,
                    primary=int(is_primary(a, b)),
                    metric=name,
                    arm_value=x[0],
                    reference_value=y[0],
                    **ci(x - y),
                )
            )
    for suffix in ("", "252"):
        a, b, c, d = [s + suffix for s in ("LD", "LP", "UD", "UP")]
        if not all(l in scores for l in (a, b, c, d)):
            continue
        for k in scores[a]:
            first = scores[a][k] - scores[b][k]
            second = scores[c][k] - scores[d][k]
            results.append(
                dict(
                    **keys,
                    arm=a + "-" + b,
                    reference=c + "-" + d,
                    primary=0,
                    metric=k,
                    arm_value=first[0],
                    reference_value=second[0],
                    **ci(first - second),
                )
            )
    return results


def strata_cohort(samples):
    masks = slices(samples)
    if samples[0]["source"] == "TRODO":
        cnt = Counter(s["group_id"] for s in samples)
        masks["small_clusters"] = masks["verified"] & np.array(
            [cnt[s["group_id"]] < 10 for s in samples]
        )
        covered = set()
        full = load(manifest("TRODO"))
        for i, j, *rest in load(R / "inputs/TRODO.near.json"):
            if rest[-1]:
                covered.update((full[i]["group_id"], full[j]["group_id"]))
        masks["unflagged_clusters"] = masks["verified"] & np.array(
            [s["group_id"] not in covered for s in samples]
        )
        masks["mechanical_unambiguous"] = masks["analog"] & np.array(
            [not s.get("review") for s in samples]
        )
        masks["exclude_wheel_audit"] = masks["verified"] & np.array(
            [not s.get("review") for s in samples]
        )
        seen = {(s["category"], s["numeric"]) for s in full if s["pilot"]}
        masks["excluding_dev_values"] = masks["verified"] & np.array(
            [(s["category"], s["numeric"]) not in seen for s in samples]
        )
    return masks


def pair_tables(samples, arms, masks, w, meta):
    d = meta["source"]
    eligible = masks["verified"] if d == "TRODO" else np.ones(len(samples), bool)
    if d != "TRODO":
        masks = dict(all=eligible, **masks)
    tables = defaultdict(list)
    labels = sorted(arms)
    comparisons = contrasts(labels)
    keep = [
        p
        for p in comparisons
        if is_primary(*p)
        or p[1] == "D"
        or p[1].startswith("Z")
        or p in [("C", "A"), ("C", "U"), ("C", "Q"), ("Q", "V"), ("LP", "UP"), ("LD", "UD")]
    ]
    for name, cohort in masks.items():
        if not np.any(cohort):
            continue
        inds = np.where(cohort)[0]
        counts = Counter(samples[i]["group_id"] for i in inds)
        keys = dict(**meta, slice=name, groups=len(counts))
        sub = w[:, cohort]
        denom = sub.sum(1)
        performance = {}
        correct = {}
        for l in labels:
            selected = [arms[l][i] for i in inds]
            x = correct[l] = column(selected, "ok")
            extra = {}
            y = np.array([s["gold"] for s in selected])
            means = performance[l] = dict(accuracy=ratio(sub @ x, denom))
            if d == "TRODO":
                edits = column(selected, "edits")
                chars = column(selected, "chars")
                means["CER"] = ratio(sub @ edits, sub @ chars)
                means["numeric"] = ratio(sub @ column(selected, "numeric_ok"), denom)
                extra.update(
                    edits=int(edits.sum()),
                    chars=int(chars.sum()),
                    numeric=int(column(selected, "numeric_ok").sum()),
                    dropped=int(column(selected, "point_missing").sum()),
                    shift=int(column(selected, "point_shift").sum()),
                    shifted_from_left=int(column(selected, "point_shift_left").sum()),
                    spurious=int(column(selected, "point_spurious").sum()),
                    point_only=int(column(selected, "point_only").sum()),
                    zero_suffix=int(column(selected, "zero_suffix").sum()),
                    digits_ok=int(column(selected, "digits_ok").sum()),
                    lost_zero=int(column(selected, "leading_dropped").sum()),
                )
            else:
                alarm = column(selected, "alarm")
                static = column(selected, "at_dense")
                means["alarm"] = ratio(sub @ alarm, denom)
                means["at_dense"] = ratio(sub @ static, denom)
                extra.update(
                    alarms=int(alarm.sum()),
                    dense_threshold_alarms=int(static.sum()),
                    positives=int(y.sum()),
                    score_mean=column(selected, "s").mean(),
                    natural_ok=int(column(selected, "natural").sum()),
                )
            spatial = summary_coverage(selected)
            if "coverage" in spatial and spatial["target_images"] == len(selected):
                means["coverage"] = ratio(sub @ column(selected, "coverage"), denom)
                if "union_coverage" in selected[0]:
                    means["union_coverage"] = ratio(sub @ column(selected, "union_coverage"), denom)
            tables["slices"].append(
                dict(
                    **keys,
                    arm=l,
                    n=len(inds),
                    ok=int(x.sum()),
                    valid=int(column(selected, "valid").sum()),
                    accuracy=x.mean(),
                    **{
                        k: v[0]
                        for k, v in means.items()
                        if k not in ("accuracy", "coverage", "union_coverage", "numeric")
                    },
                    **extra,
                    **spatial,
                    **hot(selected),
                )
            )
        for a, b in comparisons if name in ("all", "verified") else keep:
            tables["transitions"].append(
                dict(**keys, arm=a, reference=b, **transfer(correct[b], correct[a]))
            )
        tables["slice_ci"].extend(ci_rows(performance, keep, dict(**keys, n=len(inds))))
    # Conditional outcome by coverage. Keep the four transition cells separate.
    targets = eligible if d == "TRODO" else masks["positive"]
    codes = ["both_wrong", "gain", "loss", "both_right"]
    for l in labels:
        if spec(l).n != 576:
            continue
        rows = arms[l]
        for i in np.where(targets)[0]:
            assert "coverage" in rows[i]
        vals = column(rows, "coverage")
        base = column(arms["D"], "ok").astype(int)
        y = column(rows, "ok").astype(int)
        code = base * 2 + y
        for band, mask in [
            ("zero", vals <= 1e-8),
            ("partial", (vals > 1e-8) & (vals < 0.5 - 1e-8)),
            ("half_or_more", vals >= 0.5 - 1e-8),
        ]:
            idx = targets & mask
            tables["coverage_moves"].append(
                dict(**meta, arm=l, band=band, **transfer(base[idx], y[idx]))
            )
        for j, cell in enumerate(codes):
            idx = targets & (code == j)
            tables["move_coverage"].append(
                dict(
                    **meta,
                    arm=l,
                    cell=cell,
                    n=int(idx.sum()),
                    **summary_coverage([rows[i] for i in np.where(idx)[0]]),
                )
            )
    return tables
