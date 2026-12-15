"""Supplementary E005 diagnostics from frozen test rows. No additional inference."""

from collections import Counter, defaultdict
from itertools import groupby
from statistics import mean
import gzip
import json
import math
import re

from evaluate import fraction, localization
from protocol import hashfile, jobs, rank, require, sha, VISUAL


def neighbors(i):
    row, col = divmod(i, 24)
    return {
        y * 24 + x
        for y in range(max(0, row - 1), min(24, row + 2))
        for x in range(max(0, col - 1), min(24, col + 2))
        if (x, y) != (col, row)
    }


NEAR = [neighbors(i) for i in range(576)]


def adjacent(order):
    """Counts of picks with an earlier 8-neighbor in the current prefix."""
    seen, n, out = set(), 0, {}
    for step, i in enumerate(order, 1):
        n += not NEAR[i].isdisjoint(seen)
        seen.add(i)
        if step in (32, 64, 192):
            out[step] = n
    return out


def first_change(counts, dyn, same, step, mask):
    """At the first change a static winner outside the covered neighborhood cannot lose."""
    counts["n"] += 1
    if step is None:
        return
    j = step - 1
    old, new = same[j], dyn[j]
    counts["changed"] += 1
    neighbor = not NEAR[old].isdisjoint(same[:j])
    require(neighbor, "first displaced cell had no earlier neighbor")
    counts["neighbor"] += int(neighbor)
    if mask is None:
        return
    membership = {
        (True, True): "both",
        (True, False): "left_only",
        (False, True): "right_only",
        (False, False): "neither",
    }
    counts[membership[new in mask, old in mask]] += 1
    counts["displaced_target_returns"] += old in mask and old in dyn[j + 1 :]
    counts["replacement_target_absent_in_ST"] += new in mask and new not in same


def decompose(new, old, new_cut, old_cut):
    """Symmetric average over changing score first and changing cutoff first."""
    change = (new > new_cut) - (old > old_cut)
    score = ((new > new_cut) - (old > new_cut) + (new > old_cut) - (old > old_cut)) / 2
    return score, change - score


def proximity(delta):
    """Post hoc precision diagnostic only. It never sets an alarm or alters a threshold."""
    if delta == 0.0:
        return "equal"
    if abs(delta) < 1e-6:
        return "near_above" if delta > 0 else "near_below"
    return "far"


def band(delta):
    return (
        "gain_ge_5pp"
        if delta >= 0.05
        else "loss_ge_5pp"
        if delta <= -0.05
        else "within_5pp"
    )


def transition(counts, left, right):
    counts["n"] += 1
    counts["both"] += left and right
    counts["left_only"] += left and not right
    counts["right_only"] += right and not left
    counts["neither"] += not left and not right


def moves(row):
    require(
        row["n"] == sum(row[k] for k in ("both", "left_only", "right_only", "neither")),
        "transition denominator",
    )
    return dict(
        n=row["n"],
        both=row["both"],
        left_only=row["left_only"],
        right_only=row["right_only"],
        neither=row["neither"],
        net=row["left_only"] - row["right_only"],
    )


def trace_iter(folder, test):
    for blob in sorted(folder.glob("*.jsonl.gz")):
        require(test["shards"][blob.name] == hashfile(blob), "test predictions drifted")
        with gzip.open(blob) as f:
            for i, group in groupby(map(json.loads, f), key=lambda r: r["id"]):
                predictions = list(group)
                require(
                    len(predictions) == len(test["labels"])
                    and {r["arm"] for r in predictions} == set(test["labels"]),
                    "incomplete image",
                )
                yield i, {r["arm"]: r for r in predictions}, blob.name


def estimate(numbers):
    return mean(numbers) if numbers else None


def error_pair(alarms, a, b):
    return (
        "left_only"
        if alarms[a] and not alarms[b]
        else (
            "right_only"
            if alarms[b] and not alarms[a]
            else "both"
            if alarms[a]
            else "neither"
        )
    )


def subgroup(sample):
    if not sample["gold"]:
        return ("normal",)
    return ("positive", "micro") if sample["micro"] else ("positive", "other_positive")


def analyze(ds, cal, test, folder, tables, private):
    """Cross-tabulate evidence retention, alarms and matched-weight differences."""
    _, queries = jobs(ds, "test")
    samples = {q["id"]: q for q in queries}
    seen = set()
    diag = test["diagnostics"]
    reference = "ST_match" if "ST_match" in test["labels"] else "ST"
    coverage = defaultdict(lambda: defaultdict(list))
    orders = defaultdict(lambda: defaultdict(list))
    pairs, strata, joint = (
        defaultdict(Counter),
        defaultdict(Counter),
        defaultdict(Counter),
    )
    readout, loc = defaultdict(Counter), defaultdict(list)
    components, events = defaultdict(list), {}
    divergence = defaultdict(Counter)
    margins = defaultdict(Counter)
    checks = Counter()
    for i, raw, shard in trace_iter(folder, test):
        require(i not in seen, "duplicate ID")
        seen.add(i)
        sample = samples[i]
        cat = sample["category"]
        weights = raw["AN"]["anomaly"]
        scores = {m: r["yes"] - r["no"] for m, r in raw.items()}
        scores[VISUAL] = max(weights)
        thresholds = {m: c["value"] for m, c in cal["cuts"][cat].items()}
        alarm = {m: s > thresholds[m] for m, s in scores.items()}
        for m, s in scores.items():
            checks[m, "tie"] += s == thresholds[m]
            if m != VISUAL:
                bucket = proximity(s - thresholds[m])
                for group in ("all", *subgroup(sample)):
                    margins[m, group][bucket] += 1
            checks[m, "pos" if sample["gold"] else "neg"] += alarm[m]
            if sample.get("micro"):
                checks[m, "micro"] += alarm[m]
        if sample["gold"]:
            target = sample["target"]
            mask = set(target[0])
            token_auc = localization(weights, target)
            for group in subgroup(sample):
                loc[group].append(
                    (
                        token_auc,
                        raw["AN"]["selection_order"][0] in mask,
                        alarm[VISUAL],
                        alarm["AN"],
                    )
                )
            if sample.get("micro"):
                checks["micro_targets"] += len(mask)
        same = raw[reference]["selection_order"]
        dyn = raw["DY"]["selection_order"]
        first = next(
            (j for j, (a, b) in enumerate(zip(dyn, same, strict=True), 1) if a != b),
            None,
        )
        for group in ("all", *subgroup(sample)):
            target_set = mask if sample["gold"] and group != "all" else None
            first_change(divergence[group], dyn, same, first, target_set)
        area, full, state = {}, {}, {}
        for group in ["all", "micro"] if sample.get("micro") else ["all"]:
            prior = 0
            for k in (32, 64, 192):
                a, b = set(dyn[:k]), set(same[:k])
                p = orders[group, k]
                p["jaccard"].append(len(a & b) / len(a | b))
                p["different"].append(a != b)
                p["first"].append(first is not None and prior < first <= k)
                p["unchanged"].append(first is None)
                p["prefix_different"].append(first is not None and first <= k)
                if first is not None:
                    p["first_step"].append(first)
                prior = k
        for m, r in raw.items():
            w = r["raw"].strip().lower()
            valid = bool(re.fullmatch(r"(yes|no)[.!]?", w)) and r["stop"] != "limit"
            z = readout[m]
            z["valid"] += valid
            z["yes"] += valid and w.startswith("yes")
            z["correct"] += valid and w.startswith("yes") == sample["gold"]
            z["s_gt_zero"] += scores[m] > 0
            z["low_mass"] += math.exp(r["yes"]) + math.exp(r["no"]) < 0.5
            z["n"] += 1
            if not sample["gold"]:
                continue
            dense = m == "D"
            order = r["selected"] if dense else r["selection_order"]
            adj = {} if dense else adjacent(order)
            for k in (576,) if dense else (32, 64, 192):
                selected = set(order[:k])
                share = fraction(target, selected)
                retained = mask <= selected
                hit = not mask.isdisjoint(selected)
                if k == len(order):
                    area[m], full[m] = share, retained
                    state[m] = "all" if retained else "partial" if hit else "none"
                    cc = [fraction(t["grid"], selected) for t in sample["components"]]
                    if len(cc) >= 2:
                        for group in subgroup(sample):
                            components[m, group].append(
                                (mean(v > 1e-8 for v in cc), mean(v >= 0.5 for v in cc))
                            )
                for group in subgroup(sample):
                    a = coverage[m, group, k]
                    a["area"].append(share)
                    a["hit"].append(hit)
                    a["full"].append(retained)
                    if not dense:
                        a["adjacent"].append(adj[k] / k)
                    if k == len(order):
                        a["full_miss"].append(retained and not alarm[m])
                        a["hit_miss"].append(hit and not alarm[m])
                        a["miss"].append(not alarm[m])
                        a["no_hit_tp"].append(not hit and alarm[m])
        for group in subgroup(sample):
            for left, right in [("DY", m) for m in scores if m != "DY"] + [
                (VISUAL, "AN"),
                ("ST", "V"),
                ("AN", "V"),
            ]:
                for product in ("ALL", cat):
                    a = pairs[group, product, left, right]
                    transition(a, alarm[left], alarm[right])
                    if VISUAL not in (left, right):
                        score, cut = decompose(
                            scores[left],
                            scores[right],
                            thresholds[left],
                            thresholds[right],
                        )
                        a["score"] += score
                        a["threshold"] += cut
            if sample["gold"]:
                a = strata[group, band(area["DY"] - area[reference])]
                transition(a, alarm["DY"], alarm[reference])
                a["d_area"] += area["DY"] - area[reference]
                paired = joint[group, state["DY"], state[reference]]
                transition(paired, alarm["DY"], alarm[reference])
                if not (alarm["DY"] or alarm[reference]):
                    paired["dense"] += alarm["D"]
                    paired["visual"] += alarm[VISUAL]
                    if not any(alarm[m] for m in raw):
                        paired["all_missed"] += 1
                        paired["only_visual"] += alarm[VISUAL]
        role = None
        outcome = error_pair(alarm, "DY", reference)
        if sample.get("micro"):
            if outcome == "left_only":
                role = "micro_DY_only"
            elif outcome == "right_only":
                role = "micro_ST_only"
            elif outcome == "neither" and full["DY"] and full[reference]:
                role = "micro_both_full_both_missed"
            elif outcome == "neither" and alarm[VISUAL]:
                role = "micro_both_missed_Amax_hit"
        elif not sample["gold"] and outcome in ("left_only", "right_only"):
            role = (
                "normal_DY_only_FP" if outcome == "left_only" else "normal_ST_only_FP"
            )
        if role:
            key = (cat, role)
            if key not in events or rank(sample) < events[key][0]:
                token = sha(i.encode())[:16]
                entry = dict(
                    dataset=ds,
                    category=cat,
                    event=role,
                    case_key=token,
                    dy_area=area.get("DY"),
                    st_area=area.get(reference),
                    dy_s=scores["DY"],
                    dy_t=thresholds["DY"],
                    st_s=scores[reference],
                    st_t=thresholds[reference],
                    amax_alarm=int(alarm[VISUAL]),
                    first_step=first,
                )
                events[key] = (
                    rank(sample),
                    entry,
                    dict(
                        id=i,
                        shard=shard,
                        key=token,
                        image_sha256=sample["sha256"],
                        dataset=ds,
                    ),
                )
    n = len(samples)
    require(seen == set(samples), "wrong cohort")
    for m, rec in test["metrics"].items():
        for field, key in (("tp", "pos"), ("fp", "neg"), ("micro_tp", "micro")):
            require(
                sum(c[field] for c in rec["categories"].values()) == checks[m, key],
                "alarm drift",
            )
        z = readout[m]
        if m != VISUAL:
            require(
                z["n"] == n
                and abs(z["correct"] / n - diag[m]["natural_accuracy"][0]) < 1e-12
                and abs((n - z["valid"]) / n - diag[m]["invalid_answer"][0]) < 1e-12,
                "readout drift",
            )
        tables["readout"].append(
            dict(
                dataset=ds,
                arm=m,
                n=n,
                exactly_at_cutoff=checks[m, "tie"],
                at_cutoff_rate=checks[m, "tie"] / n,
                natural_yes=z.get("yes"),
                natural_correct=z.get("correct"),
                invalid=n - z["valid"] if m != VISUAL else None,
                s_gt_zero=z.get("s_gt_zero"),
                yes_no_mass_lt_half=z.get("low_mass"),
            )
        )
    for (m, group), margin in sorted(margins.items()):
        if group == "all":
            require(
                sum(margin.values()) == n and margin["equal"] == checks[m, "tie"],
                "cutoff tie drift",
            )
        tables["threshold_proximity"].append(
            dict(
                dataset=ds,
                arm=m,
                group=group,
                n=sum(margin.values()),
                epsilon=1e-6,
                equal=margin["equal"],
                near_above=margin["near_above"],
                near_below=margin["near_below"],
                at_or_beyond_epsilon=margin["far"],
            )
        )
    for (m, group, k), x in sorted(coverage.items()):
        if m != "D" and group != "other_positive":
            for field, flag in (
                ("area", "area"),
                ("hit", "hit"),
                ("full", "full_grid"),
            ):
                value, size = diag[m][f"{group}_top{k}_{flag}"]
                require(
                    size == len(x[field]) and abs(value - mean(x[field])) < 1e-12,
                    "prefix drift",
                )
        final = k in (192, 576)
        tables["coverage"].append(
            dict(
                dataset=ds,
                arm=m,
                group=group,
                prefix=k,
                n=len(x["hit"]),
                area=mean(x["area"]),
                any_hit=sum(x["hit"]),
                all_cells=sum(x["full"]),
                earlier_neighbor_share=estimate(x["adjacent"]),
                misses=sum(x["miss"]) if final else None,
                full_but_missed=sum(x["full_miss"]) if final else None,
                hit_but_missed=sum(x["hit_miss"]) if final else None,
                no_hit_but_detected=sum(x["no_hit_tp"]) if final else None,
            )
        )
        if final:
            comp = components[m, group]
            hit, half = list(zip(*comp)) if comp else ([], [])
            if group == "positive" and comp:
                require(
                    abs(diag[m]["multi_hit"][0] - mean(hit)) < 1e-12
                    and abs(diag[m]["multi_half"][0] - mean(half)) < 1e-12
                    and diag[m]["multi_hit"][1] == len(comp),
                    "component drift",
                )
            tables["components"].append(
                dict(
                    dataset=ds,
                    arm=m,
                    group=group,
                    n=len(x["hit"]),
                    multi_n=len(comp),
                    mean_any_component_share=estimate(hit),
                    mean_half_component_share=estimate(half),
                )
            )
    for group, values in sorted(loc.items()):
        valid = [v[0] for v in values if v[0] is not None]
        if group != "other_positive" and valid:
            require(
                abs(mean(valid) - diag[VISUAL][group + "_token_auroc"][0]) < 1e-12,
                "localization drift",
            )
        tables["localization"].append(
            dict(
                dataset=ds,
                group=group,
                n=len(values),
                valid=len(valid),
                one_class=len(values) - len(valid),
                token_auroc=estimate(valid),
                max_in_target=sum(v[1] for v in values),
                max_on_target_but_Amax_missed=sum(v[1] and not v[2] for v in values),
                max_on_target_but_AN_missed=sum(v[1] and not v[3] for v in values),
            )
        )
    for group, info in sorted(divergence.items()):
        labeled = group not in ("normal", "all")
        if labeled:
            require(
                info["changed"]
                == sum(info[k] for k in ("right_only", "left_only", "both", "neither")),
                "first-change target accounting",
            )
        tables["first_change"].append(
            dict(
                dataset=ds,
                group=group,
                n=info["n"],
                changed=info["changed"],
                displaced_has_earlier_neighbor=info["neighbor"],
                target_ST_only=info["right_only"] if labeled else None,
                target_DY_only=info["left_only"] if labeled else None,
                both_target=info["both"] if labeled else None,
                neither_target=info["neither"] if labeled else None,
                displaced_target_returns=info["displaced_target_returns"]
                if labeled
                else None,
                replacement_target_absent_in_ST=info["replacement_target_absent_in_ST"]
                if labeled
                else None,
            )
        )
    for (group, k), x in sorted(orders.items()):
        for flag, metric in (
            ("jaccard", "jaccard_vs_same_weight_ST"),
            ("different", "different_set"),
            ("first", "first_change_in_block"),
        ):
            require(
                abs(mean(x[flag]) - diag["DY"][f"{group}_top{k}_{metric}"][0]) < 1e-12,
                "order trajectory drift",
            )
        tables["order"].append(
            dict(
                dataset=ds,
                group=group,
                same_weight=reference,
                prefix=k,
                n=len(x["first"]),
                jaccard=mean(x["jaccard"]),
                sets_differ=sum(x["different"]),
                first_in_block=sum(x["first"]),
                prefix_order_different=sum(x["prefix_different"]),
                identical_order_192=sum(x["unchanged"]),
                changed_n_192=len(x["first_step"]),
                first_step_mean_if_changed_192=estimate(x["first_step"]),
            )
        )
    for (group, category, a, b), row in sorted(pairs.items()):
        data = moves(row)
        if category == "ALL" and a == "DY" and group != "other_positive":
            expected = test["moves"][b][group]
            require(
                (data["left_only"], data["right_only"], data["n"])
                == (expected["dy_only"], expected["other_only"], expected["n"]),
                "pairing drift",
            )
        if VISUAL not in (a, b):
            require(
                row["score"] + row["threshold"] == data["net"], "alarm decomposition"
            )
        tables["transitions"].append(
            dict(
                dataset=ds,
                group=group,
                category=category,
                left=a,
                right=b,
                **data,
                score_term=row.get("score"),
                threshold_term=row.get("threshold"),
            )
        )
    for group in ("positive", "micro", "other_positive"):
        for name in ("gain_ge_5pp", "within_5pp", "loss_ge_5pp"):
            z = strata[group, name]
            tables["area_changes"].append(
                dict(
                    dataset=ds,
                    group=group,
                    band=name,
                    **moves(z),
                    mean_area_delta=z["d_area"] / z["n"] if z["n"] else None,
                )
            )
        jointly = Counter()
        for a in ("none", "partial", "all"):
            for b in ("none", "partial", "all"):
                pair = joint[group, a, b]
                jointly.update(pair)
                tables["retention_pairs"].append(
                    dict(
                        dataset=ds,
                        group=group,
                        dy_coverage=a,
                        st_coverage=b,
                        **moves(pair),
                        neither_but_D=pair["dense"],
                        neither_but_Amax=pair["visual"],
                        missed_all_llm=pair["all_missed"],
                        only_Amax=pair["only_visual"],
                    )
                )
        require(
            moves(jointly) == moves(pairs[group, "ALL", "DY", reference]),
            "joint denominator drift",
        )
    for _, event, locator in sorted(events.values()):
        tables["cases"].append(event)
        private.append(locator)
