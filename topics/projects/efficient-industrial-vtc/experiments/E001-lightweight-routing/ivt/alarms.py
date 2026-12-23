"""Re-score only the E006 timing cohort, preserving the historical and common thresholds."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np

from bank import historical_cutoff
from bank.audit import ranking
from .estimates import csv_write, paired_binary
from .spec import RUNS, read
from .tables import admit, design, pair_rows
from .timing import ALL

ARM_NAMES = {k: a.method for k, a in ALL.items()} | {"full": "D"}
RULES = ("generated", "common", "zero")


def decision(r, image, rule):
    if rule == "generated":
        raw = r["raw_response"].strip().casefold()
        return {"yes": 1, "no": 0}.get(raw)
    if rule == "period":
        value = re.fullmatch("(yes|no)\\.?", r["raw_response"].strip().casefold())
        return int(value[1] == "yes") if value else None
    if rule == "zero":
        return int(r["s"] > 0)
    assert rule in ("common", "old")
    method, k = (ARM_NAMES[r["arm"]], r["k"]) if rule == "old" else ("D", 576)
    cutoff = historical_cutoff(method, image["source"], image["category"], k)
    if cutoff is None:
        raise ValueError("No historical threshold")
    return int(r["s"] > cutoff)


def outputs(rows, images, rule):
    assert [r["id"] for r in rows] == [s["id"] for s in images]
    assert all(not r["fixed"] and r["stop"] in ("limit", "eos") for r in rows)
    return [decision(r, im, rule) for r, im in zip(rows, images, strict=True)]


def summary(rows, images, rule):
    pred = outputs(rows, images, rule)
    pos = np.array([r["gold"] for r in images], dtype=bool)
    micro = np.array([r["micro"] if r["gold"] else False for r in images], dtype=bool)
    assert all(im["micro"] == (im["fraction"] < .0025) for im in images if im["gold"])
    yes = np.array([ans == 1 for ans in pred])
    no = np.array([ans == 0 for ans in pred])
    score = np.array([r["s"] for r in rows])
    cnt = dict(n=len(pred), positive=int(pos.sum()), normal=int((~pos).sum()),
               micro_n=int(micro.sum()), micro_tp=int((yes & micro).sum()) if micro.any() else None,
               invalid=len(pred)-int((yes | no).sum()), correct=int(((yes & pos) | (no & ~pos)).sum()),
               tp=int((yes & pos).sum()), tn=int((no & ~pos).sum()), fp=int((yes & ~pos).sum()),
               fn=int((no & pos).sum()), equal_zero=int((score == 0).sum()),
               near_zero=int((np.abs(score) <= .0001).sum()))
    if rule in ("common", "old"):
        cuts = np.array([historical_cutoff("D" if rule == "common" else ARM_NAMES[r["arm"]],
                                          im["source"], im["category"], 576 if rule == "common" else r["k"])
                         for r, im in zip(rows, images, strict=True)])
        cnt["equal_cut"] = int((score == cuts).sum())
        cnt["near_cut"] = int((np.abs(score-cuts) <= .0001).sum())
    assert cnt["n"] == cnt["tp"] + cnt["tn"] + cnt["fp"] + cnt["fn"] + cnt["invalid"]
    if rule == "common" and len({r["source"] for r in images}) == 1 and len(set(pos)) == 2:
        cnt["pooled_auroc"], cnt["pooled_ap"] = ranking(pos, score)
    return cnt


def compare(a, b, images, weights, rule):
    actual = [r["gold"] for r in images]
    ref = outputs(a, images, rule)
    cand = outputs(b, images, rule)
    hits = lambda v: [int(l == r) for l, r in zip(v, actual, strict=True)]
    stats = paired_binary(hits(ref), hits(cand), weights)
    normal = [i for i, y in enumerate(actual) if not y]
    wrong_alarm = lambda v: [int(v[i] == 1) for i in normal]
    alarm = paired_binary(wrong_alarm(ref), wrong_alarm(cand), weights[:, normal])
    stats.update(fp_ref=alarm["full"], fp_cand=alarm["cand"], new_fp=alarm["regained"],
                 suppressed_fp=alarm["lost"], fp_delta=alarm["delta"], fp_lo=alarm["lo"], fp_hi=alarm["hi"])
    return stats


def stability(a, b, images):
    assert len(a) == len(b) == len(images)
    for u, v in zip(a, b, strict=True):
        assert u["id"] == v["id"] and u["input_hash"] == v["input_hash"]
    counts = {key: sum(x[key] != y[key] for x, y in zip(a, b, strict=True))
              for key in ("first_hash", "option_logits", "first_id", "generated_ids", "selected_sha", "s",
                          "position_hash", "visual_hash")}
    counts["max_s_diff"] = max(abs(x["s"]-y["s"]) for x, y in zip(a, b, strict=True))
    rules = list(RULES)
    old = {"full", "P61-160510-3", "AP192-3"}
    if a[0]["arm"] in old and b[0]["arm"] in old:
        rules.append("old")
    for rule in rules:
        counts[rule+"_changes"] = sum(x != y for x, y in zip(outputs(a, images, rule),
                                                              outputs(b, images, rule), strict=True))
    if a[0]["selected"] is not None and b[0]["selected"] is not None:
        jac = []
        replaced = []
        for x, y in zip(a, b, strict=True):
            left, right = set(x["selected"]), set(y["selected"])
            jac.append(len(left & right) / len(left | right))
            replaced.append(len(left - right))
        counts.update(mean_iou=np.mean(jac), min_iou=min(jac), max_removed=max(replaced))
    return dict(n=len(a), **counts)


def load():
    groups, _ = admit(["legacy"])
    first, reverse = {}, {}
    for key, jobs in groups.items():
        if key.fixed:
            continue
        full, short, owners, _, _ = pair_rows(key, jobs)
        assert np.array_equal(owners, np.repeat(np.arange(100), 2))
        for phase, pairs in enumerate((first, reverse)):
            pairs[key.projection, key.candidate] = (full[phase::2], short[phase::2])
    assert len(first) == len(reverse) == 50
    return first, reverse


def analyze(out):
    first, reverse = load()
    images, weights = design("legacy")
    choices = read(RUNS / "matrix/scales.json")["choices"]
    aggregates, transitions, repeats = [], [], []
    pairings = {}
    for (col, name), (f, c) in first.items():
        for side, obs, back in zip(("full", name), (f, c), reverse[col, name], strict=True):
            for source in ("all", "VisA", "MVTec", "KSDD2"):
                idx = [i for i, r in enumerate(images) if source in ("all", r["source"])]
                rules = [*RULES, "period"]
                if side in ("full", "P61-160510-3", "AP192-3"):
                    rules.append("old")
                for rule in rules:
                    row = summary([obs[i] for i in idx], [images[i] for i in idx], rule)
                    aggregates.append(dict(projection=col, pair=name, arm=side, source=source, rule=rule, **row))
            repeats.append(dict(check="reverse", projection=col, pair=name, side=side,
                                **stability(obs, back, images)))
            if col == "last":
                other = first["all", name][int(side != "full")]
                repeats.append(dict(check="projection", projection="last/all", pair=name, side=side,
                                    **stability(obs, other, images)))
        arm = ALL[name]
        pairings[col, "full", name] = f, c
        if arm.method == "resize":
            continue
        refs = [choices[col + "." + name]["arm"], "uniform-" + str(arm.divisor)]
        if arm.method in ("P61-160510", "merger-only"):
            refs.append("AP192-" + str(arm.divisor))
        if arm.method in ("vs_fast", "vs_mean"):
            other = "vs-" + str(arm.divisor)
            refs.append(other)
            repeats.append(dict(check="selector", projection=col, pair=name, side=other,
                                **stability(first[col, other][1], c, images)))
        for ref in refs:
            if ref != name:
                pairings[col, ref, name] = first[col, ref][1], c
    for (column, ref, candidate), (a, b) in pairings.items():
        for rule in RULES:
            transitions.append(dict(projection=column, ref=ref, candidate=candidate, rule=rule,
                                    **compare(a, b, images, weights, rule)))
    csv_write(out / "binary.csv", aggregates)
    csv_write(out / "binary-pairs.csv", transitions)
    csv_write(out / "binary-agreement.csv", repeats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    analyze(p.parse_args().out)
