"""Fixed strata, paired diagnostics and support stability for disconnected and contiguous masks."""

import csv
from collections import defaultdict
import numpy as np
from common import parent_file, save
from scorecard import parents, table, read
from contrast.score import P
from dose.regions import DEFS
from dose.spot_plan import ARMS

FLAGS = (
    "label",
    "tiny",
    "alert",
    "called",
    "early",
    "far",
    "guard",
    "large",
    "feasible",
    "both",
    "each",
    "every",
    "all_half",
    "total",
    "either",
    "multi",
)


def rows(job, key):
    items = list(csv.DictReader(parent_file(job, key + ".csv").open()))
    for r in items:
        for k in FLAGS:
            if k in r:
                r[k] = r[k] == "True"
        for k in ("cover", "mincover", "size", "half", "count", "hit"):
            if r.get(k):
                r[k] = float(r[k])
    return items


def strata(r):
    for size in ("all", "tiny" if r["tiny"] else "other"):
        suffix = "far" if r["far"] else "near"
        for stage in ("all", suffix, ("early_" if r["early"] else "rest_") + suffix):
            yield size, stage


def main():
    job = parents()[0]
    records = rows(job, "full")
    info = rows(job, "regions")
    cases = rows(job, "cases")
    pool = defaultdict(list)
    for r in records:
        for level, stage in strata(r):
            if not r["label"] and level != "all":
                continue
            pool[level, stage, r["arm"]].append(r)
    overall = []
    for (size, stage, key), a in pool.items():
        pos = [r for r in a if r["label"]]
        if not pos:
            continue
        overall.append(
            dict(
                size=size,
                stage=stage,
                arm=key,
                n=len(pos),
                negative=len(a) - len(pos),
                calls=sum(r["called"] for r in a),
                fp=sum(r["alert"] and not r["label"] for r in a),
                trigger=sum(r["guard"] for r in a),
                alert=sum(r["alert"] for r in pos),
                hit=sum(r["hit"] for r in pos),
                half=sum(r["half"] for r in pos),
                cover=np.mean([r["cover"] for r in pos]),
            )
        )
    table("alerts.csv", overall)
    index = {(r["id"], r["rule"], r["arm"]): r for r in cases}
    assert len(index) == len(cases)
    pools = defaultdict(list)
    for r in info:
        for size, stage in strata(r):
            rules = [r["rule"]]
            if r["rule"] == "main":
                rules += ["separated"]
            for rule in rules:
                pools[rule, size, stage, "all"].append(r)
                if (
                    rule in ("main", "separated", "ends")
                    and stage in ("all", "early_far")
                    and size == "all"
                ):
                    pools[rule, size, stage, r["product"]].append(r)
    freq = []
    summary = []
    comparison = []
    counts = ("either", "both", "each", "every", "all_half", "total")
    for (rule, size, stage, p), items in pools.items():
        sub = [r for r in items if r["multi"] and (rule != "separated" or r["large"])]
        head = dict(rule=rule, size=size, stage=stage, product=p, den=len(items), n=len(sub))
        freq.append(
            dict(
                **head,
                triple=sum(r["count"] > 2 for r in sub),
                large=sum(r["large"] for r in sub),
                beyond_budget=sum(not r["feasible"] for r in sub),
                guard=sum(r["guard"] for r in sub)
            )
        )
        if not sub:
            continue
        value = lambda arm: [index[r["id"], r["rule"], arm] for r in sub]
        ref = value("mix")
        for arm in ARMS:
            current = value(arm)
            headarm = dict(**head, arm=arm)
            summ = {k: sum(r[k] for r in current) for k in counts}
            summary.append(
                dict(
                    **headarm,
                    alert=sum(r["alert"] for r in current),
                    **summ,
                    over_without_both=sum(r["total"] and not r["both"] for r in current),
                    half_missed=sum(r["total"] and not r["each"] for r in current),
                    mincover=np.mean([r["mincover"] for r in current]),
                    cover=np.mean([r["cover"] for r in current])
                )
            )
            if arm == "mix" or rule not in ("main", "separated", "ends", "quarter", "halves", "pca"):
                continue
            for metric in ("both", "each", "total"):
                pairs = list(zip(current, ref, strict=True))
                good = lambda r: r[metric]
                up = sum(good(a) and not good(b) for a, b in pairs)
                down = sum(good(b) and not good(a) for a, b in pairs)
                shared = sum(a["alert"] and b["alert"] for a, b in pairs)
                solo = sum(good(a) and not b["alert"] for a, b in pairs)
                other = sum(good(b) and not a["alert"] for a, b in pairs)
                comparison.append(
                    dict(
                        **headarm,
                        metric=metric,
                        common=shared,
                        gain=up,
                        loss=down,
                        common_gain=up - solo,
                        common_loss=down - other,
                        solo=solo,
                        mix_only=other
                    )
                )
    table("size.csv", freq)
    table("quality.csv", summary)
    table("versus_mix.csv", comparison)
    consistency = []
    for rule in DEFS:
        primary = "main" if rule in DEFS[:6] else "ends"
        if rule == primary:
            continue
        for arm in ARMS:
            for stage in ("all", "early_far"):

                def get(k):
                    return {
                        v["id"]: v
                        for v in cases
                        if v["rule"] == k
                        and v["arm"] == arm
                        and (stage == "all" or v["early"] and v["far"])
                    }

                a = get(primary)
                b = get(rule)
                overlap = set(a) & set(b)
                r = dict(
                    rule=rule,
                    primary=primary,
                    arm=arm,
                    stage=stage,
                    n=len(a),
                    m=len(b),
                    shared=len(overlap),
                )
                for k in ("both", "each", "total"):
                    r[k + "_up"] = sum(b[i][k] and not a[i][k] for i in overlap)
                    r[k + "_down"] = sum(a[i][k] and not b[i][k] for i in overlap)
                consistency.append(r)
    table("consistency.csv", consistency)
    paired = []
    for rule in ("main", "ends", "quarter", "halves", "pca"):
        for r in cases:
            if r["rule"] != rule or r["arm"] != "VH":
                continue
            k = r["id"]
            paired.append(
                dict(
                    product=r["product"],
                    id=k,
                    rule=rule,
                    tiny=r["tiny"],
                    far=r["far"],
                    early=r["early"],
                    guard=r["guard"],
                    gap=r["gap"],
                    size=r["size"],
                    first=r["first"],
                    second=r["second"],
                    separation=r["separation"],
                    **{
                        arm + "." + key: index[k, rule, arm][key]
                        for arm in ARMS
                        for key in ("one", "two", "both", "each", "total", "cover", "mincover")
                    }
                )
            )
    table("paired.csv", paired)
    assert (
        sum(
            r["rule"] == "main"
            and r["size"] == "all"
            and r["stage"] == "all"
            and r["product"] == "all"
            and r["den"] == 275
            for r in freq
        )
        == 1
    )
    save(
        "summary.json",
        dict(
            source=job,
            arms=ARMS,
            reference="mix",
            definitions=DEFS,
            checks="Inputs aligned per id. Gain and loss favor row method relative to mix.",
        ),
    )


if __name__ == "__main__":
    main()
