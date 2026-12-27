"""Re-evaluate fixed shape policies at all normal thresholds. No tuning here."""

import csv
import numpy as np
from common import OUT, save, parent_file, expired
from contrast.score import P
from scorecard import read, table, parents
from evidence.verify import groups, mask_pixels
from smalltower.pairs import cutoff_law, gate
from dose.regions import partition
from dose.prefix import single, merge, tangent, normal, BUDGET
from dose.line_plan import front
from dose.prefix_score import evaluate, TASKS

VIEWS = ("280b12.old", "280b12.mix", "shape50.old", "588b12f.old", "784b12f.old")
RULES = ("circle", "axis", "normal", "first512")
ARMS = ("VH", "mix", "wide", "guardWide", "farWide", "588f", "784f")


def generate(pair, grid):
    t = tangent(pair, grid)
    result = []
    for q in (None, t, normal(t)):
        result.append(merge(single(pair[0], grid, q), single(pair[1], grid, q))[0])
    result.append(front(*result[:2]))
    return result


def score(p, plan, fair, checks):
    rows = groups(p)[0][16:]
    positive = np.array([r["label"] for r in rows], bool)
    tiny = np.array([r["label"] and r["tiny"] for r in rows], bool)
    ids = [r["id"] for r in rows]
    config = read(plan)
    with np.load(parent_file(plan, p + ".npz")) as f:
        assert f["ids"].tolist() == ids
        far = f["far"]
        gap = f["gap"]
    with np.load(parent_file(config["fixed"], p + ".npz")) as f:
        scores = {k: f[k + ".score"][: len(rows) + 16] for k in ("mean", "280b12", "588b12f", "784b12f")}
    with np.load(parent_file(config["coords"], p + ".npz")) as f:
        loc = {k: f[k] for k in VIEWS}
    stats = []
    size = (len(rows), len(RULES), len(BUDGET), len(TASKS))
    values = {v: np.zeros(size) for v in VIEWS}
    for i in np.flatnonzero(positive):
        expired()
        r = rows[i]
        y, x = mask_pixels(r["mask_path"], r["mask_sha256"])
        mask = np.sort(y.astype(np.int64) * 1024 + x)
        reg = partition(mask)
        for v in VIEWS:
            g = int(v[:3]) // 14 * 15 if v[0].isdigit() else 840
            orders = generate(loc[v][i], g)
            spill = [
                len(np.setdiff1d(orders[0][:512], orders[1][:n], assume_unique=True)) for n in (2048, 8192)
            ]
            stats.append(dict(product=p, id=ids[i], view=v, spill2048=spill[0], spill8192=spill[1]))
            for j, ordered in enumerate(orders):
                values[v][i, j] = evaluate(ordered, mask, reg, tiny[i])[0]
    out = []
    for arm in ARMS:
        fixed = arm in ("588f", "784f")
        name = arm[:3] + "b12f" if fixed else "mean"
        s = scores[name]
        q, mass = cutoff_law(s[16:][~positive])
        cuts = np.r_[max(s[:16]), q][:, None]
        alert = s[None, 16:] > cuts
        if fixed:
            calls = np.zeros_like(alert)
            v = values[name + ".old"][None]
        else:
            x = scores["280b12"][None, 16:]
            extra = (x - 1.5 > cuts) & far
            calls = gate(x, cuts, "r15")
            if arm == "guardWide":
                calls |= extra & (gap <= 1.0)
            if arm in ("wide", "farWide"):
                calls |= extra
            base = "280b12.old" if arm in ("VH", "wide") else "280b12.mix"
            v = np.where(calls[:, :, None, None, None], values["shape50.old"], values[base])
        v = v * alert[:, :, None, None, None]
        if arm in checks:
            test = checks[arm]
            z = test["values"][[test["ids"].index(ids[i]) for i in np.flatnonzero(positive)]]
            np.testing.assert_array_equal(v[0, positive][:, :3], z[:, :3])
            with np.load(parent_file(fair, p + ".npz")) as a:
                np.testing.assert_array_equal(v[:, :, 0, :2, 4][:, tiny], a[test["key"]])
        else:
            np.testing.assert_array_equal(
                v[0, :, 0, 1, 3].sum(),
                checks["guard" if arm == "guardWide" else ("full" if arm == "farWide" else "full_wide")][p],
            )
        for j, rule in enumerate(RULES):
            for h, b in enumerate(BUDGET):
                result = dict(
                    product=p,
                    arm=arm,
                    rule=rule,
                    area=b,
                    n=tiny.sum(),
                    calls=calls[0].sum(),
                    random14_calls=mass @ calls[1:].sum(1),
                )
                for k, key in enumerate(TASKS):
                    response = v[:, :, j, h, k].sum(1)
                    result[key] = response[0]
                    result[key + "_14"] = mass @ response[1:]
                    if key.startswith("tiny_"):
                        result["m14" + key[4:]] = result[key + "_14"] / tiny.sum()
                out.append(result)
    print(p, len(out), flush=True)
    return stats, out


def main():
    plan, fair, original, sweep = parents()[:4]
    check = {}
    for k, key in [
        ("mix", "need.mix.early"),
        ("VH", "need.old.early"),
        ("588f", "588b12f.old.all"),
        ("784f", "784b12f.old.all"),
    ]:
        with np.load(parent_file(original, k + ".npz")) as f:
            check[k] = dict(ids=f["ids"].tolist(), values=f["values"], key=key)
    rows = list(csv.DictReader(parent_file(sweep, "by.csv").open()))
    for k, arm in [("guard", "guardWide"), ("full", "farWide")]:
        check[k] = {r["product"]: float(r["tiny"]) for r in rows if r["arm"] == arm and r["area"] == "2048"}
    # wide retains the near-group VH display, unlike farWide.
    check["full_wide"] = {
        r["product"]: float(r["tiny"]) for r in rows if r["arm"] == "wide" and r["area"] == "2048"
    }
    stats = []
    results = []
    for p in P:
        a, b = score(p, plan, fair, check)
        stats.extend(a)
        results.extend(b)
    table("sets.csv", stats)
    table("by.csv", results)
    macro = []
    for arm in ARMS:
        for rule in RULES:
            for b in BUDGET:
                sample = [r for r in results if (r["arm"], r["rule"], r["area"]) == (arm, rule, b)]
                assert len(sample) == 6
                row = dict(arm=arm, rule=rule, area=b)
                for k in sample[0]:
                    if k in ("product", "arm", "rule", "area"):
                        continue
                    v = [r[k] for r in sample]
                    row[k] = np.mean(v) if k.startswith("m14") else np.sum(v)
                macro.append(row)
    table("macro.csv", macro)
    save(
        "summary.json",
        dict(freeze=plan, prior=original, controls=sweep, verified=True, arms=ARMS, rules=RULES),
    )


if __name__ == "__main__":
    main()
