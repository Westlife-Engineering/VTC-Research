"""D6z. Frozen tower-only heads, seed and acquisition-control stability."""

import json

import numpy as np
import torch

from common import EXPAND, PRODUCTS, OUT, parent_file, save
from bias.pair_score import summary, sample_groups
from synth.visibility import inputs, extract, aggregate


def zscores(v):
    return (v - v[:16].mean()) / v[:16].std()


def bootstrap(data, products, name, reference):
    # Within each product resample visible-hidden pairs; separately resample
    # positives/negatives for paired AUROC. Keep original per-product weights.
    rng = np.random.default_rng(32749)
    n = 5000
    draws = np.zeros((n, 3))
    cases = []
    for p in products:
        groups, arms = data[p]
        a, b = arms[name], arms[reference]
        pos, neg = groups["pos"], groups["neg"]
        ix = rng.choice(pos, (n, len(pos), 1))
        iy = rng.choice(neg, (n, 1, len(neg)))

        def au(x):
            d = x[ix] - x[iy]
            return ((d > 0) + 0.5 * (d == 0)).mean((1, 2))

        draws[:, 0] += (au(a) - au(b)) / len(products)
        visible = groups["ix"]

        def match(x):
            diff = x[visible] - x[-len(visible) :]
            return (diff > 0) + 0.5 * (diff == 0)

        paired = match(a) - match(b)
        cases.extend(paired)
        for i, v in enumerate((paired, paired[groups["close"]]), 1):
            draws[:, i] += rng.choice(v, (n, len(v))).sum(1)
    cases = np.array(cases)
    return dict(
        win_only=int((cases > 0).sum()),
        loss_only=int((cases < 0).sum()),
        ci=np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
    )


@torch.inference_mode()
def main():
    prior, *more = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    runs = json.loads(parent_file(prior, "config.json").read_text())["parent_run_ids"]
    records, experiments, base = inputs(runs)
    learned = [item for item in experiments if item[0] == "d3.vision"]
    for run in more:
        settings = json.loads(parent_file(run, "settings.json").read_text())
        assert settings["features"] == "vision"
        learned.append(("d3." + str(settings["seed"]), run, settings))
    assert [v[2]["seed"] for v in learned] == [32749, 32750, 32751]
    table, values = {}, {}
    for p, parts in records.items():
        rows, hidden, groups = sample_groups(p)
        seq = rows + hidden
        feature = [np.load(parts[k][1]) for k in ("manifest", "visibility")]
        ids = parts["manifest"][0] + parts["visibility"][0]
        assert ids == [r["id"] for r in seq]
        v = extract(np.concatenate(feature), learned)
        arms = {}
        for i, (prefix, _, _) in enumerate(learned):
            for arm in ("position", "delta", "absolute", "paired"):
                arms[f"{arm}_{i}"] = v[prefix + "." + arm].astype(float)
        old = json.loads(parent_file(prior, p + ".json").read_text())["scores"]
        assert np.max(abs(arms["delta_0"] - np.array(old["d3.vision.delta"][: len(ids)]))) < 1e-4
        for side in (392, 672):
            tab = json.loads(parent_file(base, f"pairs-{p}-{side}.json").read_text())
            assert tab["ids"] + tab["controls"] == ids
            j = tab["columns"].index("b20p.near")
            arms["b20_" + str(side)] = np.asarray(tab["x"] + tab["h"])[:, j]
        arms["avg_delta"] = np.mean([zscores(arms[f"delta_{i}"]) for i in range(3)], 0)
        for side in (392, 672):
            arms["fused_" + str(side)] = (arms["avg_delta"] + zscores(arms["b20_" + str(side)])) / 2
        values[p] = groups, arms
        save(p + ".json", dict(ids=ids, values={k: v.tolist() for k, v in arms.items()}))
        table[p] = {arm: summary(x[: len(rows)], x[len(rows) :], **groups) for arm, x in arms.items()}
    out = dict(products=table, contrasts={})
    for split, products in [("all", PRODUCTS + EXPAND), ("expand", EXPAND)]:
        d = out[split] = aggregate(table, products)
        print(split, "AUC micro FP n win near_n near_win")
        for name, r in d.items():
            print(name, *[round(r[k], 4) for k in ("auc", "micro", "fp", "n", "win", "near_n", "near_win")])
    for side in (392, 672):
        ref = "b20_" + str(side)
        for arm in ("avg_delta", "fused_" + str(side)):
            out["contrasts"][arm + "-" + ref] = bootstrap(values, PRODUCTS + EXPAND, arm, ref)
    print(out["contrasts"])
    save("summary.json", out)


if __name__ == "__main__":
    main()
