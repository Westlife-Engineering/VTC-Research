"""Score-only real development reassessment, paired AUROC intervals by product."""

import json

import numpy as np

from common import OUT, EXPAND, PRODUCTS, metrics, parent_file, paired, product_rows, read_jsonl, save


def boot(scores, y):
    rng = np.random.default_rng(32749)
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    ix = rng.choice(pos, (5000, len(pos), 1))
    jx = rng.choice(neg, (5000, 1, len(neg)))
    out = {}
    for name, s in scores.items():
        d = s[ix] - s[jx]
        out[name] = ((d > 0) + 0.5 * (d == 0)).mean((1, 2))
    return out


def assess(run):
    records = read_jsonl(parent_file(run, "scores.jsonl"))
    (product,) = set(r["product"] for r in records)
    assert product in EXPAND + PRODUCTS
    domain = "extension" if product in EXPAND else "manifest"
    rows = product_rows(product, domain, roles=("fit", "dev"))
    paired(records, rows["fit"] + rows["dev"])
    n = len(rows["fit"])
    y = np.array([r["label"] for r in rows["dev"]], dtype=bool)
    tiny = np.array([r["tiny"] for r in rows["dev"]], dtype=bool)
    scores = {
        name: np.asarray([r["scores"][name]["score"] for r in records]) for name in records[0]["scores"]
    }
    if product in PRODUCTS:
        scores["phases"] = np.mean([scores[k] for k in ("k144", "se", "sw", "ne")], axis=0)
    old = json.loads(parent_file(run, "summary.json").read_text())
    aucs = boot({k: v[n:] for k, v in scores.items()}, y)
    result = {}
    base = None
    for name, v in scores.items():
        stat, alerts = metrics(v[n:], y, tiny, v[:n], base)
        if name in old:
            assert stat == old[name]
        if base is None:
            base = alerts
        result[name] = dict(
            stat, mean_minus_arm=np.quantile(aucs["mean"] - aucs[name], [0.025, 0.975]).tolist()
        )
    return product, result


def main():
    ids = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    out = dict(assess(run) for run in ids)
    assert len(out) == len(ids)
    for p, obj in out.items():
        print(p)
        for name, r in obj.items():
            print(
                name,
                *[round(r[k], 4) for k in ["auc", "tp", "micro", "fp"]],
                "mean minus arm CI",
                [round(v, 4) for v in r["mean_minus_arm"]]
            )
    save("summary.json", out)


if __name__ == "__main__":
    main()
