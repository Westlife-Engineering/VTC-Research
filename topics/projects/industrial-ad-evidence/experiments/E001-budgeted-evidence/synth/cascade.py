"""D7. Frozen 392-first schedule evaluated on cached scores, no timing claim."""

import json
import argparse
import numpy as np

from common import OUT, PRODUCTS, EXPAND, parent_file, save
from bias.pair_score import sample_groups, summary
from synth.fuse import zscores, bootstrap
from synth.visibility import aggregate


def shuffled(plan, low, high, g, n, split):
    # Exchangeability across all same-sized queries of one product. The gate
    # never sees object attributes, dev labels, or matched-control membership.
    rng = np.random.default_rng(32749)
    start = g["nfit"]
    init = np.where(plan, high, low)
    cut = init[:start].max()
    if split:
        chosen = np.stack(
            [np.r_[rng.permutation(plan[start:n]), rng.permutation(plan[n:])] for _ in range(500)]
        )
        assert (chosen[:, : n - start].sum(1) == plan[start:n].sum()).all()
    else:
        chosen = np.stack([rng.permutation(plan[start:]) for _ in range(500)])
    s = np.where(chosen, high[start:], low[start:])
    reassign = np.stack([rng.permutation(plan[:start]) for _ in range(len(chosen))])
    refit = np.where(reassign, high[:start], low[:start]).max(1, keepdims=True)
    vi = g["ix"] - start
    pos = g["pos"] - start
    neg = g["neg"] - start
    gap = s[:, vi] - s[:, n - start :]
    d = s[:, pos, None] - s[:, None, neg]
    return dict(
        refit_fp=float((s[:, neg] > refit).sum(1).mean()),
        refit_micro=float((s[:, pos[g["tiny"][g["pos"]]]] > refit).sum(1).mean()),
        shuffle_auc=float(((d > 0) + 0.5 * (d == 0)).mean()),
        shuffle_win=float((gap > 0).sum(1).mean()),
        shuffle_near=float((gap[:, g["close"]] > 0).sum(1).mean()),
        shuffle_fp=float((s[:, neg] > cut).sum(1).mean()),
        shuffle_micro=float((s[:, pos[g["tiny"][g["pos"]]]] > cut).sum(1).mean()),
    )


def product(run, p, split):
    rows, hidden, g = sample_groups(p)
    raw = json.loads(parent_file(run, p + ".json").read_text())
    assert raw["ids"] == [r["id"] for r in rows + hidden]
    assert len({(r["height"], r["width"]) for r in rows + hidden}) == 1
    z = {k: zscores(np.array(v)) for k, v in raw["values"].items()}
    return analyze(rows, hidden, g, z, p, split)


def analyze(rows, hidden, g, z, p, split):
    ids = [r["id"] for r in rows + hidden]
    first = z["b20_392"]
    delta = np.mean([z[f"delta_{i}"] for i in range(3)], 0)
    position = np.mean([z[f"position_{i}"] for i in range(3)], 0)
    targets = dict(b20=z["b20_672"], position=position, delta=delta, mix=(delta + position) / 2)
    plans = dict(
        always=np.ones_like(first, dtype=bool), mid=(first >= 0.5) & (first <= 2.5), high=first > 1.0
    )
    n = len(rows)
    vals = {"stop": first}
    obj = {"stop": summary(first[:n], first[n:], **g)}
    for head, teacher in targets.items():
        high = (first + teacher) / 2
        for key, pick in plans.items():
            name = head + "." + key
            out = np.where(pick, high, first)
            vals[name] = out
            scores = summary(out[:n], out[n:], **g)
            scores.update(
                dev_calls=int(pick[16:n].sum()),
                hidden_calls=int(pick[n:].sum()),
                fit_calls=int(pick[:16].sum()),
            )
            if key != "always":
                scores.update(shuffled(pick, first, high, g, n, split))
            obj[name] = scores
    save(
        p + ".json",
        dict(
            ids=ids,
            vals={k: v.tolist() for k, v in vals.items()},
            plans={k: v.tolist() for k, v in plans.items()},
        ),
    )
    return obj, (g, vals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--separate", action="store_true")
    args = parser.parse_args()
    (run,) = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    table, records = {}, {}
    for p in PRODUCTS + EXPAND:
        table[p], records[p] = product(run, p, args.separate)
    summarize(table, records)


def summarize(table, records):
    combined = aggregate(table, PRODUCTS + EXPAND)
    contrasts = {}
    for arm, result in combined.items():
        if arm != "stop":
            for key in (
                "dev_calls",
                "hidden_calls",
                "shuffle_auc",
                "shuffle_win",
                "shuffle_near",
                "shuffle_micro",
                "shuffle_fp",
                "refit_micro",
                "refit_fp",
            ):
                if key in table[PRODUCTS[0]][arm]:
                    result[key] = sum(tab[arm][key] for tab in table.values()) / (
                        6 if key == "shuffle_auc" else 1
                    )
        print(
            arm,
            *[
                round(result.get(k, 0), 3)
                for k in (
                    "auc",
                    "micro",
                    "fp",
                    "win",
                    "near_win",
                    "dev_calls",
                    "hidden_calls",
                    "shuffle_auc",
                    "shuffle_micro",
                    "shuffle_fp",
                    "shuffle_win",
                    "shuffle_near",
                )
            ],
        )
        if arm in ("delta.mid", "delta.high", "position.mid", "position.high"):
            contrasts[arm] = bootstrap(records, PRODUCTS + EXPAND, arm, "stop")
    save("summary.json", dict(products=table, total=combined, contrasts=contrasts))


if __name__ == "__main__":
    main()
