"""D10: a conditional 392px continuation after block 20, using frozen D9 readouts."""

import json
import numpy as np

from common import OUT, PRODUCTS, EXPAND, cutoff, parent_file, save
from bias.pair_score import sample_groups, summary
from synth.independent import pools
from synth.cascade import shuffled
from synth.visibility import aggregate


def evaluate(values, old, rows, hidden, g):
    n = len(rows)
    y = np.array([r["label"] for r in rows[16:]], bool)
    tiny = np.array([r["tiny"] for r in rows[16:]], bool)
    low = values["stop"]
    gates = {"mid": (low >= 0.5) & (low <= 2.5), "high": low > 1}
    stats = {}
    for kind in ("position", "delta", "mix"):
        fused = (low + values[f"392_vision_{kind}"]) / 2
        values[f"resume_{kind}.always"] = fused
        for key, pick in gates.items():
            values[f"resume_{kind}.{key}"] = np.where(pick, fused, low)
    for arm, x in values.items():
        stat = summary(x[:n], x[n:], **g)
        z = x[16:n]
        neg = z[~y]
        point = cutoff(neg)
        frac = (0.05 * len(neg) - (neg > point).sum()) / (neg == point).sum()
        assert 0 <= frac <= 1
        hit = (z > point) + frac * (z == point)
        stat.update(roc05_micro=float(hit[tiny].mean()), roc05_all=float(hit[y].mean()))
        first, key = arm.split(".") if "." in arm else (arm, "none")
        if key in gates:
            pick = gates[key]
            high = values[first + ".always"]
            assert np.allclose(np.where(pick, high, low), x)
            stat.update(shuffled(pick, low, high, g, n, True))
            stat.update(dev_calls=int(pick[16:n].sum()), hidden_calls=int(pick[n:].sum()))
        if arm in old:
            assert all(abs(stat[k] - old[arm][k]) < 1e-7 for k in ("auc_all", "win", "micro", "fp", "tp"))
        stats[arm] = stat
    return stats


def main():
    (run,) = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    old = json.loads(parent_file(run, "summary.json").read_text())
    table = {}
    for p in PRODUCTS + EXPAND:
        _, seq, _ = pools(p)
        _, hidden, g = sample_groups(p)
        raw = json.loads(parent_file(run, p + "-all.json").read_text())
        assert [r["id"] for r in seq] == raw["ids"]
        vals = {name: np.asarray(v) for name, v in raw["scores"].items()}
        table[p] = evaluate(vals, old["products"][p], seq[: -len(hidden)], hidden, g)
    result = dict(products=table)
    for name, products in [("all", PRODUCTS + EXPAND), ("expand", EXPAND)]:
        comb = result[name] = aggregate(table, products)
        for key, item in comb.items():
            for col in (
                "dev_calls",
                "hidden_calls",
                "shuffle_auc",
                "shuffle_micro",
                "shuffle_fp",
                "refit_micro",
                "refit_fp",
                "shuffle_win",
                "roc05_micro",
                "roc05_all",
            ):
                if col in table[products[0]][key]:
                    denom = len(products) if col in ("shuffle_auc", "roc05_micro", "roc05_all") else 1
                    item[col] = sum(table[p][key][col] for p in products) / denom
            if name == "all":
                print(
                    key,
                    *[
                        round(item.get(k, 0), 4)
                        for k in (
                            "auc",
                            "micro",
                            "fp",
                            "win",
                            "near_win",
                            "roc05_micro",
                            "roc05_all",
                            "shuffle_auc",
                            "refit_micro",
                            "refit_fp",
                            "shuffle_win",
                        )
                    ],
                )
    save("summary.json", result)


if __name__ == "__main__":
    main()
