"""D11. Empirical ROC at 5% FPR and equal-count shuffles with paired uncertainty."""

import json
import numpy as np

from common import OUT, PRODUCTS, EXPAND, parent_file, save
from bias.pair_score import sample_groups


def operating_point(neg, positive):
    n = neg.shape[1]
    cut = np.sort(neg, axis=1)[:, int(np.ceil(0.95 * n)) - 1, None]
    frac = (0.05 * n - (neg > cut).sum(1, keepdims=True)) / (neg == cut).sum(1, keepdims=True)
    assert np.min(frac) >= 0 and np.max(frac) <= 1
    return ((positive > cut) + frac * (positive == cut)).mean(1)


def main():
    (prior,) = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    rng = np.random.default_rng(32749)
    policy = (
        "stop",
        "mix.high",
        "mix.mid",
        "mix.always",
        "b20.high",
        "b20.always",
        "position.high",
        "position.always",
    )
    draws = {key: [] for key in policy}
    realizations = {key: [] for key in policy}
    shuffled = {key: [] for key in policy if key.endswith((".mid", ".high"))}
    detail = {}
    for p in PRODUCTS + EXPAND:
        rows, hidden, g = sample_groups(p)
        expected = [r["id"] for r in rows[16:] + hidden]
        raw = json.loads(parent_file(prior, p + "-all.json").read_text())
        assert raw["ids"][16:] == expected
        v = {k: np.array(x) for k, x in raw["scores"].items()}
        neg = g["neg"]
        pos = g["pos"][g["tiny"][g["pos"]]]
        assert len(pos) > 0
        ix = rng.choice(neg, (5000, len(neg)))
        iy = rng.choice(pos, (5000, len(pos)))
        d = detail[p] = {}
        for key in policy:
            s = v[key]
            draws[key].append(operating_point(s[ix], s[iy]))
            empirical = float(operating_point(s[None, neg], s[None, pos])[0])
            realizations[key].append(empirical)
            d[key] = empirical
        for trigger in ("high", "mid"):
            start = v["stop"]
            gate = start > 1 if trigger == "high" else (start >= 0.5) & (start <= 2.5)
            gates = np.stack([rng.permutation(gate[16 : len(rows)]) for _ in range(5000)])
            for key in shuffled:
                if not key.endswith(trigger):
                    continue
                high = v[key.split(".")[0] + ".always"]
                assert np.allclose(v[key], np.where(gate, high, start))
                scores = np.where(gates, high[16 : len(rows)], start[16 : len(rows)])
                shuffled[key].append(operating_point(scores[:, neg - 16], scores[:, pos - 16]))
    out = dict(products=detail)
    for k in draws:
        vals = np.mean(draws[k], 0)
        obj = out[k] = dict(macro=float(np.mean(realizations[k])))
        for other in ("stop", "b20.high", "mix.always"):
            obj["ci_vs_" + other] = np.quantile(vals - np.mean(draws[other], 0), [0.025, 0.975]).tolist()
        if k in shuffled:
            r = np.mean(shuffled[k], axis=0)
            obj.update(shuffled=float(r.mean()), shuffled_interval=np.quantile(r, [0.025, 0.975]).tolist())
        print(k, obj)
    save("summary.json", out)


if __name__ == "__main__":
    main()
