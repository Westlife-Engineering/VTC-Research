"""AD06. Threshold and score swaps for the same row contents with shifted coordinates."""

from collections import Counter
import json
import argparse

import numpy as np

from common import OUT, EXPAND, paired, parent_file, product_rows, read_jsonl, save


def counts(x, threshold, y, tiny):
    act = x > threshold
    return np.array([sum(act & y), sum(act & tiny), sum(act & ~y)], dtype=int)


def compare(records, decimals):
    (product,) = set(r["product"] for r in records)
    assert product in EXPAND
    rows = product_rows(product, "extension", roles=("fit", "dev"))
    paired(records, rows["fit"] + rows["dev"])
    n = len(rows["fit"])
    assert n == 16
    y = np.array([r["label"] for r in rows["dev"]], dtype=bool)
    tiny = np.array([r["tiny"] for r in rows["dev"]], dtype=bool)
    scores = {k: np.array([r["scores"][k]["score"] for r in records]) for k in records[0]["scores"]}

    if decimals is not None:
        scores = {k: v.round(decimals) for k, v in scores.items()}
    result = dict(dev_fp1={}, exchange={})
    for arm, s in scores.items():
        dev = s[n:]
        second = float(np.sort(dev[~y])[-2])
        result["dev_fp1"][arm] = counts(dev, second, y, tiny).tolist()
    for first, second in [("k144", "nw_at_se"), ("mean", "mean_at_se")]:
        old, new = scores[first], scores[second]
        maxima = [old[:n].max(), new[:n].max()]
        cases = dict()
        for name, input_score, cut in zip(
            ("old", "score", "threshold", "both"),
            (old, new, old, new),
            (maxima[0], maxima[0], maxima[1], maxima[1]),
        ):
            cases[name] = counts(input_score[n:], cut, y, tiny).tolist()
        diffs = []
        for j in range(n):
            base = counts(old[n:], np.delete(old[:n], j).max(), y, tiny)
            alt = counts(new[n:], np.delete(new[:n], j).max(), y, tiny)
            diffs.append(tuple((alt - base).tolist()))
        cases["loo"] = [{"diff": k, "n": v} for k, v in Counter(diffs).items()]
        cases["thresholds"] = maxima
        cases["same_argmax"] = bool(old[:n].argmax() == new[:n].argmax())
        cases["median_abs_delta"] = float(np.median(abs(new[n:] - old[n:])))
        result["exchange"][first] = cases
    return product, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--decimals", type=int)
    args = parser.parse_args()
    ids = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    data = dict(compare(read_jsonl(parent_file(i, "scores.jsonl")), args.decimals) for i in ids)
    assert set(data) == set(EXPAND)
    summary = dict(products=data, aggregate={})
    for typ, tab in data[EXPAND[0]]["exchange"].items():
        summary["aggregate"][typ] = {
            case: np.sum([r["exchange"][typ][case] for r in data.values()], 0).tolist()
            for case in ("old", "score", "threshold", "both")
        }
    summary["dev_fp1"] = {
        arm: np.sum([r["dev_fp1"][arm] for r in data.values()], 0).tolist()
        for arm in data[EXPAND[0]]["dev_fp1"]
    }
    print(summary["aggregate"], summary["dev_fp1"])
    for p, r in data.items():
        print(p, r["exchange"]["k144"])
    save("summary.json", summary)


if __name__ == "__main__":
    main()
