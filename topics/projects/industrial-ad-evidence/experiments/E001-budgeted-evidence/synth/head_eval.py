"""Audit real deployed baselines, compare direct top-two and replay, summarize DP runs."""

import json
import numpy as np

from common import OUT, EXPAND, PRODUCTS, metrics, paired, product_rows, read_jsonl, parent_file, save


def measure(table, rows):
    n = len(rows["fit"])
    y = [r["label"] for r in rows["dev"]]
    tiny = [r["tiny"] for r in rows["dev"]]
    stats = {}
    for kind in ("scores", "top2"):
        if kind not in table[0]:
            continue
        for arm in table[0][kind]:
            x = np.array([r[kind][arm] for r in table])
            cut = np.sort(x[n:][np.asarray(y) == 0])[-2]
            item, _ = metrics(x[n:], y, tiny, x[:n])
            item["fp1"] = int(((x[n:] > cut) & (np.array(y) == 0)).sum())
            item["micro1"] = int(((x[n:] > cut) & np.array(tiny, dtype=bool)).sum())
            stats[kind + "." + arm] = item
    return stats


def main():
    parents = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    controls = {}
    groups = {}
    for run in parents:
        cfg = json.loads(parent_file(run, "config.json").read_text())
        if cfg["tag"].startswith("AD"):
            rows = read_jsonl(parent_file(run, "scores.jsonl"))
            controls[rows[0]["product"]] = rows
        else:
            rows = read_jsonl(parent_file(run, "real.jsonl"))
            groups[cfg["command"][-2]] = rows
    assert set(groups) in (set(PRODUCTS), set(EXPAND)) and set(groups) == set(controls)
    checks = []
    product_stats = {}
    for p, records in groups.items():
        rows = product_rows(p, "extension" if p in EXPAND else "manifest", roles=("fit", "dev"))
        seq = rows["fit"] + rows["dev"]
        paired(records, seq)
        paired(controls[p], seq)
        for a, b in zip(records, controls[p], strict=True):
            for arm in ("k144", "mean", "full"):
                checks.append(abs(a["scores"][arm] - b["scores"][arm]["score"]))
        stats = product_stats[p] = measure(records, rows)
        print(p)
        for name, item in stats.items():
            print(name, round(item["auc"], 4), item["tp"], item["micro"], item["fp"])
    keys = next(iter(product_stats.values())).keys()
    fields = ("tp", "micro", "fp", "micro1", "fp1")
    summary = {}
    print("macro AUC, pooled TP micro FP micro1 FP1")
    for arm in keys:
        metrics_arm = [a[arm] for a in product_stats.values()]
        summary[arm] = dict(
            auc=float(np.mean([s["auc"] for s in metrics_arm])),
            **{k: sum(s[k] for s in metrics_arm) for k in fields}
        )
        print(arm, round(summary[arm]["auc"], 4), *[summary[arm][k] for k in fields])
    audit = dict(n=len(checks), max=max(checks), mismatch=sum(v != 0 for v in checks))
    print(audit)
    save("summary.json", dict(products=product_stats, summary=summary, audit=audit))


if __name__ == "__main__":
    main()
