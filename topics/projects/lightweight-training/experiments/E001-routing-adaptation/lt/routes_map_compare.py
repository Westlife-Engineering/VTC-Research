"""Product bootstrap for descriptive paired uncertainty on a fixed training screen."""
import argparse
import json
from pathlib import Path

import numpy as np

from .routes_map_extract import panel
from .routes_map_score import auc, fields


def main(first, second, out):
    rows = panel()
    base = [json.loads(line) for line in first.read_text().splitlines()]
    alt = [json.loads(line) for line in second.read_text().splitlines()]
    for r, a, b in zip(rows, base, alt, strict=True):
        assert r["group_id"] == a["group"] == b["group"]
        for key in ("query_hash", "support_hash", "query_key", "support_key"):
            assert a[key] == b[key]
        assert a["maps"]["wide"] == b["maps"]["wide"]
    products = np.array([r["category"] for r in rows])
    positive = np.array([r["visibility"] == "visible" for r in rows])
    truth = np.array([np.argmax(r["quadrant_counts"]) if r["quadrant_counts"] else -1 for r in rows])
    metrics = {}
    for arm, items in [("global", base), *[(arm, alt) for arm in alt[0]["maps"]]]:
        y, conf = fields(np.array([r["maps"][arm] for r in items], dtype=np.float32))
        x = conf["top"]
        pairs = []
        for p in sorted(set(products)):
            sel = products == p
            assert sum(sel & positive) == sum(sel & ~positive) == 16
            pairs.append((auc(x[sel & positive], x[sel & ~positive]),
                          np.mean(y[sel & positive] == truth[sel & positive])))
        metrics[arm] = np.asarray(pairs)
    draws = np.random.default_rng(42).integers(0, len(set(products)), size=(10000, len(set(products))))
    result = {}
    for arm, control in [("wide", "global"), *((name, "wide") for name in alt[0]["maps"] if name != "wide")]:
        diff = metrics[arm] - metrics[control]
        ci = np.quantile(diff[draws].mean(1), [.025, .975], axis=0)
        result[arm + "-" + control] = dict(delta=diff.mean(0).tolist(), ci=ci.tolist(),
                                          positive=(diff > 0).sum(0).tolist(), negative=(diff < 0).sum(0).tolist())
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("first", "second", "out"):
        parser.add_argument(name, type=Path)
    main(**vars(parser.parse_args()))
