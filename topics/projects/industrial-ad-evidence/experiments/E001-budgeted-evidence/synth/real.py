"""AD03. Full-frame phase and pooling readouts. No defect location inputs."""

import argparse
import json

import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, expired, metrics, paired, product_rows, save
from engine import Engine
from roles.data import load_rgb
from synth.edits import layouts
from synth.measure import evaluate


def actions():
    grid = np.arange(576).reshape(24, 24)
    fixed = layouts(0)
    methods = {name: fixed[name] for name in ("k144", "mean", "k72", "k288", "full")}
    for name, r, c in [("se", 1, 1), ("ne", 0, 1), ("sw", 1, 0)]:
        ix = grid[r::2, c::2].ravel()
        methods[name] = (ix, ix)
    return methods


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=PRODUCTS + EXPAND)
    product = parser.parse_args().product
    expand = product in EXPAND
    rows = product_rows(product, domain="extension" if expand else "manifest", roles=("fit", "dev"))
    seq = rows["fit"] + rows["dev"]
    if expand:
        assert all(r["cohort"] == "expand" for r in seq)
    methods = actions()
    if expand:
        se = methods["se"][1]
        methods = {name: methods[name] for name in ("k144", "mean", "full")}
        methods["nw_at_se"] = (methods["k144"][0], se)
        methods["mean_at_se"] = (None, se)
    engine = Engine()
    records = []
    with (OUT / "scores.jsonl").open("x") as f:
        for i, row in enumerate(seq):
            expired()
            image = load_rgb(row)
            prep = engine.prepare(image)
            preds = {name: evaluate(engine, prep, *spec) for name, spec in methods.items()}
            if expand:
                preds["small"] = engine.read(engine.prepare(image, side=336))
                assert preds["small"]["k"] == 144
            result = dict(id=row["id"], product=product, role=row["role"], scores=preds)
            records.append(result)
            print(json.dumps(result, allow_nan=False), file=f, flush=True)
            if i % 5 == 0:
                print(i + 1, len(seq), flush=True)
    paired(records, seq)
    label = [r["label"] for r in rows["dev"]]
    tiny = [r["tiny"] for r in rows["dev"]]
    n = len(rows["fit"])
    assert n == 16
    summary = {}
    baseline = None
    for name in records[0]["scores"]:
        scores = [r["scores"][name]["score"] for r in records]
        stat, alerts = metrics(scores[n:], label, tiny, scores[:n], baseline)
        if baseline is None:
            baseline = alerts
        summary[name] = stat
    print(summary)
    save("summary.json", summary)


if __name__ == "__main__":
    main()
