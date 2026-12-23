"""Render the Markdown training figure and count only measured post-20 changes."""
from __future__ import annotations

import argparse
from csv import DictReader, DictWriter
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

from analysis4096 import charts
from s0.records import read_json, sha_file


def read_tables(root):
    receipt = read_json(root / "evidence.json")
    if sha_file(Path(charts.__file__)) != receipt["analysis_source_sha256"]["charts.py"]:
        raise ValueError("the chart renderer differs from the source record")
    tables = {}
    for name in ("training", "validation", "selections"):
        path = root / (name + ".csv")
        if sha_file(path) != receipt["outputs_sha256"][path.name]:
            raise ValueError(f"unverified CSV: {path}")
        with path.open() as stream:
            rows = list(DictReader(stream))
        for row in rows:
            for key in ("epoch", "train_loss", "validation_bce"):
                if key in row:
                    row[key] = (None if not row[key] else (int if key == "epoch" else float)(row[key]))
        tables[name] = rows
    return tables


def deltas(tables):
    for name in charts.HEADS:
        tr = {r["epoch"]: r["train_loss"] for r in tables["training"] if r["head"] == name}
        val = [r for r in tables["validation"] if r["method"] == name and r["epoch"] >= 20]
        if [r["epoch"] for r in val] != list(range(20, 141, 10)):
            raise ValueError("this figure expects the exact original 20 to 140 observations")
        for left, right in pairwise(val):
            a, b = left["epoch"], right["epoch"]
            yield dict(head=name, start=a, end=b, train_delta=tr[b]-tr[a],
                       validation_delta=right["validation_bce"] - left["validation_bce"],
                       ap_delta=float(right["average_precision"]) - float(left["average_precision"]),
                       retention_score_delta=float(right["selection_score"]) - float(left["selection_score"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    tables = read_tables(Path(__file__).resolve().parent / "results/s0")
    differences = list(deltas(tables))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "changes.csv").open("x", newline="") as f:
        w = DictWriter(f, fieldnames=differences[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(differences)

    def raster(fig, folder, name):
        fig.savefig(folder / (name + ".png"), dpi=130)
        charts.plt.close(fig)

    with patch.object(charts, "_save", raster):
        charts._loss_curves(args.out, tables)
    print("higher BCE", sum(item["validation_delta"] > 0 for item in differences), "/", len(differences))


if __name__ == "__main__":
    main()
