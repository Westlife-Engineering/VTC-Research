"""Export the S0 development measurements as a self-contained offline HTML viewer."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re


HEADS = ("pointwise", "local", "global")
TRAIN_EPOCHS = tuple(range(1, 141))
VALIDATION_EPOCHS = (*range(1, 21), *range(30, 141, 10))
SELECTED_EPOCH = 4
SCHEMA = "S0-development-curves-v1"

TRAIN_METRICS = ("train_loss", "learning_rate", "train_images_per_second", "train_seconds")
LOSS_METRICS = (
    "validation_bce", "normal_bce", "visible_bce", "positive_bce_contribution",
    "negative_bce_contribution", "mean_weighted_positive_bce", "mean_negative_bce",
)
CLASSIFICATION_METRICS = (
    "accuracy", "sensitivity", "specificity", "balanced_accuracy", "ap", "auroc",
)
RETENTION_METRICS = tuple(
    f"{scope}{metric}_{budget}" for scope in ("", "tiny_")
    for budget in (72, 192) for metric in ("hit", "recall")
)
RATE_METRICS = (
    *(f"{unit}_{metric}" for unit in ("grid", "max") for metric in CLASSIFICATION_METRICS),
    *RETENTION_METRICS,
)
COUNTS = ("n", "positive", "tp", "fp", "tn", "fn", "equal")
VALIDATION_COUNTS = tuple(f"{unit}_{key}" for unit in ("grid", "max") for key in COUNTS)
TEMPLATE = Path(__file__).with_name("browser_curves.html")


def read_observations(raw: bytes, epochs: tuple[int, ...], source: Path) -> dict:
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    rows = {}
    for row in reader:
        key = row["head"], int(row["epoch"])
        if key in rows or None in row:
            raise ValueError(f"{source}: duplicate or malformed row {key}")
        rows[key] = row
    expected = {(head, epoch) for head in HEADS for epoch in epochs}
    if rows.keys() != expected:
        raise ValueError(f"{source}: unexpected heads or epochs")
    return rows


def series(rows: dict, epochs: tuple[int, ...], columns: tuple[str, ...], rates=()) -> dict:
    result = {}
    for column in columns:
        values = [[float(rows[head, epoch][column]) for epoch in epochs] for head in HEADS]
        maximum = 1 if column in rates else math.inf
        if any(not math.isfinite(value) or not 0 <= value <= maximum
               for head in values for value in head):
            raise ValueError(f"invalid values in {column}")
        result[column] = values
    return result


def build_payload(metrics: Path, training: Path) -> dict:
    evidence_raw = (metrics / "evidence.json").read_bytes()
    evidence = json.loads(evidence_raw)
    measured_path = metrics / "measured.csv"
    measured_raw, training_raw = measured_path.read_bytes(), training.read_bytes()
    measured_hash, training_hash = sha256(measured_raw).hexdigest(), sha256(training_raw).hexdigest()
    if (
        evidence["schema"] != SCHEMA or evidence["threshold"] != "logit > 0"
        or evidence["image_score"] != "maximum of all 576 logits"
        or evidence["provenance"] != "local-measurement"
        or evidence["epochs"] != list(VALIDATION_EPOCHS)
        or evidence["rows"] != len(HEADS) * len(VALIDATION_EPOCHS)
        or evidence["table"] != measured_hash or evidence["inputs"]["s0/training.csv"] != training_hash
    ):
        raise ValueError("source data does not match the frozen S0 curve evidence")

    measured = read_observations(measured_raw, VALIDATION_EPOCHS, measured_path)
    trained = read_observations(training_raw, TRAIN_EPOCHS, training)
    if any(float(row["train_bce"]) != float(trained[key]["train_loss"]) or float(row["weight"]) != 20
           for key, row in measured.items()):
        raise ValueError("training BCE or positive weight differs from S0 validation evidence")
    validated = series(measured, VALIDATION_EPOCHS, LOSS_METRICS + RATE_METRICS, RATE_METRICS)
    selected = VALIDATION_EPOCHS.index(SELECTED_EPOCH)
    if any(values.index(min(values)) != selected for values in validated["validation_bce"]):
        raise ValueError("S0 selected epoch differs from the per-head minimum validation BCE")

    counts = {}
    for unit in ("grid", "max"):
        for key in COUNTS:
            column = f"{unit}_{key}"
            counts[column] = [
                [int(measured[head, epoch][column]) for epoch in VALIDATION_EPOCHS]
                for head in HEADS
            ]
        n, positive = (294912, 1778) if unit == "grid" else (512, 256)
        for row in measured.values():
            total, pos, tp, fp, tn, fn, equal = (int(row[f"{unit}_{key}"]) for key in COUNTS)
            if (
                (total, pos) != (n, positive) or tp + fn != pos or tn + fp != n - pos
                or min(tp, fp, tn, fn, equal) < 0 or equal > tn + fn
                or float(row[f"{unit}_all_negative_accuracy"]) != (n - pos) / n
            ):
                raise ValueError(f"unexpected {unit} denominator, baseline or confusion counts")

    return {
        "heads": HEADS, "trainEpochs": TRAIN_EPOCHS, "validationEpochs": VALIDATION_EPOCHS,
        "selectedEpoch": SELECTED_EPOCH, "train": series(trained, TRAIN_EPOCHS, TRAIN_METRICS),
        "validation": validated, "counts": counts,
        "baselines": {unit: float(measured["pointwise", 1][f"{unit}_all_negative_accuracy"])
                      for unit in ("grid", "max")},
        "logits": [[measured[head, epoch]["logits_sha256"] for epoch in VALIDATION_EPOCHS] for head in HEADS],
        "proof": {
            "measured.csv": measured_hash, "training.csv": training_hash,
            "evidence.json": sha256(evidence_raw).hexdigest(), "最终训练链": evidence["final_sha256"],
            "模型修订": evidence["model_revision"], "数据集修订": evidence["dataset_revision"],
        },
    }


def include_replay(payload: dict, root: Path, pin: str) -> dict:
    """Attach end-of-epoch measurements on the original samples. Keep online training logs separate."""
    proof = (root / "evidence.json").read_bytes()
    raw = (root / "metrics.csv").read_bytes()
    meta = json.loads(proof)
    count = len(HEADS) * len(VALIDATION_EPOCHS)
    if not (sha256(proof).hexdigest() == pin and meta["schema"] == "train-replay-v1"
            and meta["table_sha256"] == sha256(raw).hexdigest()
            and meta["curves_sha256"] == payload["proof"]["evidence.json"]
            and meta["final"] == payload["proof"]["最终训练链"]
            and meta["validation_exact"] == meta["count"] == count and meta["epochs"] == list(VALIDATION_EPOCHS)
            and meta["weight"] == 20 and meta["seed"] == 42 and meta["zero_cut"] == "logit > 0"
            and meta["training_split"] == {"normal": 1367, "visible": 1365, "invisible": 1364}):
        raise ValueError("training replay does not match validation evidence")
    rows = list(csv.DictReader(io.StringIO(raw.decode(), newline="")))
    by_key = {(r["head"], int(r["epoch"]), r["population"]): r for r in rows}
    sizes = {"train": 4096, "normal_visible": 2732}
    if len(by_key) != len(rows) or set(by_key) != {
        (head, epoch, pop) for head in HEADS for epoch in VALIDATION_EPOCHS for pop in sizes
    }:
        raise ValueError("missing or duplicate replay row")
    fields = ("replay_bce", *(f"{unit}_{k}" for unit in ("grid", "max") for k in CLASSIFICATION_METRICS))
    replay = {}
    for i, head in enumerate(HEADS):
        data = {field: [[], []] for field in fields}
        digests = []
        for j, epoch in enumerate(VALIDATION_EPOCHS):
            logit_sha = by_key[head, epoch, "train"]["train_logits_sha256"]
            digests.append(logit_sha)
            for part, (pop, n) in enumerate(sizes.items()):
                row = by_key[head, epoch, pop]
                if not (re.fullmatch("[0-9a-f]{64}", logit_sha) and row["train_logits_sha256"] == logit_sha
                        and row["design_logits_sha256"] == payload["logits"][i][j]
                        and float(row["online_train_bce"]) == payload["train"]["train_loss"][i][epoch - 1]
                        and float(row["validation_bce"]) == payload["validation"]["validation_bce"][i][j]
                        and int(row["max_n"]) == n and int(row["grid_n"]) == n * 576
                        and int(row["max_positive"]) == 1365 and int(row["grid_positive"]) == 9757):
                    raise ValueError("replay checkpoint or split mismatch")
                for field in fields:
                    value = float(row[field])
                    if not math.isfinite(value) or value < 0 or (field != "replay_bce" and value > 1):
                        raise ValueError("invalid replay measurement")
                    data[field][part].append(value)
        replay[head] = {"series": data, "logits": digests}
    return {**payload, "replay": replay, "proof": {
        **payload["proof"], "轮末训练分数复算": pin, "训练复算 metrics.csv": meta["table_sha256"]}}


def render(payload: dict) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    serialized = serialized.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__S0_DATA__") != 1:
        raise ValueError("expected exactly one data placeholder")
    return template.replace("__S0_DATA__", serialized)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="Directory with measured.csv and evidence.json")
    parser.add_argument("--training", type=Path, required=True, help="Frozen S0 training.csv")
    parser.add_argument("--replay", nargs=2, metavar=("DIR", "SHA256"), help="Verified training replay")
    parser.add_argument("--out", type=Path, required=True, help="New HTML output path")
    args = parser.parse_args()
    payload = build_payload(args.metrics, args.training)
    if args.replay:
        payload = include_replay(payload, Path(args.replay[0]), args.replay[1])
    html = render(payload)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(html)


if __name__ == "__main__":
    main()
