"""Recompute the E003 three-seed development metrics from the locked validation logits."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from io import BytesIO
import math
import os
from pathlib import Path

import numpy as np
import torch

from analysis4096.sources import load_design, read_logits
from curve_figures import FONT, configure, plt
from curve_metrics import DATA, FINAL, decompose, metrics
from matplotlib import __version__ as matplotlib_version
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
from seed_figures import EPOCHS, HEADS, INK, SEEDS, axes_style, canvas, legend, load_data, read_table, require
from s0.geometry import MODEL_REVISION
from s0.manifest import DATASET_REVISION
from s0.records import canonical, read_json, sha_bytes, sha_file

HERE = Path(__file__).resolve().parent
SEED_EVIDENCE = "bed73cd23f40c82a3cc2590ad493bf4be3852c2f5e4b02f8d33f0e4c2ddddbfd"
MAIN_EVIDENCE = "546e27ad846d17dbce95c5f953c3804fbf04b9a45f237b015ce7605495468192"
RANK_FIELDS = {"auroc": "auroc", "ap": "average_precision"}
EXPORTED_METRICS = ("ap", "auroc", "accuracy", "balanced_accuracy", "sensitivity", "specificity",
                    "tp", "fp", "tn", "fn", "equal")
TOLERANCE = 1e-12
BASELINE_COLOR = "#708597"


@dataclass(frozen=True)
class Arm:
    directory: Path
    run: dict
    summary: dict


def labels(runs, evidence):
    cohort = load_design(runs, DATA, evidence["cache"]["design"]["sha256"])
    split = cohort.split
    target = split.coverage.numpy() > 0
    visible = np.array(split.visibility) == "visible"
    require(split.provenance == evidence["cache"]["design"]
            and sha_bytes(canonical(list(split.ids))) == evidence["design_order_sha256"]
            and target.shape == (512, 576) and target.sum() == 1778 and visible.sum() == 256
            and np.array_equal(target.any(axis=1), visible) and len(set(cohort.objects)) == 512,
            "unexpected frozen design label census or view order")
    return target, visible, split.ids


def verify_design_order(directory, ids, design_sha):
    require(read_json(directory / "design-order.json", design_sha) == list(ids),
            f"{directory}: logits use a different design view order")


def load_arm(runs, seed, head, evidence, ids):
    info = evidence["arms"][f"{seed}/{head}"]["fit"]
    if seed == 42:
        directory = runs / "adaptive-replication" / "fit" / "epoch-020" / head
    else:
        directory = runs / "seed-sensitivity-v1" / "fit" / f"seed-{seed}" / head
    require(directory == Path(info["directory"]), f"{seed}/{head}: unexpected run directory")
    run = read_json(directory / "run.json", info["run_sha256"])
    summary = read_json(directory / "summary.json", info["summary_sha256"])
    verify_design_order(directory, ids, evidence["design_order_sha256"])
    require(run["recipe"]["seed"] == seed and run["head"] == head and run["grid"] == [24, 24]
            and run["model_revision"] == MODEL_REVISION and run["dataset_revision"] == DATASET_REVISION
            and (run["train"], run["design"]) == (evidence["cache"]["train"], evidence["cache"]["design"])
            and run["positive_weight"] == 20 and run["schedule_sha256"] == info["schedule_sha256"]
            and summary["run_sha256"] == info["run_sha256"] and summary["state_sha256"] == info["state_sha256"]
            and run["final_step"] == summary["final_step"] == 5120
            and [row["epoch"] for row in summary["epochs"]] == list(EPOCHS),
            f"{seed}/{head}: unexpected run, validation grid or epochs")
    return Arm(directory, run, summary)


def compare_value(observed, recorded, label):
    delta = abs(observed - float(recorded))
    require(delta <= TOLERANCE, f"{label}: recomputed {observed} disagrees with {recorded}")
    return delta


def compare_main(result, original, record, label):
    require(original["logits_sha256"] == result["logits_sha256"]
            and float(original["validation_bce"]) == result["design_bce"]
            and float(original["train_bce"]) == record["train_loss"] and float(original["weight"]) == 20,
            f"{label}: seed-42 main table raw evidence differs")
    return max(compare_value(value, original[key], f"{label} main table {key}")
               for key, value in result.items() if key.startswith(("grid_", "max_")))


def measure_arm(arm, points, seed, head, run_id, target, visible, main, differences):
    rows = []
    positive = int(target.sum())
    for record in arm.summary["epochs"]:
        epoch = record["epoch"]
        label = f"{seed}/{head}/{epoch}"
        exported = points[(seed, head, epoch)]
        validation = record["validation"]
        ranking = validation["metrics"]["cell"]
        require(exported["run_id"] == run_id and int(exported["step"]) == record["step"] == epoch * 256
                and exported["checkpoint_sha256"] == record["model"]["sha256"]
                and exported["logits_sha256"] == validation["logits_sha256"]
                and float(exported["design_bce"]) == validation["loss"]
                and float(exported["train_bce"]) == record["train_loss"]
                and (ranking["positive_cells"], ranking["negative_cells"]) == (positive, target.size - positive),
                f"{label}: seed table and frozen summary disagree")
        logits = read_logits(arm, record, target.shape).numpy()
        grid = metrics(logits, target)
        image = metrics(logits.max(axis=1), visible)
        for name, raw_field in RANK_FIELDS.items():
            observed = grid[name]
            compare_value(observed, ranking[raw_field], f"{label} summary {name}")
            delta = compare_value(observed, exported[f"cell_{name}"], f"{label} seed table {name}")
            differences[f"cell_{name}"] = max(differences[f"cell_{name}"], delta)

        bce = decompose(logits, target, arm.run["positive_weight"])
        loss = bce["positive_bce_contribution"] + bce["negative_bce_contribution"]
        bce_delta = abs(loss - validation["loss"])
        require(math.isclose(loss, validation["loss"], rel_tol=1e-6, abs_tol=1e-7),
                f"{label}: reconstructed BCE differs from the frozen validation loss")
        differences["bce"] = max(differences["bce"], bce_delta)
        result = dict(seed=seed, head=head, epoch=epoch, run_id=run_id,
                      selected=exported["selected"] == "True", design_bce=validation["loss"],
                      logits_sha256=validation["logits_sha256"])
        full_metrics = {f"{unit}_{name}": value for unit, values in (("grid", grid), ("max", image))
                        for name, value in values.items()}
        if seed == 42:
            delta = compare_main(result | full_metrics, main[head, epoch], record, label)
            differences["seed42_main"] = max(differences["seed42_main"], delta)
        result.update({f"{unit}_{metric}": full_metrics[f"{unit}_{metric}"]
                       for unit in ("grid", "max") for metric in EXPORTED_METRICS})
        rows.append(result)
    return rows


def collect(runs, seed_source):
    evidence = read_json(seed_source / "evidence.json", SEED_EVIDENCE)
    curves, provenance = load_data(seed_source, SEED_EVIDENCE)
    require(not provenance["missing_arms"], "all nine arms are required")
    seed_rows = read_table(seed_source, "epochs", evidence)
    points = {(int(r["seed"]), r["head"], int(r["epoch"])): r for r in seed_rows}
    require(len(seed_rows) == len(points) == len(SEEDS) * len(HEADS) * len(EPOCHS),
            "expected 180 distinct validation observations")

    main_source = HERE / "results" / "curves"
    main_evidence = read_json(main_source / "evidence.json", MAIN_EVIDENCE)
    require(main_evidence["data_lock_sha256"] == DATA and main_evidence["final_sha256"] == FINAL
            and main_evidence["design_cache_sha256"] == evidence["cache"]["design"]["sha256"],
            "main table uses a different development freeze")
    main_rows = read_table(main_source, "measured", {"measured_sha256": main_evidence["table"]})
    main = {(r["head"], int(r["epoch"])): r for r in main_rows}
    require(len(main) == len(main_rows), "duplicate observations in seed-42 main table")

    target, visible, ids = labels(runs, evidence)
    differences = dict(cell_ap=0., cell_auroc=0., bce=0., seed42_main=0.)
    rows = []
    arms = {}
    for seed in SEEDS:
        for head in HEADS:
            key = f"{seed}/{head}"
            arm = load_arm(runs, seed, head, evidence, ids)
            identity = evidence["arms"][key]
            arms[key] = {
                "run_id": identity["run_id"],
                "gpu_uuid": identity["gpu_uuid"],
                "directory": arm.directory.relative_to(runs).as_posix(),
                "run_sha256": identity["fit"]["run_sha256"],
                "summary_sha256": identity["fit"]["summary_sha256"],
                "selected_epoch": curves[seed, head]["low"],
            }
            rows.extend(measure_arm(arm, points, seed, head, identity["run_id"], target, visible, main, differences))
    source_index = {
        "schema": "e003-seed-metrics-v1",
        "provenance": "local-measurement",
        "scope": "Real-IAD frozen design, 20 observed epochs across nine unchanged seed/head arms",
        "runs_root": str(runs),
        "seed_tables": {"directory": str(seed_source), **provenance["inputs"]},
        "seed42_main": {"directory": "results/curves", "evidence.json": MAIN_EVIDENCE,
                        "measured.csv": main_evidence["table"]},
        "arms": arms,
        "design": {
            **evidence["cache"]["design"],
            "data_lock_sha256": DATA,
            "catalog_sha256": main_evidence["design_catalog_sha256"],
            "order_sha256": evidence["design_order_sha256"],
            "grid_n": int(target.size),
            "grid_positive": int(target.sum()),
            "max_n": int(visible.size),
            "max_positive": int(visible.sum()),
        },
        "evaluator": {"model_revision": MODEL_REVISION, "dataset_revision": DATASET_REVISION,
                      "metric_code": sha_file(HERE / "curve_metrics.py"), "code": sha_file(Path(__file__)),
                      "numpy": np.__version__, "torch": torch.__version__, "matplotlib": matplotlib_version,
                      "torch_threads": torch.get_num_threads()},
        "checks": {"ranking_rows": len(rows), "seed42_main_rows": len(HEADS) * len(EPOCHS),
                   "max_absolute_delta": differences, "ranking_and_main_abs_tolerance": TOLERANCE},
        "definitions": {
            "threshold": "logit > 0",
            "image_score": "maximum of 576 grid logits per view",
            "image_positive": "view with a visible defect",
            "grid_positive": "locked mask coverage > 0",
            "average_precision": main_evidence["AP"],
            "auroc": main_evidence["AUROC"],
            "balanced_accuracy": "mean of sensitivity and specificity",
            "selected": "minimum weighted validation BCE, earliest on ties",
            "positive_bce_weight": 20,
            "probability_calibration": "unmeasured",
        },
    }
    return rows, source_index


def figure(rows, unit):
    values = {(r["seed"], r["head"], r["epoch"]): r for r in rows}
    metric_labels = [("ap", "AP"), ("auroc", "AUROC"), ("accuracy", "准确率（ACC）")]
    if unit == "grid":
        title = "逐格异常分数的验证曲线"
        subtitle = "同列为同一个头。每轮合并 512 个设计视角的 294,912 格，其中 1,778 格覆盖缺陷。"
        baseline = (294912-1778) / 294912
        footer = ("灰色横线是全部判为正常时的准确率（99.40%）。平衡准确率等权计入正格召回率和负格特异度。\n"
                  "横轴为训练轮次。准确率以 logit > 0 判为缺陷。正格 BCE 权重为 20，sigmoid 分数未经概率校准。")
        metric_labels.append(("balanced_accuracy", "平衡准确率"))
    else:
        title = "最大格分数的图级验证曲线"
        subtitle = "每图取 576 格中的最大 logit。设计集包含 256 张正常图和 256 张可见缺陷图。"
        baseline = .5
        footer = ("灰色横线是全部判为正常时的准确率（50%）。两类等量，因此准确率与平衡准确率相同。\n"
                  "横轴为训练轮次。最大 logit > 0 为诊断阈值，模型分数未经概率校准。")
        metric_labels[-1] = ("accuracy", "准确率＝平衡准确率")
    fig = canvas(title, subtitle, footer, width=12.7)
    fig.set_size_inches(12.7, 2 * len(metric_labels) + 2.45)
    handles = [Line2D([], [], color=color, ls=style, lw=2, label=f"种子 {seed}")
               for seed, (color, style) in SEEDS.items()]
    handles.append(Line2D([], [], ls="none", marker="D", mfc="white", mec=INK,
                          label="各曲线的验证 BCE 最低轮"))
    legend(fig, handles)
    grid = fig.add_gridspec(len(metric_labels), len(HEADS), left=.102, right=.972, top=.75, bottom=.135,
                            hspace=.37, wspace=.15)
    for row_index, (metric, label) in enumerate(metric_labels):
        field = f"{unit}_{metric}"
        shown = [r[field] for r in rows]
        if metric == "accuracy":
            shown.append(baseline)
        lower, upper = min(shown), max(shown)
        pad = max((upper-lower)*.075, .0005)
        for col, (head, name) in enumerate(HEADS.items()):
            ax = fig.add_subplot(grid[row_index, col])
            axes_style(ax, "y")
            ax.set_xlim(.55, 20.45)
            ax.set_ylim(lower - pad, upper + pad)
            ax.set_xticks([1, 4, 8, 12, 16, 20])
            ax.tick_params(labelleft=col == 0, labelbottom=row_index == len(metric_labels)-1)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
            if col == 0:
                ax.set_ylabel(label, fontsize=10.3)
            if row_index == 0:
                ax.set_title(name, loc="left", fontsize=13, weight="bold", pad=8)
            if metric == "accuracy":
                ax.axhline(baseline, color=BASELINE_COLOR, ls=(0, (3, 2)), lw=1)
            for seed, (color, style) in SEEDS.items():
                points = [values[seed, head, epoch] for epoch in EPOCHS]
                selected = next(r for r in points if r["selected"])
                ax.plot(EPOCHS, [r[field] for r in points], color=color, ls=style, lw=1.6)
                ax.plot(selected["epoch"], selected[field], marker="D", ms=5, mfc="white",
                        mec=color, mew=1.2, zorder=4)
    return fig


def render(rows, source_index, fonts, out):
    configure(fonts)
    out.mkdir(exist_ok=False)
    table = out / "metrics.csv"
    with table.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    table_sha = sha_file(table)
    outputs = {table.name: table_sha}
    for unit, name in (("grid", "grid.png"), ("max", "image-max.png")):
        fig = figure(rows, unit)
        try:
            buffer = BytesIO()
            fig.savefig(buffer, format="png", metadata={"Software": "E003 seed_metrics.py",
                                                       "Description": f"metrics.csv SHA-256 {table_sha}"})
            payload = buffer.getvalue()
            (out / name).write_bytes(payload)
            outputs[name] = sha_bytes(payload)
        finally:
            plt.close(fig)
    source_index.update(files=outputs, fonts={f"NotoSansCJKsc-{name}.otf": sha for name, sha in FONT.items()})
    (out / "sources.json").write_bytes(canonical(source_index))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--seed-source", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists() and args.out.parent.is_dir() and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "new output directory on CPU required")
    torch.set_num_threads(1)
    rows, source_index = collect(args.runs.resolve(), args.seed_source.resolve())
    render(rows, source_index, args.fonts.resolve(), args.out)
    print("verified", len(rows), sha_file(args.out / "sources.json"))


if __name__ == "__main__":
    main()
