"""Rebuild E009 figures 01–04 from the summary CSVs without prediction access."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis import DATASETS, METHODS, SIZE_BINS  # noqa: E402


LABELS = dict(zip(METHODS, ("Vanilla", "Fourier-0.67", "DivPrune", "AP", "DINO-guided", "P61")))
COLORS = dict(zip(METHODS, ("#60666d", "#c46b11", "#1766ae", "#8343a1", "#007e82", "#c03235")))
MARKERS = dict(zip(METHODS, ("o", "s", "D", "v", "P", "^")))
LINESTYLES = dict(zip(METHODS, ("--", "-", "-.", ":", "-", "--")))
DATASET_LABELS = {"VisA": "VisA", "MVTec": "MVTec AD"}
RATE_LABELS = {
    "macro_auroc_pct": "Macro AUROC (%)",
    "tiny_recall_at_5fpr_pct": "Tiny recall at 5% FPR (%)",
}
SCOPE_LABELS = dict(
    all_anomalies="All anomalies", tiny_anomalies="Tiny anomalies", normals="Normal images",
)


def read_table(directory, name):
    with (directory / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value):
    return float(value) if value else np.nan


def save(figure, directory, basename):
    for extension in ("pdf", "png"):
        figure.savefig(directory / f"{basename}.{extension}", dpi=200)
    plt.close(figure)


def missing(axis):
    axis.set_axis_off()
    axis.text(.5, .5, "Dataset unavailable", ha="center", va="center", transform=axis.transAxes,
              color="#60666d")


def figure_quality(directory, output):
    quality = {(r["dataset"], r["method"]): r for r in read_table(directory, "main_results")}
    confidence = {
        (r["dataset"], r["method"], r["metric"]): r
        for r in read_table(directory, "confidence_intervals")
        if r["category"] == "ALL" and r["subset"] == "overall" and r["reference"] == ""
    }
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7), layout="constrained")
    fig.suptitle("Detection performance with paired 95% bootstrap intervals", weight="bold")
    for col, dataset in enumerate(DATASETS):
        reference = quality.get((dataset, "Vanilla"))
        for row, (metric, label) in enumerate(RATE_LABELS.items()):
            axis = axes[row, col]
            if reference is None:
                missing(axis)
                continue
            axis.set_title(f"{DATASET_LABELS[dataset]}  ·  {int(reference['n_test']):,} images, "
                           f"{int(reference['n_tiny']):,} tiny", fontsize=10)
            axis.set_xlabel(label + ("  ·  descriptive ROC interpolation" if row else ""))
            axis.set_axisbelow(True)
            axis.grid(axis="x", color="#d8dee4", linewidth=.6)
            intervals = [as_float(reference[metric])]
            for y, method in enumerate(METHODS):
                estimate = quality[dataset, method]
                ci = confidence[dataset, method, metric]
                low, high = as_float(ci["lower"]), as_float(ci["upper"])
                point = as_float(estimate[metric])
                intervals.extend(value for value in (point, low, high) if np.isfinite(value))
                axis.hlines(y, low, high, color=COLORS[method], linewidth=1.5)
                axis.scatter(point, y, marker=MARKERS[method], c=COLORS[method], zorder=3)
            if np.isfinite(intervals).any():
                minimum, maximum = float(np.nanmin(intervals)), float(np.nanmax(intervals))
                pad = max(2., (maximum - minimum) * .08)
                axis.set_xlim(max(-1, minimum - pad), min(101, maximum + pad))
            if np.isfinite(intervals[0]):
                axis.axvline(intervals[0], color=COLORS["Vanilla"], linewidth=.8, linestyle="--")
            axis.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
            axis.set_ylim(len(METHODS) - .5, -.5)
    save(fig, output, "01_quality")


def figure_size(directory, output):
    records = {(r["dataset"], r["method"], r["size_bin"]): r
               for r in read_table(directory, "defect_size")}
    specs = (("recall_pct", "Recall at calibrated threshold (%)"),
             ("delta_recall_pp", "Change vs. Vanilla (pp)"))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), layout="constrained", sharex="col")
    fig.suptitle("Detection by original mask area with 95% bootstrap intervals", weight="bold")
    x = np.arange(len(SIZE_BINS))
    for col, dataset in enumerate(DATASETS):
        if (dataset, "Vanilla", SIZE_BINS[0]) not in records:
            for axis in axes[:, col]:
                missing(axis)
            continue
        ticks = [f"{size}\nn={records[dataset, 'Vanilla', size]['n']}" for size in SIZE_BINS]
        n = sum(int(records[dataset, "Vanilla", size]["n"]) for size in SIZE_BINS)
        axes[0, col].set_title(f"{DATASET_LABELS[dataset]}  ·  {n:,} anomalies with masks")
        for row, (metric, label) in enumerate(specs):
            axis = axes[row, col]
            axis.set_ylabel(label)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#d8dee4", linewidth=.6)
            single = np.array([int(records[dataset, "Vanilla", size]["n"]) == 1 for size in SIZE_BINS])
            for tick in x[single]:
                axis.axvspan(tick-.21, tick+.21, color="#f2f3f5", zorder=0)
            for index, method in enumerate(METHODS):
                shifted = x + (index - 2.5) * .035
                series = [records[dataset, method, size] for size in SIZE_BINS]
                point, lower, upper = tuple(
                    np.array([as_float(record[metric + suffix]) for record in series])
                    for suffix in ("", "_lower", "_upper")
                )
                axis.vlines(shifted, lower, upper, color=COLORS[method], linewidth=.9, alpha=.55)
                axis.scatter(shifted[single], point[single], marker=MARKERS[method], color=COLORS[method], s=16)
                axis.plot(shifted, np.where(single, np.nan, point), label=LABELS[method], color=COLORS[method],
                          marker=MARKERS[method], linestyle=LINESTYLES[method], markersize=4)
            if row:
                axis.axhline(0, color="#666666", linewidth=.7)
                axis.set_xticks(x, ticks, fontsize=8)
            else:
                axis.set_ylim(-2, 103)
    legend_axis = next((axis for axis in axes[0, :] if axis.axison), None)
    if legend_axis is not None:
        legend_axis.legend(loc="best", ncols=2, fontsize=8, framealpha=.9)
    save(fig, output, "02_defect_size")


def figure_categories(directory, output):
    rows = read_table(directory, "per_category")
    values = {(r["dataset"], r["category"], r["method"]): as_float(r["delta_auroc_pp_vs_vanilla"])
              for r in rows}
    finite = [abs(value) for value in values.values() if np.isfinite(value)]
    limit = max(finite + [1.])
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.2), layout="constrained")
    fig.suptitle("Product AUROC change from Vanilla (percentage points)", weight="bold")
    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad("#dedede")
    image = None
    for dataset, axis in zip(DATASETS, axes):
        categories = [r["category"] for r in rows if r["dataset"] == dataset and r["method"] == "Vanilla"]
        if not categories:
            missing(axis)
            continue
        matrix = np.array([[values[dataset, cat, method] for method in METHODS[1:]]
                           for cat in categories])
        image = axis.imshow(matrix, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        count = sum(int(r["n_test"]) for r in rows if r["dataset"] == dataset and r["method"] == "Vanilla")
        axis.set_title(f"{DATASET_LABELS[dataset]}  ·  {len(categories)} products, {count:,} images", fontsize=10)
        axis.set_xticks(range(len(METHODS) - 1), [LABELS[m] for m in METHODS[1:]],
                        rotation=25, ha="right", fontsize=9)
        axis.set_yticks(range(len(categories)), categories, fontsize=9)
        for (row, col), value in np.ndenumerate(matrix):
            color = "white" if np.isfinite(value) and abs(value / limit) > .65 else "#171717"
            label = f"{value:+.2f}" if np.isfinite(value) else "NA"
            axis.text(col, row, label, ha="center", va="center", color=color, fontsize=8)
    if image is not None:
        fig.colorbar(image, ax=axes, label="ΔAUROC (pp)", shrink=.7)
    save(fig, output, "03_product_differences")


def complement_table(axis, rows):
    axis.set_axis_off()
    axis.set_title("Fourier and P61 at calibrated thresholds", fontsize=10)
    records = []
    for subset in SCOPE_LABELS:
        row = rows.get(subset)
        if row:
            rate = as_float(row["union_pct"])
            records.append([
                f"{SCOPE_LABELS[subset]}\n(n={int(row['n']):,})",
                row["both"], row["fourier_only"], row["p61_only"], row["neither"],
                f"{rate:.2f}%" if np.isfinite(rate) else "NA",
            ])
    tab = axis.table(
        cellText=records, colLabels=("Group", "Both", "Fourier\nonly", "P61\nonly", "Neither", "Either"),
        bbox=[0, .2, 1, .65], cellLoc="center", colWidths=[.23, .13, .17, .15, .15, .17],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(8)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor("#d8dee4")
        if row == 0:
            cell.set_facecolor("#ebeff3")
            cell.set_text_props(weight="bold")
    axis.text(0, 0, "Either = OR recall for anomalies and OR false-positive rate for normals.",
              transform=axis.transAxes, fontsize=8)


def figure_transitions(directory, output):
    paired = {(r["dataset"], r["subset"], r["method"], r["reference"]): r
              for r in read_table(directory, "paired_comparison") if r["category"] == "ALL"}
    unions = {(r["dataset"], r["subset"]): r for r in read_table(directory, "complementarity")}
    comparisons = [(method, "Vanilla") for method in METHODS[1:]] + [("P61", "Fourier")]
    labels = [LABELS[method] + " vs. " + LABELS[reference] for method, reference in comparisons]
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 9), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1, .64]})
    fig.suptitle("Lost and recovered detections at calibrated thresholds", weight="bold")
    y = np.arange(len(comparisons))
    for col, dataset in enumerate(DATASETS):
        for row, subset in enumerate(("all_anomalies", "tiny_anomalies")):
            axis = axes[row, col]
            selection = [paired.get((dataset, subset, method, ref)) for method, ref in comparisons]
            if any(record is None for record in selection):
                missing(axis)
                continue
            lost = [int(r["lost"]) for r in selection]
            saved = [int(r["recovered"]) for r in selection]
            net = [int(r["net_gain"]) for r in selection]
            span = max(lost + saved + [1])
            for idx, (method, _) in enumerate(comparisons):
                axis.barh(idx, -lost[idx], color=COLORS[method], alpha=.44, height=.64)
                axis.barh(idx, saved[idx], color=COLORS[method], height=.64)
                axis.text(span * 1.04, idx, f"{net[idx]:+d}" if net[idx] else "0", va="center", fontsize=8)
            axis.text(span * 1.04, -.72, "Net", va="center", fontsize=8, weight="bold")
            axis.axvline(0, color="#555555", linewidth=.8)
            axis.set_xlim(-span * 1.08, span * 1.38)
            axis.set_ylim(len(comparisons) - .5, -1)
            axis.set_yticks(y, labels, fontsize=8)
            axis.set_xticks([-span, 0, span], [str(span), "0", str(span)])
            axis.set_xlabel("Lost ← images → Recovered", fontsize=9)
            axis.set_title(f"{DATASET_LABELS[dataset]}  ·  {SCOPE_LABELS[subset]}  "
                           f"(n={int(selection[0]['n']):,})", fontsize=10)
        complement = {s: unions[dataset, s] for s in SCOPE_LABELS if (dataset, s) in unions}
        if complement:
            complement_table(axes[2, col], complement)
        else:
            missing(axes[2, col])
    save(fig, output, "04_paired_transitions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    output = args.out_dir or args.results_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for render in (figure_quality, figure_size, figure_categories, figure_transitions):
        render(args.results_dir, output)


if __name__ == "__main__":
    main()
