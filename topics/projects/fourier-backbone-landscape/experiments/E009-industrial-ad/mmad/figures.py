"""Render E009 MMAD quality and reference contrasts from the summary tables."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .stats import ARM_NAMES, METHODS, TASKS
else:
    from stats import ARM_NAMES, METHODS, TASKS


COLORS = dict(zip(METHODS, ("#5b626b", "#bd6511", "#1a66a7", "#0c806d")))
MARKERS = {"Z": "o", "O": "s", "C": "^"}
TITLES = ("Anomaly detection", "Defect classification", "Defect localization")


def read_csv(directory, name, parser):
    with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        return [
            row for row in csv.DictReader(handle) if row["source"] == "ALL" and row["parser"] == parser
        ]


def draw_point(axis, y, row, color, marker):
    estimate, low, high = [float(row[key]) if row[key] else np.nan
                           for key in ("estimate", "ci95_low", "ci95_high")]
    if np.isfinite(low) and np.isfinite(high):
        axis.hlines(y, low, high, color=color, linewidth=1.4)
    if np.isfinite(estimate):
        axis.scatter(estimate, y, marker=marker, color=color, s=28, zorder=3)


def style_axis(axis):
    axis.grid(axis="x", linewidth=.6, color="#d7dce1")
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def quality(rows, strict=False):
    index = {(row["task"], row["arm"]): row for row in rows}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), layout="constrained")
    title = "MMAD three-task accuracy"
    fig.suptitle(title + (" · Exact one-letter parser" if strict else ""), weight="bold")
    positions = {
        f"{regime}-{method}": 4 * index + offset
        for index, method in enumerate(METHODS)
        for offset, regime in enumerate("ZOC")
    }
    possible = [float(row[key]) for row in rows if row["task"] in TASKS
                for key in ("ci95_low", "ci95_high", "estimate") if row[key]]
    lower = max(-1, min(possible) - 4)
    upper = min(101, max(possible) + 4)
    for idx, (axis, task) in enumerate(zip(axes, TASKS)):
        row = index[task, ARM_NAMES[0]]
        axis.set_title(f"{TITLES[idx]}\n{int(row['n']):,} questions")
        axis.set_xlabel("Source-macro accuracy (%)")
        axis.set_xlim(lower, upper)
        if row["estimate"]:
            axis.axvline(float(row["estimate"]), linestyle="--", color="#7c838a", linewidth=.75)
        for arm in ARM_NAMES:
            draw_point(axis, positions[arm], index[task, arm], COLORS[arm[-1]], MARKERS[arm[0]])
        axis.set_yticks([positions[arm] for arm in ARM_NAMES], ARM_NAMES if idx == 0 else [])
        axis.set_ylim(max(positions.values()) + .6, -.6)
        style_axis(axis)
    fig.supxlabel("Z  No reference     O  Full reference     C  Compressed reference     "
                  "Dashed line  Z-V     Bars  95% paired-bootstrap intervals", fontsize=9)
    return fig


def reference_contrasts(rows, strict=False):
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.3), layout="constrained")
    title = "Effect of adding or compressing the normal reference"
    fig.suptitle(title + (" · Exact one-letter parser" if strict else ""), weight="bold")
    cases = (
        ("O-Z", "O − Z", "Full reference added", "VFDS"),
        ("C-O", "C − O", "Reference compressed", "FDS"),
    )
    index = {(row["comparison"], row["task"], row["candidate"][-1]): row for row in rows}
    possible = [abs(float(row[key])) for row in rows
                if row["task"] in TASKS and row["comparison"] in ("O-Z", "C-O")
                for key in ("ci95_low", "ci95_high", "estimate") if row[key]]
    limit = max(1., max(possible) * 1.12)
    for i, (family, label, subtitle, methods) in enumerate(cases):
        for j, task in enumerate(TASKS):
            axis = axes[i, j]
            axis.axvline(0, color="#60666d", linewidth=.8)
            for y, method in enumerate(methods):
                row = index[family, task, method]
                draw_point(axis, y, row, COLORS[method], MARKERS[row["candidate"][0]])
            axis.set_yticks(range(len(methods)), [METHODS[m] for m in methods] if j == 0 else [])
            axis.set_ylim(len(methods) - .5, -.5)
            axis.set_xlim(-limit, limit)
            n = int(index[family, task, methods[0]]["n"])
            axis.set_title(f"{TITLES[j]}  ·  {n:,} questions" if i == 0 else TITLES[j], fontsize=10)
            axis.set_xlabel(f"{label} accuracy (pp)")
            if j == 0:
                axis.set_ylabel(subtitle, labelpad=12)
            style_axis(axis)
    fig.supxlabel("Positive = higher accuracy in the first configuration. "
                  "Bars = 95% paired-bootstrap intervals.", fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    for parser_name in ("fixed", "strict_letter"):
        strict = parser_name == "strict_letter"
        if args.out_dir is not None:
            output = args.out_dir / "strict" if strict else args.out_dir
        else:
            output = args.results_dir / "strict" / "figures" if strict else args.results_dir / "figures"
        output.mkdir(parents=True, exist_ok=True)
        for basename, table, render in (
            ("01_task_accuracy", "task_results", quality),
            ("02_reference_contrasts", "paired_comparison", reference_contrasts),
        ):
            figure = render(read_csv(args.results_dir, table, parser_name), strict=strict)
            for extension in ("pdf", "png"):
                figure.savefig(output / f"{basename}.{extension}", dpi=200, metadata={"Creator": "E009 MMAD"})
            plt.close(figure)


if __name__ == "__main__":
    main()
