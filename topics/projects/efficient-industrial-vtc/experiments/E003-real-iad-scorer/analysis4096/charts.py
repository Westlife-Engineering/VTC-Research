"""Vector figures drawn from the published aggregate tables."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from blocks import MIN_DROP

from .report import BASELINES, HEADS, VALIDATION_ROLE


COLORS = {
    "pointwise": "#0072B2", "local": "#D55E00", "global": "#009E73",
    "uniform": "#555555", "token_norm": "#999999",
}
LABELS = {"pointwise": "Pointwise", "local": "Local", "global": "Global",
          "uniform": "Uniform", "token_norm": "Token Norm"}
MARKERS = {"pointwise": "o", "local": "s", "global": "^"}
METADATA = {"CreationDate": None, "ModDate": None}


def _style(ax, xlabel=None, ylabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=.65)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def _legend(fig, baseline=(), *, extras=(), loc="outside upper center"):
    handles = [
        Line2D([], [], color=COLORS[head], marker=MARKERS[head], label=LABELS[head], linewidth=1.15, markersize=4)
        for head in HEADS
    ]
    handles += [
        Line2D([], [], color=COLORS[name], label=LABELS[name], linestyle="--", linewidth=1)
        for name in baseline
    ]
    handles.extend(extras)
    fig.legend(handles=handles, loc=loc, ncols=len(handles), frameon=False, fontsize=8)


def _series(ax, rows, field, *, sparse=False, linestyle="-", mark_dense=True):
    ends = []
    for head in HEADS:
        series = sorted((row["epoch"], row[field]) for row in rows
                        if row.get("head", row.get("method")) == head and row[field] is not None)
        if not series:
            continue
        ends.append(series[-1][0])
        color = COLORS[head]
        marker = MARKERS[head]
        primary = [pair for pair in series if not sparse or pair[0] <= 20]
        if primary:
            ax.plot(*zip(*primary), color=color, marker=marker if mark_dense else None, markersize=3,
                    linewidth=1.15, linestyle=linestyle)
        if sparse:
            extension = [pair for pair in series if pair[0] > 20]
            if extension:
                ax.plot(*zip(*extension), color=color, marker=marker, markersize=4, linestyle="none")
    if ends and max(ends) > 20:
        ax.axvline(20, color="#bbbbbb", linewidth=.55, zorder=0)


def _reference(ax, rows, field):
    for row in rows:
        if row["method"] in BASELINES and row[field] is not None:
            ax.axhline(row[field], color=COLORS[row["method"]], linestyle="--", linewidth=.85)


def _save(fig, folder, name):
    fig.savefig(Path(folder) / f"{name}.pdf", metadata=METADATA)
    plt.close(fig)


def _optimization(folder, tables):
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.2), layout="constrained")
    _series(axes[0, 0], tables["training"], "train_loss")
    _series(axes[0, 1], tables["validation"], "validation_bce", sparse=True)
    for ax, ylabel in zip(axes[0], ("Training BCE", "Design BCE"), strict=True):
        _style(ax, "Epoch", ylabel)
    stats = [dict(row, epoch=row["end_epoch"]) for row in tables["block_resources"]]
    _series(axes[1, 0], stats, "max_preclip_gradient_norm", linestyle="none")
    rel = [dict(row, drop_pp=100 * row["relative_bce_drop"] if row["relative_bce_drop"] is not None else None)
           for row in stats]
    _series(axes[1, 1], rel, "drop_pp", linestyle="none")
    axes[1, 1].axhline(100 * MIN_DROP, color="#777777", linestyle="--", linewidth=.9)
    _style(axes[1, 0], "Block endpoint", "Peak preclip gradient norm")
    _style(axes[1, 1], "Block endpoint", "Relative BCE drop (%)")
    _legend(fig)
    _save(fig, folder, "optimization")


def _loss_curves(folder, tables):
    training = tables["training"]
    design = tables["validation"]
    selected = {
        (row["method"], row["epoch"]): row["validation_bce"]
        for row in tables["selections"] if row["role"] == VALIDATION_ROLE and row["method"] in HEADS
    }
    end = max(row["epoch"] for row in training)
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.2), layout="constrained", sharex="col")
    for column, limit in enumerate((20, end)):
        local_design = [row for row in design if row["epoch"] is not None and row["epoch"] <= limit]
        local_training = [row for row in training if row["epoch"] <= limit]
        design_ax, train_ax = axes[:, column]
        _series(design_ax, local_design, "validation_bce", sparse=True)
        _series(train_ax, local_training, "train_loss", mark_dense=False)
        for (head, epoch), loss in selected.items():
            if epoch <= limit:
                design_ax.plot(epoch, loss, marker=MARKERS[head], color=COLORS[head], markerfacecolor="white",
                               markeredgewidth=1.3, markersize=7, linestyle="none", zorder=5)
        # A shared optimum can be labeled once without covering the three loss curves.
        best_epochs = {epoch for _, epoch in selected}
        if column == 0 and len(best_epochs) == 1:
            epoch = next(iter(best_epochs))
            if epoch <= limit:
                design_ax.axvline(epoch, linestyle=":", linewidth=.75, color="#888888", zorder=0)
                design_ax.annotate(f"Epoch {epoch}", (epoch, .96), xycoords=("data", "axes fraction"),
                                   xytext=(5, 0), textcoords="offset points", va="top", color="#444444", fontsize=8)
        _style(design_ax, ylabel="Design BCE")
        _style(train_ax, "Epoch", "Training BCE")
        design_ax.set_title("Dense validation · epochs 1–20" if column == 0 else f"Full record · epochs 1–{end}",
                            loc="left", fontsize=10, fontweight="bold")
        if column == 0:
            train_ax.set_xticks([1, 4, 8, 12, 16, 20])
        else:
            train_ax.set_xticks([1, *range(20, end + 1, 20), *([end] if end % 20 else [])])
        train_ax.set_xlim(.5, limit + max(.5, .018 * limit))
    best = Line2D([], [], color="#444444", marker="o", markerfacecolor="white", markeredgewidth=1.3,
                  markersize=6, linestyle="none", label="Lowest design BCE")
    _legend(fig, extras=(best,), loc="outside lower center")
    _save(fig, folder, "loss_curves")


def _curves(folder, tables):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), layout="constrained")
    for ax, field, label in zip(axes[:, 0], ("average_precision", "auroc"), ("Cell AP", "Cell AUROC"), strict=True):
        _series(ax, tables["validation"], field, sparse=True)
        _reference(ax, tables["validation"], field)
        _style(ax, "Epoch", label)
    for column, budget in enumerate((72, 192), 1):
        rows = [row for row in tables["retention_macro"] if row["scope"] == "visible" and row["budget"] == budget]
        for ax, field, label in zip(axes[:, column], ("hit_rate", "defect_cell_recall"),
                                    ("Macro hit rate", "Macro defect-cell recall"), strict=True):
            _series(ax, rows, field, sparse=True)
            _reference(ax, rows, field)
            _style(ax, "Epoch", label)
        axes[0, column].set_title(f"{budget} of 576 merger rows")
    _legend(fig, BASELINES)
    _save(fig, folder, "design_curves")


def _maxima(folder, tables):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained", width_ratios=(1.5, 1.5, 1))
    normal = [row for row in tables["image_maxima"] if row["state"] == "normal"]
    for ax, field, label in zip(axes[:2], ("p50", "p95"), ("Median logit maximum", "95th percentile logit maximum"),
                                strict=True):
        _series(ax, normal, field, sparse=True)
        _style(ax, "Epoch", label)
    normal_norm = next(row for row in normal if row["method"] == "token_norm")
    axes[2].plot([normal_norm[key] for key in ("p25", "p50", "p75", "p95")], [3, 2, 1, 0], "o", color=COLORS["token_norm"])
    axes[2].set_yticks([3, 2, 1, 0], ["P25", "P50", "P75", "P95"])
    _style(axes[2], "L2 norm maximum")
    axes[2].set_title("Token Norm")
    _legend(fig)
    _save(fig, folder, "normal_image_maxima")


def _paired(folder, tables, role):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.3), layout="constrained", sharey=True, sharex=True)
    labels = [f"{LABELS[head]} − {LABELS[base]}" for head in HEADS for base in BASELINES]
    for i, scope in enumerate(("visible", "tiny_visible")):
        for j, budget in enumerate((72, 192)):
            ax = axes[i, j]
            rows = [row for row in tables[f"paired_macro_{scope}"] if row["comparison"] == role
                    and row["right_method"] in BASELINES and row["budget"] == budget]
            ax.axvline(0, color="#888888", linewidth=.7)
            usable = bool(rows and rows[0]["effective_categories"])
            if usable:
                for index, row in enumerate(rows):
                    for key, offset, color, marker in (("hit", -.15, "#333333", "o"),
                                                        ("recall", .15, "#0072B2", "s")):
                        estimate = row[f"{key}_delta"] * 100
                        low = row[f"{key}_ci_low"] * 100
                        high = row[f"{key}_ci_high"] * 100
                        y = len(rows) - 1 - index + offset
                        ax.plot((low, high), (y, y), color=color, linewidth=1)
                        ax.plot(estimate, y, marker, color=color, markersize=3.5)
                n = rows[0]["visible_n"]
                categories = rows[0]["effective_categories"]
                name = "Visible" if i == 0 else "Tiny visible"
                ax.set_title(f"{name} · {budget}/576 rows · n={n}, classes={categories}", fontsize=9)
            else:
                ax.set_title(f"Tiny visible · {budget}/576 rows", fontsize=9)
                ax.text(.5, .5, "No eligible views", ha="center", va="center", transform=ax.transAxes)
            ax.set_yticks(range(len(labels) - 1, -1, -1), labels, fontsize=8)
            _style(ax, "Paired difference (percentage points)" if i else None)
    handles = [Line2D([], [], color=color, marker=marker, label=label, markersize=4)
               for color, marker, label in (("#333333", "o", "Hit rate"), ("#0072B2", "s", "Defect-cell recall"))]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False, fontsize=8)
    _save(fig, folder, f"{role}_paired")


def figures(folder, tables):
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42}):
        _optimization(folder, tables)
        _curves(folder, tables)
        _maxima(folder, tables)
        has_validation_best = any(row["role"] == VALIDATION_ROLE for row in tables["selections"])
        if has_validation_best:
            _loss_curves(folder, tables)
        _paired(folder, tables, VALIDATION_ROLE if has_validation_best else "cumulative_best")
