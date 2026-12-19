"""Figures of the readings against the kept fraction, read from ``results/curve.csv``.

Static SVG for the report: ``curve`` and ``fixed`` hold four small multiples each, one y-axis
per panel, the linked CSV as the table view; ``rivals`` holds the lead route's differences against
D and against the strongest comparators, with their paired intervals, the linked table being
``intervals.csv``. Labels are English because the server has no Chinese font to draw with.
Colours are slots 1-6 of the reference palette in their documented order (blue, orange, aqua,
yellow, magenta, green), which that palette documents as passing its adjacent-pair checks; the
two trivial controls are neutral grey lines with their own dash patterns, and the full input is
a reference line, not a series. Needs matplotlib: run with the isolated package directory of
E006 on PYTHONPATH (read-only) and MPLCONFIGDIR pointing elsewhere.

    PYTHONPATH=<isolated>:<experiment> MPLCONFIGDIR=<scratch> python -B -m e008.figures
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .collect import RESULTS, ROUTE_NAMES  # noqa: E402
from .common import DATASETS  # noqa: E402

TEXT, MUTED, GRID, RULE = "#191919", "#666666", "#efefef", "#9c9c9c"
ROUTES_FIGURE = {"P61_160510": "#257de0", "AP192": "#f47230", "SETS": "#00b894", "NORM": "#f2a600",
                 "DIV": "#ee7fac", "FASTV": "#008a17"}
FIXED_FIGURE = {"P61_160510": "#257de0", "AN": "#f47230", "ST": "#00b894", "AP192": "#f2a600",
                "A5_side_3": ("#ee7fac", "-"), "A5_side_5": ("#ee7fac", (0, (4, 2))),
                "X_RO_2_LR": ("#008a17", "-"), "X_RO_2_FO": ("#008a17", (0, (4, 2))),
                "X_OO_8_FR": ("#6a4ce2", "-"), "X_OO_8_FO": ("#6a4ce2", (0, (4, 2)))}
CONTROLS = {"RAND": (0, (5, 2)), "UNIFORM": (0, (1.2, 1.6))}
NAMES = {"P61_160510": "P61_160510 (route)", "AP192": "AP192", "SETS": "SETS-VLM", "NORM": "Token norm",
         "DIV": "DivPrune", "FASTV": "FastV", "RAND": "Random", "UNIFORM": "Uniform grid", "AN": "AN",
         "ST": "ST", "A5_side_3": "A5_side_3", "A5_side_5": "A5_side_5", "X_RO_2_LR": "X_RO_2_LR",
         "X_RO_2_FO": "X_RO_2_FO", "X_OO_8_FR": "X_OO_8_FR", "X_OO_8_FO": "X_OO_8_FO"}
PANELS = (("micro", "Micro-defect hits", 1), ("fp", "False alarms", 1),
          ("auroc", "Macro AUROC (%)", 100), ("ap", "Macro AP (%)", 100))


def read(folder=RESULTS):
    """Readings by dataset, configuration and fraction. A fraction that the stop cut short (read for
    some products only) is not drawn: its pooled point would not compare with the others."""
    partial = set()
    if (Path(folder) / "fractions.csv").exists():
        with (Path(folder) / "fractions.csv").open(newline="", encoding="utf-8") as fp:
            partial = {(row["dataset"], int(row["fraction"].split("/")[1])) for row in csv.DictReader(fp) if row["partial"] == "1"}
    table = {}
    with (Path(folder) / "curve.csv").open(newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if (row["dataset"], int(row["fraction"].split("/")[1])) not in partial:
                table.setdefault((row["dataset"], row["config"]), {})[int(row["fraction"].split("/")[1])] = row
    return table


def rivals(folder, table):
    """Per dataset and fraction: the lead route minus D, minus the strongest paper baseline and
    minus the strongest of our own fixed selections (both chosen on micro-defect hits), with the
    95% paired bootstrap interval. Partial fractions are left out, as in the curve figures."""
    out = {ds: [] for ds in DATASETS}
    partial = set()
    if (Path(folder) / "fractions.csv").exists():
        with (Path(folder) / "fractions.csv").open(newline="", encoding="utf-8") as fp:
            partial = {(r["dataset"], int(r["fraction"].split("/")[1])) for r in csv.DictReader(fp) if r["partial"] == "1"}
    iv = {}
    if (Path(folder) / "intervals.csv").exists():
        with (Path(folder) / "intervals.csv").open(newline="", encoding="utf-8") as fp:
            iv = {(r["dataset"], int(r["fraction"].split("/")[1]), r["config"], r["comparator"], r["metric"]): r
                  for r in csv.DictReader(fp) if r["comparator_fraction"] == r["fraction"]}
    for ds in DATASETS:
        lead = table.get((ds, "P61_160510"), {})
        for d in sorted(lead):
            if (ds, d) in partial:
                continue
            best = {}
            for group, members in (("paper", ("SETS", "RAND", "UNIFORM", "NORM", "DIV", "FASTV")), ("own", ("AP192", "ST", "AN"))):
                here = {name: float(table[(ds, name)][d]["micro"]) for name in members if d in table.get((ds, name), {})}
                if here:
                    best[group] = max(here, key=here.get)
            row = dict(fraction=d)
            for series, comparator in (("D", "D"), ("paper", best.get("paper")), ("own", best.get("own"))):
                if comparator is None:
                    continue
                for metric in ("micro", "auroc"):
                    r = iv.get((ds, d, "P61_160510", comparator, metric))
                    if r is None:
                        continue
                    scale = 100 if metric == "auroc" else 1
                    row[(series, metric)] = (float(r["delta"]) * scale, float(r["delta_low"]) * scale, float(r["delta_high"]) * scale,
                                             r["excludes_zero"] in ("True", "1"))
            out[ds].append(row)
    return out


RIVAL_STYLE = {"D": ("#191919", "Full input (D)"), "own": ("#257de0", "Strongest of our fixed selections (AP192, ST, AN)"),
               "paper": ("#ee7fac", "Strongest paper baseline")}


def rival_figure(ds, rows, out, title):
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "font.size": 9, "svg.fonttype": "none", "axes.edgecolor": RULE, "axes.linewidth": 0.6,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "axes.labelcolor": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), facecolor="#ffffff")
    xs_all = [1 / r["fraction"] for r in rows]
    for ax, (metric, label) in zip(axes, (("micro", "Micro-defect hits: P61_160510 minus comparator"),
                                          ("auroc", "Macro AUROC (points): P61_160510 minus comparator"))):
        ax.set_facecolor("#ffffff")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color=RULE, linewidth=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(min(xs_all) / 1.25, max(xs_all) * 1.25)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(xs_all))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: "1/%g" % round(1 / x)))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylabel(label, fontsize=9)
        dodge = {"D": -0.045, "own": 0.0, "paper": 0.045}
        for i, series in enumerate(("D", "own", "paper")):
            color, name = RIVAL_STYLE[series]
            points = [(r["fraction"], r[(series, metric)]) for r in rows if (series, metric) in r]
            if not points:
                continue
            xs = [1 / d * math.exp(dodge[series]) for d, _ in points]
            ys = [v[0] for _, v in points]
            ax.plot(xs, ys, color=color, linewidth=1.3, marker="o", markersize=5, markerfacecolor=color, markeredgecolor="#ffffff",
                    markeredgewidth=0.9, label=name, zorder=4 if series == "paper" else 3)
            for x, (_, v) in zip(xs, points):  # the 95% interval; an open marker when it includes zero
                ax.plot([x, x], [v[1], v[2]], color=color, linewidth=1.2, solid_capstyle="butt", zorder=2)
                if not v[3]:
                    ax.plot([x], [v[0]], marker="o", markersize=5, markerfacecolor="#ffffff", markeredgecolor=color,
                            markeredgewidth=1.2, zorder=5)
        low = [v[1] for r in rows for k, v in r.items() if isinstance(k, tuple) and k[1] == metric]
        high = [v[2] for r in rows for k, v in r.items() if isinstance(k, tuple) and k[1] == metric]
        if low:
            pad = (max(high) - min(low)) * 0.1 or 1.0
            ax.set_ylim(min(low + [0.0]) - pad, max(high + [0.0]) + pad)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=TEXT,
               bbox_to_anchor=(0.5, 0.004), handlelength=2.4, columnspacing=1.8)
    fig.suptitle(title, fontsize=10.5, color=TEXT, y=0.985)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94), w_pad=2.2)
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, format="svg", facecolor="#ffffff")
    fig.savefig(target.with_suffix(".png"), format="png", dpi=110, facecolor="#ffffff")
    plt.close(fig)


def style(color, dash="-"):
    return dict(color=color, linestyle=dash, linewidth=1.6, solid_joinstyle="round", solid_capstyle="round",
                marker="o", markersize=5.5, markerfacecolor=color, markeredgecolor="#ffffff", markeredgewidth=1.0)


def draw(ax, points, metric, scale, color, dash="-", linewidth=1.6, marker=True, label=None, zorder=3):
    xs = sorted(points)
    if not xs:
        return None
    ys = [float(points[d][metric]) * scale for d in xs]
    spec = style(color, dash)
    spec.update(linewidth=linewidth, zorder=zorder)
    if not marker:
        spec.update(marker="", markeredgecolor=color)
    line, = ax.plot([1 / d for d in xs], ys, label=label, **spec)
    return line


def figure(ds, table, series, controls, out, band=False, title=""):
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "font.size": 9, "svg.fonttype": "none", "axes.edgecolor": RULE, "axes.linewidth": 0.6,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "axes.labelcolor": TEXT})
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.9), facecolor="#ffffff")
    full = table.get((ds, "D"), {})
    ticks = sorted({d for (name, _), points in table.items() if name == ds for d in points})
    for ax, (metric, label, scale) in zip(axes.flat, PANELS):
        ax.set_facecolor("#ffffff")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xscale("log")
        ax.set_xlim(1 / (max(ticks) * 1.35), 1 / (min(ticks) * 0.72))
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1 / d for d in ticks]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: "1/%g" % round(1 / x)))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylabel(label, fontsize=9)
        if band:
            others = [name for name in ROUTE_NAMES if name != "P61_160510"]
            low = {d: min(float(table[(ds, name)][d][metric]) for name in others if d in table.get((ds, name), {}))
                   for d in ticks if any(d in table.get((ds, name), {}) for name in others)}
            high = {d: max(float(table[(ds, name)][d][metric]) for name in others if d in table.get((ds, name), {}))
                    for d in low}
            xs = sorted(low)
            ax.fill_between([1 / d for d in xs], [low[d] * scale for d in xs], [high[d] * scale for d in xs],
                            color="#257de0", alpha=0.13, linewidth=0, zorder=1, label="Other 6 routes (min–max)")
        if full:
            draw(ax, full, metric, scale, MUTED, dash=(0, (5, 3)), marker=False, label="Full input (D)", zorder=2)
        for name, (dash) in controls.items():
            if (ds, name) in table:
                draw(ax, table[(ds, name)], metric, scale, MUTED, dash=dash, linewidth=1.2, label=NAMES[name], zorder=3)
        for name, color in series.items():
            if (ds, name) not in table:
                continue
            if isinstance(color, tuple):
                line = draw(ax, table[(ds, name)], metric, scale, color[0], dash=color[1], label=NAMES[name])
            else:
                line = draw(ax, table[(ds, name)], metric, scale, color, linewidth=2.0 if name == "P61_160510" else 1.6,
                            label=NAMES[name], zorder=4 if name == "P61_160510" else 3)
        values = [float(points[d][metric]) * scale for (name, _), points in table.items() if name == ds for d in points]
        if full:
            values.append(float(next(iter(full.values()))[metric]) * scale)
        if values:
            low, high = min(values), max(values)
            pad = (high - low) * 0.08 or 1.0
            ax.set_ylim(max(0.0, low - pad) if metric in ("micro", "fp") and low - pad < 0 else low - pad, high + pad)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    rows = -(-len(labels) // 4)
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=TEXT,
               bbox_to_anchor=(0.5, 0.012), handlelength=2.6, columnspacing=1.6)
    fig.suptitle(title, fontsize=10.5, color=TEXT, y=0.985)
    fig.tight_layout(rect=(0, 0.055 + 0.026 * rows, 1, 0.955), h_pad=1.6, w_pad=1.8)
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, format="svg", facecolor="#ffffff")
    fig.savefig(target.with_suffix(".png"), format="png", dpi=110, facecolor="#ffffff")
    plt.close(fig)
    return len(labels)


def build(folder=RESULTS, out=None):
    out = Path(out) if out else folder / "figures"
    table = read(folder)
    made = []
    for ds in DATASETS:
        if (ds, "P61_160510") not in table:
            continue
        title = f"{'VisA' if ds == 'VisA' else 'MVTec AD'}, native resolution: readings against the kept fraction of visual rows"
        made.append(("curve", ds, figure(ds, table, ROUTES_FIGURE, CONTROLS, out / f"curve_{ds}.svg", band=True, title=title)))
        made.append(("fixed", ds, figure(ds, table, FIXED_FIGURE, {}, out / f"fixed_{ds}.svg", title=title)))
    for ds, rows in rivals(folder, table).items():  # the lead route against D and the strongest comparators
        if rows:
            rival_figure(ds, rows, out / f"rivals_{ds}.svg",
                         f"{'VisA' if ds == 'VisA' else 'MVTec AD'}, native resolution: P61_160510 (route) minus comparators at the same kept fraction")
            made.append(("rivals", ds, len(RIVAL_STYLE)))
    return made


if __name__ == "__main__":
    for kind, ds, count in build():
        print(kind, ds, count)
