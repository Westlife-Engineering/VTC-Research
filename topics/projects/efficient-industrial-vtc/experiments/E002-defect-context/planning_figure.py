"""Render aggregate-only planning figures from an independently registered E002 prelock."""
from __future__ import annotations

import argparse
import csv
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import curve_figures as theme
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from diagnostics import power_primary, power_stats, review
from real_eval import latency_power
from real_eval.time_export import TARGETS


COLUMNS = tuple((selector, 576 // divisor) for selector, divisor in power_primary.COLUMNS)
SERIES = (
    ("四格同时支持", theme.INK, "D", "-"),
    ("VisionSelector · 192", "#1267B6", "o", "-"),
    ("VisionSelector · 72", "#1267B6", "s", "--"),
    ("逐格 S0 · 192", "#007B68", "o", "-"),
    ("逐格 S0 · 72", "#007B68", "s", "--"),
)
REFERENCE = "#9B5A23"
TIMING_CASES = ("empirical", "parity", "boundary", "margin")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_json(ref):
    path = Path(ref["path"])
    require(path.is_absolute(), "Expected an absolute path from the prelock")
    return json.loads(review._locked_bytes(path, ref["sha256"]))


def frequency(value, draws):
    require(type(value) in (int, float) and 0 <= value <= 1 and float(value * draws).is_integer(),
            "Probability must represent whole outer draws")
    return value


def probability(record, draws):
    value = frequency(record["probability"], draws)
    wilson_bounds(value, record["mc_ci95"])
    return value


def wilson_bounds(p, bounds):
    lo, hi = bounds
    # At p=1 the producers can round the upper endpoint to the preceding float.
    eps = 4 * np.finfo(float).eps
    require(0 <= lo <= hi <= 1 and lo - eps <= p <= hi + eps, "Invalid Wilson simulation interval")
    return min(lo, p), max(hi, p)


def projections_by_size(data):
    rows = data["projections"]
    observed, *grid = rows
    n_classes = len(data["classes"])
    observed_sizes = set(data["classes"].values())
    expected = [n for n in power_stats.PER_CLASS if observed_sizes != {n}]
    require(observed["allocation"] == "observed-allocation" and observed["objects"] == data["objects"]
            and [row["allocation"] for row in grid] == [f"{n}-per-class" for n in expected]
            and [row["objects"] for row in grid] == [n_classes * n for n in expected],
            "Allocation grid disagrees with the design counts")
    # The native producer deduplicates balance points that match the original allocation.
    by_size = dict(zip(expected, grid, strict=True))
    return {n: by_size.get(n, observed) for n in power_stats.PER_CLASS}


def load_primary(lock):
    protocol = lock["protocol"]
    refs = lock["spec"]["artifacts"]
    data = frozen_json(refs["joint_planning"])
    expected = dict(schema="e002-primary-planning-v1", provenance="estimate", role="design", scope="all",
                    primary=power_primary.PANEL, metric=power_primary.METRIC, direction=-1, assumed_true_effect=-.05,
                    outer=power_stats.OUTER_DRAWS, inner=power_stats.BOOTSTRAPS, seed=power_stats.SEED,
                    reference=power_stats.POWER_TARGET, formal_acceptance_size="insufficient-evidence",
                    cohort=refs["design"]["sha256"], power_sha256=refs["power"]["sha256"])
    code = {name: protocol["code_sha256"][name] for name in ("power.py", "power_stats.py", "power_primary.py", "receipts.py")}
    columns, classes = data["columns"], data["classes"]
    require(all(data.get(k) == v for k, v in expected.items()) and data["code"] == code
            and tuple((c["selector"], c["k"]) for c in columns) == COLUMNS
            and len(classes) == protocol["category_count"]
            and all(type(n) is int and n > 0 for n in classes.values())
            and sum(classes.values()) == data["objects"], "Expected the prelocked full-design primary planning export")
    for column in columns:
        counts = column["by_class"]
        require(counts.keys() == classes.keys() and all(type(n) is int and 0 <= n <= classes[c] for c, n in counts.items())
                and sum(counts.values()) == column["comparable"], "Invalid comparable-object counts")
    projections_by_size(data)
    for row in data["projections"]:
        support = [probability(x, data["outer"]) for x in row["primary_5pp_by_column"]]
        available = [probability(x, data["outer"]) for x in row["available_intervals"]]
        joint = probability(row["primary_5pp_joint"], data["outer"])
        require(len(support) == len(available) == len(COLUMNS)
                and all(joint <= s <= a for s, a in zip(support, available, strict=True))
                and row["reaches_planning_reference"] is (joint >= data["reference"]),
                "Primary probabilities disagree with the margins or interval availability")
    return data


def load_timing(lock):
    refs = lock["spec"]["artifacts"]
    ref = refs["timing_power"]
    summary = frozen_json(ref)
    cases = dict(latency_power.SCENARIOS)
    require(cases.keys() == set(TIMING_CASES), "Unknown latency planning scenario set")
    keys = set(product(TARGETS, cases, latency_power.PER_CLASS))
    n_classes = lock["protocol"]["category_count"]
    expected = dict(schema="vtc-real-timing-planning-v1", provenance="estimate", formal_size="undetermined",
                    source=refs["timing_source"]["sha256"], design_sha256=refs["design"]["sha256"],
                    algorithm=lock["protocol"]["code_sha256"]["E001/real_eval/latency_power.py"],
                    pilot_objects=2 * n_classes, classes=n_classes, outer=latency_power.OUTER,
                    inner=latency_power.BOOTSTRAPS, seed=latency_power.SEED, rows=len(keys))
    require(all(summary.get(k) == v for k, v in expected.items()), "Expected the prelocked E001 latency planning export")

    payload = review._locked_bytes(Path(ref["path"]).with_name("planning.csv"), summary["file_sha256"])
    reader = csv.DictReader(StringIO(payload.decode("utf-8"), newline=""))
    fields = ("arm", "scenario", "per_class", "objects", "rescale", "population_p50_ratio", "population_p95_ratio",
              *review.TIMING_PROBABILITIES, "timing_ref80")
    require(reader.fieldnames == list(fields), "Unexpected timing planning CSV columns")
    values = {}
    for row in reader:
        require(None not in row and None not in row.values(), "Malformed timing planning row")
        arm, case, n = row["arm"], row["scenario"], int(row["per_class"])
        key = arm, case, n
        require(key in keys and key not in values and int(row["objects"]) == n_classes * n,
                "Unknown, duplicate or inconsistent timing allocation")
        p = frequency(float(row["timing_pass"]), summary["outer"])
        wilson_bounds(p, (float(row["timing_mc_lo"]), float(row["timing_mc_hi"])))
        require(all(p <= float(row[field]) <= 1 for field in ("p50_pass", "p95_pass"))
                and row["timing_ref80"] == str(p >= .80), "Invalid timing planning probability")
        values[key] = p
    require(values.keys() == keys, "Incomplete timing planning grid")
    return summary, values


def planning_series(row):
    estimates = [row["primary_5pp_joint"], *row["primary_5pp_by_column"]]
    marginal_available = [r["probability"] > 0 for r in row["available_intervals"]]
    return estimates, [all(marginal_available), *marginal_available]


def primary_figure(data):
    fig, (design, grid) = plt.subplots(1, 2, figsize=(12.9, 6.1), width_ratios=[1.05, 1.67])
    fig.subplots_adjust(left=.182, right=.97, top=.695, bottom=.272, wspace=.30)
    fig.text(.044, .943, "E002  ·  主定位题的样本量估计", size=21, weight="bold", va="top")
    fig.text(.044, .86, "可见缺陷实物｜移除缺陷格与移除等量匹配普通格相比，假定四格严格定位正确率均下降 5 个百分点。",
             color=theme.MUTED, va="top")
    n_classes, n_objects = len(data["classes"]), data["objects"]
    design.set_title(f"设计组原配额 · {n_classes} 类 / {n_objects} 件", loc="left", weight="bold", pad=10)
    grid.set_title("每类等额的模拟配额", loc="left", weight="bold", pad=10)
    quota = projections_by_size(data)
    observed = data["projections"][0]
    estimates, available = planning_series(observed)
    labels = [SERIES[0][0], *[f"{label}  ({c['comparable']}/{n_objects})"
                              for (label, *_), c in zip(SERIES[1:], data["columns"], strict=True)]]
    design.set_yticks(range(len(SERIES)), labels)
    design.tick_params(axis="y", labelsize=9.8, pad=7)
    design.set_ylim(4.53, -.53)
    design.set_xlim(-.06, 1.035)
    design.set_xticks([0, .25, .50, .75, 1.], ["0%", "25%", "50%", "75%", "100%"])
    design.set_xlabel("支持概率 · 设计组可比实物数见左侧", labelpad=8)
    design.grid(axis="x", color=theme.GRID)
    design.axvline(data["reference"], color=REFERENCE, linestyle=":", zorder=2)
    design.set_axisbelow(True)
    for i, ((_, color, marker, _), record, usable) in enumerate(zip(SERIES, estimates, available, strict=True)):
        if not usable:
            design.plot(0, i, marker="x", color=theme.MUTED, ms=7, mew=1.3)
            continue
        p = record["probability"]
        lo, hi = wilson_bounds(p, record["mc_ci95"])
        design.errorbar(p, i, xerr=[[p - lo], [hi - p]], fmt=marker, color=color, capsize=3, ms=6)
        # Always keep the probability label within the plotted width.
        right = p <= .77
        design.annotate(f"{p:.1%}", (hi if right else lo, i), xytext=(6 if right else -6, 0),
                        textcoords="offset points", va="center", ha="left" if right else "right", size=9, color=color,
                        bbox=dict(fc="white", ec="none", pad=.3))

    x = list(quota)
    grid.set_xscale("log", base=2)
    grid.set_xlim(3.45, 148)
    grid.set_xticks(x, [f"{n}\n原配额" if quota[n] is observed else str(n) for n in x])
    grid.set_xlabel(f"每类候选实物（件） · 总件数为每类配额 × {n_classes}", labelpad=5)
    grid.set_ylim(-.07, 1.04)
    grid.set_yticks([0, .25, .50, .75, 1.])
    grid.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    grid.set_ylabel("支持概率", labelpad=5)
    grid.grid(axis="y", color=theme.GRID)
    grid.set_axisbelow(True)
    grid.axhline(data["reference"], color=REFERENCE, linestyle=":", zorder=2)
    estimates_by_size, valid = zip(*(planning_series(row) for row in quota.values()), strict=True)
    for i, (label, color, marker, style) in reversed(list(enumerate(SERIES))):
        ys = np.array([rows[i]["probability"] if flags[i] else np.nan
                       for rows, flags in zip(estimates_by_size, valid, strict=True)])
        grid.plot(x, ys, label=label, color=color, marker=marker, linestyle=style, linewidth=2.1 if i == 0 else 1.4,
                  ms=5 if i == 0 else 4, zorder=5 if i == 0 else 4)
        if i == 0:
            bounds = np.array([rows[i]["mc_ci95"] if flags[i] else [np.nan, np.nan]
                               for rows, flags in zip(estimates_by_size, valid, strict=True)])
            grid.fill_between(x, bounds[:, 0], bounds[:, 1], color=color, alpha=.13, linewidth=0, zorder=3)
    for n, flags in zip(x, valid, strict=True):
        if not flags[0]:
            grid.plot(n, -.032, marker="x", color=theme.MUTED, ms=7, mew=1.3, zorder=6)
    handles = [Line2D([], [], label=label, color=color, marker=marker, linestyle=style, ms=5)
               for label, color, marker, style in SERIES]
    handles.append(Line2D([], [], label=f"{data['reference']:.0%} 规划参考", color=REFERENCE, linestyle=":"))
    fig.legend(handles=handles, ncols=6, loc="upper left", bbox_to_anchor=(.038, .817), frameon=False, fontsize=9.5)
    figure_notes(fig, [
        "估计来自单批规划模拟。外层 256 次按品类共同重抽实物，内层 2,000 次取双侧 95% 百分位区间，所有外层模拟均入分母。",
        "支持要求区间非零宽且严格低于零（容差 1e-10）。× 表示相应格在所有模拟中无可用区间，联合项有任一此类格即标 ×。",
        "短须和阴影是 Wilson 95% 蒙特卡洛区间。每类配额含不合格实物，原配额相同时复用同一次模拟。正式验收样本量待定。",
        "图中 −5 个百分点为情景假设。八个方向的重复判定须分别评估设计批与独立复核批。",
    ])
    return fig


def figure_notes(fig, lines):
    for i, line in enumerate(lines):
        fig.text(.044, .148 - i * .032, line, size=9.4, color=theme.MUTED, va="top")


def timing_figure(summary, values):
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 7.85), sharey=True)
    fig.subplots_adjust(left=.121, right=.966, top=.789, bottom=.255, wspace=.075)
    fig.text(.044, .945, "E001  ·  自然生成时延的样本量估计", size=21, weight="bold", va="top")
    n_classes, n_objects = summary["classes"], summary["pilot_objects"]
    fig.text(.044, .888, f"设计组计时样本 {n_classes} 类 / {n_objects} 件 · 672² · 末位投影 · 同卡配对墙钟。"
             "每行单独比较相邻 Full，同时满足 P50 与 P95 三项条件才计通过。", color=theme.MUTED, va="top")
    shades = LinearSegmentedColormap.from_list("latency", ["#F0F5F9", "#91BCD8", "#0C5189"])
    quota = latency_power.PER_CLASS
    targets = dict(latency_power.SCENARIOS)
    for ax, case in zip(axes, TIMING_CASES, strict=True):
        target = targets[case]
        heading = "设计组经验分布" if target is None else f"假定总体 P50 比为 {target:.2f}"
        matrix = np.array([[values[arm, case, n] for n in quota] for arm in TARGETS])
        image = ax.imshow(matrix, aspect="auto", cmap=shades, vmin=0, vmax=1, interpolation="nearest")
        rows, columns = np.nonzero(matrix >= .80)
        ax.scatter(columns, rows, s=8, c="white", marker="o", linewidths=0)
        ax.set_xticks(range(len(quota)), quota)
        ax.set_xticks(np.arange(len(quota) + 1) - .5, minor=True)
        ax.set_yticks(np.arange(0, len(TARGETS) + 1, 2) - .5, minor=True)
        ax.grid(which="minor", color="white", lw=.85)
        ax.tick_params(which="minor", length=0)
        ax.set_title(heading, size=12, weight="bold", pad=10)
        ax.set_xlabel("每类实物（件）", size=10)
    arms = [arm.rsplit("-", 1) for arm in TARGETS]
    axes[0].set_yticks(range(len(TARGETS)), [f"{method} · {576 // int(divisor)}" for method, divisor in arms], size=9.5)
    cax = fig.add_axes([.125, .179, .238, .021])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, .25, .50, .75, 1.],
                       format=PercentFormatter(1, decimals=0))
    bar.outline.set_visible(False)
    fig.text(.374, .189, "时延通过概率 · 白点达到 80% 规划参考", color=theme.MUTED, va="center", size=10)
    figure_notes(fig, [
        "同次模拟要求候选 / Full 的 P50 点估计 ≤ 0.90，Full / 候选的 P50 比值 95% 区间下界 > 1，候选 / Full 的 P95 比值 95% 区间上界 ≤ 1.05。",
        "三种假定情景对候选耗时乘同一常数，P95 随同缩放。按品类重抽实物，外层 256 次，内层 2,000 次取双侧百分位区间。零宽计未定。",
        "通过概率以所有外层模拟为分母。每类只从原有两件经验实物重抽。图中概率只涉及时延门槛，正式验收样本量待定。",
    ])
    return fig


def render(prelock, sha256, fonts, output, *, timing=False):
    lock = json.loads(review._locked_bytes(prelock, sha256))
    require(lock.get("schema") == review.PRELOCK_SCHEMA and lock["protocol"]["source_role"] == review.SOURCE_ROLE
            and lock["protocol"]["role"] == review.REVIEW_ROLE
            and tuple(lock["spec"]["selectors"]) == review.SELECTORS, "Expected the three-selector E002 review prelock")
    primary = load_primary(lock)
    latency = load_timing(lock) if timing else None
    require(not output.exists(), "Choose a new output directory")
    theme.configure(fonts)
    metadata = {"Prelock SHA-256": sha256, "Joint planning SHA-256": lock["spec"]["artifacts"]["joint_planning"]["sha256"]}
    with TemporaryDirectory(prefix=".planning-figures-", dir=output.parent) as tmp:
        staged = Path(tmp) / "figures"
        staged.mkdir()
        fig = primary_figure(primary)
        fig.savefig(staged / "e002-primary-planning.png", dpi=175, metadata=metadata)
        plt.close(fig)
        if latency:
            fig = timing_figure(*latency)
            fig.savefig(staged / "e001-latency-planning.png", dpi=175, metadata={
                "Prelock SHA-256": sha256,
                "Timing planning SHA-256": lock["spec"]["artifacts"]["timing_power"]["sha256"],
                "Timing CSV SHA-256": latency[0]["file_sha256"],
            })
            plt.close(fig)
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prelock", type=Path, required=True)
    parser.add_argument("--prelock-sha256", required=True)
    parser.add_argument("--fonts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing", action="store_true", help="also render the separate E001 latency planning grid")
    args = parser.parse_args()
    try:
        render(args.prelock, args.prelock_sha256, args.fonts, args.output, timing=args.timing)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
