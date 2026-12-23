"""Plot the four archived 7B development observations per S0 head, without interpolation."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import curve_figures as theme
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

PALETTE, INK, MUTED, GRID = theme.PALETTE, theme.INK, theme.MUTED, theme.GRID
BUDGETS = 192, 72
STEPS = {"pointwise": (4, 7, 20, 140), "local": (4, 7, 20, 140), "global": (4, 9, 20, 140)}
ARMS = tuple((h, e, k) for h, epochs in STEPS.items() for k in BUDGETS for e in epochs)
FULL = "full", 0, 576
TASKS = {
    ("visible", "type", "strict"): ("类型答对", 96),
    ("visible", "location", "strict"): ("定位答对", 86),
    ("visible", "binary", "tau"): ("共同阈值检出", 96),
    ("normal", "binary", "tau"): ("共同阈值误报", 96),
}
TABLES = ("binary_changes", "binary_metrics", "grid", "late", "replay", "answers")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def source(root, pin):
    file = root / "evidence.json"
    check(theme.sha(file) == pin, "wrong table receipt")
    info = json.loads(file.read_bytes())
    check((info["schema"], info["role"], info["views"], info["groups"], info["questions"],
           info["bootstrap_draws"], info["bootstrap_seed"], info["threshold"]) ==
          ("e002-epoch-comparison-v1", "design", 192, 192, 566, 2000, 42, -0.8750000298023224),
          "unrecognized epoch source")
    check(set(info["tables"]) == {k + ".csv" for k in TABLES}, "unknown table list")
    out = {}
    for name in TABLES:
        path = root / (name + ".csv")
        meta = info["tables"][path.name]
        check(path.stat().st_size == meta["bytes"] and theme.sha(path) == meta["sha256"], "changed " + name)
        with path.open(encoding="utf-8", newline="") as f:
            out[name] = list(csv.DictReader(f))
        check(len(out[name]) == meta["rows"], "truncated " + name)
    return out


def arm(row):
    return row["head"], int(row["epoch"]), int(row["k"])


def task(row):
    return row["visibility"], row["kind"], row["rule"]


def indexed(rows, key, population):
    found = {key(r): r for r in rows}
    check(len(found) == len(rows) and set(found) == set(population), "missing, duplicate or unexpected rows")
    return found


def prob(value):
    x = float(value)
    check(0 <= x <= 1 and math.isfinite(x), "invalid proportion")
    return x


def prepare(data):
    rank = indexed([r for r in data["binary_metrics"] if r["scope"] == "all" and r["phase"] == "first"],
                   arm, (*ARMS, FULL))
    points = {a: {} for a in rank}
    for a, r in rank.items():
        y = points[a]
        check(int(r["pairs"]) == 96, "changed binary denominator")
        for field in ("auroc", "ap", "pair_order", "accuracy_tau", "accuracy_tolerant", "accuracy_strict",
                      "tpr", "fpr"):
            y[field] = prob(r[field])
        check(all(abs(y[measure] * 96 - int(r[count])) < 1e-5
                  for count, measure in (("tp", "tpr"), ("fp", "fpr"))) and
              abs((1 + y["tpr"] - y["fpr"]) / 2 - y["accuracy_tau"]) < 1e-7, "confusion matrix changed")
    grid = indexed([r for r in data["grid"] if r["scope"] == "all" and r["visibility"] == "visible"
                    and r["contrast"] == "full"], arm, ARMS)
    for a, r in grid.items():
        check(int(r["n"]) == 96 and int(r["ref_k"]) == 576, "wrong patch population")
        for m in ("recall", "area", "hit"):
            check(float(r["ref_" + m]) == 1, "wrong Full coverage")
            points[a][m], points[FULL][m] = prob(r[m]), 1.
    selected = [r for r in data["answers"] if r["scope"] == "all" and r["contrast"] == "full"
                and task(r) in TASKS]
    rows = indexed(selected, lambda r: (arm(r), task(r)), [(a, t) for a in ARMS for t in TASKS])
    for (a, t), row in rows.items():
        n = TASKS[t][1]
        check(int(row["n"]) == n and int(row["ref_k"]) == 576, "wrong answer population")
        metric = t[1] if t[1] != "binary" else "tpr" if t[0] == "visible" else "fpr"
        for u, prefix in ((a, ""), (FULL, "ref_")):
            val = prob(int(row[prefix + "events"]) / n)
            check(abs(val - points[u].setdefault(metric, val)) < 1e-7, "inconsistent Full or binary counts")
    late = indexed(data["late"], lambda r: (arm(r), task(r)),
                   [((h, 140, k), t) for h in STEPS for k in BUDGETS for t in TASKS])
    for ((h, _, k), t), r in late.items():
        n = TASKS[t][1]
        start, end = (int(rows[(h, e, k), t]["events"]) for e in (20, 140))
        plus, minus = int(r["plus"]), int(r["minus"])
        check(r["contrast"] == "late" and r["scope"] == "all" and
              (r["ref_head"], int(r["ref_epoch"]), int(r["ref_k"]), int(r["n"])) == (h, 20, k, n)
              and (int(r["ref_events"]), int(r["events"])) == (start, end)
              and end - start == plus - minus and min(plus, minus) >= 0 and plus + minus <= n
              and abs(float(r["delta"]) * n - (end - start)) < 1e-5
              and -1 <= float(r["delta_lo"]) <= float(r["delta_hi"]) <= 1
              and prob(r["p_holm"]) >= prob(r["p"]), "inconsistent late contrast")
    return points, late


CHARTS = {
    "answers": ("压缩后，7B 的问答和报警怎样变化",
                "类型和象限用严格生成。二元检出和误报用固定的首位分差阈值，误报越低越好。",
                (("type", "可见缺陷类型正确率  ·  96 题"), ("location", "可见缺陷定位正确率  ·  86 题"),
                 ("tpr", "可见缺陷检出率  ·  96 张"), ("fpr", "正常图误报率  ·  96 张"))),
    "scores": ("同一批二元题的排序和准确率",
               "96 对实物，192 题。AUROC、AP 与阈值准确率使用首位 Yes 与 No 的分数差。宽松生成只多容许一个句点，无法解析计错。",
               (("auroc", "AUROC"), ("ap", "平均精度 AP"), ("accuracy_tau", "准确率  ·  共同阈值"),
                ("accuracy_tolerant", "准确率  ·  生成容许单个句点"))),
    "grid": ("各检查点选中的视觉行覆盖了多少缺陷",
             "96 张可见缺陷图。按图等权。D 是 merger 网格上与掩码重叠面积大于零的格子。Full 的覆盖均为 100%。",
             (("hit", "至少命中一格的图片比例"), ("recall", "D 格平均召回率"), ("area", "平均缺陷面积保留率"))),
}


def heading(fig, title, subtitle, legend):
    h = fig.get_figheight()
    fig.text(.055, 1-.23/h, "E002   /   REAL-IAD    •    设计组    /    四个训练检查点",
             fontsize=11, weight="bold", color="#007B68", va="top")
    fig.text(.055, 1-.56/h, title, fontsize=19, weight="bold", va="top")
    fig.text(.055, 1-1.04/h, subtitle, fontsize=10.8, color=MUTED, va="top")
    if legend:
        keys = [Line2D([0], [0], marker=m, color=c, ms=6, lw=1.6, label=s)
                for s, c, m in PALETTE.values()]
        keys.append(Line2D([0], [0], color=MUTED, ls="--", lw=1.2, label="Full · 576 行"))
        fig.legend(handles=keys, loc="upper right", bbox_to_anchor=(.976, 1-.10/h),
                   frameon=False, ncol=4, handlelength=1.6, columnspacing=1.3, handletextpad=.45, fontsize=10)


def trajectories(points, name):
    title, intro, metrics = CHARTS[name]
    height = 2.41*len(metrics) + 2.32
    fig, axes = plt.subplots(len(metrics), 2, figsize=(12.9, height), dpi=135)
    heading(fig, title, intro, True)
    fig.subplots_adjust(top=1-1.85/height, left=.088, right=.963, bottom=.89/height, hspace=.68, wspace=.26)
    for ax_pair, (key, caption) in zip(axes, metrics):
        observed = [v[key]*100 for v in points.values()]
        low, high = min(observed), max(observed)
        pad = max(1.5, .12*(high-low))
        limits = max(-1.5, low-pad), min(101.5, high+pad)
        for k, ax in zip(BUDGETS, ax_pair):
            ax.set_title(f"{k} 行    /    {caption}  （%）", fontsize=11.6, weight="bold", loc="left", pad=10)
            ax.set_xlim(-.18, 3.18)
            ax.set_ylim(limits)
            ax.set_xticks(range(4), ("4", "7 或 9", "20", "140"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
            ax.grid(axis="y", color=GRID, lw=.7)
            ax.axhline(points[FULL][key]*100, lw=1.2, color=MUTED, ls=(0, (4, 3)))
            for offset, (h, (label, color, marker)) in zip((-.035, 0, .035), PALETTE.items()):
                y = [points[h, epoch, k][key]*100 for epoch in STEPS[h]]
                ax.plot(np.arange(4)+offset, y, marker=marker, color=color, ms=6.3, lw=1.7,
                        markeredgecolor="white", markeredgewidth=.55)
            ax.tick_params(labelsize=9.7, pad=6)
    note = "横轴为离散轮次。第二点为旧召回率优胜轮次，逐格与局部为 7，全图为 9。点位略错开。连线仅连接实测点，各列纵轴在同行内共用。"
    fig.text(.055, .24/height, note, color=MUTED, fontsize=9.8)
    return fig


def contrasts(late):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.55), dpi=140)
    heading(fig, "从第 20 轮到第 140 轮，哪些答案变了",
            "点为后者减前者，单位为百分点。线为同一实物配对重抽的 95% 区间。右侧为事件新增与消失的实物数。", False)
    fig.subplots_adjust(top=.773, left=.121, right=.89, bottom=.119, hspace=.55, wspace=.58)
    extreme = max(abs(float(r[f])) for r in late.values() for f in ("delta", "delta_lo", "delta_hi"))*100
    limit = max(5, 5 * math.ceil(extreme / 5))
    for ax, (t, (caption, n)) in zip(axes.flat, TASKS.items()):
        ax.set_title(f"{caption}  ·  {n} 件" + ("    越低越好" if t[0] == "normal" else ""),
                     fontsize=12, weight="bold", loc="left", pad=11)
        ax.set_xlim(-limit*1.05, limit*1.05)
        ax.set_ylim(-.6, 5.65)
        ax.axvline(0, color=MUTED, lw=1.25)
        ax.axhline(2.5, color=GRID, lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.grid(axis="x", color=GRID, lw=.7)
        labels = []
        ax.text(1.04, 1.055, "新增 / 消失", fontsize=9.3, color=MUTED, transform=ax.transAxes)
        i = 5
        for k in BUDGETS:
            for h, (label, color, marker) in PALETTE.items():
                labels.append(f"{label}   {k}")
                row = late[(h, 140, k), t]
                lo, mid, hi = (100*float(row[x]) for x in ("delta_lo", "delta", "delta_hi"))
                ax.plot((lo, hi), (i, i), color=color, lw=2.1, solid_capstyle="round")
                ax.scatter(mid, i, c=color, marker=marker, s=47, zorder=4, edgecolors="white", lw=.65)
                ax.text(1.04, i, f"+{row['plus']}  /  −{row['minus']}", transform=ax.get_yaxis_transform(),
                        va="center", fontsize=9.7, color=INK)
                i -= 1
        ax.set_yticks(range(5, -1, -1), labels)
        ax.tick_params(pad=6, labelsize=9.8)
    fig.text(.055, .037, "每个头、每档保留行数分别比较。误报新增代表退化。区间逐项计算，24 个双侧检验的 Holm 校正值另见 late.csv。", color=MUTED, size=10)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    check(not args.output.exists(), "need a new figure directory")
    points, late = prepare(source(args.source, args.sha256))
    theme.configure(args.fonts)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        out = Path(folder) / "figures"
        out.mkdir()
        for name in (*CHARTS, "late"):
            fig = contrasts(late) if name == "late" else trajectories(points, name)
            fig.savefig(out / (name + ".png"), metadata={"Software": "VTC Research"})
            plt.close(fig)
        meta = {"source_sha256": args.sha256, "script_sha256": theme.sha(Path(__file__)),
                "theme_sha256": theme.sha(Path(theme.__file__)), "fonts": theme.FONT,
                "figures": {x.name: theme.sha(x) for x in sorted(out.glob("*.png"))}}
        (out / "sources.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        out.rename(args.output)
    print(theme.sha(args.output / "sources.json"))


if __name__ == "__main__":
    main()
