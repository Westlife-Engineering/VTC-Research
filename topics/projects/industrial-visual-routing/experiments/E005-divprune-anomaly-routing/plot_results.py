"""Render two aggregate-only PNG charts for the Markdown report."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

INK = "#162D40"
SLATE = "#496477"
PALE = "#DBE5EA"
TEAL = "#006B63"
GOLD = "#B15116"
COLORS = dict(V="#617889", ST="#32539E", DY=TEAL, SP="#997541", AN="#9B5175", D="#465063")
LABELS = dict(V="DivPrune", ST="静态加权", DY="动态抑制", SP="空间对照", AN="异常优先", D="完整输入")


def visa(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if r["dataset"] == "VisA"]


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(13, height), facecolor="white")
    fig.text(0.026, 0.94, title, va="center", color=INK, fontsize=19, weight="bold")
    fig.text(0.027, 0.855, subtitle, va="center", color=SLATE, fontsize=11.7)
    fig.add_artist(Rectangle((0.026, 0.8), 0.948, 0.002, transform=fig.transFigure, color=PALE))
    return fig


def tidy(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=SLATE, labelsize=11, pad=6)
    ax.set_axisbelow(True)


def forest(folder, output):
    rows = visa(folder, "intervals")
    values = {
        (r["right"], r["metric"]): tuple(float(r[x]) * 100 for x in ("difference", "low", "high"))
        for r in rows
        if r["metric"] in ("micro_recall", "fpr")
    }
    fig = canvas(
        "VisA  |  动态抑制 DY 相对各对照的报警变化",
        "差值均为 DY 减去相应对照，单位为百分点。圆点为实测差值，线段为重新校准阈值后的 95% 配对区间。",
        5.3,
    )
    methods = ["ST", "V", "SP", "AN", "D"]
    for n, (metric, title) in enumerate(
        (
            ("micro_recall", "微小缺陷召回率    722 张  ·  越高越好"),
            ("fpr", "正常件误报率    962 张  ·  越低越好"),
        )
    ):
        left = 0.157 + 0.42 * n
        ax = fig.add_axes((left, 0.19, 0.225, 0.495))
        tidy(ax)
        lim = max(abs(x) for m in methods for x in values[m, metric])
        extent = max(2, math.ceil(lim * 1.05))
        ax.set(xlim=(-extent, extent), ylim=(4.5, -0.5), yticks=[])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True, symmetric=True))
        ax.grid(axis="x", color="#E9EEF1", linewidth=0.8)
        ax.axvline(0, color=SLATE, lw=1.1)
        if n == 1:
            ax.plot([1, 1], [-0.43, 1.43], color=GOLD, lw=1.4, dashes=[3, 2])
        fig.text(left, 0.739, title, weight="bold", color=INK, fontsize=12.7)
        for j, m in enumerate(methods):
            point, lo, hi = values[m, metric]
            color = TEAL if j == 0 else SLATE
            if j == 0:
                ax.axhspan(-0.46, 0.46, color="#E9F6F4", zorder=-2)
            if n == 0:
                y = 0.19 + 0.495 * (1 - (j + 0.5) / len(methods))
                fig.text(0.027, y, m, fontsize=12.3, va="center", weight="bold", color=color)
                fig.text(0.063, y, LABELS[m], fontsize=11.8, va="center", color=INK)
            ax.plot([lo, hi], [j, j], color=color, marker="|", markersize=9, lw=2)
            ax.scatter(point, j, color=color, s=58, zorder=5, edgecolor="white", linewidth=0.8)
            ax.text(
                1.05,
                j,
                f"{point:+.2f}  [{lo:+.2f}, {hi:+.2f}]",
                fontsize=10.6,
                transform=ax.get_yaxis_transform(),
                va="center",
                color=color,
                weight="bold" if not j else "normal",
            )
    fig.text(
        0.027,
        0.045,
        "主比较为 DY 与 ST，二者权重均为 4。橙色短虚线标出 ST 和 V 的误报增幅上限（+1 个百分点）。",
        fontsize=11,
        color=SLATE,
    )
    fig.savefig(output / "paired.png", dpi=170)
    plt.close(fig)


def retention(folder, output):
    cov = {(r["arm"], int(r["prefix"])): r for r in visa(folder, "coverage") if r["group"] == "micro"}
    mlist = ["V", "AN", "ST", "DY", "SP"]
    fig = canvas(
        "VisA  |  选到缺陷所在的格子后，模型发出报警了吗？",
        "同一批 722 张微小缺陷图。只把最终 192 格送入语言模型，前 32 和 64 格均从同一条选点轨迹截取。",
        5.65,
    )
    ax = fig.add_axes((0.072, 0.21, 0.385, 0.43))
    tidy(ax)
    fig.text(0.029, 0.733, "掩码面积保留率（逐图平均）", fontsize=13, weight="bold", color=INK)
    fig.text(0.534, 0.733, "全部相交格入选的图中，检出与漏检各有多少？", fontsize=13, weight="bold", color=INK)
    ax.set(
        ylim=(0, 110),
        xlim=(-0.52, 2.52),
        yticks=[0, 25, 50, 75, 100],
        yticklabels=["0", "25%", "50%", "75%", "100%"],
        xticks=[0, 1, 2],
        xticklabels=["前 32 格", "前 64 格", "最终 192 格"],
    )
    ax.grid(axis="y", color=PALE, linewidth=0.7)
    for j, m in enumerate(mlist):
        first = 0.036 + j * 0.084
        fig.add_artist(Rectangle((first, 0.663), 0.012, 0.018, transform=fig.transFigure, color=COLORS[m]))
        fig.text(first + 0.017, 0.671, m, va="center", fontsize=10.8, color=INK)
        for x, k in enumerate((32, 64, 192)):
            width = 0.155
            value = float(cov[m, k]["area"]) * 100
            cx = x + (j - 2) * 0.178
            ax.bar(cx, value, width, color=COLORS[m])
            ax.text(cx, value + 1.8, f"{value:.0f}", ha="center", fontsize=10.4, color=INK)
    right = fig.add_axes((0.586, 0.2, 0.27, 0.445))
    tidy(right)
    right.set(
        xlim=(0, 722), ylim=(4.55, -0.55), xticks=[0, 200, 400, 600], yticks=list(range(5)), yticklabels=mlist
    )
    right.grid(axis="x", color=PALE, linewidth=0.7)
    for j, (x, c, txt) in enumerate(((0.536, TEAL, "已报警"), (0.632, "#DE9767", "仍漏检"))):
        fig.add_artist(Rectangle((x, 0.663), 0.012, 0.018, transform=fig.transFigure, color=c))
        fig.text(x + 0.017, 0.671, txt, va="center", fontsize=10.8, color=INK)
    fig.text(0.861, 0.671, "漏检 / 全选（张）", fontsize=10.5, color=SLATE, va="center")
    for j, m in enumerate(mlist):
        r = cov[m, 192]
        full = int(r["all_cells"])
        miss = int(r["full_but_missed"])
        right.barh(j, full - miss, color=TEAL, height=0.53)
        right.barh(j, miss, left=full - miss, color="#DE9767", height=0.53)
        right.text(
            1.03,
            j,
            f"{miss} / {full}",
            va="center",
            transform=right.get_yaxis_transform(),
            color=INK,
            fontsize=11.5,
        )
    fig.text(
        0.027,
        0.045,
        "左图先算每张图保留的掩码面积比例，再按图平均。右图各行的样本构成不同，不能据此估计覆盖的因果效应。",
        fontsize=11,
        color=SLATE,
    )
    fig.savefig(output / "coverage.png", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", type=Path, required=True)
    args = p.parse_args()
    font_manager.fontManager.addfont(str(args.font))
    font = font_manager.FontProperties(fname=str(args.font)).get_name()
    plt.rcParams.update({"font.family": ["DejaVu Sans", font], "axes.unicode_minus": False})
    args.out.mkdir(parents=True, exist_ok=True)
    forest(args.tables, args.out)
    retention(args.tables, args.out)


if __name__ == "__main__":
    main()
