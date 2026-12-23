"""Offline Chinese-language figures for the frozen S0 development curves."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np

INK, MUTED, GRID = "#15304A", "#47627A", "#DFE8EE"
PALETTE = {"pointwise": ("逐格", "#1267B6", "o"), "local": ("局部残差", "#C14C05", "s"),
           "global": ("全图残差", "#007B68", "^")}
FONT = {"Regular": "81cb2594914ac06be36192a80d25de48d56c1f3c246b700f7e7fff8609d90a47",
        "Bold": "5551fd38f1669fdff54db071029bf013b9e1820721987c35807e8b427c8a4e39"}
EPOCHS = (*range(1, 21), *range(30, 141, 10))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(fonts):
    for weight, expected in FONT.items():
        file = fonts / f"NotoSansCJKsc-{weight}.otf"
        if sha(file) != expected:
            raise ValueError(f"Unexpected figure font {file}")
        fm.fontManager.addfont(str(file))
    mpl.rcParams.update({"font.family": "Noto Sans CJK SC", "font.size": 11,
                         "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "xtick.major.size": 0, "ytick.major.size": 0,
                         "axes.grid": False, "savefig.facecolor": "white"})


def load_data(root):
    evidence = json.loads((root / "curves/evidence.json").read_text())
    file = root / "curves/measured.csv"
    if sha(file) != evidence["table"] or any(sha(root / k) != v for k, v in evidence["inputs"].items()):
        raise ValueError("curve tables differ from the checked measurements")
    with file.open(encoding="utf-8") as stream:
        obs = list(csv.DictReader(stream))
    with (root / "s0/training.csv").open(encoding="utf-8") as stream:
        tr = list(csv.DictReader(stream))
    for rows, epochs in ((obs, EPOCHS), (tr, tuple(range(1, 141)))):
        if len(rows) != 3 * len(epochs) or any(
                tuple(int(x["epoch"]) for x in rows if x["head"] == h) != epochs for h in PALETTE):
            raise ValueError("duplicate, missing or reordered epochs")
    grouped = {h: [r for r in obs if r["head"] == h] for h in PALETTE}
    train = {h: [float(r["train_loss"]) for r in tr if r["head"] == h] for h in PALETTE}
    return grouped, train


def canvas(title, subtitle, footer, rows):
    fig = plt.figure(figsize=(12.2, 2.56*rows+2.26), dpi=155)
    fig.text(.06, .975, "E003   /   REAL-IAD     •     S0", color="#007B68", size=12, weight="bold", va="top")
    fig.text(.06, 1-.54/fig.get_figheight(), title, size=19, weight="bold", va="top")
    fig.text(.06, 1-1.04/fig.get_figheight(), subtitle, size=10.6, color=MUTED, va="top")
    for i, (name, color, marker) in enumerate(PALETTE.values()):
        x = .644 + (.087 if i >= 1 else 0.) + (.129 if i == 2 else 0.)
        y = 1 - .35 / fig.get_figheight()
        fig.add_artist(Line2D([x], [y], marker=marker, ms=7, color=color, transform=fig.transFigure))
        fig.text(x+.013, y, name, color=color, size=11, weight="bold", va="center")
    fig.text(.06, .17 / fig.get_figheight(), footer, color=MUTED, size=9.5, va="bottom")
    boxes = fig.add_gridspec(rows, 2, left=.081, right=.973, top=1-1.77/fig.get_figheight(),
                             bottom=.82/fig.get_figheight(), wspace=.23, hspace=.68)
    return fig, boxes


def plot_panel(fig, box, metric, name, ticks, decimals, points, train, scale):
    grid = box.subgridspec(1, 2, width_ratios=(1, 1.26), wspace=.072)
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1], sharey=ax1)
    ax1.set_title(name, fontsize=12.3, weight="bold", loc="left", pad=9, x=-.03)
    pad = (ticks[-1] - ticks[0]) * .052
    ax1.set_ylim(ticks[0] - pad, ticks[-1] + pad)
    ax1.yaxis.set_major_locator(FixedLocator(ticks))
    ax1.yaxis.set_major_formatter(FormatStrFormatter("%." + str(decimals) + "f"))
    ax2.tick_params(labelleft=False)
    for i, axes in enumerate((ax1, ax2)):
        axes.set_xlim((.15, 20.8) if i == 0 else (21, 144))
        axes.set_xticks([1, 4, 7, 10, 15, 20] if i == 0 else [30, 60, 90, 120, 140])
        axes.grid(axis="y", color=GRID, linewidth=.75)
        axes.tick_params(axis="both", which="major", labelsize=9.5, pad=4)
        axes.set_axisbelow(True)
        if metric == "grid_accuracy":
            axes.axhline(float(points["pointwise"][0]["grid_all_negative_accuracy"])*100, color="#738797",
                         ls=(0, (3, 2)), lw=1.1)
        if i == 0:
            axes.axvline(4, color="#8C9FAF", linewidth=.8, ls=(0, (2, 2)))
        for h, (_, c, marker) in PALETTE.items():
            if metric == "train":
                x = np.arange(1, 141)
                y = np.asarray(train[h])
            else:
                y = np.array([float(r[metric])*scale for r in points[h]])
                x = np.asarray(EPOCHS)
            if not np.isfinite(y).all() or y.min() < ticks[0] - pad or y.max() > ticks[-1] + pad:
                raise ValueError(f"Unplotted value for {metric} {h} {y.min()} {y.max()}")
            sel = x <= 20 if i == 0 else x > 20
            axes.plot(x[sel], y[sel], lw=1.6 if i == 0 or metric == "train" else 1.2, color=c,
                      linestyle="-" if i == 0 or metric == "train" else (0, (2, 2)),
                      marker=None if metric == "train" else marker, ms=3.4 if i == 0 else 4.4, mew=.2,
                      solid_joinstyle="round", alpha=.96)
    ax2.spines["left"].set_visible(True)
    ax2.spines["left"].set_color(GRID)


def sheet(out, filename, points, train, title, subtitle, items, footer=None):
    if footer is None:
        footer = "横轴为训练轮次。左段放大前 20 轮，右段每 10 轮验证一次。点为实测，虚线仅连接相邻测量。竖虚线标出第 4 轮。"
    fig, boxes = canvas(title, subtitle, footer, len(items)//2)
    for i, row in enumerate(items):
        plot_panel(fig, boxes[i//2, i%2], *row[:-1], points, train, row[-1])
    fig.savefig(out / (filename + ".png"), metadata={"Software": "E003 / S0"})
    plt.close(fig)


def render(root, out, fonts):
    configure(fonts)
    obs, train = load_data(root)
    out.mkdir(exist_ok=False)
    sheet(out, "loss", obs, train, "训练损失继续下降，验证损失在早期达到最低",
          "训练 4,096 个视角，验证 512 个视角。逐格加权 BCE 中正格权重为 20。下排各按 256 张图 × 576 格取平均。", [
              ("train", "训练损失", [0, .07, .14, .21], 2, 1),
              ("validation_bce", "验证损失", [.12, .18, .24, .30], 2, 1),
              ("normal_bce", "正常图的验证损失", [0, .015, .03, .045], 3, 1),
              ("visible_bce", "可见缺陷图的验证损失", [.2, .35, .5, .65], 2, 1)],
          "横轴为轮次，左段放大前 20 轮。训练每轮记录，验证从第 20 轮后每 10 轮测量。竖虚线为第 4 轮，点线仅连接实测验证值。")
    sheet(out, "ranking", obs, train, "按格和按图看，分数排序的变化不同",
          "上排合并验证集全部 294,912 格。下排用每图最大格分数区分正常与可见缺陷，各 256 图。图级分数仅作诊断。", [
              ("grid_auroc", "格级 AUROC", [.945, .955, .965, .975], 3, 1),
              ("grid_ap", "格级 AP", [.42, .47, .52, .57], 2, 1),
              ("max_auroc", "图级 AUROC", [.82, .86, .90, .94], 2, 1),
              ("max_ap", "图级 AP", [.85, .88, .91, .94], 2, 1)])
    sheet(out, "accuracy", obs, train, "格级准确率上升时，仍可能漏掉更多缺陷格",
          "固定以 logit > 0 判为缺陷。1,778 个正格和 293,134 个负格。若全部预测为负，准确率仍有 99.40%（灰色横线）。", [
              ("grid_accuracy", "准确率 ACC（%）", [98.6, 98.9, 99.2, 99.5], 1, 100),
              ("grid_balanced_accuracy", "平衡准确率（%）", [76, 78.5, 81, 83.5], 1, 100),
              ("grid_sensitivity", "正格召回率（%）", [52, 58, 64, 70], 0, 100),
              ("grid_specificity", "负格特异度（%）", [98.6, 99.0, 99.4, 99.8], 1, 100)])
    sheet(out, "retention", obs, train, "命中率接近满分，保留的缺陷格比例仍有差距",
          "每图从 576 行保留 Top-K，先类内平均。全可见切片（256 图）按 24 类等权，微小切片（面积 < 0.25%，163 图）按 23 类等权。", [
              ("recall_72", "72 行  ·  缺陷格召回（%）", [84, 87, 90, 93], 0, 100),
              ("recall_192", "192 行  ·  缺陷格召回（%）", [96, 97, 98, 99], 0, 100),
              ("hit_72", "72 行  ·  至少命中一格（%）", [98.2, 98.8, 99.4, 100], 1, 100),
              ("hit_192", "192 行  ·  至少命中一格（%）", [99.4, 99.6, 99.8, 100], 1, 100),
              ("tiny_recall_72", "72 行  ·  微小缺陷格召回（%）", [84, 87.5, 91, 94.5], 1, 100),
              ("tiny_recall_192", "192 行  ·  微小缺陷格召回（%）", [95.5, 97, 98.5, 100], 1, 100)])
    sheet(out, "components", obs, train, "正格损失上升，负格损失下降",
          "上排两项之和为验证 BCE，分母均是 294,912 格。下排用每图最大分数和未校准的零阈值做诊断，未调用语言模型。", [
              ("positive_bce_contribution", "正格对平均 BCE 的贡献", [.08, .16, .24, .32], 2, 1),
              ("negative_bce_contribution", "负格对平均 BCE 的贡献", [.005, .02, .035, .05], 3, 1),
              ("max_sensitivity", "图级检出率（%）", [89, 92, 95, 98], 0, 100),
              ("max_specificity", "图级特异度（%）", [20, 40, 60, 80], 0, 100)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, required=True)
    args = parser.parse_args()
    render(args.root, args.out, args.fonts)
