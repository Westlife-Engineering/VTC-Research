"""Show S0 minus each fixed reference at the same budget. Bars are pointwise intervals."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import curve_figures as theme
from matplotlib import pyplot as plt
import numpy as np

from panel_release import check, check_files, pinned, put, sha

PANELS = (("visible", "hit", "可见 · 至少命中一格"),
          ("visible", "recall", "可见 · 缺陷格召回"),
          ("visible", "area", "可见 · 缺陷面积保留"),
          ("visible", "type", "可见 · 类型答对"),
          ("visible", "location", "可见 · 象限答对"),
          ("visible", "both", "可见 · 两题都对"),
          ("normal", "type", "正常 · 类型答对"),
          ("normal", "location", "正常 · 象限答对"),
          ("normal", "both", "正常 · 两题都对"),
          ("visible", "alarm", "可见 · 检出"),
          ("normal", "alarm", "正常 · 误报 ↑ 不利"),
          ("paired", "auroc", "二元 · AUROC"),
          ("paired", "ap", "二元 · AP"))
COLS = [(k, ref) for k in (192, 72) for ref in ("visionselector", "uniform")]
COLORS = {"visionselector": "#055C92", "uniform": "#9B4A17"}


def load(source, pin):
    report = pinned(source / "evidence.json", pin)
    check(report["schema"] == "e002-equal-k-v1" and report["family"] == 32 and
          report["split"] in ("design", "sealed-review") and report["pairs"] == 96 and
          set(report["files"]) == {"contrasts.csv"}, "wrong table")
    check_files(source, report["files"])
    with (source/"contrasts.csv").open() as file:
        rows = list(csv.DictReader(file))
    table = {}
    for row in rows:
        key = row["subset"], int(row["k"]), row["reference"], row["side"], row["metric"]
        check(key not in table and row["pairs"] == ("96" if row["subset"] == "all" else "95"), "duplicate row")
        vals = [float(row[name]) for name in ("s0_mean", "reference_mean", "delta", "lo", "hi")]
        x, y, delta, lo, hi = vals
        check(np.isfinite(vals).all() and 0 <= min(x, y) <= max(x, y) <= 1 and -1 <= lo <= hi <= 1
              and abs(x - y - delta) <= 2e-8 and 0 < int(row["n"]) <= int(row["pairs"]), "bad bound")
        test = key[0] == "all" and key[-1] in ("type", "location", "both", "alarm")
        check(bool(row["p_holm"]) == test and (not test or 0 <= float(row["p_holm"]) <= 1), "family mismatch")
        table[key] = dict(d=delta*100, low=lo*100, high=hi*100, n=int(row["n"]),
                          flag=test and float(row["p_holm"]) < .05)
    subsets = ("all", "disjoint") if report["split"] == "design" else ("all",)
    check(len(table) == report["rows"] and set(table) == {
        (s, k, ref, side, name) for s in subsets for k, ref in COLS for side, name, _ in PANELS
    }, "missing budget, subset or metric")
    return report, {key[1:]: val for key, val in table.items() if key[0] == "all"}


def chart(report, table):
    fig = plt.figure(figsize=(14, 9.5), dpi=170, facecolor="white")
    tag = "设计组" if report["split"] == "design" else "独立复核组"
    fig.text(.044, .957, "E002   /   "+tag+"   /   96 对实物   /   相同预算下的原短集",
             color="#007866", fontweight="bold")
    fig.text(.044, .9, "相同行数下，逐格 S0 保留的缺陷和答对的题各有多少变化？",
             fontsize=20, fontweight="bold")
    fig.text(.044, .86, "点和右侧数字为 S0 减该列对照，横线为逐项 95% 配对区间。上、下两组横轴刻度不同。",
             color=theme.MUTED)
    for j, (k, ref) in enumerate(COLS):
        left = .226 + j*.193
        color = COLORS[ref]
        method = "VisionSelector" if ref == "visionselector" else "均匀选格"
        fig.text(left+.072, .803, f"{k} 行 · 对比 {method}", color=color,
                 ha="center", fontsize=11.6, fontweight="bold")
        for first, last, bottom, height, step in ((0, 3, .653, .131, 25), (3, 13, .145, .44, 20)):
            extents = [table[a, b, s, m][field] for a, b in COLS for s, m, _ in PANELS[first:last]
                       for field in ("low", "high", "d")]
            start = min(0 if first == 0 else -20, step*np.floor(min(extents)/step))
            end = max(100 if first == 0 else 20, step*np.ceil(max(extents)/step))
            ax = fig.add_axes([left, bottom, .133, height])
            ax.set_xlim(start-.055*(end-start), end+.055*(end-start))
            ax.set_ylim(last-.5, first-.5)
            ax.set_xticks(np.arange(start, end+.01, step))
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, pad=5, labelcolor=theme.MUTED)
            ax.grid(False)
            for i in range(first, last):
                side, metric, label = PANELS[i]
                val = table[k, ref, side, metric]
                if j == 0:
                    check({table[a, b, side, metric]["n"] for a, b in COLS} == {val["n"]}, "count mismatch")
                    ax.text(-.14, i, f"{label}   {val['n']}", transform=ax.get_yaxis_transform(),
                            ha="right", va="center", fontsize=10.3)
                if i in (6, 7, 8, 11, 12):
                    ax.axhspan(i-.50, i+.50, facecolor="#F0F5F9", lw=0, zorder=-3)
                ax.plot([val["low"], val["high"]], [i, i], color=color, lw=2, solid_capstyle="round")
                ax.plot(val["d"], i, "o", color=color, ms=6, markeredgecolor="white", markeredgewidth=.8)
                number = ("0.0" if abs(val["d"]) < .05 else f"{val['d']:+.1f}") + ("*" if val["flag"] else "")
                ax.text(1.02, i, number, color=color, va="center", fontsize=10.1,
                        transform=ax.get_yaxis_transform(), fontweight="bold" if val["flag"] else "normal")
            for tick in ax.get_xticks():
                ax.axvline(tick, color="#758A9D" if tick == 0 else theme.GRID, lw=1, zorder=-1)
    fig.text(.044, .078, "纵轴末尾为实物数，AUROC 和 AP 为配对数。两题指类型和绝对象限。误报上升为代价。"
             "比率差以百分点计，AUROC 和 AP 差乘 100。", color=theme.MUTED, fontsize=10.2)
    fig.text(.044, .039, "* 表示该批次 32 个答题和报警比较经 Holm 校正后 p < 0.05。格子与排序只描述差异。"
             "系统比较不隔离监督、数据或结构的贡献。", color=theme.MUTED, fontsize=10.2)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    check(not a.output.exists() and not a.output.is_symlink(), "new figure directory required")
    theme.configure(a.fonts)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        folder = Path(tmp)/"figures"
        folder.mkdir()
        fig = chart(*load(a.source, a.sha256))
        path = folder / "equal-k.png"
        fig.savefig(path, metadata={"Software": "VTC Research"})
        plt.close(fig)
        put(folder / "sources.json", dict(files={path.name: sha(path)}, source=a.sha256,
                                          code=sha(Path(__file__)), theme=sha(Path(theme.__file__)),
                                          fonts=theme.FONT, matplotlib=theme.mpl.__version__))
        folder.rename(a.output)
    print(sha(a.output / "sources.json"))


if __name__ == "__main__":
    main()
