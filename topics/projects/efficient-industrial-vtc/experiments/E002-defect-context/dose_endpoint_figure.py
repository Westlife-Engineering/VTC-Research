"""Show every method and readout in the isolated C1 range, without optimizing a dose."""
import argparse
import csv
import json
from pathlib import Path

from curve_figures import FONT, GRID, INK, MUTED, configure, plt
from ivt.spec import put, sha

SCOPE = ("72", "context-dose-near1", "[0,1,8,16]")
COLS = (("uniform", "Uniform"), ("visionselector", "VisionSelector"), ("s0", "逐格 S0"))
BATCH = (("design", "设计", "#185F9B", "o"), ("review", "复核", "#B34515", "s"))
ROWS = (("visible", "location", "可见图  ·  定位正确率", (0, 30, 60)),
        ("visible", "type", "可见图  ·  类型正确率", (0, 10, 20)),
        ("visible", "binary", "可见图  ·  检出率", (0, 35, 70)),
        ("normal", "location", "正常图  ·  定位题正确率", (60, 80, 100)),
        ("normal", "type", "正常图  ·  类型题正确率", (60, 80, 100)),
        ("normal", "binary", "正常图  ·  误报率", (0, 15, 30)))


def build(root, pin, fonts, out):
    manifest = root / "evidence.json"
    path = root / "endpoints.csv"
    if sha(manifest) != pin or sha(path) != json.loads(manifest.read_bytes())["files"][path.name]["sha256"]:
        raise ValueError("Unverified dose endpoints")
    with path.open(newline="") as f:
        subset = [r for r in csv.DictReader(f) if (r["k"], r["comparison"], r["doses"]) == SCOPE]
    rows = {(r["selector"], r["visibility"], r["kind"]): r for r in subset}
    if len(rows) != len(subset) or len(rows) != len(COLS)*len(ROWS):
        raise ValueError("Expected one exact range for every selector, side and task")
    configure(fonts)
    out.mkdir()
    fig, axes = plt.subplots(len(ROWS), len(COLS), figsize=(12, 14.7), dpi=145)
    fig.subplots_adjust(left=.086, right=.972, top=.855, bottom=.086, wspace=.3, hspace=.92)
    fig.text(.045, .96, "固定 72 行，第一圈邻域从 0 增到 16 行", fontsize=21, weight="bold")
    fig.text(.045, .93, "探索性切片   /   C1，M = 16   ·   每条线内实物相同   ·   报警用同一阈值   ·   正常图按配对位置假干预",
             color=MUTED, fontsize=11)
    for i, (_, title, color, marker) in enumerate(BATCH):
        fig.text(.045+.1*i, .901, ("●  " if marker == "o" else "■  ")+title+"组", color=color, weight="bold")
    fig.text(.263, .901, "各图右上角按设计 / 复核列实物数。不同起点的可比样本可能不同。", color=MUTED, fontsize=10)
    for j, (method, method_name) in enumerate(COLS):
        for i, (side, kind, title, ticks) in enumerate(ROWS):
            ax = axes[i, j]
            row = rows[method, side, kind]
            if i == 0:
                ax.text(0, 1.31, method_name, fontsize=14, transform=ax.transAxes, weight="bold")
            ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
            ax.set_title(f"n  {row['design_n']} / {row['review_n']}", loc="right", fontsize=9.6, color=MUTED)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, linewidth=.9)
            pad = (ticks[-1] - ticks[0])*.07
            ax.set_ylim(ticks[0]-pad, ticks[-1]+pad)
            ax.set_yticks(ticks, [f"{v}%" for v in ticks])
            ax.set_xticks([0, 1, 8, 16])
            ax.set_xlim(-.65, 16.65)
            ax.tick_params(labelsize=9.4)
            for batch, _, color, marker in BATCH:
                values = [v*100 for v in json.loads(row[batch+"_rates"])]
                if len(values) != 4 or min(values) < ticks[0] or max(values) > ticks[-1]:
                    raise ValueError("Incomplete or clipped dose trajectory")
                ax.plot([0, 1, 8, 16], values, lw=1.9, marker=marker, ms=5.2, color=color,
                        markeredgecolor="white", markeredgewidth=.7)
    fig.text(.53, .049, "实际保留的 C1 邻域行数", ha="center", fontsize=11, color=INK)
    fig.text(.045, .019, "E002   /   Real-IAD 设计与封存复核   ·   事后回查的范围。点为三种子图内平均，未校正多重比较。", color=MUTED, fontsize=10)
    figure = out / "context-16.png"
    fig.savefig(figure, metadata={"Source": pin})
    plt.close(fig)
    put(out/"sources.json", dict(endpoints=pin, table=sha(path), scope=SCOPE, fonts=FONT, code=sha(Path(__file__)),
                               files={figure.name: sha(figure)}))
    print(sha(out/"sources.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sha256", "fonts", "output"):
        p.add_argument("--"+name, type=str if name == "sha256" else Path, required=True)
    a = p.parse_args()
    build(a.source, a.sha256, a.fonts, a.output)
