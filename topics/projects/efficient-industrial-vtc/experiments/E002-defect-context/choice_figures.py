"""Fixed-menu outcome decomposition for the automatic type and quadrant questions."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import curve_figures as theme
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from panel_release import check, check_files, pinned, put, sha

KINDS = ("type", "location")
NAMES = {"uniform": "Uniform", "vs": "VisionSelector", "s0": "逐格 S0",
         "norm": "Norm", "div": "DIV", "balanced": "Balanced", "AP192": "AP192",
         "P61-160510": "P61", "merger-only": "仅 merger"}
SHORT = tuple(f"{h}-{d}" for h in ("uniform", "vs", "s0") for d in (3, 8))
SIZES = {"0.5": 144, "0.67": 256, "0.8": 361, "0.9": 484}
DESIGN = tuple(f"{h}-{d}" for h in NAMES for d in (3, 8)) + tuple(f"resize-{s}" for s in SIZES)
BASE = "full-vs-original"
EDITS = ("defect-remove", "defect-add")
GREEN, BLUE, RED = "#00745D", "#185F9E", "#B34116"


def label(arm):
    name, div = arm.rsplit("-", 1)
    return ("缩图 × " + div, SIZES[div]) if name == "resize" else (NAMES[name], 576 // int(div))


def load(root, pin):
    info = pinned(root / "evidence.json", pin)
    design = info["split"] == "design"
    check(info["schema"] == "e002-choice-v1" and info["split"] in {"design", "sealed-review"}
          and info["projection"] == "last" and info["seeds"] == [42, 43, 44]
          and info["views"] == info["pieces"] == 192 and info["bootstrap_draws"] == 2000
          and info["bootstrap_seed"] == 42 and bool(info["prelock_sha256"]) != design
          and set(info["files"]) == {"choices.csv", "transitions.csv"},
          "unknown choice tables or population")
    check_files(root, info["files"])
    def table(name):
        with (root / name).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        mapping = {(r["arm"], r["comparison"], r["side"], r["kind"]): r for r in rows}
        check(len(rows) == len(mapping) == info["rows"] == info["files"][name]["rows"], "duplicate cells")
        return mapping
    results = table("choices.csv")
    transitions = table("transitions.csv")
    arms = DESIGN if design else SHORT
    expect = {(a, BASE, s, t) for a in arms for s in ("visible", "normal") for t in KINDS}
    expect.update((a, e, "visible", t) for a in SHORT for e in EDITS for t in KINDS)
    check(results.keys() == transitions.keys() == expect, "incomplete choice comparisons")
    for key in expect:
        a, comp, side, kind = key
        r, m = results[key], transitions[key]
        n = int(r["n"])
        check(int(m["n"]) == n and int(r["views"]) == 96 and int(r["k"]) == label(a)[1]
              and int(r["eligible"]) - int(r["eligible_no_truth"]) == n
              and n + int(r["ineligible_with_truth"]) + int(r["no_truth"]) == 96
              and (n > 0 or comp != BASE), "broken roster or denominator")
        if n:
            cols = [v for k, v in m.items() if "_to_" in k]
            check(len(cols) == 16 and abs(sum(map(float, cols))-n) < 1e-5
                  and abs(n*float(r["delta_correct"]) - float(r["gained"]) + float(r["lost"])) < 1e-5,
                  "generation transitions do not close")
    return results, arms, "设计组" if design else "复核组"


def interval(row, key):
    if int(row["n"]) == 0:
        return None
    v = np.array([float(row["delta_" + key + suffix]) * 100 for suffix in ("_lo", "", "_hi")])
    check(np.isfinite(v).all() and v[0] <= v[2] and max(abs(v)) <= 100.0001
          and abs(v[1] - 100 * (float(row[key]) - float(row["ref_" + key]))) < .00001, "invalid interval")
    return v


def band(ax, x, y, width, value, span, color):
    if value is None:
        ax.text(x + width/2, y, "缺测", va="center", ha="center", size=9, color=theme.MUTED)
        return
    lo, v, hi = value
    x0 = x + .35*width
    scale = width*.335/span
    ax.plot([x0, x0], [y-.5, y+.5], color="#ABBCCE", lw=.85)
    ax.plot([x0+lo*scale, x0+hi*scale], [y, y], lw=1.7, color=color, solid_capstyle="round")
    ax.plot(x0+v*scale, y, "o", ms=5.5, color=color, markeredgecolor="white", markeredgewidth=.5)
    text = f"{v:+.1f}" if abs(v) >= .05 else "0.0"
    ax.text(x + .98*width, y, text, ha="right", va="center", size=9.4, color=color)


def chart(results, arms, name, intervention=False):
    rows = ([(a, comp) for comp in EDITS for a in SHORT] if intervention else [(a, BASE) for a in arms])
    metrics = [("visible", "specific", "报具体项", BLUE), ("visible", "correct", "严格答对", GREEN),
               ("visible", "true_top", "真值排首", "#714997")]
    if not intervention:
        metrics.append(("normal", "specific", "正常报具体项", RED))
    data = {(i, t, j): interval(results[arm, comp, s, task], k)
            for i, (arm, comp) in enumerate(rows) for t, task in enumerate(KINDS)
            for j, (s, k, _, _) in enumerate(metrics)}
    span = max(10, 5 * np.ceil(max(np.max(np.abs(v)) for v in data.values() if v is not None)/5))
    height = .332 * len(rows) + 3.23
    fig = plt.figure(figsize=(15.2, height), dpi=154)
    def line(x, y, text, size=11, color=theme.INK, weight="normal", ha="left"):
        fig.text(x, 1-y/height, text, ha=ha, va="top", size=size, color=color, weight=weight)
    line(.036, .18, "REAL-IAD   /   " + name + "   ·   探索性分解", 12, GREEN, "bold")
    line(.965, .18, "Qwen2.5-VL-7B   /   单图   /   首次生成与首位分数", 10.5, theme.MUTED, ha="right")
    line(.036, .50, "交换缺陷格后，模型如何判断有无缺陷及其类型和位置？" if intervention
         else "压缩后，更常报出缺陷的同时，能否分清类型和位置？", 20, weight="bold")
    line(.036, .96, ("同样的视觉行数。移除或补入缺陷格，减去同量普通格操作。每件先平均三个种子。"
         if intervention else "同图短输入减 Full。每组前三列为可见缺陷图，末列为正常图。正常图选了具体类型或象限就算误报。")
         + "  数值均为百分点差。", 11, theme.MUTED)
    left, right, gap = .18, .966, .027
    width = (right-left-gap)/2
    ax = fig.add_axes([0, .88/height, 1, .332*len(rows)/height])
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows)-.5, -.5)
    ax.axis("off")
    line(.036, 1.94, "原始选格" if intervention else "方法", 10, theme.MUTED, "bold")
    line(.161, 1.94, "行", 10, theme.MUTED, "bold", "right")
    for t, task in enumerate(KINDS):
        x = left + t*(width+gap)
        total = int(results["s0-8", BASE, "visible", task]["n"])
        heading = ("类型" if t == 0 else "象限") + ("  ·  三个种子均可编辑且有真值" if intervention else f"  ·  可见 {total} 件，正常 96 件")
        line(x, 1.46, heading, 13, GREEN, "bold")
        prefix = .034 if intervention else 0
        if intervention:
            line(x+.027, 1.94, "件数", 9.8, theme.MUTED, "bold", "right")
        col = (width-prefix)/len(metrics)
        for j, (_, _, header, color) in enumerate(metrics):
            line(x+prefix+(j+.5)*col, 1.94, header, 10, color, "bold", "center")
    for i, (arm, comp) in enumerate(rows):
        tag, k = label(arm)
        if i % 2:
            ax.add_patch(Rectangle((.028, i-.5), .944, 1., color="#F4F7FA", lw=0, zorder=-1))
        if i > 0 and (comp != rows[i-1][1] or not intervention and i in (6, 12, 18)):
            ax.axhline(i-.5, .03, .97, color="#B7C7D3", lw=.95)
        text = ({"defect-remove": "删  ", "defect-add": "补  "}.get(comp, "") + tag)
        highlight = arm.startswith("s0-")
        ax.text(.036, i, text, va="center", size=10.2, color=theme.INK, weight="bold" if highlight else "normal")
        ax.text(.161, i, str(k), va="center", ha="right", size=10.2, color=theme.MUTED)
        for t, task in enumerate(KINDS):
            x = left + t*(width+gap)
            if intervention:
                n = results[arm, comp, "visible", task]["n"]
                ax.text(x+.027, i, n, ha="right", va="center", size=10, color=theme.MUTED)
            for j, (_, _, _, color) in enumerate(metrics):
                band(ax, x+prefix+j*col, i, col, data[i, t, j], span, color)
    line(.036, height-.64, f"竖线为零，点为差值，横线为逐项 95% 配对区间。各小列共用 ±{span:.0f} 点的范围，未做多重校正。", 10, theme.MUTED)
    line(.036, height-.36, "「真值排首」仅在首位分数中排除无缺陷选项，若真值并列最高则按并列数均分。此列不改变提示，也不改判严格答案。", 10, theme.MUTED)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--fonts", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    check(not args.output.exists() and not args.output.is_symlink(), "new image directory required")
    theme.configure(args.fonts)
    inputs = load(args.source, args.sha256)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp)/"figures"
        folder.mkdir()
        files = {}
        for filename, edits in (("original.png", False), ("edits.png", True)):
            fig = chart(*inputs, intervention=edits)
            fig.savefig(folder / filename, metadata={"Software": "VTC Research"})
            plt.close(fig)
            files[filename] = sha(folder / filename)
        put(folder / "sources.json", {"files": files, "source": args.sha256,
                                     "code": sha(Path(__file__)), "theme": sha(Path(theme.__file__)),
                                     "fonts": theme.FONT})
        folder.rename(args.output)
    print(sha(args.output / "sources.json"))


if __name__ == "__main__":
    main()
