"""Render Real-IAD development QA and alert counts and paired effects from the published summaries."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from curve_figures import GRID, INK, MUTED, configure, sha
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

PROOF = "314b6185ef81dad0ddcf7d59a2440f935d855ac6186fb721a583f52703b3ccd3"
COLUMNS = (("type", "visible"), ("location", "visible"), ("type", "normal"), ("location", "normal"),
           ("binary", "visible"), ("binary", "normal"))
METHODS = (("uniform", "Uniform"), ("norm", "Token Norm"), ("div", "DIV"),
           ("vs", "VisionSelector"), ("balanced", "Balanced"), ("AP192", "AP192"),
           ("P61-160510", "P61-160510"), ("merger-only", "仅 merger"))
NAVY, BLUE, GREEN, ORANGE, RED = "#15304A", "#1267B6", "#007B68", "#A45910", "#AA3F34"
GROUPS = ("原图", "无库", "正常库", "缩图")
ROWS = [("full", "Full", 576, 0)] + [
    (key+"-"+d, label, rows, 1 if i < 5 else 2)
    for i, (key, label) in enumerate(METHODS) for d, rows in (("3", 192), ("8", 72))
] + [("resize-"+k, "缩至 " + str(m*28) + " px", m**2, 3)
     for k, m in (("0.5", 12), ("0.67", 16), ("0.8", 19), ("0.9", 22))]
BASE = Path(__file__).resolve().parent/"results"/"real-quality"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def table(root, proof, name):
    for item in proof["tables"][name]:
        file = root/item["file"]
        require(file.stat().st_size == item["bytes"] and sha(file) == item["sha256"], item["file"])
        with file.open(encoding="utf-8") as f:
            values = list(csv.DictReader(f))
        require(len(values) == item["rows"], "row count")
        for r in values:
            if (r["cohort"], r["edge"], r["projection"]) == ("design", "672", "last"):
                yield r


def keyed(rows, *keys):
    out = {}
    for row in rows:
        index = tuple(row[key] for key in keys)
        require(index not in out, f"duplicate {index}")
        out[index] = row
    return out


def read(root=BASE):
    file = root/"provenance.json"
    require(sha(file) == PROOF, "use the frozen development export")
    proof = json.loads(file.read_text())
    get = lambda name: table(root, proof, name)
    score = keyed(get("quality"), "arm", "kind", "slice", "rule")
    alert = keyed(get("binary"), "arm", "slice", "rule")
    rank = keyed(get("binary-rank"), "arm", "slice")
    grid = keyed(get("visual-budget"), "arm")
    paired = keyed((r for r in get("paired") if r["ref"] == "full" and r["ref_projection"] == ""),
                   "arm", "kind", "slice", "rule")
    changed = keyed((r for r in get("paired-alerts") if r["ref"] == "full" and r["ref_projection"] == ""),
                    "arm", "slice", "rule")
    require(set(grid) == {(r[0],) for r in ROWS}, "candidate set")
    counts, effects, ranking = {}, {}, {}
    for arm, _, size, group in ROWS:
        info = grid[arm,]
        require(int(info["visual_k"]) == size and int(info["uses_bank"]) == int(group == 2), arm)
        actual = alert[arm, "all", "common"]
        roc = rank[arm, "all"]
        require(int(actual["n"]) == int(roc["n"]) == 192 and
                all(int(r[key]) == 96 for r in (actual, roc) for key in ("positives", "negatives")), arm)
        counts[arm], effects[arm] = [], []
        ranking[arm] = float(roc["auroc"])
        for j, (kind, subset) in enumerate(COLUMNS):
            n = 86 if (kind, subset) == ("location", "visible") else 96
            if kind == "binary":
                value = int(actual["tp" if subset == "visible" else "fp"])
            else:
                row = score[arm, kind, subset, "generated"]
                value = int(row["correct"])
                require(int(row["expected"]) == int(row["n"]) == n, "quality denominator")
            counts[arm].append(value)
            if arm == "full":
                continue
            if kind == "binary":
                comp = changed[arm, subset, "common"]
                pos, neg = int(comp["new_yes"]), int(comp["removed_yes"])
            else:
                comp = paired[arm, kind, subset, "generated"]
                pos, neg = int(comp["wrong_to_right"]), int(comp["right_to_wrong"])
            base = counts["full"][j]
            require(int(comp["before"]) == base and int(comp["after"]) == value and
                    int(comp["pieces"]) == int(comp["n"]) == n and int(comp["bootstrap_draws"]) == 2000 and
                    pos-neg == value-base, f"{arm} {kind} counts")
            delta = 100*(value-base)/n
            require(math.isclose(float(comp["delta_pp"]), delta, abs_tol=1e-6), "effect size")
            lo, hi = float(comp["lo_pp"]), float(comp["hi_pp"])
            require(-23 <= lo <= delta <= hi <= (42 if j == 4 else 22), f"interval outside plot {comp}")
            effects[arm].append((lo, delta, hi))
    return counts, effects, ranking


def base(title, subtitle, footer, height):
    fig = plt.figure(figsize=(13.2, height), dpi=155)
    fig.text(.041, 1-.31/height, "E001   /   REAL-IAD     •     设计组", color=GREEN, weight="bold", size=12)
    fig.text(.959, 1-.31/height, "Qwen2.5-VL-7B     /     末位投影", ha="right", color=MUTED, size=11)
    fig.text(.041, 1-.83/height, title, weight="bold", size=19)
    fig.text(.041, 1-1.17/height, subtitle, color=MUTED, size=11)
    fig.text(.041, .21/height, footer, color=MUTED, size=10.2)
    return fig


def finish(fig, out):
    fig.savefig(out, metadata={"Software": "E001 / Real-IAD"})
    plt.close(fig)


def render_quality(out, counts, ranking):
    fig = base("答对的题数与触发的报警数", "24 类，每类 4 对同机位实物。类型与定位按严格单字母记分。报警用同一校准阈值，AUROC 按全部 192 图的二元分数计算。",
               "横条长度为该栏比例，末列为 AUROC。误报越少越好。保留行数按实际进入语言模型的视觉行计算，缩图另列。", 9.35)
    ax = fig.add_axes([.04, .064, .92, .79])
    ax.set(xlim=(0, 100), ylim=(21.7, -2.4))
    ax.axis("off")
    def label(x, y, value, color=INK, size=10.8, bold=False, align="center"):
        ax.text(x, y, value, ha=align, va="center", color=color, size=size, weight="bold" if bold else "normal")
    for x, name in [(3.8, "来源"), (8.5, "方法"), (27, "行数")]:
        label(x, -1.1, name, MUTED, bold=True, align="left" if x == 8.5 else "center")
    for x, title, tint in [(40.5, "可见缺陷图答对", BLUE), (60.5, "正常图答对", GREEN), (80.5, "共同阈值报警", ORANGE)]:
        label(x, -1.83, title, tint, 11.5, True)
        ax.plot([x-9, x+9], [-1.28]*2, color=tint, lw=1)
    label(95.5, -1.83, "二元排序", MUTED, 11, True)
    for j, title in enumerate(("类型 /96", "定位 /86", "类型 /96", "定位 /96", "检出 /96", "误报 /96", "AUROC")):
        label(35.5+j*10, -.76, title, RED if j == 5 else MUTED, 10.3, True)
    for i, (arm, title, size, group) in enumerate(ROWS):
        y = i + .24 * group
        if i == 0 or group != ROWS[i-1][3]:
            ax.plot([0,100], [y-.53]*2, lw=1, color="#A5BCC7", zorder=2)
        if group == 0 or ((i-1)//2) % 2 == 0:
            ax.add_patch(Rectangle((0, y-.5), 100, 1, color="#E7F0F8" if not i else "#F4F7FA", lw=0))
        if i == 0 or group != ROWS[i-1][3]:
            label(3.8, y, GROUPS[group], [NAVY, BLUE, GREEN, ORANGE][group], 10.2, True)
        if i == 0 or title != ROWS[i-1][1]:
            label(8.5, y, title, INK, 10.7, True, "left")
        label(27, y, str(size), INK, 10.6, i == 0)
        for j, value in enumerate([*counts[arm], ranking[arm]]):
            fraction = value if j == 6 else value / (86 if j == 1 else 96)
            color = [BLUE, BLUE, GREEN, GREEN, BLUE, RED, ORANGE][j]
            x = 35.5 + j * 10
            ax.add_patch(Rectangle((x-4.35, y-.405), 8.7*fraction, .81, color=color, alpha=.205, lw=0))
            label(x, y, f"{value:.3f}" if j == 6 else str(value), RED if j == 5 else INK, 10.8, i == 0)
    finish(fig, out/"answer-counts.png")


def render_deltas(out, effects):
    fig = base("相对 Full 的变化有多大", "点为同题差值，线为 2,000 次分层配对重抽的 95% 区间，单位为百分点。虚线为零。前五列越高越好，最后一列误报越低越好。",
               "红色点线为误报增加 2 个百分点的参考。检出栏横轴单独延伸至 +40。各区间未作多重比较校正，限同品类开发分析。", 8.9)
    boxes = fig.add_gridspec(1, 7, left=.038, right=.958, bottom=.114, top=.77,
                             width_ratios=[1.65, 1, 1, 1, 1, 1.42, 1], wspace=.17)
    axs = [fig.add_subplot(boxes[0, i]) for i in range(7)]
    for k, (ax, title) in enumerate(zip(axs, ("方法与保留行", "可见类型", "可见定位", "正常类型", "正常定位", "缺陷检出", "正常误报"))):
        ax.set_ylim(20.7, -.64)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.set_title(title, weight="bold", pad=9, size=11.5, color=RED if k == 6 else INK)
        for line in (9.73, 16.13):
            ax.axhline(line, lw=.9, color="#B1C3CE")
        if k == 0:
            ax.set_xticks([])
            ax.set_xlim(0,1)
        else:
            ax.set_xlim(-23, 42 if k == 5 else 22)
            ax.set_xticks([-20,0,20] + ([40] if k == 5 else []))
            ax.tick_params(axis="x", labelsize=10, pad=7)
            ax.grid(axis="x", color=GRID, lw=.7)
            ax.axvline(0, lw=.9, color="#8D9DA8", ls="--")
            if k == 6:
                ax.axvline(2, lw=1.1, color=RED, ls=":")
    for i, (arm, name, size, group) in enumerate(ROWS[1:]):
        y = i+.4*(group-1)
        color = [NAVY, BLUE, GREEN, ORANGE][group]
        if i % 2 == 0:
            for ax in axs:
                ax.axhspan(y-.49,y+.49, facecolor="#F3F7FA", ec="none", zorder=-1)
        if i % 2 == 0 or group == 3:
            axs[0].text(.03, y, name, color=color, va="center", size=10.6, weight="bold")
        axs[0].text(.98, y, str(size), color=INK, va="center", ha="right", size=10.5)
        for j, (lo, d, hi) in enumerate(effects[arm]):
            ax = axs[j+1]
            ax.plot([lo, hi], [y, y], lw=1.45, color=color, solid_capstyle="round")
            ax.plot(d, y, marker="s" if size == 72 else ("D" if group == 3 else "o"), ms=5.7,
                    color=color, mec="white", mew=.65)
    finish(fig, out/"answer-deltas.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fonts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    counts, effects, ranking = read()
    configure(args.fonts)
    args.out.mkdir(exist_ok=False)
    render_quality(args.out, counts, ranking)
    render_deltas(args.out, effects)
    for f in sorted(args.out.glob("*.png")):
        print(f.name, sha(f))


if __name__ == "__main__":
    main()
