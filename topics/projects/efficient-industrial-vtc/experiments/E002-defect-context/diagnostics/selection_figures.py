"""Cell-level layouts of all four anomalous quick views, without source imagery."""
from __future__ import annotations

import numpy as np
from curve_figures import INK, MUTED, configure
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

LABEL = {"uniform": "Uniform", "visionselector": "VisionSelector", "s0": "逐格 S0"}
TARGET = "#AD3C18"
CHOSEN = "#007D6E"


def draw_grid(out, quick, fonts):
    configure(fonts)
    if len(quick) != 4:
        raise ValueError("expected every visible pilot view")
    fig = plt.figure(figsize=(14, 11.45), dpi=155)
    fig.text(.045, .966, "E002   /   REAL-IAD     •     设计先导", size=12, weight="bold", color=CHOSEN)
    fig.text(.955, .966, "672 × 672 px     /     24 × 24 视觉格", size=11, ha="right", color=MUTED)
    fig.text(.045, .925, "压缩后哪些视觉行仍能进入语言模型", size=20, weight="bold")
    fig.text(.045, .895, "展示先导的全部 4 张可见缺陷图。每个方格是一行 merger 特征，按空间原位排列。格下标出保留的缺陷格数与原有总数。", size=11.5, color=MUTED)
    for x, color, title in [(.045, "#E4ECF1", "移除的其他格"), (.238, "#50768F", "保留的其他格"),
                            (.438, TARGET, "移除的缺陷格"), (.632, CHOSEN, "保留的缺陷格")]:
        fig.add_artist(Rectangle((x,.851), .014,.017, transform=fig.transFigure, lw=0, color=color))
        fig.text(x+.019, .859, title, size=11.2, va="center")
    fig.text(.947, .859, "黑框标出缺陷范围", size=10.5, ha="right", va="center", color=MUTED)
    cmap = ListedColormap(["#E4ECF1", "#50768F", TARGET, CHOSEN])
    for i, (category, tiny, target, sets) in enumerate(quick):
        status = "面积 < 0.25%" if tiny else "面积 ≥ 0.25%"
        bottom = .633 - i*.185
        fig.text(.045, bottom+.087, category.replace("_", " "), size=11.3, weight="bold")
        fig.text(.045, bottom+.064, status, size=10, color=MUTED)
        for group, k in enumerate((72, 192)):
            left = .176+.409*group
            if i == 0:
                fig.text(left+.187, .807, f"保留 {k} 行  /  576", size=13.4, weight="bold", ha="center")
            for j, (method, label) in enumerate(LABEL.items()):
                selected = sets[method, k]
                data = np.zeros((24, 24), dtype=int)
                data.flat[target] = 2
                data.flat[selected] += 1
                ax = fig.add_axes([left+.127*j, bottom, .114, .114*14/11.45])
                ax.pcolormesh(data, cmap=cmap, vmin=0, vmax=3, edgecolors="white", linewidth=.24)
                ax.set(xlim=(0,24), ylim=(24,0), xticks=[], yticks=[])
                ax.spines[:].set_visible(False)
                if i == 0:
                    ax.set_title(label, size=10.8, color=INK, pad=7)
                for row, col in zip(*np.where(data >= 2)):
                    ax.add_patch(Rectangle((col, row), 1, 1, lw=.78, ec="#101D2B", fill=False))
                hit = int((data == 3).sum())
                if hit != len(set(selected).intersection(target)) or (data % 2).sum() != k:
                    raise ValueError("grid rendering changed the budget or the D intersection")
                ax.text(.5, -.113, f"{hit} / {len(target)}", transform=ax.transAxes, ha="center", size=10.6,
                        weight="bold", color=CHOSEN if hit == len(target) else (TARGET if hit == 0 else INK))
    fig.text(.045, .019, "缺陷格按原掩码任意像素相交定义。每图所有题共用相同的初始选格。塔内已混合上下文，几何位置仅用于解释保留范围。", color=MUTED, size=10.4)
    fig.savefig(out/"selected-grids.png", metadata={"Software": "E002 / Real-IAD"})
    plt.close(fig)
