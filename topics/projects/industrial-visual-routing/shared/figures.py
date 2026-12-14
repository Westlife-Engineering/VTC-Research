"""Compact local charts from verified tables. Keep model labels consistent across panels."""

from __future__ import annotations
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, FuncFormatter
from PIL import Image
import numpy as np

INK = "#132b43"
SUB = "#4c6376"
MUTED = "#7890a4"
RULE = "#d2dee6"
PANEL = "#f2f6f9"
TEAL = "#007568"
CORAL = "#b64135"
BLUE = "#2855a2"
GOLD = "#a36a13"
PLUM = "#864c95"
DARK = "#20313e"
SOURCES = ["TRODO", "MVTec", "VisA", "KSDD2"]
ARMCOLORS = dict(
    D=INK,
    Z="#696463",
    Z616="#696463",
    U="#566c7c",
    A=TEAL,
    B=TEAL,
    C=TEAL,
    L=TEAL,
    V=BLUE,
    N=BLUE,
    Q=BLUE,
    UP=PLUM,
    UD=PLUM,
    LP=PLUM,
    LD=PLUM,
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelcolor": SUB,
        "axes.edgecolor": RULE,
        "text.color": INK,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.titlelocation": "left",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.dpi": 110,
        "savefig.dpi": 176,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.unicode_minus": True,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "svg.fonttype": "none",
    }
)


def canvas(w, h, kicker, title, description, legend=None, footer="", run=None):
    f = plt.figure(figsize=(w, h))
    top = 1 - 0.30 / h

    def text(x, y, msg, **kw):
        return f.text(x, y, msg, transform=f.transFigure, **kw)

    text(0.038, top, kicker.upper(), va="center", fontsize=9.5, color=TEAL, weight="bold")
    if run:
        text(0.963, top, run, va="center", ha="right", fontsize=9.5, color=SUB)
    text(0.038, 1 - 0.72 / h, title, va="center", fontsize=18.5, weight="bold")
    text(0.038, 1 - 1.10 / h, description, va="center", fontsize=10.5, color=SUB)
    if legend:
        leg = f.legend(
            handles=legend,
            bbox_to_anchor=(0.030, 1 - 1.24 / h),
            loc="upper left",
            ncol=len(legend),
            handlelength=1.4,
            fontsize=10,
            handletextpad=0.44,
            columnspacing=2,
        )
    if footer:
        f.add_artist(
            Line2D([0.038, 0.963], [0.57 / h, 0.57 / h], transform=f.transFigure, lw=0.8, color=RULE)
        )
        text(0.038, 0.295 / h, footer, va="center", color=SUB, fontsize=9.2)
    return f


def guide(ax, x=True, zero=True):
    ax.grid(axis="x" if x else "y", color=RULE, lw=0.7, alpha=0.85)
    if zero:
        (ax.axvline if x else ax.axhline)(0, color=MUTED, lw=1.2, zorder=1)
    ax.tick_params(pad=6, labelsize=9.3)


def span(ax, y, low, mean, high, col, marker="o", size=6):
    assert low <= high
    ax.plot([low, high], [y, y], color=col, lw=1.75, solid_capstyle="round", zorder=3)
    ax.plot(
        [mean],
        [y],
        color=col,
        marker=marker,
        markeredgecolor="white",
        markeredgewidth=0.85,
        ms=size + 1,
        zorder=4,
        linestyle="none",
    )


def save(fig, file):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    # Reject out-of-bounds titles and footnotes before saving.
    for t in fig.texts:
        z = t.get_window_extent()
        assert z.x0 >= -1 and z.y0 >= -1 and z.x1 <= w + 2 and z.y1 <= h + 2, (t.get_text(), z, w, h)
    fig.savefig(file, metadata={"Software": "Industrial visual routing · gpu41"})
    plt.close(fig)
    with Image.open(file) as im:
        assert im.width >= 1400 and im.height >= 800
        im.verify()
