"""Measurement-only Pareto sets, synchronized stages and forced length sensitivity."""

from __future__ import annotations
from shared.figures import *
from shared.evidence import *
from shared.statistics_utils import read, write
from analysis_core import verified_file
from quality_figures import place_labels, INFO, fmt
from timing_health import labels
import sys

METRIC = {
    "ttft": "Time to first generated ID",
    "e2e": "End-to-end latency",
    "peak": "Peak allocated memory",
    "decision": "Time to defect score",
}
SYMBOL = {
    "ttft": "Median TTFT",
    "e2e": "Median E2E",
    "peak": "Peak PyTorch allocated",
    "decision": "Median decision time",
}


def family(l):
    if l == "D":
        return "D"
    if l.startswith("Z"):
        return "Z"
    if l in ("U", "V", "N", "Q"):
        return "V"
    return "C" if l in ("A", "B", "C", "L") else "LD"


def fronts(dest, rows, scale, k):
    data = [x for x in rows if x["scale"] == scale and x["scope"] == "pooled"]
    arms = labels(scale)
    families = [("D", "Dense"), ("Z", "Resize"), ("V", "Entry selection"), ("C", "After layer 1")]
    if scale == "7B":
        families.append(("LD", "Block encoding"))
    legend = [
        Line2D([], [], ls="none", marker="D" if t == "D" else "o", ms=7, color=ARMCOLORS[t], label=s)
        for t, s in families
    ]
    legend.append(Line2D([], [], color=INK, ls="--", lw=1.1, label="Non-dominated"))
    defect = k == "decision"
    fig = canvas(
        14.8 if defect else 13.8,
        6.8 if defect else 10.6,
        "Measured costs   /   " + scale + "   /   Natural generation",
        METRIC[k] + " versus task quality",
        "Lower cost and higher quality are preferred. Each cost uses the dense run paired on the same GPU. The defect time pool has 100 images.",
        legend=legend,
        footer="Full holdout quality, separate 100-image timings per task and two orders. Fronts use point estimates. Missing timings are excluded. D is normalized to 1.",
        run="B1     ·     BF16 eager     ·     RTX 3090",
    )
    for j, d in enumerate(SOURCES[1:] if defect else SOURCES):
        pick = [x for x in data if x["source"] == d]
        assert set(x["arm"] for x in pick) == set(arms)
        pick.sort(
            key=lambda r: (r["efficient_" + k] == "0", r["arm"] not in {"D", "C", "Q", "V"}, r["arm"])
        )
        if defect:
            ax = fig.add_axes([0.067 + 0.315 * j, 0.19, 0.25, 0.47])
        else:
            ax = fig.add_axes([0.077 + 0.48 * (j % 2), 0.51 - 0.388 * (j // 2), 0.382, 0.257])
        ax.set_title(d, pad=11, fontsize=12.5)
        ax.set_xlabel(SYMBOL[k] + "  /  paired dense", labelpad=5)
        ax.set_ylabel(INFO[d] + "  (%)", labelpad=6)
        x = np.array([float(r[k]) for r in pick])
        y = np.array([float(r["score"]) * 100 for r in pick])
        padx = max(np.ptp(x) * 0.11, 0.0025 if k == "peak" else 0.012)
        pady = max(np.ptp(y) * 0.16, 0.25)
        ax.set_xlim(np.min(x) - padx, np.max(x) + padx)
        ax.set_ylim(max(-pady * 0.35, np.min(y) - pady), np.max(y) + pady)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        guide(ax, False, False)
        ax.axvline(1, color=MUTED, lw=1, ls=":")
        ax.axhline(
            float(next(r["score"] for r in pick if r["arm"] == "D")) * 100, color=MUTED, lw=1, ls=":"
        )
        front = sorted(
            (xx, yy) for xx, yy, r in zip(x, y, pick, strict=True) if r["efficient_" + k] == "1"
        )
        ax.plot([q[0] for q in front], [q[1] for q in front], c=INK, ls=(0, (4, 3)), lw=1.2, zorder=1)
        pts = []
        for xx, yy, r in zip(x, y, pick, strict=True):
            l = r["arm"]
            sel = r["efficient_" + k] == "1"
            col = ARMCOLORS[family(l)]
            marker = "D" if l == "D" else "o"
            ax.scatter(
                [xx],
                [yy],
                s=56 if sel else 39,
                marker=marker,
                fc=col,
                ec="white",
                lw=0.9,
                zorder=4 if sel else 3,
                alpha=1 if sel else 0.82,
            )
            if sel:
                ax.scatter([xx], [yy], s=95, marker=marker, fc="none", ec=col, lw=0.8, zorder=3)
            label = (
                l if sel or l in ("D", "Z", "Z616", "C", "V", "Q") or not defect and k != "peak" else ""
            )
            pts.append((xx, yy, label, col))
        place_labels(ax, pts)
    save(fig, dest / (scale + "-" + k + ".png"))


def subplots(dest, run):
    stages = read(verified_file(run, "decomposition.csv"))
    arms = labels("7B")[1:]
    fig = canvas(
        14.3,
        8.7,
        "Where time goes   /   7B",
        "How much prefill work does routing consume?",
        "Paired differences in synchronized mean wall time, measured in separate processes. Positive savings favor the candidate.",
        legend=[
            Line2D([], [], color=c, marker=m, label=t, markersize=7, lw=0 if m else 5)
            for t, c, m in [
                ("LM + projection saved", BLUE, ""),
                ("Router cost", CORAL, ""),
                ("Net saving after routing", INK, "D"),
            ]
        ],
        footer="Excludes image preprocessing and the vision tower. Native C’s routing interval is removed from LM prefill once. Instrumentation can change runtime.",
        run="Segmented trials     ·     100 per task",
    )
    for j, task in enumerate(("reading", "defect")):
        data = {
            x["arm"]: x
            for x in stages
            if x["task"] == task
            and x["scope"] == "pooled"
            and x["scale"] == "7B"
            and x["clock"] == "wall"
        }
        assert set(arms) == data.keys()
        ax = fig.add_axes([0.081 + j * 0.476, 0.149, 0.356, 0.563])
        ax.set_title("Display reading" if not j else "Defect detection", fontsize=12.5, pad=13)
        ax.set_yticks(range(len(arms)), arms)
        ax.set_ylim(len(arms) - 0.45, -0.67)
        ax.set_xlabel("Milliseconds per request", labelpad=6)
        guide(ax)
        for i, l in enumerate(arms):
            r = data[l]
            pos, neg, net = [
                float(r[k]) for k in ("prefill_projection_saved", "routing", "prefill_net_saved")
            ]
            assert math.isclose(pos - neg, net, abs_tol=1e-6)
            ax.barh(i - 0.135, pos, height=0.247, color=BLUE)
            ax.barh(i + 0.135, -neg, height=0.247, color=CORAL)
            ax.plot([net], [i], marker="D", ls="none", mec="white", mew=0.9, c=INK, ms=6.4)
            ax.text(
                1.014,
                i,
                fmt(net),
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=9,
                color=INK,
                weight="bold",
            )
        ax.text(1.016, 1.014, "Net", transform=ax.transAxes, color=INK, fontsize=9, weight="bold")
    save(fig, dest / "stages.png")


def length_panel(dest, runs):
    fig = canvas(
        14.2,
        8.9,
        "Output length   /   Forced greedy prefixes",
        "Do savings survive longer generation?",
        "Median end-to-end time relative to dense. Each column forces the same length for both methods. Negative percentages mean less time.",
        footer="One fixed image per task. Two opposite orders, each with 20 warm-ups and 100 measured calls per arm. These runs do not contribute to task quality.",
        run="Fixed test     ·     Same GPU within each cell",
    )
    data = []
    for run in runs:
        table = read(verified_file(run, "fixed.csv"))
        for row in table:
            assert row["scope"] == "pooled" and row["ids"] == "1" and row["requests_per_arm"] == "200"
        data.extend(table)
    table = {(x["scale"], x["task"], x["arm"], int(x["fixed"])): x for x in data}
    assert len(table) == len(data) == 108
    for j, (s, task) in enumerate(
        [("7B", "reading"), ("7B", "defect"), ("3B", "reading"), ("3B", "defect")]
    ):
        arms = labels(s)[1:]
        n = len(arms)
        if j < 2:
            ax = fig.add_axes([0.075 + j * 0.32, 0.129, 0.24, 0.651])
        else:
            ax = fig.add_axes([0.713, 0.589 - (j - 2) * 0.394, 0.232, 0.191])
        ax.set_title(
            s + "   /   " + ("Reading" if task == "reading" else "Defects"), pad=14, fontsize=12.1
        )
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlim(-0.5, 2.5)
        ax.set_xticks([0, 1, 2], ["1 ID", "16 IDs", "64 IDs"])
        ax.set_yticks(range(n), arms)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(pad=6)
        for i, l in enumerate(arms):
            for k, x in enumerate((1, 16, 64)):
                val = 100 * (float(table[s, task, l, x]["e2e_ratio"]) - 1)
                color = TEAL if val < 0 else CORAL
                size = min(1.0, abs(val) / 20)
                ax.add_patch(
                    Rectangle(
                        (k - 0.49, i - 0.48), 0.98, 0.96, color=color, alpha=0.05 + 0.88 * size, lw=0
                    )
                )
                ax.text(
                    k,
                    i,
                    fmt(val) + "%",
                    ha="center",
                    va="center",
                    fontsize=9.6,
                    color="white" if size >= 0.72 else INK,
                    weight="bold" if size > 0.4 else "normal",
                )
    save(fig, dest / "fixed-length.png")


def main():
    dest = Path(sys.argv[1])
    run, time7, time3 = parentruns()
    data = read(verified_file(run, "points.csv"))
    for scale in ("7B", "3B"):
        for k in METRIC:
            fronts(dest, data, scale, k)
    subplots(dest, run)
    length_panel(dest, [time7, time3])
    print("timing figures", len(list(dest.glob("*.png"))))


if __name__ == "__main__":
    main()
