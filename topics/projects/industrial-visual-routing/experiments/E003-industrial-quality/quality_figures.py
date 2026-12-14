"""Figures backed by audited, unrounded-comparison tables. No image assets required."""

from __future__ import annotations
from shared.figures import *
from shared.evidence import *
from shared.statistics_utils import read, write
from analysis_core import verified_file
from decimal import Decimal
import sys, math

ORDER = ["U", "V", "N", "Q", "A", "B", "C", "L", "Z"]
TARGET = "TRODO"
IDEAS = [("C", "B"), ("C", "L"), ("Q", "N"), ("UD", "UP"), ("LD", "LP")]
INFO = dict(TRODO="Exact display", KSDD2="AUROC", MVTec="Macro AUROC", VisA="Macro AUROC")


def fmt(v):
    return f"{v:+.1f}" if abs(v) >= 0.05 else "0.0"


def number(t):
    x = float(t)
    assert math.isfinite(x)
    return x


def primary(d):
    return "exact" if d == TARGET else "auroc"


def data(run, d, k):
    return read(verified_file(run, d + "/" + k + ".csv"))


def key_rows(rows, keys):
    by = {tuple(r[k] for k in keys): r for r in rows}
    assert len(rows) == len(by)
    return by


def score_labels(run, d):
    return {r["arm"]: r for r in data(run, d, "quality")}


def arm_gap(stats, d):
    return key_rows(
        [r for r in data(stats, d, "paired") if r["metric"] == primary(d)], ["arm", "reference"]
    )


def span_components(row):
    return [100 * number(row[k]) for k in ("low", "value", "high")]


def range_for(rows, step=2):
    v = np.array([span_components(row) for row in rows])
    return min(-step, math.floor(v.min() / step) * step) - 0.3, max(
        step, math.ceil(v.max() / step) * step
    ) + 0.3


def paired(figpath, run7, run3):
    fig = canvas(
        14.4,
        7.75,
        "M1 & M2   /   Matched 192-row budgets",
        "What changes when the model is smaller?",
        "Paired differences from each model’s own dense reference. TRODO uses complete strings. Defect AUROC is averaged within each library.",
        legend=[
            Line2D([], [], marker=m, color=c, linewidth=1.7, label=t)
            for m, c, t in [("o", TEAL, "7B"), ("D", PLUM, "3B")]
        ],
        footer="95% paired intervals from 2,000 cluster draws. Z is a 392 × 392 resize (196 rows). Panel ranges differ. Intervals containing zero do not establish equivalence.",
        run="Holdout     ·     672² unless resized",
    )
    for j, d in enumerate(SOURCES):
        gap = [arm_gap(stats, d) for stats in (run7, run3)]
        ax = fig.add_axes([0.076 + 0.233 * j, 0.158, 0.19, 0.535])
        ax.set_title(d, pad=31, fontsize=13)
        ax.text(0, 1.055, INFO[d], transform=ax.transAxes, fontsize=9.5, color=SUB)
        ax.set_xlim(*range_for([r[l, "D"] for r in gap for l in ORDER], 2))
        ax.set_ylim(len(ORDER) - 0.4, -0.6)
        ax.set_yticks(range(len(ORDER)), ORDER)
        ax.set_xlabel("Difference  (pp)", labelpad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.axhspan(5.54, 6.46, color="#e7f4f1", zorder=-3)
        ax.axhline(7.5, lw=0.75, color=RULE)
        guide(ax)
        for i, l in enumerate(ORDER):
            for series, col, offset, m in [(0, TEAL, -0.145, "o"), (1, PLUM, 0.145, "D")]:
                span(ax, i + offset, *span_components(gap[series][l, "D"]), col, m, 5.0)
        for t in ax.get_yticklabels():
            t.set_fontweight("bold")
    save(fig, figpath)


def transfer_panel(figpath, stats):
    arms = ["U", "V", "N", "Q", "A", "B", "C", "L"]
    fig = canvas(
        14.6,
        10.6,
        "M1   /   7B   /   192 rows",
        "Where does spatial coverage coincide with a changed answer?",
        "Native target area is shown alongside the two error directions on the same target images. Defect panels contain positives only.",
        legend=[
            Line2D([], [], color=c, lw=6, label=t)
            for c, t in [
                (BLUE, "Mean area covered"),
                (CORAL, "Dense correct → wrong"),
                (TEAL, "Dense wrong → correct"),
            ]
        ],
        footer="Counts are paired against dense. Each panel uses its own count axis. Area is mask overlap or character-area-weighted overlap. Thresholds are calibrated per arm.",
        run="Holdout     ·     Full string / alarm",
    )
    audit = []
    for j, d in enumerate(SOURCES):
        subset = "verified" if d == TARGET else "positive"
        rows = {r["arm"]: r for r in data(stats, d, "slices") if r["slice"] == subset}
        trans = {
            r["arm"]: r
            for r in data(stats, d, "transitions")
            if r["slice"] == subset and r["reference"] == "D"
        }
        cnt = int(rows["D"]["ok"])
        n = int(rows["D"]["n"])
        x0 = 0.06 + 0.478 * (j % 2)
        y = 0.534 - 0.416 * (j // 2)
        fig.text(x0 - 0.017, y + 0.298, d, fontsize=13.4, weight="bold")
        fig.text(
            x0 + 0.075,
            y + 0.298,
            f"{n:,} images    ·    Dense correct {cnt:,}    /    wrong {n - cnt:,}",
            fontsize=9.5,
            color=SUB,
        )
        a = fig.add_axes([x0, y, 0.139, 0.273])
        b = fig.add_axes([x0 + 0.191, y, 0.222, 0.273])
        a.set_xlim(0, 108)
        a.set_xticks([0, 25, 50, 75, 100])
        a.set_ylim(len(arms) - 0.45, -0.55)
        a.set_yticks(range(len(arms)), arms)
        a.set_xlabel("Coverage  (%)", labelpad=5)
        guide(a, zero=False)
        b.set_yticks([])
        b.set_ylim(a.get_ylim())
        extent = max(int(trans[k][m]) for k in arms for m in ("loss", "gain"))
        lim = max(2, extent * 1.24)
        b.set_xlim(-lim, lim)
        b.set_xlabel("Lost     ←     images     →     Gained", labelpad=5)
        b.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, symmetric=True))
        b.xaxis.set_major_formatter(FuncFormatter(lambda z, p: f"{abs(z):.0f}"))
        guide(b)
        for i, arm in enumerate(arms):
            coverage = number(rows[arm]["coverage"]) * 100
            t = trans[arm]
            assert int(t["n_right"]) == cnt and int(t["n_wrong"]) == n - cnt
            lose, win = int(t["loss"]), int(t["gain"])
            assert int(rows[arm]["ok"]) - cnt == win - lose
            a.barh(i, coverage, height=0.51, color=BLUE)
            a.text(coverage + 2, i, f"{coverage:.0f}", va="center", fontsize=9, ha="left")
            for x, sgn, col, align in [(lose, -1, CORAL, "right"), (win, 1, TEAL, "left")]:
                b.barh(i, sgn * x, height=0.51, color=col)
                b.text(
                    sgn * (x + 0.035 * lim),
                    i,
                    str(x),
                    va="center",
                    fontsize=9,
                    ha=align,
                    color=col,
                    weight="bold",
                )
            audit.append(
                dict(
                    source=d,
                    arm=arm,
                    scope=subset,
                    coverage=coverage / 100,
                    **{
                        k: t[k]
                        for k in (
                            "n",
                            "n_right",
                            "n_wrong",
                            "both_right",
                            "both_wrong",
                            "loss",
                            "gain",
                            "gain_rate",
                            "loss_rate",
                        )
                    },
                )
            )
    save(fig, figpath)
    return audit


def primary_changes(figpath, stats):
    fig = canvas(
        14.8,
        6.2,
        "Controlled comparisons   /   7B",
        "Regional quotas, local choices and question weights",
        "Candidate minus reference at 192 visual rows. The last two comparisons change only the background encoding within each fixed block selection.",
        footer="95% paired cluster intervals, 2,000 draws. UD − UP uses hash-selected focus blocks. LD − LP uses Laplacian-selected blocks. All axes are in percentage points.",
        run="Holdout     ·     Five prespecified contrasts",
    )
    for j, d in enumerate(SOURCES):
        gap = arm_gap(stats, d)
        ax = fig.add_axes([0.098 + 0.225 * j, 0.195, 0.148, 0.478])
        ax.set_title(d, pad=31, fontsize=13)
        ax.text(0, 1.065, INFO[d], transform=ax.transAxes, fontsize=9.4, color=SUB)
        ax.set_xlim(*range_for([gap[p] for p in IDEAS], 1))
        ax.set_ylim(len(IDEAS) - 0.42, -0.58)
        ax.set_yticks(range(len(IDEAS)), [x + " − " + y for x, y in IDEAS] if j == 0 else [])
        ax.set_xlabel("Difference  (pp)", labelpad=6)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        guide(ax)
        for i, p in enumerate(IDEAS):
            r = gap[p]
            assert r["primary"] == "1"
            lo, mid, hi = span_components(r)
            c = [TEAL, TEAL, BLUE, PLUM, PLUM][i]
            span(ax, i, lo, mid, hi, c, "o", 6)
            ax.text(
                1.045,
                i,
                fmt(mid),
                va="center",
                color=c,
                weight="bold",
                fontsize=9.5,
                transform=ax.get_yaxis_transform(),
            )
    save(fig, figpath)


def display_errors(figpath, run):
    data = read(verified_file(run, "errors.csv"))
    source = {(x["arm"], x["slice"]): x for x in data if x["scale"] == "7B"}
    arms = ["D", *ORDER, "UP", "UD", "LP", "LD", "Z616"]
    slots = [
        ("exact", TEAL, "Exact"),
        ("number_equal", BLUE, "Correct numeric value"),
        ("point_only", GOLD, "Point only"),
        ("wrong_digits", "#af6e95", "Digits changed"),
        ("invalid", "#c8d3dd", "Invalid / cap"),
    ]
    fig = canvas(
        14.7,
        8.8,
        "TRODO   /   7B   /   Verified strings",
        "Which part of the display is lost?",
        "Each image belongs to one outcome. Numeric matches with different formatting take priority over the point-only category.",
        legend=[Line2D([], [], color=c, lw=6, label=t) for k, c, t in slots],
        footer="Point only requires identical digits after removing the point. A wrong string with the correct number is still an error. The point subset contains digital displays only.",
        run="Holdout     ·     Leading zeros count",
    )
    for j, (scope, name) in enumerate(
        [("analog", "Analog"), ("digital", "Digital"), ("point", "With decimal point")]
    ):
        ax = fig.add_axes([0.07 + 0.314 * j, 0.143, 0.243, 0.555])
        ax.set_title(name + "    ·    n = " + str(source["D", scope]["n"]), pad=14, fontsize=11.5)
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 25))
        ax.set_xlabel("Share of images  (%)", labelpad=7)
        ax.set_ylim(len(arms) - 0.3, -0.65)
        ax.set_yticks(range(len(arms)), arms)
        guide(ax, zero=False)
        for i, l in enumerate(arms):
            r = source[l, scope]
            n = int(r["n"])
            left = 0
            for k, c, t in slots:
                v = (
                    100
                    * (
                        sum(int(r[z]) for z in ("limit", "format", "empty"))
                        if k == "invalid"
                        else int(r[k])
                    )
                    / n
                )
                ax.barh(i, v, height=0.61, left=left, color=c, edgecolor="none")
                left += v
            assert abs(left - 100) < 1e-5
            ax.text(
                1.022,
                i,
                r["exact"],
                va="center",
                ha="left",
                color=TEAL,
                weight="bold",
                fontsize=9,
                transform=ax.get_yaxis_transform(),
            )
        ax.text(1.01, 1.03, "Hits", transform=ax.transAxes, fontsize=8.3, color=TEAL, weight="bold")
    save(fig, figpath)


def operating(figpath, stats):
    fig = canvas(
        14.5,
        7.45,
        "Calibrated operating points   /   7B",
        "How much does the alarm threshold matter?",
        "Each candidate uses either the matching dense threshold or its own threshold from normal training images. Points use class macro averages.",
        legend=[
            Line2D([], [], color=c, lw=1, marker=m, markerfacecolor=fp, markersize=7, label=t)
            for c, m, fp, t in [
                (MUTED, "o", "white", "Dense threshold"),
                (TEAL, "o", TEAL, "Own threshold"),
                (INK, "D", INK, "Dense reference"),
            ]
        ],
        footer="Dotted line marks the 5% calibration target. Arrows show changes in the threshold only. Recall and false positive rate use the same test labels at both ends.",
        run="Holdout     ·     Strict > threshold",
    )
    for j, d in enumerate(SOURCES[1:]):
        rows = score_labels(stats, d)
        arms = ["D", "V", "N", "Q", "B", "C", "L", "Z"]
        ax = fig.add_axes([0.07 + 0.315 * j, 0.176, 0.255, 0.505])
        ax.set_title(d, pad=13, fontsize=13)
        xlim = max(
            7.0, max(number(rows[l][k]) * 100 for l in arms for k in ("fpr", "dense_fpr")) * 1.15
        )
        ylim = max(
            12, max(number(rows[l][k]) * 100 for l in arms for k in ("recall", "dense_recall")) * 1.16
        )
        ax.set_xlim(-0.04 * xlim, xlim)
        ax.set_ylim(-0.035 * ylim, ylim)
        guide(ax, x=False, zero=False)
        ax.set_ylabel("Recall  (%)", labelpad=6)
        ax.set_xlabel("False positives  (%)", labelpad=7)
        ax.axvline(5, color=MUTED, linestyle=(0, (2, 3)), lw=1.3)
        points = []
        for l in arms[1:]:
            r = rows[l]
            x, y = number(r["fpr"]) * 100, number(r["recall"]) * 100
            x0, y0 = number(r["dense_fpr"]) * 100, number(r["dense_recall"]) * 100
            ax.scatter([x0], [y0], s=30, zorder=2, fc="white", ec=MUTED, lw=1.1)
            ax.annotate(
                "",
                xy=(x, y),
                xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="-|>", color=MUTED, lw=0.9, alpha=0.87, shrinkA=3.5, shrinkB=3
                ),
            )
            ax.scatter([x], [y], s=38, zorder=3, fc=TEAL, ec="white", lw=0.75)
            points.append((x, y, l, TEAL))
        x, y = number(rows["D"]["fpr"]) * 100, number(rows["D"]["recall"]) * 100
        ax.scatter([x], [y], s=54, marker="D", fc=INK, ec="white", lw=0.8, zorder=4)
        points.insert(0, (x, y, "D", INK))
        place_labels(ax, points)
    save(fig, figpath)


def place_labels(ax, points):
    # Choose offsets in screen coordinates to keep labels apart even where points coincide.
    ax.figure.canvas.draw()
    dpi = ax.figure.dpi
    fixed = [ax.transData.transform((x, y)) for x, y, *_ in points]
    border = ax.get_window_extent()
    occupied = []
    for i, (x, y, t, c) in enumerate(points):
        if not t:
            continue
        width = (6.6 * len(t) + 3) * dpi / 72
        height = 10.9 * dpi / 72
        origin = fixed[i]
        candidates = []
        for radius in (11, 16, 21, 27, 35, 44, 56):
            for angle in (
                0,
                45,
                90,
                -45,
                -90,
                135,
                180,
                -135,
                22.5,
                67.5,
                112.5,
                157.5,
                -22.5,
                -67.5,
                -112.5,
                -157.5,
            ):
                a = np.deg2rad(angle)
                v = np.array([np.cos(a) * (radius + len(t) * 1.5), np.sin(a) * radius])
                center = origin + v * dpi / 72
                left, bottom = center - np.array([width, height]) / 2
                right, top = center + np.array([width, height]) / 2
                if left < border.x0 or bottom < border.y0 or right > border.x1 or top > border.y1:
                    continue
                overlap = sum(
                    not (left > b2 + 2 or right < a2 - 2 or top < c2 - 2 or bottom > d2 + 2)
                    for a2, b2, c2, d2 in occupied
                )
                points_hit = sum(
                    left - 5 < vx < right + 5 and bottom - 5 < vy < top + 5 for vx, vy in fixed
                )
                cost = radius + overlap * 1000 + points_hit * 80
                candidates.append((cost, radius, v, (left, right, bottom, top)))
        cost, rad, offset, rect = min(candidates, key=lambda e: e[0])
        occupied.append(rect)
        ax.annotate(
            t,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            color=c,
            fontsize=8.5,
            weight="bold",
            zorder=6,
            arrowprops=dict(arrowstyle="-", lw=0.75, color=c, alpha=0.65, shrinkA=1, shrinkB=4)
            if rad >= 16
            else None,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4),
        )


def main():
    dest = Path(sys.argv[1])
    q7, q3, reads, check7, check3 = parentruns()
    for s, check in [("7B", check7), ("3B", check3)]:
        assert (
            load(verified_file(check, "verified.json"))["totals"]["quality_rows"]
            == {"7B": 125, "3B": 40}[s]
        )
    paired(dest / "host.png", q7, q3)
    records = transfer_panel(dest / "coverage.png", q7)
    write(dest / "coverage.csv", records)
    primary_changes(dest / "effects.png", q7)
    display_errors(dest / "transcription.png", reads)
    operating(dest / "thresholds.png", q7)
    print("quality figures", len(records), flush=True)


if __name__ == "__main__":
    main()
