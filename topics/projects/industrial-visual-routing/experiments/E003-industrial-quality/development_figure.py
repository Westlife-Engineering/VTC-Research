"""Development-only target-swap experiment, on matched eligible examples."""

from shared.figures import *
from shared.evidence import *
from analysis_core import verified_file
from shared.statistics_utils import read, write
import sys


def main():
    dest = Path(sys.argv[1])
    (run,) = parentruns()
    rows = read(verified_file(run, "corrected_dev.csv"))
    table = []
    for source in ("TRODO", "KSDD2"):
        for l in ("V", "C"):
            selected = [
                r
                for r in rows
                if r["scale"] == "7B"
                and r["source"] == source
                and r["cohort"] == ("stable_labels" if source == "TRODO" else "all")
                and r["arm"] == l + "target"
                and r["reference"] == l + "random"
            ]
            metrics = {r["metric"]: r for r in selected}
            for k in ("coverage", "ok" if source == "TRODO" else "natural_tpr"):
                table.append(metrics[k])
    assert len(table) == 8
    write(dest / "swap.csv", table)
    fig = canvas(
        12.8,
        5.5,
        "Development   /   Paired intervention",
        "Do extra target cells recover the answer?",
        "Replace up to eight background cells with missed targets or the same number of random cells. Both arms keep 192 rows.",
        footer="95% paired cluster intervals, 2,000 draws. Stable reading labels and eligible positives only. Loss / gain counts use random replacement as reference.",
        run="7B     ·     Ground truth used     ·     No deployment claim",
    )
    ax = fig.add_axes([0.22, 0.218, 0.30, 0.435])
    bx = fig.add_axes([0.62, 0.218, 0.24, 0.435])
    for a, start, end, ticks, desc in [
        (ax, -3, 62, [0, 15, 30, 45, 60], "Target area covered"),
        (bx, -13, 34, [-10, 0, 10, 20, 30], "Correct responses"),
    ]:
        a.set_ylim(3.66, -0.68)
        a.set_xlim(start, end)
        a.set_yticks([])
        a.set_xticks(ticks)
        guide(a)
        a.set_title(desc, pad=14, loc="left", fontsize=11.2)
        a.set_xlabel("Targeted − random  (pp)", fontsize=9.2, labelpad=6)
        a.axhline(1.5, color=RULE, lw=1)
    headers = ["Display exact", "Display exact", "Defect yes", "Defect yes"]
    for i, (cov, hit) in enumerate(zip(table[0::2], table[1::2], strict=True)):
        assert cov["n"] == hit["n"] and cov["arm"] == hit["arm"]
        l = cov["arm"][0]
        col = TEAL if l == "C" else BLUE
        ax.text(
            -0.60,
            i,
            hit["source"],
            ha="left",
            va="center",
            color=INK,
            fontsize=10.5,
            fontweight="bold",
            transform=ax.get_yaxis_transform(),
            clip_on=False,
        )
        ax.text(
            -0.37,
            i,
            l,
            ha="left",
            va="center",
            fontsize=11,
            color=col,
            weight="bold",
            transform=ax.get_yaxis_transform(),
        )
        ax.text(
            -0.30,
            i,
            f"n = {hit['n']}",
            ha="left",
            va="center",
            color=SUB,
            fontsize=9.7,
            transform=ax.get_yaxis_transform(),
        )
        for a, r in ((ax, cov), (bx, hit)):
            v, lo, hi = [float(r[x]) * 100 for x in ("value", "low", "high")]
            span(a, i, lo, v, hi, col, "o" if l == "C" else "D", 7)
            a.text(
                1.025,
                i,
                f"{v:+.1f}",
                transform=a.get_yaxis_transform(),
                ha="left",
                va="center",
                weight="bold",
                color=col,
                fontsize=10,
            )
        bx.text(
            1.255,
            i,
            hit["loss"] + " / " + hit["gain"],
            transform=bx.get_yaxis_transform(),
            ha="left",
            va="center",
            color=INK,
            fontsize=10,
        )
    bx.text(1.195, 1.075, "Loss / gain", transform=bx.transAxes, fontsize=9.7, weight="bold", ha="left")
    fig.text(0.038, 0.723, "V   DivPrune", fontsize=10, color=BLUE, weight="bold")
    fig.text(0.178, 0.723, "C   S²Prune", fontsize=10, color=TEAL, weight="bold")
    fig.text(
        0.331,
        0.723,
        "TRODO uses exact strings. KSDD2 uses natural yes responses on defects.",
        color=SUB,
        fontsize=10,
    )
    save(fig, dest / "swap.png")


if __name__ == "__main__":
    main()
