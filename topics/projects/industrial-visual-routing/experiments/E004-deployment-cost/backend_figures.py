"""Matched-backend figures from score, trace and uninstrumented measurement tables."""

from __future__ import annotations
from pathlib import Path
import sys
from shared.figures import (
    np,
    Rectangle,
    Line2D,
    TEAL,
    INK,
    CORAL,
    BLUE,
    SUB,
    MUTED,
    RULE,
    canvas,
    save,
    guide,
    span,
    SOURCES,
    MaxNLocator,
)
from shared.evidence import parentruns, atomic, digest
from audit_timing import rows
from timing_health import labels

SCALES = ("3B", "7B")
KEYS = [(s, a) for s in SCALES for a in labels(s)[1:]]
BACKENDS = ("eager", "sdpa")
COLOR = (BLUE, TEAL)
DEVS = "B1   /   BF16   /   RTX 3090"


def activity(dest, records, pairs):
    legend = [
        Line2D([], [], color=c, lw=2.5, marker=m, ms=7, label=k)
        for c, k, m in zip(COLOR, ("Eager", "SDPA"), ("o", "s"), strict=True)
    ]
    fig = canvas(
        14,
        7.9,
        "Backend check    /    Fixed-length generation",
        "GPU activity and single-request latency",
        "Left panels show driver samples during complete paired trials. Right panels compare dense inference on matched GPU and task.",
        legend=legend,
        footer="One image per task. Each fixed-length block has 200 visits per arm after warm-up. Timing excludes profiling. Device overlap can differ by length.",
        run=DEVS,
    )
    for j, s in enumerate(SCALES):
        y0 = 0.538 if j == 0 else 0.165
        ax = fig.add_axes([0.084, y0, 0.348, 0.20])
        ax.set_title(s + "    GPU active time (%)", fontsize=12, pad=10)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(-0.48, 2.48)
        ax.set_xticks(range(3), ["1 ID", "16 IDs", "64 IDs"])
        guide(ax, False, False)
        for u, b in enumerate(BACKENDS):
            for k, n in enumerate((1, 16, 64)):
                v = [
                    r for r in records if r["backend"] == b and r["scale"] == s and int(r["fixed"]) == n
                ]
                assert len(v) == 2 * (len(labels(s)) - 1)
                h = np.average(
                    [float(r["sample_mean"]) for r in v], weights=[int(r["samples"]) for r in v]
                )
                p = k + (-0.166 if not u else 0.166)
                ax.bar(p, h, 0.309, color=COLOR[u], alpha=0.94)
                ax.text(
                    p,
                    h + 4,
                    f"{h:.1f}",
                    color=COLOR[u],
                    fontsize=10.2,
                    va="bottom",
                    ha="center",
                    weight="bold",
                )
        for i, (metric, n, caption) in enumerate(
            [("ttft", 1, "First ID"), ("tpot", 64, "Per extra ID")]
        ):
            z = fig.add_axes([0.502 + 0.253 * i, y0, 0.192, 0.20])
            group = [r for r in pairs if r["arm"] == "D" and int(r["fixed"]) == n and r["scale"] == s]
            z.set_title(caption + " (ms)", fontsize=12, pad=10)
            if not group:
                z.text(0.5, 0.5, "No common card", ha="center", va="center", transform=z.transAxes)
                z.set_axis_off()
                continue
            raw = np.array([[float(r[metric + "_" + k]) for k in BACKENDS] for r in group])
            xp = np.array([0, 1])
            for t in raw:
                z.plot(xp, t, color=MUTED, alpha=0.40, linewidth=0.9, zorder=1)
            center = np.median(raw, axis=0)
            z.plot(xp, center, color=INK, linewidth=1.4, zorder=2)
            for j0, m in enumerate(("o", "s")):
                z.scatter(
                    [j0],
                    [center[j0]],
                    s=72,
                    c=COLOR[j0],
                    edgecolors="white",
                    marker=m,
                    linewidth=0.8,
                    zorder=4,
                )
            z.set_xticks([0, 1], [f"Eager   {center[0]:.1f}", f"SDPA   {center[1]:.1f}"])
            z.set_xlim(-0.24, 1.24)
            z.yaxis.set_major_locator(MaxNLocator(nbins=4))
            z.margins(y=0.18)
            z.text(
                1,
                1.08,
                "n = " + str(len(group)),
                ha="right",
                transform=z.transAxes,
                color=SUB,
                fontsize=9,
            )
            guide(z, False, False)
    fig.text(0.084, 0.096, "Pooled 3 s samples, both tasks and both arms.", fontsize=9.4, color=SUB)
    fig.text(
        0.50,
        0.096,
        "Lines pair the same card and task across backends. Thick line shows medians.",
        fontsize=9.4,
        color=SUB,
    )
    save(fig, dest / "backend-activity.png")


def effects(dest, runs):
    data = [r for q in runs for r in rows(q, "quality")]
    keys = KEYS
    legend = [
        Line2D([], [], color=c, marker="o", label=l, ms=6, lw=1.4)
        for c, l in [
            (TEAL, "Larger relative score with SDPA"),
            (CORAL, "Smaller relative score with SDPA"),
        ]
    ]
    fig = canvas(
        14.3,
        9.1,
        "Backend check    /    Paired differences",
        "Does the effect of routing change with attention backend?",
        "Each point is (arm − dense) under SDPA minus (arm − dense) under eager, in percentage points. Intervals resample the same image groups.",
        legend=legend,
        footer="TRODO uses exact display strings (1,662 images). Defect panels use macro AUROC. Pointwise 95% intervals, 2,000 resamples. Exploratory.",
        run=DEVS,
    )
    for i, d in enumerate(SOURCES):
        label = "exact" if d == "TRODO" else "auroc"
        obs = {(r["scale"], r["arm"]): r for r in data if r["source"] == d and r["metric"] == label}
        ax = fig.add_axes([0.08 + i * 0.229, 0.137, 0.19, 0.617])
        ax.set_title(d + ("  ·  exact" if i == 0 else "  ·  AUROC"), fontsize=11.3, pad=10)
        values = np.array(
            [
                [100 * float(obs[k][v]) for v in ("change_low", "effect_change", "change_high")]
                for k in keys
            ]
        )
        size = np.max(np.abs(values)) * 1.16 + 0.05
        ax.set_xlim(-size, size)
        ax.set_ylim(len(keys) - 0.38, -0.66)
        ax.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        ax.set_yticks(
            range(len(keys)), [s + "   " + a for s, a in keys] if i == 0 else [""] * len(keys)
        )
        guide(ax)
        ax.axhline(3.5, color=MUTED, lw=1.1, zorder=1)
        for y, (lo, p, hi) in enumerate(values):
            span(ax, y, lo, p, hi, TEAL if p >= 0 else CORAL, size=5)
        ax.set_xlabel("Change in relative score  (pp)", labelpad=5)
    save(fig, dest / "backend-quality.png")


def relative(dest, records):
    cols = [
        ("reading", "ttft", "Reading · TTFT"),
        ("reading", "e2e", "Reading · E2E"),
        ("defect", "decision", "Defect · score"),
        ("defect", "e2e", "Defect · E2E"),
        ("defect", "peak", "Defect · peak"),
    ]
    fig = canvas(
        14.8,
        9.1,
        "Backend check    /    Paired dense control",
        "Natural request costs relative to dense inference",
        "Each cell shows eager → SDPA. A ratio below 1 favors the compressed arm on that backend. Shading follows the SDPA ratio.",
        footer="Median times, maximum allocated memory. Dense is measured within the same PID on the same GPU. Differences near 1 can reflect order and device state.",
        run=DEVS,
    )
    ax = fig.add_axes([0.050, 0.113, 0.917, 0.72])
    ax.set_xlim(-0.86, 5)
    ax.set_ylim(len(KEYS) - 0.49, -1.55)
    ax.set_axis_off()
    for i, (task, metric, heading) in enumerate(cols):
        ax.text(i + 0.5, -1.04, heading, ha="center", va="center", weight="bold", fontsize=11.5)
        data = {
            (z["scale"], z["arm"]): z
            for z in records
            if z["task"] == task and z["metric"] == metric and int(z["fixed"]) == 0
        }
        for y, k in enumerate(KEYS):
            row = data[k]
            if i == 0:
                ax.text(
                    -0.79,
                    y,
                    k[0] + "     " + k[1],
                    ha="left",
                    va="center",
                    fontsize=10.7,
                    weight="bold",
                )
            a, b = float(row["eager"]), float(row["sdpa"])
            color = TEAL if b < 1 else CORAL
            alpha = min(0.84, 0.09 + 1.22 * abs(b - 1) ** 0.7) if b != 1 else 0.01
            ax.add_patch(
                Rectangle((i + 0.012, y - 0.46), 0.976, 0.92, fc=color, ec="none", alpha=alpha)
            )
            ax.text(
                i + 0.5,
                y,
                f"{a:.3f}  →  {b:.3f}",
                ha="center",
                va="center",
                fontsize=10.5,
                color="white" if alpha > 0.65 else INK,
                weight="bold" if float(row["cross_one"]) > 0 else "normal",
            )
    for y in (-0.51, 3.49):
        ax.axhline(y, color=MUTED, lw=1.05)
    save(fig, dest / "backend-cost.png")


def dense_diagnostic(dest, quality, alarms):
    """Dense-only crossed control, displayed apart from latency and routing comparisons."""
    by = {(r["metric"], r["path"]): r for r in quality}
    assert len(by) == 44
    layers = {"E": (BLUE, "o", "Eager vision"), "S": (TEAL, "s", "SDPA vision")}
    legend = [Line2D([], [], color=c, lw=2.2, marker=m, ms=7, label=l) for c, m, l in layers.values()]
    fig = canvas(
        14,
        9,
        "Backend check    /    Dense inputs only",
        "How do attention choices affect the same images?",
        "Top row changes the language backend along the horizontal axis. Each line fixes the vision backend. Whiskers show 95% image-group intervals.",
        legend=legend,
        run="7B   /   672 × 672   /   BF16",
        footer="Exploratory contrasts. All four paths retain 576 visual rows. Only the complete eager and SDPA endpoints are shown in the bottom row.",
    )
    for j, (key, caption) in enumerate(
        [
            ("exact", "Exact display (%)"),
            ("numeric", "Numeric match (%)"),
            ("auroc", "Defect AUROC (%)"),
        ]
    ):
        left = 0.069 + 0.315 * j
        ax = fig.add_axes([left, 0.536, 0.252, 0.185])
        ax.set_title(caption, fontsize=12.6, pad=12)
        ax.set_xticks([0, 1], ["Eager LM", "SDPA LM"])
        ax.set_xlim(-0.33, 1.33)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        guide(ax, False, False)
        for v, (c, m, label) in layers.items():
            yy = np.array(
                [[100 * float(by[key, v + b][p]) for b in "ES"] for p in ("value", "low", "high")]
            )
            cx = np.array([0.0, 1.0]) + (-0.047 if v == "E" else 0.047)
            ax.errorbar(
                cx,
                yy[0],
                yerr=[yy[0] - yy[1], yy[2] - yy[0]],
                capsize=3,
                fmt=m + "-",
                ms=7,
                color=c,
                elinewidth=1.35,
                lw=2,
                markeredgewidth=1.1,
                zorder=4,
            )
        ax.margins(y=0.21)
        fig.text(
            left,
            0.462,
            [
                "TRODO · 1,662 verified displays",
                "TRODO · 1,936 numeric labels",
                "KSDD2 · 110 defects, 894 normal",
            ][j],
            fontsize=10,
            color=SUB,
        )
    fig.add_artist(Line2D([0.04, 0.96], [0.428, 0.428], lw=0.9, color=RULE, transform=fig.transFigure))
    left = fig.add_axes([0.069, 0.138, 0.403, 0.185])
    right = fig.add_axes([0.554, 0.138, 0.403, 0.185])
    left.set_title("TRODO    /    Output format on 1,662 displays", fontsize=12.5, pad=25)
    right.set_title("KSDD2    /    Decisions on 1,004 images", fontsize=12.5, pad=25)
    rules = {
        r["stage"]: r
        for r in alarms
        if r["scale"] == "7B" and r["arm"] == "D" and r["source"] == "KSDD2"
    }
    old, new = rules["reuse"], rules["reestimate"]
    for ax, tags, groups in [
        (
            left,
            ["Exact", "Gold plus “.”", "Gold plus “.0”"],
            [
                (
                    label,
                    c,
                    [int(by[k, v + v]["count"]) for k in ("exact", "trailing_point", "extra_dot_zero")],
                )
                for v, (label, c) in zip("ES", [("Eager", BLUE), ("SDPA", TEAL)], strict=True)
            ],
        ),
        (
            right,
            ["Eager", "SDPA · old cutoff", "SDPA · new cutoff"],
            [
                (label, c, [int(old["reference_" + k]), int(old[k]), int(new[k])])
                for k, label, c in [("tp", "Detected / 110", INK), ("fp", "False alarms / 894", CORAL)]
            ],
        ),
    ]:
        mx = max(v for _, _, values in groups for v in values)
        ax.set_ylim(0, mx * 1.27)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xticks(np.arange(3), tags)
        guide(ax, False, False)
        for col, (label, c, values) in enumerate(groups):
            box = ax.bar(np.arange(3) + (col * 2 - 1) * 0.172, values, 0.319, label=label, color=c)
            ax.bar_label(box, padding=3, fontsize=10, color=c, weight="bold")
        ax.legend(
            loc="lower left", bbox_to_anchor=(-0.02, 0.96), fontsize=9.5, ncol=2, handlelength=1.1
        )
    save(fig, dest / "backend-drift.png")


def activity_path(dest, records):
    fig = canvas(
        14.5,
        7.4,
        "Driver samples   /   fixed responses",
        "GPU activity over the course of one request",
        "Each mark averages samples in one tenth of a request. Vertical ticks mark median time to first token. The driver averages over a preceding window.",
        legend=[
            Line2D([], [], color=c, lw=2, marker=mk, label=b)
            for c, mk, b in zip(COLOR, ("o", "s"), ("Eager", "SDPA"), strict=True)
        ],
        footer="B1. Two fixed images, one per task. Position is relative to the surrounding NVML reads. Different lengths have different time scales. Excludes warm-up.",
        run=DEVS,
    )
    for j, (scale, n) in enumerate([("3B", 16), ("3B", 64), ("7B", 16), ("7B", 64)]):
        ax = fig.add_axes([0.073 + 0.485 * (j % 2), 0.466 - 0.316 * (j // 2), 0.387, 0.205])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100], ["Start", "20%", "40%", "60%", "80%", "End"])
        ax.set_title(f"{scale}   /   {n} IDs", pad=9)
        guide(ax, False, False)
        if j % 2 == 0:
            ax.set_ylabel("Activity (%)")
        for c, mk, b in zip(COLOR, ("o", "s"), BACKENDS, strict=True):
            group = sorted(
                (
                    x
                    for x in records
                    if x["backend"] == b and x["scale"] == scale and int(x["fixed"]) == n
                ),
                key=lambda x: int(x["start_pct"]),
            )
            assert len(group) == 10
            q = float(group[0]["approximate_ttft_pct"])
            x = [float(t["start_pct"]) + 5 for t in group]
            y = [float(t["sample_mean"]) for t in group]
            ax.axvline(q, color=c, lw=1.2, ls=(0, (3, 2)), alpha=0.7)
            ax.plot(
                x,
                y,
                marker=mk,
                lw=1.75,
                color=c,
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=0.5,
            )
    save(fig, dest / "backend-position.png")


def main():
    dest = Path(sys.argv[1])
    combined, s3, s7, contrast, stability = parentruns()
    activity(dest, rows(combined, "activity"), rows(combined, "same_card"))
    activity_path(dest, rows(combined, "request_position"))
    effects(dest, [s3, s7])
    relative(dest, rows(combined, "ratios"))
    dense_diagnostic(dest, rows(contrast, "quality"), rows(stability, "transfer"))
    pics = {f.name: digest(f) for f in sorted(dest.glob("*.png"))}
    assert len(pics) == 5
    atomic(dest / "summary.json", dict(charts=pics, cohorts="paired, named per metric", test_groups=4))


if __name__ == "__main__":
    main()
