"""Post-hoc descriptive check for the host reversal of global ERC, without new inference."""

from analysis_core import *
from allocation_audit import vector
from scipy.stats import rankdata
import sys

MODES = list("ABCLVNQ")
DS = ["TRODO", "MVTec", "VisA", "KSDD2"]


def batch(run, d):
    by = {}
    for s, p in groups(run, d):
        if "target" not in s:
            continue
        a = p["A"]
        erc = np.asarray(a["erc"])
        assert erc.shape == (576,) and np.isfinite(erc).all()
        order = np.argsort(-erc, kind="stable")
        assert sorted(order[:192]) == a["selected"]
        select = np.zeros((len(MODES), 576), bool)
        for j, l in enumerate(MODES):
            select[j, p[l]["selected"]] = True
        assert np.all(select.sum(1) == 192)
        by[s["id"]] = (s, erc, select)
    return by


def against_location(t, z, cats, w):
    """Average over all within-category ordered image pairs including self.

    With i,j independent in the same category the expected overlap is the
    dot product of the two weighted means. Re-estimate both in each draw.
    """
    null = np.zeros(len(w))
    for c in sorted(set(cats)):
        idx = cats == c
        part = w[:, idx]
        n = part.sum(axis=1)
        p = part @ t[idx]
        q = part @ z[idx]
        summed = (p * q).sum(1)
        null += np.divide(summed, n, out=np.zeros_like(n), where=n != 0)
    return ratio(null, w.sum(axis=1))


def summary(d, runs, out):
    matched = [batch(runs[i], d) for i in (0, 2)]
    assert matched[0].keys() == matched[1].keys()
    ids = sorted(matched[0])
    samples = [matched[0][i][0] for i in ids]
    t = np.asarray([vector(s["target"]) for s in samples])
    assert (t >= 0).all() and np.allclose(t.sum(axis=1), 1)
    cats = np.array([s["category"] for s in samples])
    w = weights(samples)
    totals = w.sum(axis=1)
    info = dict(
        source=d, n=len(ids), groups=len({s["group_id"] for s in samples}), categories=len(set(cats))
    )
    scores = {}
    selected = []
    for j, label in enumerate(("7B", "3B")):
        ss, erc, picks = zip(*(matched[j][i] for i in ids), strict=True)
        assert all(
            a["id"] == b["id"]
            and a["category"] == b["category"]
            and a["group_id"] == b["group_id"]
            and a["target"] == b["target"]
            for a, b in zip(samples, ss, strict=True)
        )
        masks = np.asarray(picks)
        selected.append(masks)
        erc = np.asarray(erc)
        order = np.argsort(-erc, kind="stable", axis=1)
        relative = (rankdata(erc, method="average", axis=1) - 0.5) / 576
        assert np.allclose(relative.mean(1), 0.5)
        by_rank = np.take_along_axis(t, order, axis=1).reshape(len(t), 12, 48).sum(2)
        assert np.allclose(by_rank[:, :4].sum(axis=1), (t * masks[:, 0]).sum(1))
        hist = ratio(w @ by_rank, totals[:, None])
        for ix, x in enumerate(hist.T):
            out["erc_bins"].append(
                dict(**info, scale=label, rank_first=ix * 48 + 1, rank_last=(ix + 1) * 48, **ci(x))
            )
        stats = {}
        for name, z in [("top", masks[:, 0].astype(float)), ("rank", relative)]:
            aligned = ratio(w @ ((t * z).sum(1)), totals)
            spatial = against_location(t, z, cats, w)
            stats[name] = aligned
            stats[name + "_location"] = spatial
            stats[name + "_excess"] = aligned - spatial
        stats["low"] = hist[:, 8:].sum(axis=1)
        stats["middle"] = hist[:, 4:8].sum(axis=1)
        assert np.allclose(stats["low"] + stats["top"] + stats["middle"], 1)
        sorted_erc = np.take_along_axis(erc, order, axis=1)
        stats["tie_at_cut"] = ratio(w @ (sorted_erc[:, 191] == sorted_erc[:, 192]), totals)
        truth = read(verified_file(runs[2 * j + 1], d + "/slices.csv"))
        for k, l in enumerate(MODES):
            target = "verified" if d == "TRODO" else "positive"
            (check,) = [r for r in truth if r["arm"] == l and r["slice"] == target]
            cov = float((masks[:, k] * t).sum(axis=1).mean())
            assert int(check["n"]) == len(ids) and np.isclose(
                float(check["coverage"]), cov, atol=1e-9, rtol=0
            )
        scores[label] = stats
    scores["7B_minus_3B"] = {k: v - scores["3B"][k] for k, v in scores["7B"].items()}
    for label, cells in scores.items():
        for field, estimates in cells.items():
            out["erc_alignment"].append(dict(**info, scale=label, metric=field, **ci(estimates)))
    for k, l in enumerate(MODES):
        a, b = [x[:, k] for x in selected]
        jaccard = (a & b).sum(axis=1) / (a | b).sum(axis=1)
        diff_coverage = ((a.astype(float) - b) * t).sum(1)
        measures = {"jaccard": jaccard, "intersection": (a & b).sum(1), "coverage_diff": diff_coverage}
        for name, y in measures.items():
            out["host_masks"].append(dict(**info, arm=l, metric=name, **ci(ratio(w @ y, totals))))
    print(
        d,
        info,
        [(k, float(x["top"][0]), float(x["top_location"][0])) for k, x in scores.items()],
        flush=True,
    )


def plot(dest, rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.1))
    ink = "#142e45"
    soft = "#49657c"
    fig.subplots_adjust(left=0.059, right=0.982, bottom=0.26, top=0.68, wspace=0.22)
    fig.text(
        0.052,
        0.915,
        "Global ERC assigns very different ranks to target regions across models",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.052,
        0.838,
        "Each bar covers 48 visual rows in descending ERC order. The first four bins are the 192 rows kept by A.",
        fontsize=11,
        color=soft,
    )
    top = max(float(r["high"]) for r in rows) * 100
    for i, (d, ax) in enumerate(zip(DS, axes, strict=True)):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_xlim(0.25, 12.75)
        ax.set_ylim(0, top * 1.05)
        ax.tick_params(length=0, pad=5, colors=soft, labelsize=9)
        ax.set_xticks([1, 4, 8, 12])
        ax.grid(axis="y", color="#dde6ee", lw=0.6)
        ax.axvspan(0.5, 4.5, color="#e6f4f0", zorder=0)
        ax.axhline(100 / 12, color="#71879a", linestyle="--", lw=1)
        for j, (label, col) in enumerate([("7B", "#087567"), ("3B", "#854592")]):
            r = [x for x in rows if x["source"] == d and x["scale"] == label]
            assert len(r) == 12
            y = 100 * column(r, "value")
            err = np.asarray([y - 100 * column(r, "low"), 100 * column(r, "high") - y])
            ax.bar(np.arange(1, 13) + (j - 0.5) * 0.42, y, 0.39, label=label, color=col, zorder=2)
            ax.errorbar(
                np.arange(1, 13) + (j - 0.5) * 0.42,
                y,
                yerr=err,
                linestyle="none",
                color=ink,
                lw=0.7,
                capsize=1.1,
                zorder=3,
            )
        ax.set_title(
            d + "   ·   n = " + format(r[0]["n"], ","),
            fontsize=12,
            color=ink,
            loc="left",
            weight="bold",
            pad=11,
        )
        if not i:
            ax.set_ylabel("Target area (%)", color=soft)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.987, 0.87),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.052,
        0.122,
        "Rank bin     1 = highest ERC    /    12 = lowest ERC      •      Dashed line = uniform area (8.33%). Error bars are pointwise 95% cluster intervals.",
        fontsize=10,
        color=soft,
    )
    fig.text(
        0.052,
        0.056,
        "All verified strings and positive defect images. Each image contributes equally. Spatial overlap does not identify the features available to the language model.",
        fontsize=9.5,
        color=soft,
    )
    fig.savefig(dest / "erc_profiles.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True)
    runs = parentruns()
    assert len(runs) == 4
    assert [load(runs[i] / "config.json")["scale"] for i in (0, 2)] == ["7B", "3B"]
    tables = defaultdict(list)
    for d in DS:
        summary(d, runs, tables)
    for name, rows in tables.items():
        write(dest / (name + ".csv"), rows)
    plot(dest, tables["erc_bins"])
    atomic(
        dest / "summary.json",
        dict(seed=42, reps=2000, tables={k: len(v) for k, v in tables.items()}, exploratory=True),
    )
