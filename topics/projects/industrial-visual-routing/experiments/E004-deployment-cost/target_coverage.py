"""Descriptive breakdown of joint misses, frozen VisA positives and decisions.

No model fitting. Geometry is a property of ground-truth masks. It is unavailable
at inference. Feasible upper bounds never use the union of cells across methods.
"""

from __future__ import annotations
import sys
from pathlib import Path
from shared.evidence import parentruns, atomic, raw_rows, prepared, tasks, load, R
from shared.statistics_utils import read, write, weights, ratio, ci
from shared.figures import np, canvas, guide, save, Line2D, TEAL, SUB, INK, BLUE
from analysis_core import verified_file
from backend_stability import BASE, MATCH3


def decisions(run, paired, scale, ss):
    order = {s["id"]: i for i, s in enumerate(ss)}
    assert len(order) == len(ss) == 2162

    def verify(r):
        i = order[r["id"]]
        s = ss[i]
        assert (r["group"], r["gold"], r["category"], r["source"], r["split"], r["scale"]) == (
            s["group_id"],
            s["gold"],
            s["category"],
            "VisA",
            "test",
            scale,
        )
        assert r["alarm"] == (r["s"] > r["threshold"])
        return i

    allarms = {a: [None] * len(ss) for a in BASE}
    for r in raw_rows(verified_file(run, "VisA.jsonl.gz")):
        if r["arm"] not in allarms:
            continue
        i = verify(r)
        cells = allarms[r["arm"]]
        assert cells[i] is None
        cells[i] = r
    source = R / load(run / "config.json")["parents"][0]
    checked = set()
    for _, path in tasks(source, "VisA"):
        for trial in raw_rows(path):
            a = trial["arm"]
            if a not in allarms:
                continue
            i = order[trial["id"]]
            assert (a, i) not in checked
            checked.add((a, i))
            row = allarms[a][i]
            assert trial["group_id"] == ss[i]["group_id"] and trial["s"] == row["s"]
            assert all(
                row[k] == trial[k] for k in ("id", "source", "split", "gold", "scale", "arm", "k", "n")
            )
            if not ss[i]["gold"] or a == "D":
                continue
            sel = set(trial["selected"])
            assert len(sel) == len(trial["selected"]) == 192 and 0 <= min(sel) <= max(sel) < 576
            ix, mass = ss[i]["target"]
            assert len(set(ix) & sel) == row["hits"]
            # Independently sum the omitted cells using the raw indices.
            coverage = 1 - np.sum([v for k, v in zip(ix, mass, strict=True) if k not in sel]) / np.sum(
                mass
            )
            assert abs(coverage - row["coverage"]) < 1e-9 and (coverage >= 0.5 - 1e-8) == row["half"]
    assert len(checked) == len(BASE) * len(ss)
    alarms = {}
    e = np.zeros((len(ss), len(BASE) - 1))
    hits = np.zeros_like(e, dtype=bool)
    ties = np.zeros(len(ss), dtype=bool)
    for j, (a, cells) in enumerate(allarms.items()):
        alarms[a] = np.array([r["alarm"] for r in cells], bool)
        ties |= np.array([r["s"] == r["threshold"] for r in cells])
        if not j:
            continue
        for i, r in enumerate(cells):
            if not r["gold"]:
                continue
            assert (
                r["k"] == 192
                and r["n"] == 576
                and 0 <= r["hits"] <= r["target_cells"] == len(ss[i]["target"][0])
            )
            hits[i, j - 1] = r["hits"] == r["target_cells"]
            e[i, j - 1] = r["coverage"]
            assert (-1e-6 <= e[i, j - 1] <= 1 + 1e-5) and (
                not hits[i, j - 1] or abs(e[i, j - 1] - 1) < 1e-5
            )
    new = {a: np.full(len(ss), -1, int) for a in (BASE if scale == "7B" else MATCH3)}
    for pair in raw_rows(verified_file(paired, "VisA-test.jsonl.gz")):
        r = pair["sdpa"]
        a = r["arm"]
        if a not in new:
            continue
        i = verify(r)
        prev = pair["eager"]
        assert i == verify(prev) and all(
            prev[k] == allarms[a][i][k] for k in ("s", "threshold", "arm", "alarm", "id")
        )
        assert new[a][i] < 0
        new[a][i] = r["alarm"]
    assert all(v.min() >= 0 for v in new.values())
    return dict(
        dense=alarms["D"],
        any=np.any(list(alarms.values()), axis=0),
        any2=np.any(list(new.values()), axis=0),
        tie=ties,
        full=hits.any(axis=1),
        half=(e >= 0.5 - 1e-8).any(axis=1),
        by_cell=hits,
        by_area=e,
    )


def compare(ss, mask, caught, w, name, x):
    """One vote per discordant image pair, half credit for ties. Exclude within-group pairs."""
    win = np.flatnonzero(mask & caught)
    lose = np.flatnonzero(mask & ~caught)
    v = np.asarray(x, float)
    assert np.isfinite(v[mask]).all()
    diff = v[win, None] - v[None, lose]
    credit = (diff > 0) + 0.5 * (diff == 0)
    category = np.asarray([s["category"] for s in ss])
    groups = np.asarray([s["group_id"] for s in ss])
    available = groups[win, None] != groups[None, lose]
    same = category[win, None] == category[None, lose]
    a, b = w[:, win], w[:, lose]

    def total(q):
        return ((a @ q.astype(float)) * b).sum(axis=1)

    for method, ok in [("pooled", available), ("within", available & same)]:
        count = total(ok)
        rate = ratio(total(ok * credit), count)
        assert abs(rate[0] - credit[ok].mean()) < 1e-10 and np.isfinite(rate).all()
        stats = []
        for c in sorted(set(category[mask])):
            m = ok & (category[win, None] != c) & (category[None, lose] != c)
            stats.append(credit[m].mean())
        yield dict(
            feature=name,
            pairs=method,
            n_pairs=int(count[0]),
            any_detected=len(win),
            missed=len(lose),
            median_detected=np.median(v[win]),
            median_missed=np.median(v[lose]),
            **ci(rate),
            drop_one_min=min(stats),
            drop_one_max=max(stats),
        )


def analyze(ref7, ref3, q7, q3, cross):
    ss = prepared("VisA", "test")
    p = decisions(ref7, q7, "7B", ss)
    q = decisions(ref3, q3, "3B", ss)
    cat = np.array([s["category"] for s in ss])
    y = np.array([bool(s["gold"]) for s in ss])
    micro = np.array([s.get("micro", False) and s["gold"] for s in ss], bool)
    caught = p["any"] | q["any"]
    full = p["full"] | q["full"]
    half = p["half"] | q["half"]
    borderline = p["tie"] | q["tie"]
    missed = micro & ~caught
    still = missed & ~(p["any2"] | q["any2"])
    assert not (full & ~half).any()
    assert len(set(cat)) == 12 and micro.sum() == 722 and y.sum() == 1200
    assert sum(missed) == 249 and sum(still) == 221
    ref = next(r for r in read(verified_file(cross, "joint_misses.csv")) if r["scale"] == "both")
    assert (
        int(ref["original_all_missed"]) == missed.sum()
        and int(ref["original_still_missed"]) == still.sum()
    )
    area = np.zeros(len(ss))
    peak = area.copy()
    contrast = area.copy()
    cells = area.copy()
    for i, s in enumerate(ss):
        if not y[i]:
            continue
        ids, values = s["target"]
        assert abs(sum(values) / s["area"] - 1) < 2e-6
        cells[i] = len(ids)
        fraction = s["area"] / np.prod(s["size"])
        assert abs(fraction - s["fraction"]) < 1e-9 and bool(micro[i]) == (fraction < 0.0025)
        area[i] = 576 * fraction
        peak[i] = 576 * max(values) / np.prod(s["size"])
        contrast[i] = s["contrast"]
    assert peak.max() <= 1 + 1e-5
    w = weights(ss)
    geo = []
    for feature, x in (
        ("area_cells", area),
        ("largest_intersection", peak),
        ("contrast", contrast),
        ("number_touched", cells),
    ):
        geo.extend(compare(ss, micro, caught, w, feature, x))
    groups = []
    for label in ["all", *sorted(set(cat))]:
        m = np.full(len(ss), True) if label == "all" else cat == label

        def n(condition):
            return int((m & condition).sum())

        def uncertainty(event, subset):
            v = ci(ratio(w @ (m & event & subset), w @ (m & subset)))
            return v["low"], v["high"], v["valid_reps"]

        lo, hi, reps = uncertainty(missed, micro)
        groups.append(
            dict(
                category=label,
                positive=n(y),
                micro=n(micro),
                miss=n(missed),
                miss_rate=n(missed) / n(micro),
                low=lo,
                high=hi,
                valid_reps=reps,
                still=n(still),
                zero_to_some=n(missed & ~still),
                larger=n(y & ~micro),
                larger_miss=n(y & ~micro & ~caught),
                full=n(missed & full),
                mid=n(missed & ~full & half),
                under_half=n(missed & ~half),
                full_still=n(still & full),
                under_half_still=n(still & ~half),
                tied=n(missed & borderline),
                area_under_1=n(missed & (area < 1)),
                area_under_quarter=n(missed & (area < 0.25)),
                one_cell=n(missed & (cells == 1)),
                low_contrast=n(missed & (contrast < 0.05)),
                normal=n(~y),
                fp_7D=n(~y & p["dense"]),
                fp_any18=n(~y & caught),
            )
        )
    for k in ("micro", "miss", "still", "full", "mid", "under_half", "normal", "fp_any18"):
        assert sum(r[k] for r in groups[1:]) == groups[0][k]
    slices = []
    for name, mask in (
        ("full", full),
        ("mid", ~full & half),
        ("under_half", ~half),
        ("under_1", area < 1),
        ("single", cells == 1),
        ("contrast_below_005", contrast < 0.05),
        ("tie", borderline),
    ):
        for scope, sub in (("all_micro", micro), ("all_missed", missed), ("persistent", still)):
            row = ci(ratio(w @ (sub & mask), w @ sub))
            slices.append(
                dict(scope=scope, attribute=name, hits=int((sub & mask).sum()), n=int(sub.sum()), **row)
            )
    arms = []
    for scale, out in (("7B", p), ("3B", q)):
        for j, arm in enumerate(BASE[1:]):
            cv = out["by_area"][:, j]
            arms.append(
                dict(
                    scale=scale,
                    arm=arm,
                    common_misses=int(missed.sum()),
                    area_mean=cv[missed].mean(),
                    full=int((missed & out["by_cell"][:, j]).sum()),
                    half=int((missed & (cv >= 0.5 - 1e-8)).sum()),
                    no_overlap=int((missed & (cv <= 1e-8)).sum()),
                )
            )
    return groups, geo, slices, arms


def chart(rows, out):
    assert rows[0]["under_half"] == 0
    rows = sorted(rows[1:], key=lambda r: (-r["miss"], r["category"]))
    legend = [
        Line2D([], [], color=c, lw=7, solid_capstyle="butt", label=label)
        for label, c in [
            ("Missed by all 31", INK),
            ("Detected after switch", TEAL),
            ("All touched cells", BLUE),
            ("Partial coverage of at least half", "#566e82"),
        ]
    ]
    fig = canvas(
        14.5,
        8.1,
        "VisA   /   anomalies below 0.25% of image area",
        "Where do both models miss the same small defects?",
        "The left panel counts shared misses among 18 original decisions. The right panel checks the best coverage by a single 192-token selection.",
        legend=legend,
        run="722 images   /   12 products",
        footer="Numbers are image counts. All 249 shared misses had at least one selection covering half the mask. Coverage uses ground truth after inference.",
    )
    for panel_index in (0, 1):
        ax = fig.add_axes([0.13 + 0.449 * panel_index, 0.135, 0.347, 0.536])
        ax.set_ylim(len(rows) - 0.40, -0.6)
        ax.set_xlim(0, 104)
        ax.set_xticks(range(0, 101, 25), [str(i) + "%" for i in range(0, 101, 25)])
        ax.set_title(
            ("Shared misses / small defects", "Spatial coverage within shared misses")[panel_index],
            pad=11,
        )
        ax.set_yticks(range(len(rows)), [r["category"] if not panel_index else "" for r in rows])
        guide(ax, True, False)
        for i, r in enumerate(rows):
            n = r["miss"] if panel_index else r["micro"]
            pieces = (
                [("full", BLUE), ("mid", "#566e82")]
                if panel_index
                else [("still", INK), ("zero_to_some", TEAL)]
            )
            left = 0
            for k, col in pieces:
                width = 100 * r[k] / n
                ax.barh(i, width, left=left, height=0.59, color=col)
                if width > 9:
                    ax.text(
                        left + width / 2,
                        i,
                        str(r[k]),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=9,
                        weight="bold",
                    )
                left += width
            if not panel_index:
                ax.text(
                    left + 1.8, i, f"{r['miss']} / {n}", ha="left", va="center", color=SUB, fontsize=9
                )
            else:
                assert abs(left - 100) < 1e-7
    save(fig, out)


def main():
    dest = Path(sys.argv[1])
    groups, geo, slices, arms = analyze(*parentruns())
    write(dest / "arms.csv", arms)
    write(dest / "by_product.csv", groups)
    write(dest / "separation.csv", geo)
    write(dest / "slices.csv", slices)
    chart(groups, dest / "misses.png")
    atomic(
        dest / "summary.json",
        dict(
            cohort=groups[0],
            observational=True,
            arms_eager=18,
            arms_sdpa=13,
            seed=42,
            iterations=2000,
            matched_predictions=2162 * 31,
            raw_selection_checks=1200 * 16,
            inference_uses_masks=False,
        ),
    )


if __name__ == "__main__":
    main()
