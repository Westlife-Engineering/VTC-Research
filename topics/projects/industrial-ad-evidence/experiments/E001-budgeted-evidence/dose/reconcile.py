"""DOSE3. Reconcile independent summaries before publication."""

import csv
import numpy as np
from common import save, parent_file
from scorecard import read, parents, table


def text(job, filename):
    with parent_file(job, filename + ".csv").open() as f:
        return list(csv.DictReader(f))


def index(rows, *keys):
    data = {tuple(r[k] for k in keys): r for r in rows}
    assert len(data) == len(rows)
    return data


def main():
    job, cut, transport, leverage, early, test = parents()
    jobs = read(job)["jobs"]
    assert len(jobs) == 11 and read(test)["verified"]
    for other in (cut, transport, leverage):
        assert read(other)["jobs"] == jobs
    assert all(jobs[k] == v for k, v in read(early)["jobs"].items())
    a = index(text(cut, "interaction"), "path", "cut", "term")
    assert all(a[r["path"], r["cut"], r["term"]] == r for r in text(early, "interaction"))
    b = index(text(job, "compare"), "path", "cut", "group", "series")
    c = index(text(job, "parts"), "path", "cut", "group", "series", "side")
    d = index(text(leverage, "deletions"), "path", "group", "margin", "leave")
    peaks = index(
        [r for r in text(leverage, "peaks") if r["rank"] == "1" and r["peak"] == "1"], "path", "side"
    )
    moved = index(
        [r for r in text(transport, "transport") if r["term"] == "strict"], "path", "cut", "group", "side"
    )
    summary = []
    high = []
    for path in sorted(jobs):
        for side in ("392", "672"):
            winner = peaks[path, side]
            z = [
                r
                for r in text(leverage, "peaks")
                if r["path"] == path and r["side"] == side and r["rank"] == "1"
            ]
            assert len(z) == 2
            base = c[path, "fixed", "old", "all", side]
            high.append(
                dict(
                    path=path,
                    side=side,
                    normal=winner["normal"],
                    upper=winner["score"],
                    next=winner["second_max"],
                    first_y=z[0]["y"],
                    first_x=z[0]["x"],
                    second_y=z[1]["y"],
                    second_x=z[1]["x"],
                    outside=winner["outer_peaks"],
                    frozen_train=base["normal_fp"],
                    frozen_clean=base["clean_fp"],
                )
            )
        for grp in ("old", "new"):
            x = b[path, "local", grp, "all"]
            assert x["diff"] == a[path, "local", grp]["diff"] == d[path, grp, "0", "-1"]["delta"]
            assert b[path, "fixed", grp, "all"]["diff"] == a[path, "raw", grp]["diff"]
            assert int(x["diff"]) == sum(
                int(b[path, "local", grp, series]["diff"]) for series in ("pilot", "repeat")
            )
            record = dict(path=path, group=grp, equal=x["equal_move"])
            for level in ("local", "fixed", "upper", "pool95"):
                result = b[path, level, grp, "all"]
                record.update({level + "_" + k: result[k] for k in ("low", "high", "diff")})
                for side, field in (("392", "low"), ("672", "high")):
                    pos = c[path, level, grp, "all", side]
                    assert pos["strict"] == result[field]
                    if path.startswith(("patch", "cell")) and level in ("local", "fixed"):
                        assert float(moved[path, level, grp, side]["moved"]) == int(pos["strict"])
                        assert float(moved[path, level, grp, side]["original"]) == int(
                            c["raw", level, grp, "all", side]["strict"]
                        )
            drops = np.array([int(d[path, grp, "0", str(k)]["delta"]) for k in range(16)])
            alt = np.array([int(a[path, ref, grp]["diff"]) for ref in jobs])
            for z, m in ((drops, "drop"), (alt, "anchor")):
                record.update(
                    {
                        m + "_min": z.min(),
                        m + "_max": z.max(),
                        m + "_negative": (z < 0).sum(),
                        m + "_positive": (z > 0).sum(),
                    }
                )
            summary.append(
                dict(
                    **record,
                    inner_low=d[path, grp, "192", "-1"]["lo"],
                    inner_high=d[path, grp, "192", "-1"]["hi"],
                    point=x["point"],
                    localized=x["localized"],
                    order_hit=x["order_hit"],
                    tail=x["tail"],
                    persistent=x["persistent"]
                )
            )
    table("audit.csv", summary)
    table("winning.csv", high)
    save("summary.json", dict(jobs=jobs, verified=True, checked=len(summary), winners=len(high)))


if __name__ == "__main__":
    main()
