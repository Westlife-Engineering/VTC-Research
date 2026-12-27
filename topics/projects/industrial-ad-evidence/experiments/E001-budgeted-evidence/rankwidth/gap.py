"""OW03. Distinguish full-model ambiguity from changes in relative option logits."""
import numpy as np
from rankwidth.score import collect
from scorecard import parents, save, table


def summarize(model, task, subset, rows):
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return dict(model=model, task=task, subset=subset, n=len(rows),
                mean_gap=cols["gap"].mean(), median_gap=np.median(cols["gap"]),
                mean_range=cols["spread"].mean(), mean_abs_pair=cols["movement"].mean(),
                **{k: cols[k].sum() for k in ("changed", "gain", "loss", "wrong_switch", "reversed",
                                              "other_won", "off_top", "bound", "violations")})


def main():
    model, data = collect(parents(), "rest")
    rows = []
    for r, p, items in data:
        if r["status"] != "abnormal":
            continue
        for j, (t, v) in enumerate(items):
            if t not in ("loc", "class", "describe", "reason"):
                continue
            assert len(r["questions"][j]["options"]) == 4
            x, y = [np.array(p["arms"][a]["answers"][j]["scores"][:4]) for a in ("full", "rank")]
            u, w = [v[a]["resp"] for a in ("full", "rank")]
            assert u in list("ABCD") and w in list("ABCD")
            first, second = np.argsort(-x, kind="stable")[:2]
            i, k = ["ABCD".index(a) for a in (u, w)]
            d = y - x
            gap = x[first] - x[second]
            spread = np.ptp(d)
            off = x[i] < x.max() or y[k] < y.max()
            changed = i != k
            a, b = v["full"]["hit"], v["rank"]["hit"]
            rows.append(dict(task=t, gap=gap, spread=spread, movement=abs(d[first] - d[second]),
                             changed=changed, gain=b > a, loss=b < a, wrong_switch=changed and a == b == 0,
                             reversed=y[first] < y[second], other_won=changed and k not in (first, second),
                             off_top=off, bound=gap > spread, violations=changed and gap > spread))
    out = []
    for task in ("loc", "others", "class", "describe", "reason"):
        matches = [r for r in rows if r["task"] == task or (task == "others" and r["task"] != "loc")]
        for label, g in (("all", matches), ("tight", [r for r in matches if r["gap"] <= .25]),
                         ("wide", [r for r in matches if r["gap"] > .25])):
            if g:
                out.append(summarize(model, task, label, g))
    assert len(rows) == 320
    table("gap.csv", out)
    save("summary.json", dict(model=model, inputs=parents(), n=len(rows), threshold=.25))


if __name__ == "__main__":
    main()
