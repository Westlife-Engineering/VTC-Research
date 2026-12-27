"""RA. Retrospective forced choice between two independent PS03 reads of the same question."""
import csv
import unittest
from pathlib import Path

import numpy as np

from common import auc, parent_file, read_jsonl, save, sha
from scorecard import parents, read, table


def prediction(arm, tokens):
    """A-D probabilities conditional on a legal answer and unconditional top probability."""
    top = np.array([tokens[:4].index(i) for i in arm["top"]])
    z = np.array(arm["scores"])[:, :4]
    assert z.shape == (2, 4) and np.isfinite(z).all()
    assert np.array_equal(z.max(1), z[np.arange(2), top])
    prob = np.exp(z - z.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    mass = np.array(arm["mass"])
    assert mass.shape == (2,) and np.all((mass > 0) & (mass <= 1.00001))
    return top, prob, mass * prob.max(1)


def risks(mean, blind, options, tokens):
    a, p, confidence = prediction(mean, tokens)
    b, q, _ = prediction(blind, tokens)
    moved = options[0][a[0]] != options[1][a[1]]
    return dict(low=1-confidence, blind_close=-np.abs(p-q).sum(1)/2,
                unstable=[int(moved)]*2, blind_same=(a == b).astype(int))


def choice(score):
    """Higher score gets reviewed. Return per-image selection probabilities."""
    return (np.sign(score.astype(float) - score[..., ::-1]) + 1) / 2


def outcomes(d, r, tokens, width):
    assert d["uid"] == r["uid"] and r["w"] == width
    cases = r["cases"]
    assert d["digests"] == [c["image"] for c in cases]
    x, y = [c["arms"] for c in cases]
    assert x["none"] == y["none"]
    options = [v["options"] for v in d["views"]]
    assert len(set(options[0])) == 4 and set(options[0]) == set(options[1])
    signals = [risks(c["mean"], c["none"], options, tokens) for c in (x, y)]
    result = {k: np.array([s[k] for s in signals]).T for k in signals[0]}
    gold = np.array([["ABCD".index(a) for a in v["targets"]] for v in d["views"]])
    assert gold.shape == (2, 2) and np.array_equal(gold[0], gold[1, ::-1])
    assert gold[0, 0] != gold[0, 1]
    assert all(options[0][i] == options[1][j] for i, j in gold.T)
    m, f = [np.array([prediction(c[k], tokens)[0] for c in (x, y)]).T for k in ("mean", "full")]
    result.update(error=m != gold, rescue=(m != gold) & (f == gold),
                  harm=(m == gold) & (f != gold), change=m != f,
                  collision=m == m[:, ::-1], native=f == gold)
    return result


def summarize(model, panel, items, original):
    h = read(original)
    width = {"7B": 196, "LLaVA7": 576}[model]
    assert (h["model"], h["part"], h["n"]) == (model, "rest", 105)
    assert h["inputs"][0] == parents()[0] and len(set(h["tokens"])) == 5
    p = parent_file(original, "join.jsonl")
    assert sha(p.read_bytes()) == h["digest"]
    raw = read_jsonl(p)
    rows = [outcomes(d, r, h["tokens"], width) for d, r in zip(panel, raw, strict=True)]
    # Axis order throughout: independent pair, option order, image.
    a = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    net = a["rescue"].astype(int) - a["harm"].astype(int)
    assert np.array_equal(net, a["native"].astype(int) - (~a["error"]).astype(int))
    mean = next(r for r in items if (r["model"], r["group"], r["arm"]) == (model, "all", "mean"))
    for k, value in dict(hits=(~a["error"]).sum(), same=(~a["change"]).sum(),
                         gain=a["harm"].sum(), loss=a["rescue"].sum(),
                         same_image=a["collision"].sum()//2).items():
        assert value == int(mean[k])
    n = len(rows)
    both = np.ones((n, 2), dtype=bool)
    collision = a["collision"][:, :, 0]
    groups = dict(all=both, first=both & [True, False], swapped=both & [False, True],
                  same=collision, different=~collision)
    for t in sorted({d["task"] for d in panel}):
        groups[t] = both & np.array([d["task"] == t for d in panel])[:, None]
    rules = {k: a[k] for k in ("low", "blind_close", "blind_same", "unstable")}
    rules.update(random=np.zeros_like(net), oracle=net)
    budget, ranking, bins = [], [], []
    for group, mask in groups.items():
        active = mask.any(1)
        count = int(active.sum())
        sample = np.random.default_rng(2712).integers(count, size=(4096, count))
        def interval(per_order):
            by_pair = (per_order * mask).sum(1)[active]
            return np.quantile(by_pair[sample].sum(1), [.025, .975])

        base = dict(model=model, group=group, pairs=count, reviews=mask.sum(),
                    initial=(~a["error"][mask]).sum(), native=a["native"][mask].sum())
        for rule, score in rules.items():
            w = choice(score)
            selected = {k: (w[mask]*a[k][mask]).sum() for k in ("error", "change", "rescue", "harm")}
            diff = ((w-.5)*net).sum(-1)
            lower, upper = interval(diff)
            gain = selected["rescue"] - selected["harm"]
            budget.append(dict(**base, rule=rule, ties=(w[mask][:, 0] == .5).sum(),
                               **selected, net=gain, final=base["initial"]+gain,
                               vs_random=diff[mask].sum(), lo=lower, hi=upper))
            if group != "all" or rule in ("oracle", "random"):
                continue
            for k in ("error", "change", "rescue", "harm"):
                target = a[k]
                discord = target.sum(-1) == 1
                win = (w*target).sum(-1)[discord]
                ranking.append(dict(model=model, rule=rule, event=k, answers=target.size,
                                    positives=target.sum(), pooled_auc=auc(score.ravel(), target.ravel()),
                                    discordant=len(win), wins=(win == 1).sum(), ties=(win == .5).sum(),
                                    paired=win.mean()))
    high = a["low"] <= .25
    for group, take in dict(high=high, lower=~high, stable=a["unstable"] == 0,
                            unstable=a["unstable"] == 1, all=np.ones_like(high)).items():
        bins.append(dict(model=model, group=group, answers=take.sum(), pairs=take.any((1, 2)).sum(),
                         avg_confidence=(1-a["low"][take]).mean(),
                         **{k: a[k][take].sum() for k in ("error", "change", "rescue", "harm")}))
    cost = dict(model=model, width=width, pre=sum(r["pre"]*2 for r in raw),
                suffix=sum(r["n"]*2 for r in raw), reviews=n*2)
    return budget, ranking, bins, cost


def main():
    suite = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                               pattern="test_choiceconfidence*.py")
    assert suite.countTestCases() >= 3 and unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
    frozen, q, l, audit = parents()
    assert read(audit)["inputs"][:3] == [frozen, q, l]
    with parent_file(audit, "quality.csv").open() as f:
        items = list(csv.DictReader(f))
    panel = [p for p in read_jsonl(parent_file(frozen, "pairs.jsonl")) if not p["pilot"]]
    assert len(panel) == len({d["uid"] for d in panel}) == 105
    for key in ("images", "digests", "questions"):
        assert len({v for d in panel for v in d[key]}) == 210
    results = [summarize(m, panel, items, run) for m, run in (("7B", q), ("LLaVA7", l))]
    for i, name in enumerate(("budget", "ranking", "bins")):
        table(name+".csv", [row for r in results for row in r[i]])
    save("summary.json", dict(inputs=parents(), pairs=len(panel), tests=suite.countTestCases(),
                              cost=[r[3] for r in results]))


if __name__ == "__main__":
    main()
