"""280 fixed spatial removals. Equal opportunity selection uses maxima of 15 workpieces."""

from math import comb
import numpy as np
from common import OUT, expired, parent_file, save
from contrast.score import P
from evidence.verify import groups
from scorecard import read, parents, table
from witnesses.local_retrieve import FROZEN
from witnesses.trace import FOCUS
from witnesses.transitions import probability
from witnesses.subsets import FULL, LEAVE

N = 20
TOTAL = 3200


def choices(gain, idx, m):
    best = gain[:, idx].argmax(0)
    values = gain[best, idx]
    order = np.lexsort((idx, best, -values))
    chance = np.array([comb(len(idx) - 1 - t, m - 1) / comb(len(idx), m) for t in range(len(idx))])
    w = np.bincount(best[order], weights=chance, minlength=len(gain))
    assert np.isclose(w.sum(), 1)
    return w


def cell(j):
    return dict(ref=j // 400, y=(j % 400) // 20, x=j % 20)


def score(raw, base, g, tiny, n):
    neg = g["neg"]
    flag = raw > raw[:, :16].max(1)[:, None]
    old = base > base[:16].max()
    out = {}
    out["m14"] = np.zeros(len(raw))
    new = raw[:, tiny, None] > raw[:, None, neg]
    before = base[tiny, None] > base[neg]
    p = lambda b: probability(b.sum(-1), len(neg)).mean(-1)
    full = p(before)
    common = p(new & before)
    value = p(new)
    out.update(
        m14=value,
        delta=value - full,
        gain=value - common,
        loss=full - common,
        q_only=p(raw[:, tiny, None] > base[neg]) - full,
        n_only=p(base[tiny, None] > raw[:, None, neg]) - full,
    )
    for name, idx in (("tp", g["pos"]), ("fp", neg), ("micro", tiny)):
        out[name] = flag[:, idx].sum(1)
        out[name + "_delta"] = out[name] - old[idx].sum()
        out[name + "_gain"] = (flag[:, idx] & ~old[idx]).sum(1)
        out[name + "_loss"] = (~flag[:, idx] & old[idx]).sum(1)
    out["wins"] = (raw[:, g["ix"]] > raw[:, n:]).sum(1)
    out["cut"] = raw[:, :16].max(1)
    out["cut_delta"] = out["cut"] - base[:16].max()
    return out


def evaluate(p, job, out):
    expired()
    prior = read(job)
    baseline = prior["baseline"]
    rows, h, g, refs = groups(p)
    cfg = read(baseline, p + ".json")
    assert cfg["ids"] == [r["id"] for r in rows + h] and cfg["refs"] == [r["id"] for r in refs]
    focus = [a * 400 + b * 20 + c for a, b, c in FROZEN.get(p, [])]
    with np.load(parent_file(baseline, p + ".npz")) as f:
        bank = f["raw"]
    base = bank[FULL - 1]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    groupset = dict(trainfit=np.arange(16), normal=g["neg"], tiny=tiny)
    full = score(bank[np.array(LEAVE) - 1], base, g, tiny, len(rows))
    grid = np.arange(TOTAL)
    with np.load(parent_file(job, p + ".npz")) as f:
        data = {k: f[k] for k in f}
    for r in range(2):
        raw = data["raw"][r]
        meta = dict(product=p, radius=r)
        s = score(raw, base, g, tiny, len(rows))
        change = raw - base
        m = s["delta"]
        info = dict(
            **meta,
            active=(abs(m) > 1e-12).sum(),
            lower=(m < -1e-12).sum(),
            higher=(m > 1e-12).sum(),
            minimum=m.min(),
            maximum=m.max(),
            mean=m.mean(),
            cut_changes=(s["cut_delta"] > 0).sum(),
            cut_max=s["cut_delta"].max(),
            worst=m.argmin(),
            best=m.argmax(),
            n=len(m),
        )
        out["all"].append(info)
        picks = {"blind": np.full(TOTAL, 1 / TOTAL)}
        for name, idx in groupset.items():
            picks[name] = choices(change, idx, 15)
            inc = change[:, idx]
            nr = data["raised"][r][:, idx]
            alt = data["same"][r][:, idx]
            sw = data["switched"][r][:, idx]
            assert np.all((alt + sw) <= nr)
            s[name + "_max"] = inc.max(1)
            s[name + "_mean"] = inc.mean(1)
            s[name + "_changed"] = (inc > 0).sum(1)
            s[name + "_raise"] = nr.sum(1)
            s[name + "_shared"] = (nr >= 2).sum(1)
            s[name + "_within"] = alt.sum(1)
            s[name + "_cross"] = sw.sum(1)
            out["fan"].append(
                dict(
                    **meta,
                    role=name,
                    n=len(idx),
                    queries=400 * len(idx),
                    affected=nr.sum(),
                    within=alt.sum(),
                    cross=sw.sum(),
                    positive=(nr > 0).sum(),
                    shared=(nr >= 2).sum(),
                    shared_change=((inc > 0) & (nr >= 2)).sum(),
                    changed=(inc > 0).sum(),
                    multipeak=(data["blocked"][r][:, idx] == 2).sum(),
                    shared_patches=nr[nr >= 2].sum(),
                    max_per_workpiece=nr.max(0).mean(),
                    biggest=nr.max(),
                    largest_change=inc.max(),
                )
            )
        # All fixed arms are scored before choosing anything. Oracle choices are development-only checks.
        picks["worst"] = np.eye(1, TOTAL, m.argmin()).ravel()
        picks["best"] = np.eye(1, TOTAL, m.argmax()).ravel()
        for key, w in picks.items():
            v = {k: w @ a for k, a in s.items()}
            out["selected"].append(
                dict(
                    **meta,
                    choice=key,
                    mode=w.argmax(),
                    mode_mass=w.max(),
                    mass_focus=w[focus].sum(),
                    effective=1 / (w @ w),
                    **v,
                )
            )
        np.savez_compressed(OUT / (p + f".r{r}.npz"), **s, **{"weight." + k: v for k, v in picks.items()})
        for pos in sorted(set(focus + [w.argmax() for k, w in picks.items() if k != "blind"])):
            out["named"].append(
                dict(
                    **meta,
                    key=pos,
                    **cell(pos),
                    focus=int(pos in focus),
                    **{k: v[pos] for k, v in s.items()},
                    **{"p_" + k: v[pos] for k, v in picks.items()},
                )
            )
        for pos in focus:
            target = FOCUS[p][0]
            head = dict(**meta, key=pos, **cell(pos))
            yy, xx = np.divmod(grid % 400, N)
            same_size = (yy >= r) & (yy < N - r) & (xx >= r) & (xx < N - r)
            within = (grid // 400 == pos // 400) & same_size
            nonoverlap = np.maximum(abs(yy - head["y"]), abs(xx - head["x"])) > 2 * r
            choiceset = dict(
                frozen=grid == pos,
                same_ref=within & (grid != pos),
                disjoint=within & nonoverlap,
                same_place=((grid % 400) == pos % 400) & (grid != pos),
            )
            for name, b in choiceset.items():
                z = m[b]
                out["controls"].append(
                    dict(
                        **head,
                        choice=name,
                        n=b.sum(),
                        at_most=(z <= m[pos] + 1e-12).sum(),
                        lo=z.min(),
                        hi=z.max(),
                        mean=z.mean(),
                        sd=z.std(),
                        normal_lift=change[b, target].mean(),
                        threshold_lift=s["cut_delta"][b].mean(),
                        entire=full["delta"][pos // 400],
                    )
                )
            for name, idx in groupset.items():
                for t in idx:
                    out["effects"].append(
                        dict(
                            **head,
                            role=name,
                            row=t,
                            focus=int(t == target),
                            raw=base[t],
                            dropped=raw[pos, t],
                            deleted_ref=bank[LEAVE[pos // 400] - 1, t],
                            **{
                                k: data[k][r, pos, t]
                                for k in ("raised", "same", "switched", "blocked", "total_gain", "max_gain")
                            },
                        )
                    )
    print(p, flush=True)


def main():
    job = parents()[0]
    out = {k: [] for k in ("all", "selected", "fan", "controls", "effects", "named")}
    for p in P:
        evaluate(p, job, out)
    macro = []
    for r in (0, 1):
        for method in ("blind", "trainfit", "normal", "tiny", "worst", "best"):
            tmp = [a for a in out["selected"] if a["choice"] == method and a["radius"] == r]
            assert len(tmp) == 6
            v = {}
            for k in (
                "m14",
                "delta",
                "gain",
                "loss",
                "q_only",
                "n_only",
                "tp",
                "fp",
                "micro",
                "wins",
                "micro_delta",
                "fp_delta",
                "micro_gain",
                "micro_loss",
            ):
                values = np.array([a[k] for a in tmp])
                v[k] = values.sum() if k.startswith(("tp", "fp", "micro", "wins")) else values.mean()
            macro.append(dict(radius=r, method=method, **v))
            print(r, method, v["delta"], v["micro"], v["fp"], flush=True)
    out["macro"] = macro
    for k, a in out.items():
        table(k + ".csv", a)
    save("summary.json", dict(job=job, verified=True, side=280, focus=FROZEN, rows=FOCUS, choices=15))


if __name__ == "__main__":
    main()
