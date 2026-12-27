"""DOSE1b. Equal-area localization and strictly persistent response at tested levels."""

import sys
from itertools import combinations
import numpy as np
from common import OUT, expired, save, read_jsonl, parent_file
from dose.edit import DOSES, SHAPES, PHASES, SITES, build
from peakspace.peaks import select
from phasegrid.score import split
from roles.data import load_rgb
from scorecard import parents, read, table
from susceptibility.design import population

L = len(DOSES)
S = len(SITES)
W = len(SHAPES)
WIDTH = 64


def state(h):
    assert h.shape[-1] == L
    sustained = np.logical_and.accumulate(h[..., ::-1], axis=-1)[..., ::-1]
    return dict(
        ever=h.any(-1),
        persistent=h[..., -1],
        censored=~h[..., -1],
        nonmono=(h[..., :-1] & ~h[..., 1:]).any(-1),
        last_only=sustained.sum(-1) == 1,
        levels=h.sum(-1),
        streak=sustained.sum(-1),
    )


def location(first, n, coords, phase):
    """One fixed 64x64 area, translated back to unshifted 1024 pixel coordinates."""
    dx, dy = phase
    row = (2 * (first // n) + 1) * 1024 // (2 * n) - dy
    col = (2 * (first % n) + 1) * 1024 // (2 * n) - dx
    origin = np.stack([row, col], -1)
    box = (origin - WIDTH // 2).clip(0, 1024 - WIDTH)
    assert (box >= 0).all() and (box + WIDTH <= 1024).all()
    return ((coords >= box[:, None, :]) & (coords < (box + WIDTH)[:, None, :])).all(-1).any(1)


def check(job):
    cfg = read(job)
    refs, stats, bases = population(cfg["product"])
    assert [r["id"] for r in refs] == cfg["refs"] and [r["id"] for r in stats] == cfg["stats"]
    assert [bases[i]["id"] for i in cfg["indices"]] == cfg["base"]
    assert cfg["doses"] == list(DOSES)
    edits = read_jsonl(parent_file(job, "edits.jsonl"))
    expected = [meta for i in cfg["indices"] for j in range(S) for meta, _ in build(load_rgb(bases[i]), i, j)]
    assert expected == edits
    for start in range(0, len(edits), L):
        seq = edits[start : start + L]
        assert len(seq) == L and all(d["coords"] == seq[0]["coords"] for d in seq)
        assert (np.diff([d["l2"] for d in seq]) >= 0).all()
    return cfg, edits


def measure(job, side, phase, edits, count):
    def item(file):
        array = np.load(parent_file(job, f"{file}.{side}.{phase}.npy"))
        return select(split(array, side), side // 14, "g2")

    fit = item("fit")
    scores = item("maps")
    t = fit.score.max()
    raw = scores.score.reshape(count, -1)
    base = raw[:, 0]
    shaped = raw[:, 1:].reshape(count, S, L, W)
    positions = scores.positions[:, 0].reshape(count, -1)[:, 1:].reshape(shaped.shape)
    hit = np.zeros_like(shaped, dtype=bool)
    for k, d in enumerate(edits):
        i, j = divmod(k // L, S)
        assert d["site"] == j and d["dose"] == DOSES[k % L]
        coords = np.array(d["coords"])
        if d["pixels"]:
            hit[i, j, k % L] = location(positions[i, j, k % L], side // 14, coords, PHASES[phase])
    return dict(base=base, score=shaped, hit=hit, loc=positions, cut=t, fit=fit.score)


def flags(obs, m):
    y = obs["score"][:, :, :, m]
    r = obs["score"][:, :, :, 2]
    b = obs["base"][:, None, None]
    t = obs["cut"]
    alarm = y > t
    point = obs["hit"][:, :, :, m]
    base = b <= t
    joint = alarm & point
    return dict(
        strict=joint & base & (r <= t),
        localized=joint & base,
        alarm=alarm & base,
        power=joint,
        dominance=joint & base & (y > r),
        z=alarm,
    )


def paired(arr, name, kind, level):
    a, b = arr
    diff = b.astype(float) - a
    x = diff.mean((1, 2))
    return dict(
        kind=kind,
        comparison=name,
        metric=level,
        trials=a.size,
        low=a.sum(),
        high=b.sum(),
        gain=(~a & b).sum(),
        loss=(a & ~b).sum(),
        delta=diff.mean(),
        base_up=(x > 0).sum(),
        base_down=(x < 0).sum(),
        persistent_gain=(~a[:, :, -1] & b[:, :, -1]).sum(),
        persistent_loss=(a[:, :, -1] & ~b[:, :, -1]).sum(),
    )


def main():
    repeated = sys.argv[1:] == ["repeat"]
    expected = {"3B", "7B"} if repeated else {"3B", "7B", "dino"}
    jobs = parents()[: len(expected)]
    assert {read(j)["kind"] for j in jobs} == expected
    first = None
    reports = []
    curves = []
    cases = []
    effects = []
    stability = []
    for job in jobs:
        expired()
        cfg, edits = check(job)
        kind = cfg["kind"]
        n = len(cfg["base"])
        if repeated:
            pilot = read(parents()[2])
            (prev,) = [read(r) for r in pilot["jobs"] if read(r)["kind"] == kind]
            assert cfg["indices"] == list(range(8, 16)) and prev["indices"] == list(range(8))
            for k in (
                "refs",
                "stats",
                "phases",
                "product",
                "source",
                "sides",
                "asset",
                "shapes",
                "sites",
                "doses",
            ):
                assert prev[k] == cfg[k]
            assert not set(prev["base"]) & set(cfg["base"])
        if first is None:
            first = edits
            table(
                "actual.csv",
                [
                    {
                        k: v
                        for k, v in r.items()
                        if k in ("i", "site", "dose", "angle", "sign", "pixels", "peak", "l1", "l2", "capped")
                    }
                    for r in edits
                ],
            )
        assert first == edits
        store = {}
        responses = {}
        for phase in range(len(PHASES)):
            for j, side in enumerate(cfg["sides"]):
                z = measure(job, side, phase, edits, n)
                store.update({str(side) + "." + str(phase) + "." + k: v for k, v in z.items()})
                for m in range(2):
                    values = flags(z, m)
                    prefix = dict(kind=kind, side=side, phase=phase, shape=SHAPES[m])
                    for label, a in values.items():
                        responses[j, phase, m, label] = a
                    base = z["base"] > z["cut"]
                    control = z["score"][:, :, :, 2] > z["cut"]
                    for label in ("strict", "localized", "alarm", "dominance", "power"):
                        a = values[label]
                        st = state(a)
                        reports.append(
                            dict(
                                **prefix,
                                metric=label,
                                n=n * S,
                                cut=z["cut"],
                                base=base.sum(),
                                ctrl=control.sum(),
                                passing=a.sum(),
                                **{k: v.sum() for k, v in st.items()},
                            )
                        )
                    for d, dose in enumerate(DOSES):
                        curves.append(
                            dict(
                                **prefix,
                                dose=dose,
                                n=n * S,
                                cut=z["cut"],
                                base=base.sum(),
                                control=control[:, :, d].sum(),
                                point=z["hit"][:, :, d, m].sum(),
                                **{k: v[:, :, d].sum() for k, v in values.items()},
                            )
                        )
                    for label in ("strict", "localized"):
                        a = values[label]
                        st = state(a)
                        for i in range(n):
                            for site in range(S):
                                run = int(st["streak"][i, site])
                                cases.append(
                                    dict(
                                        **prefix,
                                        metric=label,
                                        i=cfg["indices"][i],
                                        site=site,
                                        passes="".join(str(int(x)) for x in a[i, site]),
                                        sustained=DOSES[L - run] if run else None,
                                        l2=edits[(i * S + site) * L + L - run]["l2"] if run else None,
                                        nonmono=int(st["nonmono"][i, site]),
                                        censored=int(not run),
                                    )
                                )
        for label in ("strict", "localized", "alarm", "dominance"):
            diffs = {}
            for ph in range(2):
                for m in range(2):
                    k = f"phase{ph}.{SHAPES[m]}"
                    pair = [responses[j, ph, m, label] for j in (0, 1)]
                    effects.append(paired(pair, k, kind, label))
                    diffs[k] = pair[1].astype(float) - pair[0]
            for a, b in combinations(diffs, 2):
                x, y = [diffs[k].mean(2).ravel() for k in (a, b)]
                stability.append(
                    dict(
                        kind=kind,
                        metric=label,
                        left=a,
                        right=b,
                        n=len(x),
                        left_gain=(x > 0).sum(),
                        right_gain=(y > 0).sum(),
                        both_gain=((x > 0) & (y > 0)).sum(),
                        reverse=((x * y) < 0).sum(),
                        expected=(x > 0).mean() * (y > 0).sum(),
                        pearson=np.corrcoef(x, y)[0, 1] if np.std(x) * np.std(y) > 0 else None,
                    )
                )
        np.savez_compressed(OUT / (kind + ".npz"), **store)
    for filename, data in (
        ("summary", reports),
        ("curves", curves),
        ("cases", cases),
        ("effects", effects),
        ("stability", stability),
    ):
        table(filename + ".csv", data)
    save(
        "summary.json",
        dict(
            jobs=jobs,
            n=n,
            towers=len(jobs),
            shape=SHAPES,
            phases=PHASES,
            doses=DOSES,
            width=WIDTH,
            verified=True,
        ),
    )


if __name__ == "__main__":
    main()
