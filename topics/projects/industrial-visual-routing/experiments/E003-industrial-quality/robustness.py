"""Exploratory case-mix and near-duplicate sensitivity; main rows remain frozen."""

from __future__ import annotations
from analysis_core import *
from concurrent.futures import ProcessPoolExecutor
import re, sys
from decimal import Decimal

MARKS = ("D", "U", "V", "N", "Q", "A", "B", "C", "L", "Z", "Z616", "LP", "LD")
CHECKS = (
    ("C", "D"),
    ("V", "D"),
    ("Q", "D"),
    ("L", "D"),
    ("C", "B"),
    ("C", "L"),
    ("C", "A"),
    ("Q", "N"),
    ("C", "Z616"),
    ("C", "U"),
    ("LD", "LP"),
)


def display_batch(s):
    # Repeated file timestamps are NOT vehicle identities.
    return re.search(r"-PHOTO-(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})", s["id"])[1]


def exclude(rows):
    base = reviewed_trodo(load(manifest("TRODO")))
    dev = [s for s in base if s["split"] == "dev"]
    vals = {(s["category"], Decimal(s["numeric"])) for s in dev}
    stamps = {(s["category"], display_batch(s)) for s in dev}
    ping = {i for a, b, *rest in load(R / "inputs/TRODO.near.json") if rest[-1] for i in (a, b)}
    suspect = {base[k]["group_id"] for k in ping}
    assert not {s["group_id"] for s in dev} & {s["group_id"] for s in rows}
    by = defaultdict(list)
    for s in rows:
        if s["gold"] is not None:
            by[s["group_id"]].append(s)
    # Select deterministically on labels and identity alone. Use whole groups
    # for all exclusions, even for the most conservative (timestamp) restriction.
    unique = {min(v, key=lambda r: shash("42|one|" + r["id"]))["id"] for v in by.values()}
    collision = {s["group_id"] for s in rows if (s["category"], Decimal(s["numeric"])) in vals}
    stamp = {s["group_id"] for s in rows if (s["category"], display_batch(s)) in stamps}
    large = {k for k, n in Counter(s["group_id"] for s in rows).items() if n >= 10}
    flags = {
        "dev_value": collision,
        "dev_timestamp": stamp,
        "suspect": suspect,
        "combined": suspect | large | collision,
        "strict": suspect | large | collision | stamp,
    }
    cohort = {
        "all": np.array([bool(s["gold"]) for s in rows]),
        "one_per_group": np.array([s["id"] in unique for s in rows]),
    }
    for name, keys in flags.items():
        cohort["excluding_" + name] = np.array(
            [s["gold"] is not None and s["group_id"] not in keys for s in rows]
        )
    assert cohort["one_per_group"].sum() == len(by)
    return cohort


def duplicates(samples, arms, scale):
    results = []
    for name, mask in exclude(samples).items():
        keep = np.flatnonzero(mask)
        sub = [samples[i] for i in keep]
        w = weights(sub)
        den = w.sum(axis=1)
        info = dict(
            scale=scale,
            subset=name,
            n=len(sub),
            groups=len({s["group_id"] for s in sub}),
            analog=sum(s["category"] == "analog" for s in sub),
            leading=sum(bool(s["leading"]) for s in sub),
            point=sum(bool(s["point"]) for s in sub),
            chars=sum(len(s["gold"]) for s in sub),
        )
        criteria = {}
        for l in MARKS:
            if l not in arms:
                continue
            r = [arms[l][i] for i in keep]
            est = dict(
                exact=ratio(w @ column(r, "ok"), den),
                cer=ratio(w @ column(r, "edits"), w @ column(r, "chars")),
                numeric=ratio(w @ column(r, "numeric_ok"), den),
            )
            criteria[l] = est
            for k, x in est.items():
                results.append(dict(**info, arm=l, reference="", metric=k, **ci(x)))
        for a, b in CHECKS:
            if a not in criteria or b not in criteria:
                continue
            for metric, z in criteria[a].items():
                results.append(
                    dict(**info, arm=a, reference=b, metric=metric, **ci(z - criteria[b][metric]))
                )
    return results


def fixed_effects(samples, inside, exposed, keys, weights_):
    # Binary exposure with stratum fixed effects. The within-stratum
    # difference has weight n_exposed*n_control/(n_exposed+n_control).
    # Refit in every original cluster draw, including groups spanning strata.
    assert np.all(exposed <= inside)
    strata = defaultdict(list)
    for j in np.where(inside)[0]:
        strata[tuple(samples[j].get(k) for k in keys)].append(j)
    coefs = np.zeros_like(weights_)
    groups = []
    mat = []
    overlap = np.zeros(len(weights_))
    used = np.zeros(len(samples), bool)
    for k, seq in sorted(strata.items()):
        indices = np.asarray(seq)
        z = exposed[indices]
        if z.all() or not z.any():
            continue
        group = weights_[:, indices]
        n1 = group @ z
        n = group.sum(axis=1)
        frac = np.divide(n1, n, out=np.zeros_like(n), where=n > 0)
        overlap += n1 * (1 - frac)
        coefs[:, indices] = group * (z[None, :] - frac[:, None])
        used[indices] = True
        mat.append((indices, z))
        groups.append(k)
    assert groups
    ok = overlap > 1e-8
    coefs = np.divide(coefs, overlap[:, None], out=np.full_like(coefs, np.nan), where=ok[:, None])
    assert np.allclose((coefs @ exposed)[ok], 1) and np.allclose(coefs[ok].sum(axis=1), 0)
    available = np.where(used)[0]
    return (
        coefs,
        dict(
            grouping="+".join(keys),
            strata=len(groups),
            overlap_weight=overlap[0],
            exposed=int((exposed & used).sum()),
            control=int((~exposed & used).sum()),
            omitted=int((inside & ~used).sum()),
            groups=len({samples[i]["group_id"] for i in available}),
        ),
        mat,
    )


def stratum_summary(samples, arms, d, scale):
    rows = []
    w = weights(samples)
    m = slices(samples)
    choices = [
        ("micro", "positive", ["category"]),
        ("micro", "positive", ["category", "contrast_bin"]),
        ("low_contrast", "positive", ["category"]),
        ("low_contrast", "positive", ["category", "micro"]),
        ("high_texture", "normal", ["category"]),
        ("highlight", "normal", ["category"]),
    ]
    metrics = {}
    for name, scope, keys in choices:
        coef, details, blocks = fixed_effects(samples, m[scope], m[name], keys, w)
        labels = [l for l in MARKS if l in arms]
        info = dict(source=d, scale=scale, exposure=name, scope=scope, **details)
        for field in ("alarm", "at_dense", "s", "coverage" if scope == "positive" else "hot_share"):
            usable = [l for l in labels if any(field in r for r in arms[l])]
            values = np.stack([column(arms[l], field) for l in usable], axis=1)
            beta = coef @ values
            effects = {}
            for col, l in enumerate(usable):
                z = beta[:, col]
                effects[l] = z
                y = values[:, col]
                u = v = 0.0
                for ix, flag in blocks:
                    wt = flag.sum() * (1 - flag.mean()) / details["overlap_weight"]
                    u += wt * y[ix][flag].mean()
                    v += wt * y[ix][~flag].mean()
                assert abs(u - v - z[0]) < 1e-8
                rows.append(
                    dict(
                        **info,
                        metric=field,
                        arm=l,
                        reference="",
                        exposed_value=u,
                        control_value=v,
                        **ci(z),
                    )
                )
            for a, b in CHECKS:
                if a not in effects or b not in effects:
                    continue
                rows.append(
                    dict(**info, metric=field, arm=a, reference=b, **ci(effects[a] - effects[b]))
                )
    return rows


def by_class(stats, d):
    entries = read(verified_file(stats, d + "/categories.csv"))
    data = {(r["category"], r["arm"]): r for r in entries}
    cats = sorted({r["category"] for r in entries})
    labels = {r["arm"] for r in entries}
    assert len(data) == len(cats) * len(labels)
    scale = entries[0]["scale"]
    results = []
    for a, b in CHECKS:
        if a not in labels or b not in labels:
            continue
        for field in ("auroc", "ap", "recall", "fpr", "dense_recall", "dense_fpr"):
            diff = np.array([float(data[c, a][field]) - float(data[c, b][field]) for c in cats])
            leave = (diff.sum() - diff) / (len(cats) - 1) if len(cats) > 1 else None
            results.append(
                dict(
                    source=d,
                    scale=scale,
                    metric=field,
                    arm=a,
                    reference=b,
                    classes=len(cats),
                    value=diff.mean(),
                    higher=int((diff > 1e-10).sum()),
                    lower=int((diff < -1e-10).sum()),
                    equal=int((abs(diff) <= 1e-10).sum()),
                    min_class=cats[diff.argmin()],
                    min_value=diff.min(),
                    max_class=cats[diff.argmax()],
                    max_value=diff.max(),
                    min_without_one=leave.min() if leave is not None else None,
                    max_without_one=leave.max() if leave is not None else None,
                )
            )
    return results


def unit(args):
    d, r7, q7, r3, q3 = args
    result = defaultdict(list)
    for raw, q in [(r7, q7), (r3, q3)]:
        samples, arms = derived(raw, d)
        scale = arms["D"][0]["scale"]
        if d == "TRODO":
            result["duplicates"].extend(duplicates(samples, arms, scale))
        else:
            result["overlap"].extend(stratum_summary(samples, arms, d, scale))
            result["leave_class_out"].extend(by_class(q, d))
    print(d, {k: len(v) for k, v in result.items()}, flush=True)
    return result


def main():
    dest = Path(sys.argv[1])
    parents = parentruns()
    assert len(parents) == 4
    result = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for ans in pool.map(unit, [(d, *parents) for d in IND]):
            for k, v in ans.items():
                result[k].extend(v)
    for k, v in result.items():
        write(dest / (k + ".csv"), v)
    atomic(
        dest / "summary.json", dict(seed=42, reps=2000, tables={k: len(v) for k, v in result.items()})
    )


if __name__ == "__main__":
    main()
