"""D136. Product choice from normal calibration overlap, with paired cluster inference."""
from collections import defaultdict
from fractions import Fraction
import json

import numpy as np

import swap_effects as se


TABLES = ("products", "allocation", "quality", "pairs", "random")
POLICIES = ("forward", "reverse")
FIXED = ("r", "x", "p")
ARMS = (*FIXED, *POLICIES)
PAIRS = (POLICIES, *((a, b) for a in POLICIES for b in ("r", "p")))
METRICS = ("tiny_recall", "recall", "fpr")
_check = se._check


def _index(rows):
    _check(isinstance(rows, list) and rows, "empty roster")
    index = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    seen, owners = set(), {}
    for r in rows:
        _check(isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k]
               for k in ("id", "group_id", "dataset", "product", "role")), "identity")
        ds, name, role = r["dataset"], r["product"], r["role"]
        y, tiny, timed = r.get("label"), r.get("tiny"), r.get("timed")
        _check(se._int(y) and y in (0, 1) and all(isinstance(x, (bool, np.bool_)) for x in (tiny, timed))
               and (not tiny or y) and (role == "A" or (role == "calibration" and not y and not timed)),
               "role or label")
        owner = ds, name, role, timed
        _check(r["id"] not in seen and owners.setdefault(r["group_id"], owner) == owner,
               "duplicate ID, shared group or split timing group")
        _check(all(se._num(r.get(a)) for a in FIXED), "nonfinite or absent score")
        seen.add(r["id"])
        index[ds][name][role].append(r)
    for products in index.values():
        for sides in products.values():
            _check(sides.keys() == {"A", "calibration"}, "incomplete product")
            for part in sides.values():
                part.sort(key=lambda r: r["id"])
    return index


def _product(a, c, reps, rng_a, rng_c):
    wa, wc = se._weights(a, reps, rng_a), se._weights(c, reps, rng_c)
    y = np.array([r["label"] for r in a], bool)
    masks = (np.array([r["tiny"] for r in a], bool), y, ~y)
    row = dict(A=len(a), positive=int(y.sum()), normal=int((~y).sum()), tiny=int(masks[0].sum()),
               timed=sum(int(r["timed"]) for r in a), cal_n=len(c))
    calls, normal = {}, {}
    for arm in FIXED:
        s = np.array([r[arm] for r in c], float)
        cut = se._threshold(s, wc)
        normal[arm] = s > cut[:, None]
        calls[arm] = np.array([r[arm] for r in a], float) > cut[:, None]
        row[arm+"_cut"] = float(cut[0])
        row[arm+"_cal_fp"] = int(normal[arm][0].sum())
        for name, mask in zip(("tiny_tp", "tp", "fp"), masks, strict=True):
            row[arm+"_"+name] = int((calls[arm][0] & mask).sum())
    # Weighted multisets of the same normal images, including multiplicities.
    overlap = tuple(np.einsum("ij,ij->i", wc, flag, dtype=np.int64) for flag in
                    (normal["r"] & normal["x"], normal["r"] | normal["x"]))
    i, u = (int(v[0]) for v in overlap)
    _check(i+u == row["r_cal_fp"]+row["x_cal_fp"], "normal overlap")
    row.update(intersection=i, union=u, jaccard=i/u if u else 0.)
    r, x, p = (calls[arm][0] for arm in FIXED)
    row.update(rx_disagree=int((r != x).sum()), rp_disagree=int((r != p).sum()),
               xp_disagree=int((x != p).sum()), any_disagree=int(((r != x) | (r != p)).sum()))
    for name, mask in zip(("tiny", "positive", "normal"), masks, strict=True):
        row["rx_"+name+"_disagree"] = int(((r != x) & mask).sum())
    return row, overlap, (wa, masks, calls)


def _ranks(overlaps):
    """Only calibration counts enter. Input columns follow lexical product order."""
    m = len(overlaps)
    ranks = {a: np.empty((m, len(overlaps[0][0])), np.int32) for a in POLICIES}
    for j in range(len(overlaps[0][0])):
        vals = [Fraction(int(i[j]), int(u[j]) or 1) for i, u in overlaps]
        for a in POLICIES:
            # Python's stable sort preserves the original order even for reverse=True.
            order = sorted(range(m), key=vals.__getitem__, reverse=(a == "forward"))
            ranks[a][order, j] = np.arange(1, m+1)
    return ranks


def _allocate(out, ds, names, summaries, overlaps, k, reps):
    ranks = _ranks(overlaps)
    selected = {a: ranks[a] <= k for a in POLICIES}
    for i, (product, row) in enumerate(zip(names, summaries, strict=True)):
        point = dict(dataset=ds, product=product, bit=i, k=k, reps=reps, **row)
        for a in POLICIES:
            chosen = selected[a][i]
            point[a+"_rank"] = int(ranks[a][i, 0])
            point[a+"_selected"] = int(chosen[0])
            point[a+"_draws"] = int(chosen[1:].sum())
            point[a+"_frequency"] = point[a+"_draws"]/reps
        out["products"].append(point)
    for a, chosen in selected.items():
        _check(np.all(chosen.sum(0) == k), "quota drift")
        indices = np.flatnonzero(chosen[:, 0]).tolist()
        out["allocation"].append(dict(dataset=ds, arm=a, products=len(names), k=k,
            mask=sum(1 << i for i in indices),
            names=json.dumps([names[i] for i in indices], ensure_ascii=False, separators=(",", ":")),
            A=sum(r["A"] for r in summaries), timed=sum(r["timed"] for r in summaries),
            saved_A=sum(summaries[i]["A"] for i in indices), saved_timed=sum(summaries[i]["timed"] for i in indices)))
    return selected


def _score(out, ds, states, chosen, k, reps, stop):
    shape = (len(METRICS), reps+1)
    den = np.zeros(shape, np.int64)
    counts = {a: np.zeros(shape, np.int64) for a in ARMS}
    disagreements = {pair: np.zeros(shape, np.int64) for pair in PAIRS}
    for i, (w, masks, fixed) in enumerate(states):
        stop()
        calls = dict(fixed)
        for a in POLICIES:
            calls[a] = np.where(chosen[a][i, :, None], fixed["x"], fixed["r"])
        for j, mask in enumerate(masks):
            wm = w*mask
            den[j] += wm.sum(1)
            for a in ARMS:
                counts[a][j] += np.einsum("ij,ij->i", wm, calls[a], dtype=np.int64)
            for a, b in PAIRS:
                disagreements[a, b][j] += np.einsum("ij,ij->i", wm, calls[a] != calls[b], dtype=np.int64)

    for j, metric in enumerate(METRICS):
        n = den[j]
        present = n > 0
        meta = dict(dataset=ds, metric=metric, n=int(n[0]), reps=reps)
        rates = {}
        for a in ARMS:
            v = counts[a][j]
            # Same order of floating-point operations as paired.quality_table.
            rates[a] = 100*np.divide(v, n, where=present, out=np.zeros_like(n, float))
            out["quality"].append(dict(meta, arm=a, count=int(v[0]), **se._interval(rates[a], present, 1.)))
        for a, b in PAIRS:
            row = dict(meta, candidate=a, reference=b, **se._interval(rates[a]-rates[b], present, 1.))
            both = disagreements[a, b][j]
            net = (counts[a][j]-counts[b][j]) * (-1 if metric == "fpr" else 1)
            rescued, lost = (both+net)//2, (both-net)//2
            _check(np.all((rescued >= 0) & (lost >= 0) & (both <= n) &
                          (rescued+lost == both) & (rescued-lost == net)), "unpaired decisions")
            for name, v in (("rescued", rescued), ("lost", lost)):
                bounds = se._interval(v, present, 1.)
                row[name] = int(v[0])
                row[name+"_lo"], row[name+"_hi"] = bounds["lo"], bounds["hi"]
            out["pairs"].append(row)

    # Conditional expectation over *all* k-subsets. Only the fixed x/r
    # decisions are needed. Count tiny images once through all positives.
    m, n = len(states), den[1]+den[2]
    correct = {a: v[1]+den[2]-v[2] for a, v in counts.items()}
    expected = (m-k)*correct["r"] + k*correct["x"]
    for a in POLICIES:
        num, scale = m*correct[a]-expected, m*n
        out["random"].append(dict(dataset=ds, candidate=a, reference="uniform_k", products=m, k=k,
            n=int(n[0]), reps=reps, correct=int(correct[a][0]), expected_num=int(expected[0]),
            expected_correct=float(expected[0])/m, delta_num=int(num[0]), delta_den=int(scale[0]),
            accuracy=se._mean(correct[a][0], n[0], 100.), expected_accuracy=se._mean(expected[0], scale[0], 100.),
            **se._interval(num, scale, 100.)))


def analyze(rows, seed=42, reps=2000, stop=lambda: None):
    """Return flat tables. Endpoints are percentages and differences are percentage points."""
    _check(se._int(seed) and seed >= 0 and se._int(reps) and reps > 0, "invalid seed or reps")
    index = _index(rows)
    out = {k: [] for k in TABLES}
    rng_a, rng_c = [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2)]
    reps = int(reps)
    for ds in sorted(index):
        names = sorted(index[ds])
        m = len(names)
        k = (m+3)//4
        _check(4*(k-1) < m <= 4*k, "incorrect product quota")
        summaries, overlaps, states = [], [], []
        for name in names:
            stop()
            sides = index[ds][name]
            point, overlap, state = _product(sides["A"], sides["calibration"], reps, rng_a, rng_c)
            summaries.append(point)
            overlaps.append(overlap)
            states.append(state)
        chosen = _allocate(out, ds, names, summaries, overlaps, k, reps)
        _score(out, ds, states, chosen, k, reps, stop)
    return out
