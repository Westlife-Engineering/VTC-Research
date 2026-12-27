"""D127. Exact hindsight limits of product-specific H shifts at a common 95% cutoff."""
from __future__ import annotations

import csv
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

from budget_shuffle import _draw
from oracle_core import _frontier, combine
import paired as p
from paired import check


SIMPLE, GATE = "ag_random_16", "r69_mad"
SOURCES = (("R03", "S03", SIMPLE, SIMPLE), ("R69", "S66", GATE, "r66_typical_uen_mad"))
METRICS = ("fpr", "recall", "tiny_recall")
TABLES = ("compact", "draws", "witnesses", "strata")
SEED, DRAWS = 42, 99


def config(name="D127"):
    return dict(name=name, kind="analysis", decision="records/D127.md", program="scale_oracle.py",
                parents=["R03", "R69", "S03", "S66", "D120"], pred=["R03", "R69"],
                samples=["A", "calibration"], seed=SEED, draws=DRAWS,
                code=["paired.py", "action_matrix.py", "oracle_core.py", "budget_shuffle.py",
                      "tables.py", "reference_tables.py", "test_scale_oracle.py", "SCALE_ORACLE.md"],
                outputs=["summary.json", *(k+".csv" for k in TABLES)], reserve_bytes=100_000_000)


def _axis(x, side, cal, y, tiny, target):
    """Threshold 0 lies below all observations. Other indices include the observed value."""
    vals, inv = np.unique(x[side], return_inverse=True)
    def suffix(mask):
        hist = np.bincount(inv[mask[side]], minlength=len(vals))
        return np.r_[hist[::-1].cumsum()[::-1], 0]
    strict = suffix(cal)
    inclusive = np.r_[strict[0], strict[:-1]]
    test = ~cal
    mismatch = suffix(test) + (target & side).sum() - 2*suffix(target)
    stats = np.column_stack([strict, inclusive, suffix(test & ~y), suffix(y), suffix(tiny), mismatch])
    return vals, stats


def _boundary(a, b, k):
    """Monotone staircase of feasible cut pairs, with ties included on either side."""
    lo = np.searchsorted(-b[:, 0], a[:, 0]-k)
    stop = np.searchsorted(-b[:, 1], a[:, 1]-k)
    lengths = stop-lo
    check((lengths >= 0).all() and 0 < lengths.sum() <= len(a)+len(b)-1, "rank path")
    i = np.repeat(np.arange(len(a)), lengths)
    j = lo[i] + np.arange(len(i)) - (lengths.cumsum()-lengths)[i]
    check((a[i, 0]+b[j, 0] <= k).all() and (a[i, 1]+b[j, 1] > k).all(), "illegal pair")
    return i, j


def _key(vals, i):
    if not len(vals):
        return "empty"
    return float(vals[i-1]).hex() if i else "below:"+float(vals[0]).hex()


def choices(x, high, n, y, tiny, ref):
    """Calibration first, followed by queries. Return local skyline and independent closest calls."""
    x, high, y, tiny, ref = map(np.asarray, (x, high, y, tiny, ref))
    check(x.ndim == 1 and x.dtype == np.float64 and np.isfinite(x).all() and
          isinstance(n, (int, np.integer)) and 0 < n < len(x), "invalid scores or sample size")
    check(all(a.dtype == bool for a in (high, y, tiny, ref)) and high.shape == x.shape
          and y.shape == tiny.shape == ref.shape == (len(x)-n,) and not (tiny & ~y).any(),
          "invalid labels or membership")
    cal = np.arange(len(x)) < n
    padded = [np.r_[np.zeros(n, bool), a] for a in (y, tiny, ref)]
    left, a = _axis(x, ~high, cal, *padded)
    right, b = _axis(x, high, cal, *padded)
    i, j = _boundary(a, b, n//20)
    counts = (a[i]+b[j])[:, 2:]
    def point(z):
        w = _key(left, i[z])+"|"+_key(right, j[z])
        return (*map(int, counts[z, :3]), w)
    # Equal count triples share a Pareto witness, never discard them before Hamming minimization.
    _, first = np.unique(counts[:, :3], axis=0, return_index=True)
    return (_frontier(point(z) for z in first), point(counts[:, 3].argmin()),
            int(counts[:, 3].min()), len(i))


def joint(products, goal):
    """No FP pruning. The infeasible case needs the exact minimum cost of relaxing two goals."""
    f, t, m = goal
    front = combine(products, max_fp=None)
    check(bool(front), "empty global skyline")
    def cost(r):
        return max(0, r[0]-f) + max(0, t-r[1])
    best = min(front, key=lambda r: (cost(r), -r[2], -r[1], r[0]))
    ok = cost(best) == 0
    return best, dict(feasible=int(ok), max_tiny=best[2] if ok else None,
                      reaches=int(ok and best[2] >= m), min_cost=cost(best),
                      min_fp_at_tp=min((r[0] for r in front if r[1] >= t), default=None),
                      max_tp_at_fp=max((r[1] for r in front if r[0] <= f), default=None),
                      frontier=len(front))


def _threshold(v, key):
    if key == "empty":
        check(len(v) == 0, "missing data on nonempty side")
        return Fraction(0)
    below = key.startswith("below:")
    x = float.fromhex(key[6:] if below else key)
    check(len(v) and (x == v.min() if below else (x == v).any()), "unknown cut")
    return Fraction(x)-int(below)


def _count(alarm, y, tiny):
    return tuple(int(alarm[m].sum()) for m in (~y, y, tiny))


def certify(x, high, n, y, tiny, ref, point):
    """Independently add the exact shift to H, recalibrate and verify the original calls."""
    lk, hk = point[3].split("|")
    tl, th = _threshold(x[~high], lk), _threshold(x[high], hk)
    if hk == 'empty':
        th = tl
    if lk == 'empty':
        tl = th
    delta = tl-th
    unit = max(delta.denominator, tl.denominator, max(float(q).as_integer_ratio()[1] for q in x))
    # Binary rationals. Python integers also handle adjacent floats and out-of-range sentinels.
    def ticks(q):
        num, den = q.as_integer_ratio()
        return num*(unit//den)
    d = ticks(delta)
    z = [ticks(float(q))+(d if h else 0) for q,h in zip(x, high, strict=True)]
    t = sorted(z[:n])[n-n//20-1]
    check(t == ticks(tl), "wrong order statistic")
    signal = np.asarray([q > t for q in z])
    a = signal[n:]
    f, p0, m = _count(a, y, tiny)
    check((f,p0,m) == point[:3], "wrong development counts")
    out = dict(tL=lk, tH=hk, delta_exact=str(delta), cal_n=n, cal_cap=n//20,
               cal_over=int(signal[:n].sum()), cal_equal=z[:n].count(t),
               cal_h=int(high[:n].sum()), query_h=int(high[n:].sum()), n=len(y),
               normal=int((~y).sum()), positive=int(y.sum()), tiny=int(tiny.sum()),
               fp=f, tp=p0, tiny_tp=m, mismatch=int((a != ref).sum()))
    for name, mask in (("normal", ~y), ("other", y & ~tiny), ("tiny", tiny)):
        out[name+"_only_witness"] = int((mask & a & ~ref).sum())
        out[name+"_only_r69"] = int((mask & ref & ~a).sum())
    check(out["cal_over"] <= n//20 < out["cal_over"]+out["cal_equal"], "calibration ties")
    return out



def _group(rows, rng, draws, key, strata):
    """Build all gates for one product. Only ordered group metadata enter the shuffle."""
    q, c = (sorted((r for r in rows if r["role"] == role), key=lambda r:(r["group_id"], r["id"]))
            for role in ("A", "calibration"))
    check(q and c and len(q)+len(c) == len(rows) and not any(r["label"] for r in c), "split")
    gates = []
    for role, part in (("A", q), ("calibration", c)):
        groups = [dict(group_id=r["group_id"], branch=r["branch"]) for r in part]
        high, mix, audit = _draw(groups, draws, rng)
        gates.append(np.vstack([np.zeros_like(high), high, mix]))
        for z in audit:
            strata.append(dict(dataset=key[0], product=key[1], role=role, high=z["H_short"],
                               **{k:v for k,v in z.items() if not k.startswith(("H_short", "L_short"))}))
    gate = np.column_stack(gates[::-1])
    n = len(c)
    y, tiny = (np.array([r[k] for r in q], bool) for k in ("label", "tiny"))
    base = {}
    for a in (SIMPLE, GATE):
        x = np.array([r[a] for r in c+q], float)
        cut = float(np.sort(x[:n])[n-n//20-1])
        calls = x[n:] > cut
        base[a] = (x, cut, calls, _count(calls, y, tiny))
    x, _, ag, ac = base[SIMPLE]
    _, _, ref, rc = base[GATE]
    meta = dict(dataset=key[0], product=key[1], cal_groups=len({r["group_id"] for r in c}),
                groups=len({r["group_id"] for r in q}), ag_cut=base[SIMPLE][1].hex(),
                r69_cut=base[GATE][1].hex(), ag_fp=ac[0], ag_tp=ac[1], ag_tiny=ac[2],
                r69_fp=rc[0], r69_tp=rc[1], r69_tiny=rc[2])
    return dict(meta=meta, data=(x,n,y,tiny,ref), gates=gate, base=base)


def _totals(groups):
    def counts(a):
        return tuple(int(z) for z in np.sum([g["base"][a][3] for g in groups.values()], axis=0))
    f, t, m = counts(GATE)
    a, b, c = counts(SIMPLE)
    y, tiny = (np.concatenate([g["data"][i] for g in groups.values()]) for i in (2,3))
    calls = {k:np.concatenate([g["base"][k][2] for g in groups.values()]) for k in (GATE,SIMPLE)}
    diff = int((calls[SIMPLE] != calls[GATE]).sum())
    return (f,t,m), dict(ag_fp=a, ag_tp=b, ag_tiny=c, r69_fp=f, r69_tp=t, r69_tiny=m,
                         ag_mismatch=diff, normal=int((~y).sum()), positive=int(y.sum()),
                         tiny=int(tiny.sum()), products=len(groups))


def _solve(groups, goal, anchors, idx, witnesses):
    gate = "single" if idx == 0 else "real" if idx == 1 else "shuffle"
    header = dict(dataset=next(iter(groups.values()))["meta"]["dataset"], gate=gate, draw=max(0,idx-1))
    options = {}
    close = {}
    support = {}
    moved = [0,0]
    inputs = {}
    for name, g in groups.items():
        x,n,y,tiny,ref = g["data"]
        h = g["gates"][idx]
        inputs[name] = (x,h,n,y,tiny,ref)
        options[name], close[name], diff, cells = choices(*inputs[name])
        support[name] = dict(grid_pairs=cells, local_front=len(options[name]), least_mismatch=diff)
        changed = h != g["gates"][1]
        moved[0] += int(changed[n:].sum())
        moved[1] += int(changed[:n].sum())
        if idx == 0:
            check(len(options[name]) == 1 and options[name][0][:3] == g["base"][SIMPLE][3],
                  "single-branch scores disagree")

    best, summary = joint(options, goal)
    totals = {}
    for objective in ("budget", "closest"):
        batch = []
        for name, g in groups.items():
            pt = close[name]
            if objective == "budget":
                pt, = [z for z in options[name] if z[3] == best[3][name]]
            cert = certify(*inputs[name], pt)
            if objective == "closest":
                check(cert["mismatch"] == support[name]["least_mismatch"], "distance witness")
            if idx == 0:
                check(cert["delta_exact"] == "0" and float.fromhex(cert["tL"]) == float.fromhex(g["meta"]["ag_cut"]), "single cutoff")
            batch.append(dict(**g["meta"], gate=gate, draw=header["draw"], objective=objective,
                              **support[name], **cert))
        witnesses.extend(batch)
        totals[objective] = tuple(sum(r[k] for r in batch) for k in ("fp","tp","tiny_tp","mismatch"))
    fp,tp,m,diff = totals["budget"]
    cf,ct,cm,least = totals["closest"]
    check((fp,tp,m) == best[:3] and least <= min(diff,anchors["ag_mismatch"]), "certificate totals")
    check(summary["min_cost"] <= max(0,anchors["ag_fp"]-goal[0])+max(0,goal[1]-anchors["ag_tp"]),
          "zero shift must be attainable")
    if idx == 0:
        check(diff == least == anchors["ag_mismatch"], "single-branch distance")
    return dict(**header, **summary, witness_fp=fp, witness_tp=tp, witness_tiny=m,
                witness_mismatch=diff, min_mismatch=least, closest_fp=cf, closest_tp=ct,
                closest_tiny=cm, changed_A=moved[0], changed_cal=moved[1])


def evaluate(items, *, draws=DRAWS, seed=SEED, stop=lambda:None):
    """All inputs are signed development and normal-calibration scores. No pixels needed."""
    check(draws >= 1 and items, "no shuffles or observations")
    ids, owners = set(), {}
    for r in items:
        p.identifiers(r)
        owner = (*p.product(r), r['role'])
        check(r['id'] not in ids and owners.setdefault(r['group_id'], owner) == owner
              and r['branch'] in ('L','H') and np.isfinite([r[SIMPLE],r[GATE]]).all(), 'identity or score')
        ids.add(r['id'])
    rng = np.random.default_rng(seed)
    tables = {name:[] for name in TABLES}
    for ds, part in sorted(p.bucket(items, lambda r:r["dataset"]).items()):
        groups = {prod:_group(rs, rng, draws, (ds,prod), tables["strata"])
                  for prod,rs in sorted(p.bucket(part, lambda r:r["product"]).items())}
        goal, anchors = _totals(groups)
        result = []
        for i in range(draws+2):
            if i % 10 == 0:
                stop()
            result.append(_solve(groups, goal, anchors, i, tables["witnesses"]))
        tables["draws"].extend(result)
        mix = result[2:]
        record = dict(**result[1], **anchors, draws=draws, single_cost=result[0]["min_cost"],
                      feasible_draws=sum(r["feasible"] for r in mix),
                      reaches_draws=sum(r["reaches"] for r in mix),
                      exact_draws=sum(r["min_mismatch"] == 0 for r in mix))
        for k in ("max_tiny","min_cost","min_mismatch"):
            z = [r[k] for r in mix if r[k] is not None]
            record.update({k+"_"+q: v for q,v in zip(("min","median","max"),
                          (min(z),float(np.median(z)),max(z)) if z else (None,None,None))})
        tables["compact"].append(record)
    return tables



def _inputs(st, state):
    import action_matrix as am
    from verify_run import readlines
    samples, rows = am.manifest()
    check(len(rows)==12221 and sum(r['role']=='A' for r in rows)==2381 and samples == state["samples"] and set(samples) == {"A","calibration"}, "manifest signature")
    by_id = {r["id"]:r for r in rows}
    prompts, cuts = {}, {}
    for tag, _, arm, _ in SOURCES:
        root, job, status, paths = st.info(tag)
        check(root.name == state["parents"][state["config"]["parents"].index(tag)]
              and status["receipt"] == state["receipts"][tag] and job["samples"] == samples
              and job["config"]["seed"] == SEED and arm in job["config"]["arms"], "source identity")
        for path in paths:
            st.check_stop()
            check(Path(path).name == "predictions.jsonl", "unexpected artifact")
            for r in readlines(path):
                if r["arm"] != arm:
                    continue
                row = by_id[r["id"]]
                check(arm not in row and all(r[k] == row[k] for k in ("role","sha256"))
                      and all(r[k] == row[k] for k in ("dataset","product","label","tiny","group_id")
                              if k in r), "prediction identity")
                sig = tuple(r[k] for k in am.KEYS)
                check(prompts.setdefault(row["id"],sig) == sig and r["grid"] == [24,24]
                      and r["n"] == 576 and r["k"] == len(set(r["selected"])) == 192
                      and len(r['order']) == 192 and sorted(r["order"]) == r["selected"] and 0 <= min(r["selected"])
                      and max(r["selected"]) < 576, "prediction layout")
                check(np.isfinite(r["score"]) and r["score"] == r["yes"]-r["no"], "raw log score")
                if arm == GATE:
                    sig = r["signals"]
                    check(np.isfinite([sig["pool"],sig["cut"]]).all()
                          and sig["cut"] == cuts.setdefault(p.product(row),sig["cut"])
                          and r["branch"] == ("L" if sig["pool"] < sig["cut"] else "H")
                          and r["action"] == ("X_RO_2_FO" if r["branch"] == "L" else "X_OO_8_FO"),
                          "R69 gate")
                    row["branch"] = r["branch"]
                else:
                    n = 12 if p.product(row) == ("MVTec","toothbrush") else 16
                    check(r["risk_n"] == r["search_n"] == n and r["branch"] == "single"
                          and r["action"] == "ag", "R03 simple baseline")
                row[arm] = float(r["score"])
        check(all(arm in r for r in rows), "missing sample")
    check(len(cuts) == 27, "missing products")
    return rows


def _history(st, state, tables):
    # Single-branch witnesses include the two unchanged controls for each product.
    controls = [r for r in tables["witnesses"] if r["gate"] == "single" and r["objective"] == "budget"]
    by_product = {p.product(r):r for r in controls}
    check(len(controls) == len(by_product) == 27, "missing product evidence")
    for _, tag, arm, alias in SOURCES:
        detail = st.get(st.path_for(tag,"out/details.json"))
        prefix = "ag" if arm == SIMPLE else "r69"
        keys = set(by_product)
        for product in detail["products"]:
            name = p.product(product)
            keys.remove(name)
            row = by_product[name]
            q, = [z for z in product["quality"] if z["arm"] == alias]
            check(float.fromhex(row[prefix+"_cut"]) == product["thresholds"][alias]["point"]
                  and row["cal_n"] == product["calibration"], "parent cut")
            for k,key,den in zip(METRICS, ("fp","tp","tiny"), ("normal","positive","tiny")):
                check(row[prefix+"_"+key] == q["numerator"][k] and row[den] == q["denominator"][k],
                      "parent counts")
        check(not keys, "missing score product")
        del detail
    historical = st.get(st.path_for("D120","out/summary.json"))
    check(all(historical["source"][tag] == state["receipts"][tag]
              for tag in state["receipts"] if tag != "D120"), "D120 lineage")
    def read(name):
        with st.path_for("D120","out/"+name+".csv").open() as f:
            return list(csv.DictReader(f))
    quality, pairs = read("quality"), read("pairs")
    for r in tables["compact"]:
        rows = [a for a in controls if a["dataset"] == r["dataset"]]
        for k,key,den,kinds in zip(METRICS, ("fp","tp","tiny"), ("normal","positive","tiny"),
                                   (("normal",),("tiny","other"),("tiny",))):
            for arm,prefix in ((GATE,"r69"),(SIMPLE,"ag")):
                q, = [z for z in quality if (z["dataset"],z["arm"],z["metric"]) == (r["dataset"],arm,k)]
                check((int(q["hit"]),int(q["den"])) == (r[prefix+"_"+key],r[den]), "D120 totals")
            b, = [z for z in pairs if (z["dataset"],z["candidate"],z["reference"],z["metric"])
                  == (r["dataset"],GATE,SIMPLE,k)]
            lone = [sum(a[size+"_only_"+side] for size in kinds for a in rows)
                    for side in ("r69","witness")]
            if k == "fpr":
                lone.reverse()
            check(lone == [int(b["rescued"]),int(b["lost"])] and int(b["n"]) == r[den],
                  "D120 same-image transitions")


def main(path):
    import study as st
    from tables import output
    path = Path(path)
    state = st.get(path)
    check(state["config"] == config(state["name"]), "design drift")
    result = evaluate(_inputs(st,state), stop=st.check_stop)
    _history(st,state,result)
    out = path.parent/"out"
    out.mkdir()
    for key, rows in result.items():
        output(out,key,rows)
    p.write(out/"summary.json", dict(split="A", seed=SEED, draws=DRAWS, parents=state["receipts"],
            samples=state["samples"], tables={k:len(rows) for k,rows in result.items()},
            checks=["R03","R69","S03","S66","D120"], objective="hindsight_only"))


def export(tag="D127"):
    from reference_tables import Export
    ex = Export(tag)
    meta = ex.source(tag,"summary.json")
    check(meta["split"] == "A" and meta["draws"] == DRAWS and meta["objective"] == "hindsight_only",
          "unexpected study")
    for key in TABLES:
        rows = ex.source(tag,key+".csv")
        check(len(rows) == meta["tables"][key], "table length")
        if key == "witnesses":
            rows = [r for r in rows if r["gate"] != "shuffle"]
        ex.add(key,rows)
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing", shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
