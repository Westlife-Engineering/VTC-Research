"""D99. Hindsight action-set limits at the original D95 independent binary cutoffs."""
from __future__ import annotations

from collections import defaultdict
import csv
from fractions import Fraction
from itertools import combinations
import math
import os
from pathlib import Path
import sys

import numpy as np
from paired import check, write


DS = ("VisA", "MVTec")
P, M, AP = "P61-160510", "merger-only", "AP192"
CHEAP = ("uniform", "A192", "mean", "ag", "fg")
TIMED = CHEAP + (M, AP)
EXTRA = ("X_RO_2_FO", "X_OO_8_FO", "A5_side_3", "X_RO_2_LR", "X_OO_8_FR", "j12_joint")
ARMS = TIMED + EXTRA
FAMILIES = {
    "cheap5": CHEAP, "timed6": TIMED[:-1], "timed7": TIMED,
    "static": CHEAP[:3] + (AP,), "single": CHEAP + EXTRA,
    "single_M": CHEAP + (M,) + EXTRA, "all13": ARMS,
}
HEAD = tuple(f"{d}_{m}" for d in DS for m in ("fp", "tp", "tiny"))
FILES = ["summary.json", "compact.csv", "subsets.csv", "arms.csv"]


def config():
    return dict(name="D99", kind="analysis", program="minimal_pool.py",
                decision="records/R99.md", parents=["D95","STA01"], pred=[],
                samples=["A","calibration","latency_A"], outputs=FILES,
                families={k:list(v) for k,v in FAMILIES.items()}, guards=["P61","both"],
                code=["paired.py","action_matrix.py","test_minimal_pool.py"],
                reserve_bytes=50_000_000)


def pack(x):
    """One bit per query, identical position for every action and denominator."""
    return int.from_bytes(np.packbits(x, bitorder="little").tobytes(), "little")


def encode(correct, labels, tiny, dataset):
    y, t, d = np.asarray(labels), np.asarray(tiny), np.asarray(dataset)
    check(y.ndim == 1 and y.shape == t.shape == d.shape and y.dtype == t.dtype == np.bool_
          and not (t & ~y).any() and set(d) == set(DS), "invalid query metadata")
    masks = tuple(pack((d == db) & mask) for db in DS for mask in (~y, y, t))
    den = tuple(m.bit_count() for m in masks)
    check(min(den) > 0, "six nonempty denominators required")
    bits = {}
    for name, v in correct.items():
        check(v.dtype == np.bool_ and v.shape == y.shape, "invalid correctness vector")
        bits[name] = pack(v)
    return bits, masks, den


def counts(bits, masks):
    # Internally all coordinates point up: correct normals, positives and tiny.
    return tuple((bits & m).bit_count() for m in masks)


def display(v, den):
    return tuple((den[j]-n if j%3 == 0 else n) for j,n in enumerate(v))


def floors(fixed, den):
    return tuple(max(0,x - n//(100 if i%3 == 0 else 50))
                 for i,(x,n) in enumerate(zip(fixed,den,strict=True)))


def margin(v, floor):
    return tuple(x-y for x,y in zip(v,floor,strict=True))


def priority(v, floor, den):
    # Tie-break only, after preserving all minimum cardinality sets.
    ratios = [Fraction(x,n) for x,n in zip(margin(v,floor),den,strict=True)]
    return min(ratios), sum(ratios)


def enumerate_pools(bits, masks, arms):
    """A set can rescue a row iff the union of correct calls covers it."""
    check(arms and len(arms) == len(set(arms)), "empty or repeated arm")
    hits = {}
    for k in range(1,len(arms)+1):
        for pool in combinations(arms,k):
            union = 0
            for a in pool:
                union |= bits[a]
            hits[pool] = counts(union,masks)
    return hits


def minimum(hits, family, floor):
    """All smallest sets, never independent choices by dataset or endpoint."""
    for k in range(1,len(family)+1):
        legal = [s for s in combinations(family,k) if min(margin(hits[s],floor)) >= 0]
        if legal:
            return legal
    return []


def tolerance(best, anchor, forced, floor):
    """Tight *marginal* error bounds under arbitrary hindsight assignment.

    A reference error is rescuable if some arm is right. A reference success
    is at risk if some arm is wrong. A tiny error also consumes one TP slot.
    """
    gain = margin(best,anchor)
    loss = margin(anchor,forced)
    slack = margin(best,floor)
    check(len(slack)==6 and min(gain+loss) >= 0, "inconsistent action bounds")
    ok = min(slack) >= 0
    result = dict(feasible=int(ok), shortfall="|".join(
        f"{key}:{-v}" for key,v in zip(HEAD,slack) if v < 0))
    for key,g,l,q in zip(HEAD,gain,loss,slack,strict=True):
        result.update({key+"_gain":g, key+"_risk":l, key+"_slack":q})
    g_all = l_all = need = protect = errors = 0
    for db,i in zip(DS,(0,3),strict=True):
        gn, gp, gt = gain[i:i+3]
        ln, lp, lt = loss[i:i+3]
        sn, sp, st = slack[i:i+3]
        check(gt <= gp and lt <= lp, "tiny nesting")
        g_all += gn+gp
        l_all += ln+lp
        # Maximum wrong choices on discordant normal and positive rows.
        dn, dp, dt = gn+ln, gp+lp, gt+lt
        if ok:
            errors += min(sn,dn) + min(sp, dp-dt+min(st,dt))
            need += max(0,gn-sn) + max(0,gp-sp,gt-st)
            protect += max(0,ln-sn) + max(0,lp-sp,lt-st)
        result[db+"_need_normal"] = max(0,gn-sn) if ok else None
        result[db+"_need_positive"] = max(0,gp-sp,gt-st) if ok else None
        result[db+"_need_tiny"] = max(0,gt-min(st,sp)) if ok else None
    result.update(can_rescue=g_all, at_risk=l_all, discordant=g_all+l_all,
                  min_rescues=need if ok else None, min_protected=protect if ok else None,
                  max_errors=errors if ok else None,
                  min_rescue_fraction=need/g_all if ok and g_all else None,
                  min_correct_fraction=1-errors/(g_all+l_all) if ok and g_all+l_all else None)
    return result


def describe(pool, hits, bits, masks, den, floor):
    anchor = max(pool, key=lambda a:priority(hits[a,],floor,den))
    common = bits[anchor]
    for a in pool:
        common &= bits[a]
    best = hits[pool]
    budget = tolerance(best,hits[anchor,],counts(common,masks),floor)
    actual = dict(zip(HEAD,display(best,den),strict=True))
    return dict(pool="|".join(pool), k=len(pool), anchor=anchor, **actual, **budget)


def summarize(bits, masks, den, stop=lambda:None):
    hits = enumerate_pools(bits,masks,ARMS)
    base, other = (floors(counts(bits[a],masks),den) for a in (P,M))
    limits = {"P61":base, "both":tuple(map(max,base,other))}
    compact, detail = [], []
    for guard,floor in limits.items():
        minimum_in, whole_in = defaultdict(list), defaultdict(list)
        for family, members in FAMILIES.items():
            stop()
            legal = minimum(hits,members,floor)
            for pool in legal:
                minimum_in[pool].append(family)
            whole_in[members].append(family)
            # No feasible subset implies the full family also fails.
            check(bool(legal) == (min(margin(hits[members],floor)) >= 0), "monotonicity")
            rep = max(legal,key=lambda s:priority(hits[s],floor,den)) if legal else members
            required = [a for a in members if legal and all(a in s for s in legal)]
            info = describe(rep,hits,bits,masks,den,floor)
            compact.append(dict(guard=guard, family=family, tested=(1<<len(members))-1,
                                min_k=len(rep) if legal else None, n_min=len(legal),
                                essential="|".join(required), example="minimum" if legal else "full_failed",
                                **{f"full_{k}":v for k,v in zip(HEAD,display(hits[members],den),strict=True)},
                                **{k:v for k,v in info.items() if not k.endswith(("_gain","_risk","_slack"))
                                   or k=="at_risk"}))
        for pool in hits:
            pair = len(pool)==2 and set(pool)<=set(TIMED)
            if pair or pool in minimum_in or pool in whole_in:
                detail.append(dict(guard=guard, minimum_in="|".join(minimum_in[pool]),
                                   whole_in="|".join(whole_in[pool]), timed_pair=int(pair),
                                   **describe(pool,hits,bits,masks,den,floor)))
    return compact, detail, limits


def crosscheck(source, pools, bits, masks, den):
    """Verify every fixed action in every original pool and each decision oracle."""
    expected = {}
    for name, arms in pools.items():
        union = 0
        for a in arms:
            union |= bits[a]
        for d,j in zip(DS,(0,3),strict=True):
            for a in [*arms,""]:
                v = counts(bits[a] if a else union,masks)
                expected[d,name,a] = display(v,den)[j:j+3] + den[j:j+3]
    count = len(expected)
    for r in source:
        if r["kind"] not in ("fixed","decision"):
            continue
        a = r["fixed_id"]
        check(bool(a) == (r["kind"]=="fixed"), "D95 action ID")
        key = (r["dataset"],r["pool"],a)
        value = tuple(int(r[k]) for k in ("fp","tp","tiny_tp","normal","anomaly","tiny"))
        check(expected.pop(key,None)==value, "D95 decision or fixed mismatch")
    check(not expected, "D95 missing fixed or decision rows")
    return count


def arms_table(summary, bits, masks, den):
    check(summary["split"]=="A", "timing split")
    rows = [r for r in summary["timing"] if r["dataset"]=="mixed"]
    timed = {r["arm"]:r for r in rows}
    check(len(rows)==len(timed) and set(timed)==set(summary["design"]["timed_arms"])
          and set(ARMS).intersection(timed)==set(TIMED) and P in timed, "STA01 arms")
    quality = {(r["dataset"],r["arm"]):r for r in summary["quality"]}
    report = []
    for arm in (*ARMS,P):
        v = display(counts(bits[arm],masks),den)
        t = timed.get(arm)
        if t:
            check(t["observations"]==400 and t["images"]==200 and
                  all(math.isfinite(t[k]["point"]) and t[k]["point"]>0 for k in ("p50","p95")),
                  "STA01 timing scope")
            for d,j in zip(DS,(0,3),strict=True):
                q = quality[d,arm]
                for k,metric in enumerate(("fpr","recall","tiny_recall")):
                    check(q["numerator"][metric]==v[j+k] and q["denominator"][metric]==den[j+k],
                          "STA01 quality mismatch")
        report.append(dict(arm=arm, candidate=int(arm!=P), timed_TA01=int(t is not None),
                           p50_ms=t["p50"]["point"] if t else None,
                           p95_ms=t["p95"]["point"] if t else None,
                           **dict(zip(HEAD,v,strict=True))))
    return report


def save(path, records):
    with path.open("x", newline="") as f:
        wr = csv.DictWriter(f,list(records[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(records)


def main(path):
    import action_matrix as am
    import study as st
    state = st.get(path)
    check(__debug__ and state["config"]==config() and os.environ.get("CUDA_VISIBLE_DEVICES")=="",
          "CPU study contract")
    check(state["samples"]=={k:st.sha(st.manifest(k)) for k in config()["samples"]}, "manifest drift")
    parents = {}
    for i,tag in enumerate(config()["parents"]):
        root, prev, status, _ = st.info(tag)
        check(root.name==state["parents"][i] and status["receipt"]==state["receipts"][tag]
              and prev["samples"]=={k:state["samples"][k] for k in prev["config"]["samples"]}
              and prev["code"]["paired.py"]==state["code"]["paired.py"], "parent drift")
        parents[tag] = prev
    check(parents["D95"]["code"]["action_matrix.py"]==state["code"]["action_matrix.py"]
          and parents["STA01"]["config"]["timing"]==["TA01"]
          and parents["D95"]["receipts"]["R01"]==parents["STA01"]["receipts"]["R01"],
          "parent lineage")
    paths = {"matrix":st.path_for("D95","out/matrix.npz"),
             "fronts":st.path_for("D95","out/fronts.csv"),
             "timing":st.path_for("STA01","out/summary.json")}
    rows,data = am.reload()
    check(tuple(am.DS)==DS and tuple(am.SINGLE)==FAMILIES["single"]
          and tuple(am.POOLS["static"])==FAMILIES["static"], "D95 arm order")
    scores = data["scores"]
    correct = np.zeros(scores.shape,bool)
    covered = np.zeros(len(rows),bool)
    for d,b,ai,ci in am.grouped(rows):
        check(not covered[ai].any(), "duplicate query")
        covered[ai] = True
        y = np.array([rows[i]["label"] for i in ai],bool)
        correct[ai] = (scores[ai]>am.cut(scores[ci])) == y[:,None]
    check(np.array_equal(covered,[r["role"]=="A" for r in rows]), "A coverage")
    query = [r for r in rows if r["role"]=="A"]
    bits,masks,den = encode({a:correct[covered,j] for a,j in am.INDEX.items()},
                            np.array([r["label"] for r in query],bool),
                            np.array([r["tiny"] for r in query],bool),
                            np.array([r["dataset"] for r in query]))
    check(den==sum((am.COUNTS[d] for d in DS),()), "D95 denominators")
    with paths["fronts"].open(newline="") as f:
        verified = crosscheck(csv.DictReader(f),am.POOLS,bits,masks,den)
    arms = arms_table(st.get(paths["timing"]),bits,masks,den)
    compact,detail,limits = summarize(bits,masks,den,st.check_stop)
    out = path.parent/"out"
    out.mkdir()
    for name,table in (("arms",arms),("compact",compact),("subsets",detail)):
        save(out/(name+".csv"),table)
    write(out/"summary.json",dict(split="A",diagnostic_only=True,unique_subsets=(1<<len(ARMS))-1,
          denominators=dict(zip(HEAD,den)), limits={k:dict(zip(HEAD,display(v,den))) for k,v in limits.items()},
          same_limits=limits["P61"]==limits["both"], d95_checks=verified, compact=compact,
          parents=state["parents"],receipts=state["receipts"],samples=state["samples"],
          inputs={k:st.sha(v) for k,v in paths.items()}, outputs={f.name:st.sha(f) for f in sorted(out.iterdir())}))
    check({f.name for f in out.iterdir()}==set(FILES),"output contract")
    print("D95 cross-checks",verified,"compact",len(compact),"detail",len(detail))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
