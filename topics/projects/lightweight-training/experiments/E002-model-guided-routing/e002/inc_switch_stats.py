"""J10: offline support swaps for frozen X alarms on Y or W discovery pairs.

Inputs in ROOT/summary: switch (actual S x R), geom-fuse, cascade.
Only the two diagonal support assignments are single-support pipelines.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from itertools import combinations, product
import json
from math import factorial
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_fuse as f, inc_geom_fuse as geom
from .config import digest
from .inc_account import table
from .inc_fuse import require
from .inc_fuse_stats import SUPPORTS, bootstrap
from .inc_guard_band import X_HASHES
from .inc_one_call import POOLS
from .runlog import now, write_json

CORE = "core12.pool"
ARMS = (CORE, "core12.avg64", "q16.pool", "full.full")
ROLES = {"V": "visible", "N": "normal"}
DRAWS, SEED = 4000, 42


def source(root, frozen, hashes):
    pairs, groups, manifest = f.cohort(root/"dataset/data", hashes)
    pool, n = POOLS[manifest]
    ids = sorted(pairs)
    require(len(ids) == n, "unexpected cohort size")
    for name, value in X_HASHES.items():
        require(digest(frozen/name) == value, f"unrecognized X {name}")
    old, prior = geom.restore(frozen, pairs, groups, product(SUPPORTS, (*ARMS, "g16")), hashes)
    require(Counter(p["product"] for p in old.values()) == {p["product"]:20 for p in pairs.values()},
            "X calibration cohort")

    def rows(name):
        folder = (root/"summary"/name).resolve()
        audit = json.loads(f.read(folder/"audit.json", hashes))
        require(audit["manifest"] == manifest, f"wrong {name} manifest")
        if name != "switch":
            require(folder == Path(audit["root"])/"summary"/name and
                    all(audit["inputs"][str(frozen/k)] == v for k,v in X_HASHES.items()),
                    f"{name} source or X mismatch")
        path = folder/"cases.csv"
        require(digest(path) == audit["sha"][path.name], f"bad {name} digest")
        hashes[str(path)] = audit["sha"][path.name]
        with path.open(newline="") as stream:
            yield from csv.DictReader(stream)
        require(digest(path) == hashes[str(path)], f"changed {name} input")

    def index(name):
        data = {}
        for r in rows(name):
            if name == "geom-fuse" and (r["policy"] != "frozen" or r["method"] != "m+g16"
                                        or r["arm"] not in ARMS):
                continue
            i = r["pair_id"]
            p = pairs[i]
            require(all(r[k] == p[k] for k in ("product","camera")), "wrong pair identity")
            if name == "switch":
                key = (i, r["role"], r["S"], r["R"])
                if "view" in r:
                    require(p[ROLES[r["role"]]]["view_id"] == r["view"], "wrong switch view")
            else:
                require(p["support"][r["support"]] == r["support_view"] and r["batch"] == p["batch"]
                        and p["code"] == r["code"], "wrong source metadata")
                if name == "cascade":
                    require(p[r["role"]]["view_id"] == r["view_id"], "wrong cascade view")
                key = (i, r["support"], r["arm"] if name == "geom-fuse" else r["role"])
            require(key not in data, f"duplicate {name} key {key}")
            data[key] = r
        return data

    switches, scores, actual = map(index, ("switch", "geom-fuse", "cascade"))
    require(set(switches) == set(product(ids, ROLES, SUPPORTS, SUPPORTS)) and
            set(scores) == set(product(ids, SUPPORTS, ARMS)) and
            set(actual) == set(product(ids, SUPPORTS, ROLES.values())), "incomplete input keys")
    return pool, manifest, pairs, old, prior, switches, scores, actual


def calibrate(products, old, prior, arm):
    """Two calibration packets per held product, each from exactly 340 X normals."""
    packets = {}
    for p in sorted(set(products)):
        donor = [i for i in sorted(old) if old[i]["product"] != p]
        require(len(donor) == 340, "wrong calibration count")
        packets[p] = []
        for s in SUPPORTS:
            x = np.array([[prior[s,k][i][1] for k in (arm, "g16")] for i in donor])
            _, cuts, mean, sd = geom.fit(x, x)
            packets[p].append([*mean, *sd, np.median(x[:,1]), cuts["t10"], cuts["t5"]])
    return np.array([packets[p] for p in products])


def crossed(ids, switches, role, diagonal):
    keys = list(product(SUPPORTS, repeat=2))
    m = np.array([[float(switches[i,role,s,r]["m"]) for s,r in keys] for i in ids])
    common = np.array([[int(switches[i,role,s,r]["overlap"]) for s,r in keys] for i in ids])
    require(np.isfinite(m).all() and np.array_equal(m[:,[0,3]], diagonal), "nonfinite or wrong diagonal m")
    require(np.all((common >= 0) & (common <= 12)) and np.all(common == common[:,[0]]),
            "invalid or inconsistent overlap")
    same = m[common[:,0] == 12]
    require(np.array_equal(same[:,:2], same[:,2:]), "unchanged selection changed margin")
    return m, common[:,0]


def combine(m, g, packets):
    """Arrays are [pair, M or (S,R), G, C]. Last index flips fastest."""
    mu_m, mu_g, sd_m, sd_g, median = packets.transpose(2,0,1)[:5]
    require(np.isfinite(m).all() and np.isfinite(g).all(), "nonfinite observation")
    mz = (m[:,:,None] - mu_m[:,None,:])/sd_m[:,None,:]
    gz = (g[:,:,None] - mu_g[:,None,:])/sd_g[:,None,:]
    return mz[:,:,None,:] + gz[:,None,:,:], g[:,:,None] >= median[:,None,:]


def endpoint_check(ids, role, arm, scores, actual, z, call, packets):
    side = role.lower()
    for j,s in enumerate(SUPPORTS):
        for k,i in enumerate(ids):
            row = scores[i,s,arm]
            end = 0 if j == 0 else -1
            score = z[k,end,j,j]
            require(score == float(row[side]), "frozen score mismatch")
            for t, target in enumerate(f.TARGETS):
                gate = packets[k,j,5+t]
                full = int(score > gate)
                require(gate == float(row[f"t{target}"]) and
                        full == int(row[("hit" if role=="V" else "fp")+str(target)]), "F7 decision mismatch")
                if arm == CORE:
                    a = actual[i,s,ROLES[role]]
                    active = int(call[k,j,j])
                    require(active == int(a["binary_call"]) == 1-int(a["early"]) and
                            full == int(a[f"full{target}"]) and full*(1-active) == int(a[f"lost{target}"])
                            and full*active == int(a[f"original_t{target}"]), "actual cascade mismatch")


def edges(events, factors):
    """Uniform contexts for flips, all permutation orders for signed endpoint attribution.

    Integer Shapley numerators make closure exact for *every* row, including unchanged
    endpoints. No conditioning on an observed disagreement for the primary estimand.
    """
    n, width = events.shape
    d = len(factors)
    require(width == 2**d and np.isin(events, (0,1)).all(), "invalid alarm cube")
    y = events.astype(np.int64)
    terms = {}
    total = np.zeros(n, dtype=np.int64)
    denom = factorial(d)
    for j, factor in enumerate(factors):
        bit = 1 << (d-1-j)
        start = np.array([k for k in range(width) if not k & bit])
        change = y[:, start+bit] - y[:, start]
        weights = np.array([factorial(k.bit_count())*factorial(d-1-k.bit_count()) for k in start])
        numer = change @ weights
        total += numer
        terms[factor] = (change, numer/denom)
    require(np.array_equal(total, denom*(y[:,-1]-y[:,0])), "endpoint attribution failed")
    return terms


def interval(values, groups, draws):
    """Product bootstrap, keeping all paired event differences and X folds fixed."""
    count = np.bincount(groups, minlength=draws.shape[1])
    summed = np.bincount(groups, weights=values, minlength=len(count))
    if np.count_nonzero(count) < 2:
        return dict(lo=None, hi=None, draws=0)
    divisor = draws @ count
    valid = divisor > 0
    samples = (draws[valid] @ summed)/divisor[valid]
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(lo=lo, hi=hi, draws=len(samples))


def effects(context, events, factors, groups, draws, strata, out):
    require(factors.endswith("C") and events.dtype == bool, "expected binary cube, C last")
    for c, y, names in (("both", events, factors), ("R1", events[:,::2], factors[:-1]),
                        ("R2", events[:,1::2], factors[:-1])):
        terms = edges(y, names)
        if c == "both":
            full = terms
        for subset, mask in strata.items():
            if c != "both" and subset not in ("all", "no_toy"):
                continue
            base = dict(**context, C=c, subset=subset, n=int(mask.sum()))
            rates = {}
            terminal = y[mask,0] != y[mask,-1]
            for name,(delta, phi) in terms.items():
                change = delta[mask]
                value = rates[name] = np.abs(change).mean(1)
                out.append(dict(**base, factor=name, reference="", estimate=value.mean(),
                                **interval(value, groups[mask], draws), edges=change.size,
                                up=int((change > 0).sum()), down=int((change < 0).sum()),
                                net=change.mean(), path_sum=phi[mask].sum(),
                                path_up=phi[mask & ~y[:,0] & y[:,-1]].sum(),
                                path_down=phi[mask & y[:,0] & ~y[:,-1]].sum(),
                                same_abs_path=np.abs(phi[mask][~terminal]).sum()))
            for a,b in combinations(names, 2):
                diff = rates[a] - rates[b]
                out.append(dict(**base, factor=a, reference=b, estimate=diff.mean(),
                                **interval(diff, groups[mask], draws)))
    return full


def strata_for(products, codes, role):
    result = {"all": np.ones(len(products), dtype=bool), "no_toy": products!="toy", "toy": products=="toy"}
    if role == "V":
        result.update(QS=codes=="QS", non_QS=codes!="QS", toy_QS=(codes=="QS") & result["toy"])
    return result


def marginal_counts(endpoints):
    """Intersection range and independent reassignment expectation at fixed margins."""
    a,b = endpoints.sum(0).astype(int)
    n = len(endpoints)
    return np.array([n,a,b,np.all(endpoints, axis=1).sum(),a*b/n,max(0,a+b-n),min(a,b)])


def cameras(context, endpoints, products, cameras, codes, overlap, out):
    """Sum the fixed-margin expectations *after* conditioning on product and camera."""
    for role, events in endpoints.items():
        for subset, mask in strata_for(products, codes, role).items():
            blocks = defaultdict(list)
            for i in np.flatnonzero(mask):
                blocks[products[i],cameras[i]].append(i)
            agg = defaultdict(list)
            for (p,c), idx in blocks.items():
                x = marginal_counts(events[idx])
                # Only V and N on the same complete product-camera population are comparable.
                shift = int(x[2]-x[1])
                opposite = endpoints["V" if role=="N" else "N"][idx].astype(int)
                pair = shift*int((opposite[:,1]-opposite[:,0]).sum())
                row = np.r_[x, int(pair>0), int(pair<0), overlap[role][idx].sum()]
                agg["*","*"].append(row)
                if subset in ("all","QS"):
                    agg[p,c].append(row)
                    agg[p,"*"].append(row)
            for (p,c), rows in agg.items():
                n,a,b,both,ex,low,high,same,opposed,total = np.sum(rows, axis=0)
                paired = subset in ("all","toy","no_toy")
                out.append(dict(**context, role=role, subset=subset, product=p, camera=c,
                                blocks=len(rows), n=int(n), R1=int(a), R2=int(b), both=int(both),
                                either=int(a+b-both), up=int(b-both), down=int(a-both),
                                expected_both=ex, min_both=int(low), max_both=int(high),
                                excess_both=both-ex, expected_flips=a+b-2*ex,
                                same_shift=int(same) if paired else None,
                                opposite_shift=int(opposed) if paired else None,
                                mean_overlap=total/n if context["arm"] == CORE else None))


def contrasts(matrix):
    """Order is m11, m12, m21, m22. Interaction is raw difference in differences."""
    a,b,c,d = matrix.T
    return dict(S=((c-a)+(d-b))/2, R=((b-a)+(d-c))/2, SR=(d-c)-(b-a), diagonal=d-a)


def margins(m, products, codes, groups, draws, out):
    for response,x in (("V",m["V"]), ("N",m["N"]), ("D",m["V"]-m["N"]), ("C",(m["V"]+m["N"])/2)):
        for subset,mask in strata_for(products, codes, response).items():
            z = x[mask]
            for name,diff in contrasts(z).items():
                out.append(dict(response=response, subset=subset, term=name, n=len(z),
                                **dict(zip(("m11","m12","m21","m22"), z.mean(0))),
                                estimate=diff.mean(), **interval(diff, groups[mask], draws),
                                mean_abs=np.abs(diff).mean(), up=int((diff>0).sum()), down=int((diff<0).sum())))


def summarize(pairs, old, prior, switches, scores, actual):
    ids = sorted(pairs)
    products, cams, codes = [np.array([pairs[i][k] for i in ids]) for k in ("product","camera","code")]
    names, groups = np.unique(products, return_inverse=True)
    draws = bootstrap(len(names), DRAWS, SEED)[1:]
    outputs = {key:[] for key in ("cases","effects","margins","camera")}
    overlap, cross = {}, {}

    for arm in ARMS:
        packets = calibrate(products, old, prior, arm)
        ends = defaultdict(dict)
        for role in ROLES:
            def feature(key, field):
                return np.array([[float(scores[i,s,key][field+"_"+role.lower()]) for s in SUPPORTS] for i in ids])

            g = feature(CORE, "g16")
            require(np.array_equal(g, feature(arm, "g16")), "g16 differs across arms")
            m = feature(arm, "margin")
            strata = strata_for(products, codes, role)
            if arm == CORE:
                cross[role], overlap[role] = crossed(ids, switches, role, m)
                m = cross[role]
            z, call = combine(m, g, packets)
            endpoint_check(ids, role, arm, scores, actual, z, call, packets)
            for t, target in enumerate(f.TARGETS):
                full = z > packets[:,None,None,:,5+t]
                for policy in (("always","T5") if arm == CORE else ("always",)):
                    cube = full if policy=="always" else full & call[:,None,:,:]
                    ends[target,policy][role] = cube.reshape(len(ids),-1)[:,[0,-1]]
                    for factors in (("MGC","SRGC") if arm == CORE else ("MGC",)):
                        part = cube[:,[0,-1]] if factors=="MGC" else cube
                        y = part.reshape(len(ids),-1)
                        ctx = dict(arm=arm, policy=policy, factors=factors, target=target, role=role)
                        terms = effects(ctx, y, factors, groups, draws, strata, outputs["effects"])
                        for k,i in enumerate(ids):
                            outputs["cases"].append(dict(
                                **ctx, pair_id=i, product=products[k], camera=cams[k],
                                code=codes[k] if role=="V" else "", overlap=overlap[role][k] if arm==CORE else None,
                                R1=int(y[k,0]), R2=int(y[k,-1]), states="b"+"".join("01"[int(b)] for b in y[k]),
                                **{"path_"+key:phi[k] for key,(_,phi) in terms.items()}))
        for (target,policy), endpoints in ends.items():
            cameras(dict(arm=arm, policy=policy, target=target), endpoints, products, cams, codes,
                    overlap, outputs["camera"])
    margins(cross, products, codes, groups, draws, outputs["margins"])
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","frozen","out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    root, frozen, out = (p.resolve() for p in (args.root,args.frozen,args.out))
    require(not out.exists(), "use an unused output directory")
    hashes = {}
    pool, manifest, pairs, *data = source(root, frozen, hashes)
    synthetic = json.loads((root/"summary/switch/audit.json").read_text()).get("simulated", False)
    outputs = summarize(pairs, *data)
    out.mkdir(parents=True, exist_ok=False)
    for name,rows in outputs.items():
        table(out/(name+".csv"), rows)
    write_json(out/"audit.json", dict(
        schema="e002-J10-v1", root=str(root), frozen=str(frozen), pool=pool, manifest=manifest,
        pairs=len(pairs), simulated=synthetic, inputs=hashes, sha={p.name:digest(p) for p in sorted(out.glob("*.csv"))},
        rows={k:len(v) for k,v in outputs.items()}, utc=now(), numpy=np.__version__,
        source_sha=digest(Path(__file__)), cwd=str(Path.cwd()),
        command=shlex.join([sys.executable,"-B","-m","e002.inc_switch_stats",*sys.argv[1:]]),
        checked=dict(cascade_views=len(pairs)*4, frozen_views=len(pairs)*4*len(ARMS),
                     targets=list(f.TARGETS), exact_integer_path_closure=True),
        scope="Training discovery only. Mixed supports diagnose sensitivity, not deployment accuracy.",
        definitions=[
            "States in binary counting order of factors, R1=0 and R2=1. S selection, R read support, "
            "M bundled margin, G g16.4, C X normal calibration including median. G also controls T5 exit.",
            "Effects are mean alarm flips across equally weighted contexts, or factor minus reference "
            "if specified. Up and down are counts of directed edges, not counts of items. N up adds FP.",
            "Paths average all switching orders. path_up/down sum contributions within each endpoint "
            "direction. same_abs_path sums absolute contributions on unchanged endpoints. Fixed C removes C.",
            "CI: 4000 product resamples, seed 42, fixed X. Reweight actual subset sizes, omit empty draws "
            "and do not give intervals for one product. Rates and differences in fractions.",
            "Camera expectation and bounds sum across product-camera blocks. Same/opposite counts compare "
            "the signs of changes in V and N alarm totals per block. No label applied to N from its pair.",
            "Margins: raw native m before exit. D=V-N, C=(V+N)/2. SR=m22-m21-m12+m11. "
            "Overlap counts shared query cells out of 12. Only the 28-row arm has crossed inputs."]))
    print(pool, len(pairs), {k:len(v) for k,v in outputs.items()})


if __name__ == "__main__":
    main()
