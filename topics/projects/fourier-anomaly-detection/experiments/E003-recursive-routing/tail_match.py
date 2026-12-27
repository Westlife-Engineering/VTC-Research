"""C11. Match a branch's calibration alarm count without observing development labels."""
from __future__ import annotations

import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np

import gate_cross as cross
import match_gate as m
import paired as p
from paired import check


GATE, LF, UB = "b6_p_bin", "X_RO_2_FO", "X_OO_8_FO"
SPECS = [dict(gate=GATE, low=LF, high=UB, ref=LF, branch_high=["H"])]
REPLACE = {LF: "H", UB: "L"}
CELLS = (*cross.CELLS, "tail_lo", "tail_hi", "bound_lo", "bound_hi")
S06 = "results/S06/pairs.csv"
OUTPUTS = ("summary.json", "details.json", "cases.jsonl", "audit.json")


def tail_cuts(real, alternative, weights, gate_cut):
    """Columns are calibration images restricted to the branch to replace.

    lo/hi refer to strict alarm counts, so the associated thresholds are reversed.
    Every positive rank uses the first score reaching that weighted ascending rank.
    """
    w = weights
    check(w.shape == (len(gate_cut), len(real)) and real.shape == alternative.shape
          and np.issubdtype(w.dtype, np.integer) and np.all(w >= 0)
          and all(np.isfinite(v).all() for v in (real, alternative, gate_cut)), "invalid calibration")
    n = w.sum(1, dtype=np.int32)
    target = (w * (real > gate_cut[:, None])).sum(1, dtype=np.int32)
    missing = n == 0
    if not len(real):
        return dict(n=n, m=target, lo=n, hi=n, cut_lo=gate_cut.copy(), cut_hi=gate_cut.copy())

    order = np.argsort(alternative, kind="stable")
    scores = alternative[order]
    # Collapse the entire tie block. Columns with zero multiplicity in a draw
    # cannot contribute their score as an empirical order statistic.
    end = np.r_[scores[1:] != scores[:-1], True]
    cumulative = w[:, order].cumsum(1, dtype=np.int32)[:, end]
    distinct = scores[end]
    idx = np.arange(len(n))
    rank = n - target
    first = (cumulative >= rank[:, None]).argmax(1)
    reached = cumulative[idx, first]
    previous = np.where(first > 0, cumulative[idx, first-1], 0)
    lo = np.where(rank == 0, n, n - reached)
    hi = np.where(lo == target, target, n - previous)

    def cutoff(count):
        k = n - count
        j = (cumulative >= k[:, None]).argmax(1)
        return np.where(missing, gate_cut, np.where(k == 0, -np.inf, distinct[j]))

    low, high = cutoff(lo), cutoff(hi)
    check(np.all((lo <= target) & (target <= hi) & (low >= high)), "invalid tail bracket")
    for cut, count in ((low, lo), (high, hi)):
        check(np.array_equal((w * (alternative > cut[:, None])).sum(1), count),
              "strict exceedance mismatch")
    return dict(n=n, m=target, lo=lo, hi=hi, cut_lo=low, cut_hi=high)


def marker(x):
    return "-inf" if np.isneginf(x) else float(x)


def threshold_record(ds, prod, ref, cal, replace, cuts, tail):
    point = {k: marker(v[0]) if k.startswith("cut_") else int(v[0]) for k,v in tail.items()}
    missing, tie = tail["n"] == 0, tail["lo"] != tail["hi"]
    return dict(dataset=ds, product=prod, reference=ref, replace=REPLACE[ref],
                calibration=len(cal), calibration_groups=len({r["group_id"] for r in cal}),
                branch_groups=len({r["group_id"] for r, take in zip(cal, replace) if take}),
                gate_cut=p.interval(cuts[GATE]), ref_cut=p.interval(cuts[ref]), point=point,
                missing=bool(missing[0]), missing_draws=int(missing[1:].sum()),
                tie_gap=bool(tie[0]), tie_gap_draws=int(tie[1:].sum()),
                counts={k:p.interval(tail[k]) for k in ("n","m","lo","hi")},
                full_tail_draws={k:int(np.isneginf(tail["cut_"+k][1:]).sum()) for k in ("lo","hi")})


def evaluate(rows, data, ref, scores, cuts, replace, tail, w, masks):
    """Keep real scores and the real gate threshold on the untouched branch."""
    real, alt = scores[GATE], scores[ref]
    tg, tr = cuts[GATE][:,None], cuts[ref][:,None]
    check(np.array_equal(real[~replace], alt[~replace]), "unchanged branch score mismatch")
    calls = dict(rr=alt > tr, gr=real > tr, rg=alt > tg, gg=real > tg)
    missing = (tail["n"][:,None] == 0) & replace
    for side in ("lo", "hi"):
        x = np.where(replace, alt > tail["cut_"+side][:,None], calls["gg"])
        check(np.array_equal(x[missing], calls["rg"][missing]), "missing branch fallback drift")
        calls["tail_"+side] = x
        calls["bound_"+side] = np.where(missing, side == "hi", x)
    for a,b in zip(("bound_lo","tail_lo","tail_hi"), ("tail_lo","tail_hi","bound_hi")):
        check(not np.any(calls[a] & ~calls[b]), "nonmonotone sensitivity bounds")

    def count(mask):
        return (w * mask) @ masks

    totals = {k:count(x) for k,x in calls.items()}
    totals.update(n=w @ masks, missing=count(missing), replaced=count(replace),
                  tie_gap=count((tail["lo"][:,None] != tail["hi"][:,None]) & replace))
    # Store both directions of alarm changes against the same reference, including
    # the actual overlap on identical images. FPR rescue reverses the orientation.
    rr, gg = calls["rr"], calls["gg"]
    for name in ("gg", "tail_lo", "tail_hi"):
        candidate = calls[name]
        totals[name+"_up"] = count(~rr & candidate)
        totals[name+"_down"] = count(rr & ~candidate)
        if name != "gg":
            totals[name+"_joint_up"] = count(~rr & candidate & gg)
            totals[name+"_joint_down"] = count(rr & ~candidate & ~gg)

    events = []
    for i,row in enumerate(rows):
        bits = [bool(calls[k][0,i]) for k in CELLS]
        item = cross.case(row, GATE, ref, data, cuts, bits[:4])
        item.update(bitmap="".join(str(int(b)) for b in bits), replaced=bool(replace[i]),
                    unsupported=bool(missing[0,i]), cut_lo=marker(tail["cut_lo"][0]),
                    cut_hi=marker(tail["cut_hi"][0]))
        for key in ("n","m","lo","hi"):
            item[key] = int(tail[key][0])
        for side,bit in (("lo",bits[4]),("hi",bits[5])):
            expected = (item["ref_score"] > tail["cut_"+side][0]) if replace[i] else bits[3]
            check(bit == expected, "wrong tail call")
        events.append(item)
    return totals, events


def summarize(ds, prod, ref, totals, events):
    rows = []
    for j, ep in enumerate(m.ENDPOINTS):
        positive = ep != "fpr"
        sizes = (("tiny",), ("tiny","other"), ("normal",))[j]
        group = [x for x in events if x["size"] in sizes]
        values = {k:v[:,j] for k,v in totals.items()}
        den = values["n"]
        check(len(group) == den[0], "wrong denominator")
        rates = {k:100*p.divide(values[k], den) for k in CELLS}
        alarms = {k:int(values[k][0]) for k in CELLS}
        for i,k in enumerate(CELLS):
            check(sum(x["bitmap"][i] == "1" for x in group) == alarms[k], "alarm count drift")
        effects = cross.effects(np.column_stack([rates[k] for k in cross.CELLS]))
        deltas = {}
        moves = {}
        overlap = {}
        for name in ("gg", "tail_lo", "tail_hi", "bound_lo", "bound_hi"):
            deltas[name+"_minus_rr"] = p.interval(rates[name] - rates["rr"])
            if name != "gg":
                deltas["gg_minus_"+name] = p.interval(rates["gg"] - rates[name])
            if name.startswith("bound"):
                continue
            i = CELLS.index(name)
            actual = cross.transitions(group, positive, 0, i)
            if name != "gg":
                # Both the reconstructed policy and rr always use the fixed arm's input.
                for key in ("rescued","lost"):
                    actual[key+"_same_set"] = actual[key]
                moves[name+"_to_gg"] = cross.transitions(group, positive, i, 3)
                overlap[name] = {}
            for key, direction in (("rescued","up" if positive else "down"),
                                   ("lost","down" if positive else "up")):
                change = values[name+"_"+direction]
                check(actual[key] == change[0], "transition count mismatch")
                actual[key+"_draws"] = p.interval(change)
                if name != "gg":
                    joint = values[name+"_joint_"+direction]
                    real = values["gg_"+direction]
                    check(np.all((joint <= real) & (joint <= change)), "overlap mismatch")
                    overlap[name][key] = dict(both=p.interval(joint), gate_only=p.interval(real-joint),
                                               replacement_only=p.interval(change-joint))
                    # Tail -> gate consists of gate-only rescues and undone tail-only
                    # losses (or vice versa), since the reference decision is binary.
                    other = "down" if direction == "up" else "up"
                    direct = real - joint + values[name+"_"+other] - values[name+"_joint_"+other]
                    edge = moves[name+"_to_gg"]
                    check(direct[0] == edge[key], "direct transition mismatch")
                    edge[key+"_draws"] = p.interval(direct)
            moves["rr_to_"+name] = actual
        full = moves["rr_to_gg"]
        rows.append(dict(dataset=ds, product=prod, gate=GATE, reference=ref, replace=REPLACE[ref],
                         endpoint=ep, images=len(group), groups=len({x["group_id"] for x in group}),
                         alarms=alarms, cells={k:p.interval(v) for k,v in rates.items()},
                         effects=effects, deltas=deltas, transitions=moves, overlap=overlap,
                         support={k:p.interval(values[k]) for k in ("replaced","missing","tie_gap")},
                         **full))
    return rows


def analyze(ids, data, case_file, stop=lambda:None):
    rng, cal_rng = map(np.random.default_rng, np.random.SeedSequence(p.SEED).spawn(2))
    grouped = p.bucket(sorted(ids.values(), key=lambda r:r["id"]), lambda r:(*p.product(r),r["role"]))
    products = sorted({k[:2] for k in grouped if k[2]=="A"})
    check(set(products) == {k[:2] for k in grouped if k[2]=="calibration"}, "product mismatch")
    summary = dict(split="A", diagnostic=True, seed=p.SEED, resamples=p.REPS, comparisons=SPECS,
                   bitmap=list(CELLS), rows=[])
    details = dict(rows=[], thresholds=[])
    aggregate, events = {}, defaultdict(list)
    for ds, prod in products:
        stop()
        rows, cal = grouped[ds,prod,"A"], grouped[ds,prod,"calibration"]
        w = p.weights(rows,rng)[0][:p.BASE].astype(float)
        wc = p.weights(cal,cal_rng)[0][:p.BASE].copy()
        masks = m.indicators(rows)

        def vectors(part):
            scores = {a:np.array([data[a][r["id"]].value.score for r in part], float)
                      for a in (GATE, LF, UB)}
            branches = np.array([data[GATE][r["id"]].value.branch for r in part])
            return scores, branches

        scores, branch = vectors(rows)
        normal, cbranch = vectors(cal)
        cuts = {a:p.thresholds(v,wc) for a,v in normal.items()}
        for ref, side in REPLACE.items():
            use = cbranch == side
            tail = tail_cuts(normal[GATE][use], normal[ref][use], wc[:,use], cuts[GATE])
            record = threshold_record(ds,prod,ref,cal,use,cuts,tail)
            details["thresholds"].append(record)
            totals, cases = evaluate(rows,data,ref,scores,cuts,branch==side,tail,w,masks)
            details["rows"].extend(summarize(ds,prod,ref,totals,cases))
            if (ds,ref) not in aggregate:
                aggregate[ds,ref] = totals
            else:
                for key,value in totals.items():
                    aggregate[ds,ref][key] += value
            events[ds,ref].extend(cases)
            for case in cases:
                case_file.write(json.dumps(case,allow_nan=False,ensure_ascii=False,separators=(",",":"))+"\n")
    for (ds,ref), totals in sorted(aggregate.items()):
        summary["rows"].extend(summarize(ds,"ALL",ref,totals,events[ds,ref]))
    return summary,details


def verify_cross(summary, prior):
    """C08 is read only after the four original cells have been recomputed."""
    for key in ("split","seed","resamples"):
        check(summary[key] == prior[key], "C08 sampling mismatch")
    check(prior["bitmap"] == list(cross.CELLS) and SPECS[0] in prior["comparisons"], "wrong C08 gate")
    def key(r):
        return r["dataset"], r["reference"], r["endpoint"]
    original = [r for r in prior["rows"] if r["gate"] == GATE]
    reference = {key(r):r for r in original}
    check(len(original) == len(reference) == len(summary["rows"])
          and set(reference) == {key(r) for r in summary["rows"]}, "C08 coverage mismatch")
    for r in summary["rows"]:
        truth = reference[key(r)]
        for field in ("images","groups","rescued","lost","changed_groups","rescued_same_set",
                      "lost_same_set","effects"):
            check(r[field] == truth[field], f"C08 {key(r)} {field} mismatch")
        for field in ("alarms","cells"):
            check({k:r[field][k] for k in cross.CELLS} == truth[field], f"C08 {key(r)} {field} mismatch")
    return len(reference)


def main(path, api=None):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    if api is None:
        import study as api
    state = api.get(path)
    cfg = state["config"]
    check(cfg["kind"]=="analysis" and cfg["program"]=="tail_match.py"
          and cfg["parents"]==["R01","G06","C08"] and cfg["pred"]==["R01","G06"]
          and cfg["comparisons"]==SPECS and cfg["samples"]==["A","calibration"]
          and cfg["seed"]==p.SEED and sorted(cfg["outputs"])==sorted(OUTPUTS), "wrong C11 configuration")
    check(all(api.sha(api.E/k)==state["code"][k] for k in ("gate_cross.py","paired.py","match_gate.py",S06)),
          "changed sources or S06 checks")
    paths = [api.manifest(k) for k in cfg["samples"]]
    check({x.stem:api.sha(x) for x in paths}==state["samples"], "manifest drift")
    ids = p.manifests(*paths)

    def source(tag):
        api.check_stop()
        root,frozen,status,files = api.info(tag)
        check(root.name==state["parents"][cfg["parents"].index(tag)]
              and status["receipt"]==state["receipts"][tag]
              and frozen["samples"]==state["samples"], "parent drift")
        return frozen,files

    sources = {}
    for tag in cfg["pred"]:
        frozen,files = source(tag)
        check(files and all(Path(f).name=="predictions.jsonl" for f in files), "missing predictions")
        src = frozen["config"]
        if tag=="R01":
            check(src["model"]==m.MODEL and src["size"]==672 and src["k"]==192
                  and src["backend"]=="sdpa" and src["dtype"]=="BF16" and not src["tf32"]
                  and src["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753","wrong R01 protocol")
        else:
            check(src["program"]=="binary_gate.py" and frozen["receipts"]["R01"]==state["receipts"]["R01"],
                  "wrong G06 source")
        sources[tag] = files
    data,audit = cross.load(ids,sources,SPECS)
    out = Path(path).parent/"out"
    out.mkdir(exist_ok=False)
    with (out/"cases.jsonl").open("x") as cases:
        summary,details = analyze(ids,data,cases,api.check_stop)
    prior,_ = source("C08")
    check(prior["config"]["program"]=="gate_cross.py"
          and all(prior["receipts"][k]==state["receipts"][k] for k in cfg["pred"]), "wrong C08 source")
    c08 = api.path_for("C08","out/summary.json")
    checked = dict(C08=verify_cross(summary,api.get(c08)))
    with (api.E/S06).open(newline="") as f:
        checked["S06"] = cross.check_pairs(summary["rows"],list(csv.DictReader(f)))
    check(checked["C08"]==checked["S06"]==12, "incomplete C11 verification")
    summary["verified_endpoints"] = checked
    p.write(out/"summary.json",summary)
    p.write(out/"details.json",details)
    audit.update(config_hash=state["config_hash"],code=state["code"],samples=state["samples"],
                 receipts=state["receipts"],checks=checked,C08=p.digest(c08),S06=p.digest(api.E/S06),
                 outputs=[p.digest(out/k) for k in OUTPUTS[:-1]])
    p.write(out/"audit.json",audit)
    print("verified",audit["verified"],"readouts and",checked,"endpoint contrasts")


if __name__=="__main__":
    main(sys.argv[1])
