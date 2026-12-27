"""G90. Cross query ranking with the high-side count on leave-one-image-out support."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import math
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
import gate_replay as g
import map_store as maps
import paired
from paired import check
import pin_gate as pg
from runio import grouped, product, rows
import study as st


BASE, PIN, FULL, SHIFT = pg.BASE["b"], pg.arm("b", "pin"), pg.FULL, pg.arm("b", "shift")
ANCHORS = [BASE, PIN, FULL, SHIFT]
MODE = {"b": "base", "p": "pin"}
OLD = {"b": BASE, "p": PIN}
MID = ["r90_mid_" + pair for pair in ("bb", "bp", "pb", "pp")]
CROSS = ("bp", "pb")
REL = ["r90_rel_" + pair for pair in CROSS]
PRED = [*pg.PRED, "G84"]
PARENTS = [*PRED, "D09", "Q09"]
FILES = ["predictions.jsonl", "summary.json", "audit.json", "fits.json", "quota.csv", "dispatch.csv"]
CODE = list(dict.fromkeys([*pg.CODE, "pin_gate.py", "stage_quota_gate.py", "test_quota_gate.py",
                           "test_joint_diagnostics.py", "QUOTA_GATE.md"]))


def bracket(desc, h):
    """For H iff score >= cut, the admissible interval is (lo, hi]."""
    check(0 <= h <= len(desc), "quota out of range")
    return (float(desc[h]) if h < len(desc) else None, float(desc[h-1]) if h else None)


def threshold(lo, hi, t):
    """One final rounding. Never let a cut round back onto the excluded lower endpoint."""
    check(0 < t <= 1, "fraction outside support interval")
    if lo is None:
        return hi
    if hi is None:
        return math.nextafter(lo, math.inf)
    check(lo < hi, "unseparated boundary")
    cut = float((1-t)*Fraction(lo) + t*Fraction(hi))
    return max(math.nextafter(lo, math.inf), cut)


def fit(scores, cuts):
    """A score axis supplies the query value. A quota axis supplies h and optionally t."""
    check(set(scores) == set(cuts) == set(MODE), "two axes required")
    desc = {k: np.sort(np.asarray(v, dtype=np.float64))[::-1] for k, v in scores.items()}
    n = len(desc["b"])
    check(n and all(d.shape == (n,) and np.isfinite(d).all() for d in desc.values())
          and all(math.isfinite(c) for c in cuts.values()), "invalid support values")
    out = {}
    for x in MODE:
        for y in MODE:
            pair = x+y
            src, dst = desc[y], desc[x]
            old = float(cuts[y])
            h = int((src >= old).sum())
            left, right = bracket(src, h)
            t = None
            if 0 < h < n:
                check(left < old <= right, "source boundary")
                t = (Fraction(old)-Fraction(left))/(Fraction(right)-Fraction(left))
                check(threshold(left, right, t) == old, "identity transfer")
            lo, hi = bracket(dst, h)
            tied = lo is not None and lo == hi
            lower = int((dst > lo).sum()) if tied else h
            upper = int((dst >= hi).sum()) if tied else h
            check(lower < h < upper if tied else lower == upper == h, "infeasible tie resolution")
            common = dict(score_axis=x, quota_axis=y, requested=h, src_lo=left, src_hi=right,
                          source_cut=old, relative=None if t is None else float(t),
                          dst_lo=lo, dst_hi=hi, tied=tied, lower=lower, upper=upper)

            def record(arm, rule, count, fraction, reason=None):
                a, b, cut = None, None, None
                if reason is None:
                    a, b = bracket(dst, count)
                    cut = threshold(a, b, fraction)
                    check(math.isfinite(cut) and int((dst >= cut).sum()) == count, "realized support count")
                out[arm] = dict(common, rule=rule, realized=count, cut=cut, lo=a, hi=b, missing=reason)

            name = "r90_mid_"+pair
            record(name, "mid", lower, Fraction(1, 2))
            if pair in CROSS:
                record(name+"_hi", "mid_hi", upper, Fraction(1, 2))
                reason = "extreme" if t is None else "tie" if tied else None
                record("r90_rel_"+pair, "relative", h if reason is None else None, t, reason)
            else:
                check(not tied and lower == h, "original gate splits a tie")
    return out


def plan(support):
    """Resolve variants using only support, before inspecting a query or prediction."""
    check(bool(support), "empty support")
    arms = list(MID)
    for a in MID[1:3]:
        if any(p["gates"][a]["tied"] for p in support.values()):
            arms.append(a+"_hi")
    missing = {a: sorted(k for k, p in support.items() if p["gates"][a]["missing"]) for a in REL}
    arms.extend(a for a in REL if not missing[a])
    return arms, missing


def scores(measure):
    return {k: measure["b"]["values"][v] for k, v in MODE.items()}


def support():
    """Check the G84 fit for every product and reconstruct both original rank vectors."""
    archive = st.get(st.path_for("G84", "out/fits.json"))
    out = {}
    for key, group in grouped(rows(["support"])).items():
        source = st.R/"bank"/key/"normal.npy"
        old = archive[key]
        check(st.sha(source) == old["source"] and old["ids"] == st.digest([r["id"] for r in group])
              and old["n"] == len(group) and all(r["label"] == 0 for r in group), "support roster")
        d = np.load(source, allow_pickle=False)
        check(d.shape == (len(group), 4, 576), "support map shape")
        z = [pg.measure(v) for v in d]
        check(pg.fit(z) == old["gates"], "G84 support drift")
        values = {k: [scores(v)[k] for v in z] for k in MODE}
        gates = fit(values, {k: old["gates"][a]["cut"] for k, a in OLD.items()})
        for k, ref in OLD.items():
            check(gates["r90_mid_"+k+k]["requested"] == old["gates"][ref]["support_high"],
                  "source quota drift")
        out[key] = dict(n=old["n"], ids=old["ids"], source=old["source"], gates=gates)
    check(archive.keys() == out.keys() and len(out) == 27 and sum(p["n"] for p in out.values()) == 844,
          "support coverage")
    arms, _ = plan(out)
    for p in out.values():
        p["gates"] = {a: gate for a, gate in p["gates"].items() if a in arms or a in REL}
    return out


def config(book=None):
    if book is None:
        book = support()
    arms, missing = plan(book)
    return dict(name="G90", kind="replay", program="quota_gate.py", decision="records/R90.md",
                samples=list(pg.TOTAL), parents=PARENTS, pred=PRED, arms=arms, outputs=FILES,
                code=CODE, reserve_bytes=1_500_000_000, support_plan=st.digest(book),
                relative_missing=missing)


def registry(state, book):
    check(state["config"] == config(book) and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "G90 design")
    root, parent, receipt, paths = st.info("G84")
    items, specs, prompts, proof = pg.registry(parent)
    names = dict(zip(pg.PARENTS, parent["parents"], strict=True), G84=root.name)
    check(state["parents"] == [names[k] for k in PARENTS] and state["samples"] == parent["samples"]
          and state["receipts"] == dict(parent["receipts"], G84=receipt["receipt"]), "G90 lineage")
    for name in ("pin_gate.py", "two_peak.py", "alignment_gate.py", "affine_gate.py", "binary_inputs.py",
                 "gate_replay.py", "map_store.py", "layer_drop.py", "switches.py"):
        check(state["code"][name] == parent["code"][name], "G84 code drift "+name)
    check(paths and all(Path(p).name == "predictions.jsonl" for p in paths)
          and st.get(st.path_for("G84", "out/summary.json"))["arms"] == pg.ARMS, "G84 output")
    specs["G84"] = paths, pg.ARMS
    return items, specs, prompts, proof


def validate(item, d, z, original_gates, blocks, replay):
    pg.validate(item, d, z, original_gates, blocks)
    expected = {r["arm"]: r for r in pg.derive(d, z, original_gates, blocks[0])}
    check(expected == replay, "G84 same-image witness mismatch")


def derive(d, z, gates, arms, original):
    # The full Q09 field serves only as evidence. Recompute the two ranking inputs separately.
    b = d[[0, 1, 3]]
    ids, base, *_ = pg.nominate(b)
    extra = d[2:3, ids]
    values = {"b": base, "p": pg.complete(base, extra)}
    check(ids == z["b"]["nominees"] and scores(z) == values, "two-cell queries")
    hashes = dict(b=g.sha_array(b), p=g.sha_array(d))
    for a in arms:
        gate = gates[a]
        x, cut = gate["score_axis"], gate["cut"]
        check(cut is not None, "undefined relative cut")
        value = values[x]
        high = value >= cut
        action = bi.HIGH if high else bi.LOW
        r = bi.copy_action(original[action], a, high, action, dict(pool=value, cut=cut))
        r.update(maps_sha=hashes[x], base_sha=hashes["b"], nominees=ids, score_axis=x,
                 quota_axis=gate["quota_axis"], rule=gate["rule"], requested=gate["requested"],
                 realized=gate["realized"], supplement_ids=[ids] if x == "p" else [],
                 supplement_sha=g.sha_array(extra) if x == "p" else None,
                 action_source="R01", readout_source="R01")
        check(all(r[k] == original[action][k] for k in bi.SOURCE), "R01 action drift")
        yield r


def quota_rows(book, arms):
    for key, entry in sorted(book.items()):
        ds, p = key.split("/")
        for a in dict.fromkeys([*arms, *REL]):
            yield dict(dataset=ds, product=p, n=entry["n"], arm=a, scored=int(a in arms),
                       **entry["gates"][a])


class Diagnostics:
    contrasts = ("b", "p", "at_quota", "at_score")

    def __init__(self, arms):
        self.arms = arms
        self.counts = Counter()
        self.cells = defaultdict(Counter)

    def observe(self, item, z, gates, prior):
        ds, p, role = item["dataset"], item["product"], item["role"]
        size = paired.label(item) if role == "A" else role
        self.counts[role] += 1
        vals = scores(z)
        refs = {x: vals[x] >= prior[name]["cut"] for x, name in OLD.items()}
        for a in dict.fromkeys([*self.arms, *REL]):
            gate = gates[a]
            v, cut = vals[gate["score_axis"]], gate["cut"]
            obs = dict(n=1, available=int(cut is not None), high=0, equal=0)
            for x in self.contrasts:
                obs.update({f"{x}_high": 0, f"{x}_up": 0, f"{x}_down": 0})
            if cut is not None:
                high = v >= cut
                obs.update(high=int(high), equal=int(v == cut))
                # In each face, the two same-axis corners supply the matched references.
                def diagonal(x):
                    if gate["rule"] == "relative":
                        return refs[x]
                    return vals[x] >= gates["r90_mid_"+x+x]["cut"]
                matched = dict(refs, at_quota=diagonal(gate["quota_axis"]),
                               at_score=diagonal(gate["score_axis"]))
                for x, ref in matched.items():
                    obs.update({f"{x}_high": int(ref), f"{x}_up": int(high and not ref),
                                f"{x}_down": int(ref and not high)})
            for label in (p, "*"):
                self.cells[ds, label, role, size, a].update(obs)

    def table(self):
        for (ds, p, role, size, a), counts in sorted(self.cells.items()):
            for x in self.contrasts:
                check(counts["high"]-counts[f"{x}_high"] == counts[f"{x}_up"]-counts[f"{x}_down"],
                      "unbalanced transitions")
            yield dict(dataset=ds, product=p, role=role, size=size, arm=a, scored=int(a in self.arms), **counts)

    def verify(self, book, replay):
        check(self.counts == pg.TOTAL, "G90 role coverage")
        for key, entry in book.items():
            ds, p = key.split("/")
            for a in dict.fromkeys([*self.arms, *REL]):
                v = entry["gates"][a]
                c = self.cells[ds, p, "support", "support", a]
                check(c["n"] == entry["n"] and c["available"] == c["n"]*int(v["cut"] is not None)
                      and c["high"] == (v["realized"] or 0), "support high count")
                if v["cut"] is not None:
                    check(c["at_quota_high"] == v["requested"]
                          and c["at_quota_up"]-c["at_quota_down"] == v["realized"]-v["requested"],
                          "matched quota transitions")
                if v["cut"] is not None and v["score_axis"] == v["quota_axis"]:
                    x = v["score_axis"]
                    check(c[f"{x}_up"] == c[f"{x}_down"] == 0, "midpoint changed own support decisions")
        for a in self.arms:
            for role in ("A", "calibration"):
                seq = [c for (_, p, t, _, name), c in self.cells.items() if p == "*" and t == role and name == a]
                high = sum(n for (_, _, t, _, name, b), n in replay.dispatch.items()
                           if t == role and name == a and b == "H")
                check(sum(c["available"] for c in seq) == pg.TOTAL[role]
                      and sum(c["high"] for c in seq) == high, "decision coverage")


def main(path):
    state = st.get(path)
    book = support()
    items, specs, prompts, proof = registry(state, book)
    arms = state["config"]["arms"]
    out, stats = path.parent/"out", Diagnostics(arms)
    with maps.Evidence("Q09") as source, bi.Replay(out, arms) as replay:
        old, _ = pg.support(source, pg.Diagnostics())
        check(st.get(st.path_for("G84", "out/fits.json")) == old, "G84 certified support mismatch")
        for key, group in grouped(rows(["support"])).items():
            d = np.load(st.R/"bank"/key/"normal.npy", allow_pickle=False)
            for item, field in zip(group, d, strict=True):
                stats.observe(item, pg.measure(field), book[key]["gates"], old[key]["gates"])
        original = pg.ag.aligned(items, specs)
        prior = pg.tp.ld.stream(specs["G84"], items)
        for i, ((item, blocks), (sid, historical)) in enumerate(zip(original, prior, strict=True)):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            check(item["id"] == sid, "G84 sample order")
            key = product(item)
            d = pg.tp.ld.query_maps(source, item, prompts[sid], blocks[0][g.P61], book[key]["n"])
            z = pg.measure(d)
            gates, orig = book[key]["gates"], old[key]["gates"]
            validate(item, d, z, orig, blocks, historical)
            replay.emit(item, derive(d, z, gates, arms, blocks[0]))
            stats.observe(item, z, gates, orig)
    stats.verify(book, replay)
    paired.write(out/"fits.json", book)
    pg.ag._write(out/"quota.csv", quota_rows(book, arms))
    pg.ag._write(out/"dispatch.csv", stats.table())
    replay.finish(state, cache_index=proof, new_forwards=0, role_counts=stats.counts,
                  support_queries=pg.TOTAL["support"], anchors=ANCHORS,
                  relative_missing=state["config"]["relative_missing"], support_plan=st.digest(book),
                  witness_checks=len(items)*len(ANCHORS))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
