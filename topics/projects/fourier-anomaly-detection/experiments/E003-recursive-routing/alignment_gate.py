"""G78. Eight label-free alignment gates over the same two measured R01 actions."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import math
import os
from pathlib import Path
import sys

import numpy as np

import alignment_core as core
import binary_inputs as bi
import gate_replay as g
import map_store as maps
import paired
from paired import check
from runio import grouped, product, rows
import study as st
import switches as sw
import two_peak as tp


GROUPS = ("late", "split")
RULES = ("pair", "cheap", "upper", "single")
SPECS = {f"r78_{group}_{rule}": (group, rule) for group in GROUPS for rule in RULES}
ARMS = list(SPECS)
PRED = ["R01", "G06", "G60", "G64"]
PARENTS = [*PRED, "D09", "Q09"]
FILES = ["predictions.jsonl", "summary.json", "audit.json", "dispatch.csv", "geometry.csv"]
CODE = [*tp.CODE, "two_peak.py", "test_two_peak.py", "alignment_core.py", "test_alignment_core.py", "ALIGNMENT_CORE.md",
        "stage_alignment.py", "test_alignment_gate.py", "ALIGNMENT_GATE.md"]
TOTAL = {"support": 844, "A": 2381, "calibration": 9840}
NUMBERS = ("f0", "f_blind", "f_best", "f_other", "gap", "f_align", "cheap_gap", "u", "upper_gap",
           "f_blind_align", "n_best", "n_other", "n_equal", "n_better", "n_x", "n_y",
           "n_shared", "n_blind_shared")


def config():
    return dict(name="G78", kind="replay", program="alignment_gate.py", decision="records/R78.md",
                samples=list(TOTAL), parents=PARENTS, pred=PRED, arms=ARMS,
                outputs=FILES, code=CODE, reserve_bytes=2_000_000_000)


def registry(state):
    check(state["config"] == config() and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "G78 design or CPU")
    samples = {k: st.sha(st.manifest(k)) for k in TOTAL}
    query = {k: samples[k] for k in ("A", "calibration")}
    runs = {tag: st.info(tag) for tag in PARENTS}
    check(state["samples"] == samples and state["parents"] == [v[0].name for v in runs.values()]
          and state["receipts"] == {k: v[2]["receipt"] for k, v in runs.items()}, "G78 lineage")
    specs = {}
    for tag, (_, f, _, files) in runs.items():
        cfg = f["config"]
        roles = query if tag in bi.CORE else {"support": samples["support"]} if tag == "D09" else samples
        check(f["samples"] == roles and cfg["name"] == tag, "source manifests")
        for name, receipt in f.get("receipts", {}).items():
            if name in runs:
                check(receipt == state["receipts"][name], "cross-parent mismatch")
        if tag not in PRED:
            continue
        if tag == "R01":
            check(cfg["model"] == g.MODEL and cfg["size"] == 672 and cfg["k"] == 192
                  and cfg["backend"] == "sdpa" and cfg["dtype"] == "BF16" and not cfg["tf32"]
                  and cfg["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753"
                  and cfg["write_cache"] and not cfg["audit"] and not cfg["cache_run"], "R01 protocol")
            arms = cfg["arms"]
        else:
            arms = st.get(st.path_for(tag, "out/summary.json"))["arms"]
            expected = {"G06": list(tp.ld.sg.bg.ARMS), "G60": tp.af.ARMS, "G64": tp.ARMS}
            parents = {"G06": ["R01"], "G60": tp.af.PARENTS, "G64": tp.PARENTS}
            check(arms == expected[tag] and cfg["parents"] == parents[tag]
                  and set(f["receipts"]) == set(parents[tag]), "witness arms or parents")
        check(files and all(Path(p).name == "predictions.jsonl" for p in files), "prediction path")
        specs[tag] = files, arms
    for tag, name in (("G60", "affine_gate.py"), ("G64", "two_peak.py")):
        check(runs[tag][1]["code"][name] == state["code"][name], "witness implementation drift")
    r01 = runs["R01"][0]
    proof = st.get(r01/"review.json")["details"]["cache_index"]
    check(st.sha(r01/"cache_index.json") == proof and runs["Q09"][1]["config"]["prompt_source"] == r01.name,
          "Q09 prompt receipt")
    items = paired.manifests(st.manifest("A"), st.manifest("calibration"))
    prompts = st.get(r01/"cache_index.json")
    check(prompts.keys() == items.keys() and len(items) == 12221, "prompt roster")
    return items, specs, prompts, proof


def aligned(items, specs):
    # G64 aligns its separate J source onto R01 before writing predictions.
    streams = [tp.ld.stream(specs[k], items) for k in PRED]
    seen = set()
    for blocks in zip(*streams, strict=True):
        sid = blocks[0][0]
        check(sid not in seen and all(i == sid for i, _ in blocks), "source order or duplicate")
        seen.add(sid)
        yield items[sid], [block for _, block in blocks]
    check(seen == items.keys(), "missing action evidence")


def evaluate(d, *, oracle=False):
    """The sole new decision boundary. No role, product, threshold or historical decision input."""
    check(core.GROUPS == {"late": (0, 3, 1, 2), "split": (0, 1, 2, 3)}
          and tuple(core.RULES) == RULES, "unexpected geometry design")
    result = core.evaluate_all(d)
    check(set(result) == set(GROUPS), "incomplete groups")
    f0 = float(tp.peaks(d, tp.KEEP["all"]))
    for group, r in result.items():
        if oracle:
            check(r == core.reference(d, group), "independent roll mismatch")
        check(all(math.isfinite(v) for v in r.values()) and r["f0"] == f0, "nonfinite or G64 field mismatch")
        check(r["f_best"] == max(f0, r["f_other"]) and r["gap"] == f0-r["f_other"]
              and r["cheap_gap"] == f0-r["f_align"] and r["upper_gap"] == r["u"]-f0,
              "score or margin")
        for prefix, value, aligned_value, shared in (
                ("", f0, r["f_align"], r["n_shared"]),
                ("blind_", r["f_blind"], r["f_blind_align"], r["n_blind_shared"])):
            expected = (value == r["f_best"], value >= aligned_value, value == r["u"], shared > 0)
            check(all(type(r[prefix+k]) is bool and r[prefix+k] == v
                      for k, v in zip(RULES, expected, strict=True)), "rule or blind direction")
        check(r["pair"] == (r["n_better"] == 0) and 0 <= r["n_equal"]+r["n_better"] <= 575,
              "rank and ties")
    return result


def uen_check(full, original, r60, r64, cut):
    """Use the immutable original cutoff for validation only."""
    value = float(tp.peaks(full, tp.KEEP["all"]))
    high = value >= cut
    action = bi.HIGH if high else bi.LOW
    row = bi.copy_action(original[action], "r64_all_ub", high, action, dict(pool=value, cut=cut))
    row["maps_sha"] = g.sha_array(full)
    check(dict(row, action_source="R01", readout_source="R01") == r64, "G64 complete UB witness")
    check(dict(row, arm="r60_uen", signals=dict(pool=8*value, cut=8*cut)) == r60, "G60 complete UEN witness")
    return high


def validate(item, full, original, binary, affine, old, cut):
    gates = {b: binary[f"b6_{b}_bin"] for b in sw.GATES}
    tuple(sw.derive(item, original, gates))
    signature = g.sha_array(full)
    check(signature == original[g.P61]["maps_sha"] == gates["p"]["maps_sha"], "P61 field drift")
    for row in gates.values():
        check(all(row[k] == original[row["action"]][k] for k in bi.SOURCE), "G06 source mismatch")
    for action in (bi.LOW, bi.HIGH):
        x = original[action]
        check(x["arm"] == x["action"] == action and x["steps"] == 192, "fixed action budget")
        check(all(x[k] == original[g.P61][k] for k in g.SIGNATURE), "action prompt mismatch")
    return uen_check(full, original, affine["r60_uen"], old["r64_all_ub"], cut)


def derive(result, original, signature):
    for name, (group, rule) in SPECS.items():
        signals = result[group]
        high = signals[rule]
        action = bi.HIGH if high else bi.LOW
        row = bi.copy_action(original[action], name, high, action, signals)
        row.update(maps_sha=signature, action_source="R01", readout_source="R01", group=group, rule=rule)
        check(all(row[k] == original[action][k] for k in bi.SOURCE), "G78 readout drift")
        yield row


class Diagnostics:
    def __init__(self):
        self.gates = defaultdict(Counter)
        self.fields = defaultdict(Counter)
        self.uen = defaultdict(Counter)
        self.oracle = Counter()
        self.counts = Counter()

    def observe(self, item, result, reference, oracle):
        ds, prod, role = item["dataset"], item["product"], item["role"]
        size = paired.label(item) if role == "A" else role
        check(prod != "*" and type(reference) is bool, "diagnostic identity or reference type")
        self.counts[role] += 1
        self.uen[product(item), role].update(n=1, high=int(reference))
        if oracle:
            self.oracle[role] += 1
        for group, r in result.items():
            geo = {key: r[key] for key in NUMBERS}
            geo.update(n=1, tied_best=int(r["n_best"] > 1), tied_other=int(r["n_other"] > 1),
                       tied_x=int(r["n_x"] > 1), tied_y=int(r["n_y"] > 1),
                       tied_gap=int(r["gap"] == 0.), tied_cheap=int(r["cheap_gap"] == 0.),
                       align_zero=int(r["align_shift"] == 0), blind_align_zero=int(r["blind_align_shift"] == 0),
                       pair_strict=int(r["gap"] > 0.), shared_many=int(r["n_shared"] > 1),
                       cheap_not_pair=int(r["cheap"] and not r["pair"]),
                       single_not_cheap=int(r["single"] and not r["cheap"]),
                       pair_not_upper=int(r["pair"] and not r["upper"]))
            for p in (prod, "*"):
                key = ds, p, role, size, group
                self.fields[key].update(geo)
                for rule in RULES:
                    high, blind = r[rule], r["blind_"+rule]
                    self.gates[(*key, rule)].update(
                        n=1, high=int(high), blind_high=int(blind), uen_high=int(reference),
                        up_from_blind=int(high and not blind), down_from_blind=int(blind and not high),
                        up_from_uen=int(high and not reference), down_from_uen=int(reference and not high))

    def dispatch(self):
        for (d, p, role, size, group, rule), c in sorted(self.gates.items()):
            check(c["n"] == self.fields[d, p, role, size, group]["n"], "gate denominator")
            for source in ("uen", "blind"):
                check(c["high"]-c[source+"_high"] == c["up_from_"+source]-c["down_from_"+source],
                      "unbalanced paired transitions")
            yield dict(dataset=d, product=p, role=role, size=size, group=group, rule=rule,
                       arm="r78_"+group+"_"+rule, **c, high_rate=c["high"]/c["n"],
                       blind_rate=c["blind_high"]/c["n"], uen_rate=c["uen_high"]/c["n"])

    def geometry(self):
        for (d, p, role, size, group), c in sorted(self.fields.items()):
            yield dict(dataset=d, product=p, role=role, size=size, group=group, **c,
                       **{"mean_"+k: c[k]/c["n"] for k in NUMBERS})

    def finish(self, archive, replay):
        check(self.counts == TOTAL and self.oracle == dict.fromkeys(TOTAL, 27), "coverage or oracle sample")
        for key, report in archive.items():
            for role, old in report["gates"]["all"]["roles"].items():
                got = self.uen[key, role]
                check(all(old[k] == got[k] for k in ("n", "high")), "G64 product dispatch")
        for arm, (group, rule) in SPECS.items():
            for role, n in TOTAL.items():
                subset = [c for (_, p, r, _, g0, rule0), c in self.gates.items()
                          if p == "*" and (r, g0, rule0) == (role, group, rule)]
                check(sum(c["n"] for c in subset) == n, "stratified coverage")
                if role != "support":
                    observed = sum(x for (_, _, r, _, a, b), x in replay.dispatch.items()
                                   if r == role and a == arm and b == "H")
                    check(sum(c["high"] for c in subset) == observed, "replayed gate count")


def support(evidence, diagnostics, oracle_ids):
    cert = st.R/"bank/certified.json"
    d09 = st.get(st.path_for("D09", "out/summary.json"))
    check(st.sha(cert) == d09["certificate"], "normal certificate")
    hashes = st.get(cert)["products"]
    old = st.get(st.path_for("G60", "out/fits.json"))
    archive = st.get(st.path_for("G64", "out/fits.json"))
    roster = grouped(rows(["support"]))
    check(roster.keys() == hashes.keys() == old.keys() == archive.keys() == d09["products"].keys()
          and len(roster) == 27, "product roster")
    for name, records in roster.items():
        st.check_stop()
        root = st.R/"bank"/name
        d, p, report = d09["products"][name], old[name], archive[name]
        check(st.sha(root/"normal.npy") == d["normal"] == hashes[name] == p["source"] == report["source"]
              and st.sha(root/"verified.json") == d["source"], "bank drift")
        bank = st.get(root/"verified.json")
        n = len(records)
        check(bank["revision"] == g.MODEL and bank["product"] == name
              and n == report["n"] == p["n"] == d["n"] and n in (12, 32)
              and st.digest([v["id"] for v in records]) == report["ids"] == p["ids"], "support binding")
        normal = np.load(root/"normal.npy", allow_pickle=False)
        fit, affine = report["gates"]["all"], p["arms"]["r60_uen"]
        check(normal.shape == (n, 4, 576) and g.sha_array(normal) == fit["loo_sha"]
              and all(8*fit[k] == affine[k] for k in ("cut", "median", "mad")), "G64 LOO witness")
        scores = tp.af.pools(normal, p["ratio"])["r60_uen"]
        check(int((scores >= affine["cut"]).sum()) == affine["support_high"], "G60 support decisions")
        for i, (rec, src, fields) in enumerate(zip(records, bank["refs"], normal, strict=True)):
            row = evidence.index[rec["id"]]
            check(row["id"] == rec["id"] == src["id"] and row["role"] == "support"
                  and row["key"] == name and row["support_index"] == i and row["n"] == n
                  and row["image"] == rec["sha256"] == src["image"] and row["visual"] == src["visual_hash"]
                  and row["maxima"] is None and not rec["label"], "support order or Q09 identity")
            oracle = rec["id"] in oracle_ids
            gates = evaluate(fields, oracle=oracle)
            check(gates["late"]["f0"]*8 == scores[i], "support F0 identity")
            diagnostics.observe(rec, gates, bool(scores[i] >= affine["cut"]), oracle)
    return archive


def _write(path, sequence):
    records = list(sequence)
    check(bool(records), "empty diagnostics")
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main(path):
    state = st.get(path)
    items, specs, prompts, proof = registry(state)
    out = path.parent/"out"
    diagnostics = Diagnostics()
    oracle_ids = {group[0]["id"] for role in TOTAL for group in grouped(rows([role])).values()}
    check(len(oracle_ids) == 81, "one audit image per product and role")
    with maps.Evidence("Q09") as evidence, bi.Replay(out, ARMS) as replay:
        archive = support(evidence, diagnostics, oracle_ids)
        for i, (rec, blocks) in enumerate(aligned(items, specs)):
            if i % 250 == 0:
                st.check_stop()
                print(i, flush=True)
            sid = rec["id"]
            stored = archive[product(rec)]
            d = tp.ld.query_maps(evidence, rec, prompts[sid], blocks[0][g.P61], stored["n"])
            oracle = sid in oracle_ids
            result = evaluate(d, oracle=oracle)
            old = validate(rec, d, *blocks, stored["gates"]["all"]["cut"])
            replay.emit(rec, derive(result, blocks[0], g.sha_array(d)))
            diagnostics.observe(rec, result, old, oracle)
    diagnostics.finish(archive, replay)
    _write(out/"dispatch.csv", diagnostics.dispatch())
    _write(out/"geometry.csv", diagnostics.geometry())
    replay.finish(state, new_forwards=0, cache_index=proof, support_queries=TOTAL["support"],
                  uen_checks=len(items), groups=core.GROUPS, rules=RULES, blind_shift=core.BLIND,
                  role_counts=diagnostics.counts, oracle_images=diagnostics.oracle,
                  oracle_checks=2*len(oracle_ids), support_fits=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
