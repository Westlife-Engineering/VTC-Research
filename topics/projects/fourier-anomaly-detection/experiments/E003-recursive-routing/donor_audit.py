"""D23h. Post-hoc diagnostics on immutable R23 interventions, never a pairing rule."""
from collections import Counter, defaultdict
from hashlib import sha256
import math
import os
from pathlib import Path
import sys

import numpy as np
from control import digest
from paired import check, label, manifests, records, write
import study as st
from swap_plan import PARENT, ARMS, SWAP, BIN, ROTATE
from tables import output


PARENTS = ["S23", "D23", "R19", "R23", "R01"]
PRED = ["R19", "R23"]
OUTPUTS = ["summary.json", "donors.csv", "bins.csv"]
METHODS = [PARENT, *ARMS]
SIGNATURE = ("visual_hash", "mask_hash", "position_hash_full", "ids_hash", "n", "text_rows", "grid")
STRATA = ("dataset", "product", "role", "branch", "recipient_size")


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["name"] == "D23h"
          and cfg["kind"] == "analysis" and cfg["parents"] == PARENTS and cfg["pred"] == PRED
          and cfg["samples"] == ["A", "calibration"] and sorted(cfg["outputs"]) == sorted(OUTPUTS),
          "D23h configuration")
    paths = [st.manifest(k) for k in cfg["samples"]]
    check({p.stem: st.sha(p) for p in paths} == state["samples"], "manifest hashes")
    ids = manifests(*paths)
    parents = {}
    for tag in PARENTS:
        st.check_stop()
        root, job, status, files = st.info(tag)
        check(job["config"]["name"] == tag and job["samples"] == state["samples"]
              and all(Path(p).name == "predictions.jsonl" for p in files), "wrong input or role")
        parents[tag] = root, job, status["receipt"], files
    check(state["parents"] == [v[0].name for v in parents.values()]
          and state["receipts"] == {k: v[2] for k,v in parents.items()}, "receipts")
    score = parents["S23"][1]
    physical = parents["R23"][1]
    cache_root, source, _, _ = parents["R01"]
    assignment = st.path_for("D23", "out/assignment.json")
    check(all(score["receipts"][k] == parents[k][2] for k in ("R19","R23","R01"))
          and physical["cpu"]["D23"]["receipt"] == parents["D23"][2]
          and physical["config"]["cache_run"] == physical["config"]["prompt_source"] == cache_root.name
          and physical["config"]["arms"] == ARMS and physical["config"]["offline_only"]
          and st.R/physical["config"]["assignment"] == assignment, "R23 lineage")
    table = st.get(assignment)
    check(digest(table) == st.get(st.path_for("D23", "out/summary.json"))["assignment"],
          "assignment changed")
    index = cache_root/"cache_index.json"
    proof = st.get(cache_root/"review.json")["details"]["cache_index"]
    check(source["config"]["write_cache"] and proof == st.sha(index), "cache index changed")
    entries = st.get(index)
    check(entries.keys() == ids.keys(), "cache IDs")
    return ids, table, parents, entries, proof


def read_rows(paths, ids, names, entries):
    """Keep only the scores and discrete selections needed after validating the source."""
    values = {arm: {} for arm in names}
    for r in records(paths):
        arm, sid = r["arm"], r["id"]
        if arm not in values:
            continue
        check(sid in ids and sid not in values[arm], "duplicate or unknown ID")
        item, entry = ids[sid], entries[sid]
        check(entry["id"] == sid and item["role"] == r["role"]
              and entry["image"] == item["sha256"] == r["sha256"]
              and entry["signature"] == {k:r[k] for k in SIGNATURE}, "receiver mismatch")
        check(r["branch"] in ("L", "H") and math.isfinite(r["score"])
              and r["score"] == r["yes"] - r["no"], "invalid readout")
        order = r["order"]
        check(r["selected"] == sorted(set(order)) and len(order) == len(r["selected"]) == r["k"] == 192
              and all(type(j) is int and 0 <= j < 576 for j in order), "wrong selection")
        row = {k:r[k] for k in ("score","order","branch","visual_hash","hit","defect")}
        if arm == PARENT:
            row["merger_sha"] = r["merger_sha"]
        else:
            check(r["offline_only"] and r["parent_arm"] == PARENT and r["action"] == arm, "wrong control")
            row.update(donor=r["source_visual"], shared=r["shared"])
        values[arm][sid] = row
    check(all(x.keys() == ids.keys() for x in values.values()), "incomplete arms")
    return values


def donors_for(ids, table, values):
    """No outcomes or label fields enter this frozen assignment check."""
    baseline = values[PARENT]
    lookup = {row["visual_hash"]:sid for sid,row in baseline.items()}
    check(len(lookup) == len(ids) and lookup.keys() == table.keys(), "visual identity")
    donors = {}
    for sid, row in baseline.items():
        visual = row["visual_hash"]
        old = table[visual]
        check(old["order"] == row["order"] and old["branch"] == row["branch"], "D23 vs R19")
        donor = lookup[old["donor"]]
        donors[sid] = donor
        check(all(ids[sid][k] == ids[donor][k] for k in ("dataset","product","role"))
              and row["branch"] == baseline[donor]["branch"]
              and (sid == donor or ids[sid]["group_id"] != ids[donor]["group_id"]), "donor isolation")
        for arm in ARMS:
            x = values[arm][sid]
            check(x["branch"] == row["branch"] and x["visual_hash"] == visual
                  and x["donor"] == (old["donor"] if arm == SWAP else visual)
                  and x["shared"] == len(set(row["order"]).intersection(x["order"])), "changed assignment")
            if arm == SWAP:
                check(x["order"] == baseline[donor]["order"], "wrong donor coordinates")
            if arm == ROTATE:
                check(x["order"] == [575-j for j in row["order"]], "rotation drift")
    check(set(donors.values()) == ids.keys()
          and all(donors[j] == i or donors[donors[j]] == i for i,j in donors.items()),
          "invalid donor permutation")
    return donors


def read_a(sid, entry, expected, model):
    from safetensors import safe_open
    key = sha256(sid.encode()).hexdigest()
    path = st.R/"cache/prompts"/key[:2]/(key+".safetensors")
    check(st.sha(path) == entry["file"], "R01 cache SHA")
    with safe_open(path, framework="pt", device="cpu") as src:
        check(src.metadata()["id"] == sid and src.metadata()["model"] == model, "cache metadata")
        a = src.get_tensor("a").numpy()
    check(a.shape == (576,) and a.dtype == np.float32 and 0 <= a.min() and a.max() <= 2
          and sha256(a.tobytes()).hexdigest() == expected, "R19 merger distances")
    return a


def product(item):
    return item["dataset"], item["product"]


def calibration(ids, values, details):
    groups = defaultdict(list)
    for sid,item in ids.items():
        if item["role"] == "calibration":
            groups[product(item)].append(sid)
    cuts = {}
    for rec in details["products"]:
        key = product(rec)
        members = groups.pop(key)
        n = len(members)
        check(n == rec["calibration"] and n > 0, "calibration count")
        cuts[key] = {}
        for arm in METHODS:
            scores = sorted(values[arm][sid]["score"] for sid in members)
            cut = scores[n - n//20 - 1]
            check(cut == rec["thresholds"][arm]["point"], "S23 threshold mismatch")
            cuts[key][arm] = cut
    check(not groups and set(cuts) == {product(r) for r in ids.values()}, "missing product")
    return cuts


def alarms(item, ref, row, old_cut, new_cut):
    before = ref["score"] > old_cut
    fixed = row["score"] > old_cut
    actual = row["score"] > new_cut
    target = bool(item["label"])
    check(row["defect"] == ref["defect"], "defect grid")
    den = ref["defect"] or 0
    result = dict(images=1, reference_alarm=int(before), fixed_alarm=int(fixed), alarm=int(actual),
                  threshold_change=int(fixed != actual), covered_images=int(den > 0),
                  ref_any=int(den > 0 and ref["hit"] > 0), any_hit=int(den > 0 and row["hit"] > 0),
                  ref_all=int(den > 0 and ref["hit"] == den), all_hit=int(den > 0 and row["hit"] == den))
    for key, flag in (("fixed", fixed), ("recal", actual)):
        result[key+"_rescued"] = int(flag != before and flag == target)
        result[key+"_lost"] = int(flag != before and flag != target)
    return result


def overlap(order, new):
    shared = len(set(order).intersection(new))
    return dict(rows=len(order), shared=shared, displaced=len(order)-shared,
                changed_set=int(shared != len(order)), first_kept=int(order[0] in new),
                first_unchanged=int(order[0] == new[0]))


def geometry(a, order, new, exact):
    """Stable ranks. Compare set displacement to its within-band capacity."""
    rank = np.empty(576, dtype=np.int64)
    rank[np.argsort(a, kind="stable")] = np.arange(576)
    bins = rank // 24
    counts = np.bincount(bins[order], minlength=24)
    other = np.bincount(bins[new], minlength=24)
    if exact:
        check(np.array_equal(counts, other) and np.array_equal(bins[order], bins[new]),
              "changed A band")
    peak = int(a.argmax())
    full = int((counts == 24).sum()) * 24
    top = float(a[order].max())
    return dict(full_bin_rows=full, partial_bin_rows=len(order)-full,
                bin_max_displaced=int(np.minimum(counts, 24-counts).sum()),
                bin_overlap_numerator=int(counts @ counts), band_count_delta=int(abs(counts-other).sum())//2,
                peak_in_parent=int(peak in order), peak_in_arm=int(peak in new),
                peak_retained=int(peak in order and peak in new),
                ref_max_a=top, max_a=float(a[new].max()),
                max_a_preserved=int(a[new].max() == top),
                ref_mean_a=float(a[order].mean(dtype=np.float64)),
                mean_a=float(a[new].mean(dtype=np.float64)))


def collect(ids, values, donors, cuts, load_a, stop):
    by_donor, by_bin, totals = (defaultdict(Counter) for _ in range(3))
    for i, (sid, item) in enumerate(ids.items()):
        if i % 500 == 0:
            stop()
        ref = values[PARENT][sid]
        key = (*product(item), item["role"], ref["branch"], label(item))
        t = cuts[product(item)]
        a = load_a(sid)
        for arm in ARMS:
            row = values[arm][sid]
            flow = alarms(item, ref, row, t[PARENT], t[arm])
            common = overlap(ref["order"], row["order"])
            spatial = geometry(a, ref["order"], row["order"], arm == BIN)
            if arm == BIN:
                check(common["displaced"] <= spatial["bin_max_displaced"], "impossible bin displacement")
            detail = dict(**flow, **common, **spatial)
            by_bin[(*key, arm)].update(detail)
            totals[item["dataset"], item["role"], label(item), arm].update(detail)
            if arm == SWAP:
                other = donors[sid]
                cycle = 1 if other == sid else 2 if donors[other] == sid else 3
                by_donor[(*key, label(ids[other]), cycle)].update(
                    **flow, **common, nonself=int(other != sid))
    return by_donor, by_bin, totals


def verify(summary, totals):
    checked = 0
    for r in summary["pairs"]:
        ds, arm = r["dataset"], r["candidate"]
        if ds == "equal" or r["reference"] != PARENT or arm not in ARMS:
            continue
        for metric, labels in (("tiny_recall", ("tiny",)), ("recall", ("tiny","other")),
                               ("fpr", ("normal",))):
            c = Counter()
            for size in labels:
                c.update(totals[ds,"A",size,arm])
            n = c["images"]
            check(n > 0 and r["transitions"][metric] == dict(
                n=n, rescued=c["recal_rescued"], lost=c["recal_lost"]), "S23 rescue counts")
            for prefix, field, record in (("fixed","fixed_alarm",r["fixed_threshold"]), ("recal","alarm",r)):
                diff = c[field] - c["reference_alarm"]
                sign = -1 if metric == "fpr" else 1
                check(diff == sign*(c[prefix+"_rescued"]-c[prefix+"_lost"])
                      and abs(100*diff/n - record[metric]["point"]) < 1e-10, "S23 point mismatch")
            checked += 1
    check(checked == 2 * len(ARMS) * 3, "incomplete S23 comparisons")
    return checked


def flatten(table, fields):
    for key, counts in sorted(table.items()):
        yield dict(zip(fields, key, strict=True), **counts)


def main(path):
    state = st.get(path)
    ids, table, parents, entries, proof = registry(state)
    values = read_rows(parents["R19"][3], ids, [PARENT], entries)
    values.update(read_rows(parents["R23"][3], ids, ARMS, entries))
    donors = donors_for(ids, table, values)
    details = st.get(st.path_for("S23", "out/details.json"))
    cuts = calibration(ids, values, details)
    model = parents["R01"][1]["config"]["model"]

    def load(sid):
        return read_a(sid, entries[sid], values[PARENT][sid]["merger_sha"], model)

    d, b, totals = collect(ids, values, donors, cuts, load, st.check_stop)
    check(sum(c["images"] for c in d.values()) == len(ids)
          and sum(c["images"] for c in b.values()) == len(ids)*len(ARMS), "missing audit rows")
    checked = verify(st.get(st.path_for("S23", "out/summary.json")), totals)
    folder = path.parent/"out"
    folder.mkdir()
    output(folder, "donors", flatten(d, (*STRATA, "donor_size", "cycle")))
    output(folder, "bins", flatten(b, (*STRATA, "arm")))
    write(folder/"summary.json", dict(images=len(ids), parent=PARENT, arms=ARMS,
          receipt=state["receipts"], samples=state["samples"], assignment=digest(table),
          cache_index=proof, verified_endpoints=checked, verified_thresholds=len(cuts)*len(METHODS),
          thresholds=[dict(dataset=k[0], product=k[1], cuts=t) for k,t in sorted(cuts.items())],
          totals=list(flatten(totals, ("dataset","role","recipient_size","arm"))),
          outputs={k: st.sha(folder/k) for k in ("donors.csv","bins.csv")}))
    print("verified", len(ids), "receivers and caches,", checked, "S23 endpoints", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
