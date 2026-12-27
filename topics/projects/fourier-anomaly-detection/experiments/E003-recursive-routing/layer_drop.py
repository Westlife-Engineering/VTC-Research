"""G30. Refit a one-tap deletion on whole-image LOO and dispatch three recorded actions."""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
from control import digest
import dual_memory as dm
import gate_replay as g
import map_store as maps
import paired
from paired import check
from runio import grouped, product, rows
import simple_gate as sg
import study as st
import support_pairs as sp
import switches as sw
import two_cuts as cuts


DROPS = ("no16", "no24", "no8")
KEEP = {"all": (0,1,2,3), **{k:g.LAYERS[k] for k in DROPS}}
MODES = {"pkb":"pkb", "nom":"no_mean"}
HIGH = {"ub":bi.HIGH, "j":dm.jd.JOINT}
MOTHERS = {("pkb","ub"):"b6_p_bin", ("nom","ub"):"e17_p_no_mean",
           ("pkb","j"):"m15_p_lf_j", ("nom","j"):"c18_p_j"}
ALIAS = "b6_h_bin"
PRED = [*dm.PARENTS,"G02","G15","G17","G18"]
PARENTS = [*PRED,"D09","Q09"]
OUTPUTS = ["predictions.jsonl","summary.json","audit.json","fits.json"]


def arm(drop, mode, high):
    if drop == "all":
        return MOTHERS[mode,high]
    if (drop,mode,high) == ("no24","pkb","ub"):
        return ALIAS
    return f"r30_{drop}_{mode}_{high}"


SPECS = {arm(d,m,h):(d,m,h) for d in DROPS for m,h in MOTHERS}
ARMS = [a for a in SPECS if a != ALIAS]


def learn(normal):
    """Fit both scalar gates, retaining the original layer order after each deletion."""
    check(normal.dtype == np.float32 and normal.ndim == 3 and normal.shape[1:] == (4,576)
          and len(normal) >= 2 and 0 <= normal.min() and normal.max() <= 2, "invalid LOO")
    original = g.prepare(normal)
    full, report = sg.learn(normal)
    models, audit = {"all":full["p"]}, {}
    check(sg.bg.KEEP["h"] == (0,1,2), "three-layer slot changed")
    for drop, keep in KEEP.items():
        train = np.take(normal, keep, axis=1)
        if drop != "all":
            # G17's h fit reads exactly columns 0..2 of its four-slot API.
            # Use an unused empty fourth slot. It never enters the chosen fit.
            slots = np.zeros_like(normal)
            slots[:,:3] = train
            models[drop] = sg.learn(slots)[0]["h"]
        layer, stats = models[drop]
        prior = original[drop]
        z = g.old.standardize(train.astype(float),prior["layers"]).mean(1)
        values = sg.raw(z)
        check(np.array_equal(values["pkb"],g.old.pooled_risk(z)[0]), "PKB arithmetic")
        for key in ("layers","PKB0131"):
            check(all(np.array_equal(x,y) for x,y in zip(layer[key],prior[key],strict=True)),
                  "historical layer or PKB fit")
        detail = {}
        for name in MODES.values():
            mad = stats[name]["mad"]
            check(all(np.array_equal(x,y) for x,y in
                      zip(mad,g.old.location_scale(values[name]),strict=True)), "pooled fit")
            flags,_ = sg.classify(stats[name],values[name])
            detail[name] = dict(mad=[x.tolist() for x in mad], high=int(flags.sum()))
        audit[drop] = dict(keep=keep, support=len(normal), loo_sha=g.sha_array(train),
                           layers=[x.tolist() for x in layer["layers"]], gates=detail)
    return (original,full,models), report, audit


def prepare(evidence):
    meta = st.get(st.path_for("D09","out/summary.json"))
    products = meta["products"]
    fitted, report, audit = {}, {}, {}
    cert = st.R/"bank/certified.json"
    check(st.sha(cert) == meta["certificate"], "support certificate")
    locked = st.get(cert)["products"]
    for name, support in grouped(rows(["support"])).items():
        st.check_stop()
        root, source = st.R/"bank"/name, products[name]
        n = len(support)
        check(n == source["n"] and st.sha(root/"verified.json") == source["source"]
              and st.sha(root/"normal.npy") == source["normal"] == locked[name], "D09 provenance")
        bank = st.get(root/"verified.json")
        check(bank["product"] == name and bank["revision"] == g.MODEL
              and len(bank["refs"]) == n, "support bank")
        for j,(row,ref) in enumerate(zip(support,bank["refs"],strict=True)):
            q = evidence.index[row["id"]]
            check(row["id"] == ref["id"] and row["sha256"] == ref["image"] == q["image"]
                  and q["role"] == "support" and q["key"] == name and q["support_index"] == j
                  and q["visual"] == ref["visual_hash"], "support order")
        normal = np.load(root/"normal.npy",allow_pickle=False)
        check(st.sha(root/"loo_pairs.npy") == bank["files"]["loo_pairs.npy"]["sha"], "merger receipt")
        merger = np.load(root/"loo_pairs.npy",allow_pickle=False)
        idx = np.arange(n)
        check(merger.shape == (n,n,576) and merger.dtype == np.float32, "merger matrix")
        merger[idx,idx] = np.inf
        check(np.array_equal(merger.min(1),normal[:,0]), "whole-image merger LOO")
        for i,tap in enumerate(sp.TAPS,1):
            src = st.path_for("D09",f"out/{name}/tap{tap}.npy")
            check(st.sha(src) == source["taps"][str(tap)]["sha"], "D09 distance receipt")
            d = np.load(src,allow_pickle=False)
            check(d.shape == (n,n,2304) and np.isposinf(d[idx,idx]).all()
                  and np.array_equal(sp.pool(d,idx,idx),normal[:,i]), "whole-image tap LOO")
        fitted[name], report[name], audit[name] = learn(normal)
    check(fitted.keys() == products.keys() == locked.keys() and len(fitted) == 27
          and report == st.get(st.path_for("G17","out/fits.json")), "support population or G17 fits")
    return fitted, audit


def decide(field, model):
    layer, stats = model
    z = g.old.standardize(field.astype(float)[None],layer["layers"]).mean(1)
    raw = sg.raw(z)
    choices = {}
    for mode,key in MODES.items():
        high, risk = sg.classify(stats[key], raw[key])
        score = float(risk[0])
        check(bool(high[0]) == (score >= g.old.RISK_THRESHOLD), "risk threshold drift")
        choices[mode] = bool(high[0]), {"PKB0131" if mode == "pkb" else "gate_value":score}
    return choices


def historical(name, raw_gate, disagreement, original, row):
    """G02 predates maps_sha/signals. Rebuild and compare every key it actually wrote."""
    branch, action, x = g.resolve(raw_gate,disagreement)
    src = original[action]
    expected = dict(arm="r_"+name, branch=branch, action=action, x=x,
                    **{k:src[k] for k in ("id","role","k","readout_arm","visual_hash","order",*g.READOUT)})
    check(row == expected, "G02 action, order or readout drift")
    return branch in ("B","U")


def dispatch(drop, mode, high, choice, signature, original, trajectory):
    flag, signals = choice
    action = HIGH[high] if flag else bi.LOW
    owner = "R12" if action == dm.jd.JOINT else "R01"
    physical = (trajectory if owner == "R12" else original)[action]
    result = bi.copy_action(physical,arm(drop,mode,high),flag,action,signals)
    result.update(maps_sha=signature, parent_arm=MOTHERS[mode,high], action_source=owner,
                  readout_source="R01" if result["readout_arm"].startswith("@R01/") else owner)
    return result


def witness(result, prior):
    keys = (*bi.SOURCE,"arm","branch","signals","action","x")
    check(all(result[k] == prior[k] for k in keys), "binary parent mismatch")
    # G15 carries gate_arm and sources, but stores no maps_sha.
    if prior["arm"] == "m15_p_lf_j":
        check(prior["gate_arm"] == "b6_p_bin", "G15 gate binding")
    else:
        check(result["maps_sha"] == prior["maps_sha"], "binary field mismatch")


def derive(rec, full, fits, blocks, counts):
    original, binary, trajectory, low, old, g15, g17, g18 = blocks
    prior, all_fits, models = fits
    check(g15 == {r["arm"]:r for r in dm.derive(rec,original,binary,trajectory,low)}, "G15 drift")
    gates = {b:binary[f"b6_{b}_bin"] for b in sw.GATES}
    check(g17 == {r["arm"]:r for r in sg.derive(full,all_fits,original,gates,Counter())}, "G17 drift")
    check(g18 == {r["arm"]:r for r in cuts.combine(original,trajectory,g17)}, "G18 drift")
    anchors = {**binary, **g15, **g17, **g18}
    _, disagreement = g.verify_parents(original,full,prior)
    for name, keep in KEEP.items():
        field = np.take(full,keep,axis=0)
        signature = g.sha_array(field)
        choices = decide(field,models[name])
        raw_gate = g.classify(full,prior[name],keep,False)
        check(raw_gate[2]["PKB0131"] == choices["pkb"][1]["PKB0131"], "PKB score drift")
        if name != "all":
            high = historical(name,raw_gate,disagreement,original,old["r_"+name])
            check(high == choices["pkb"][0], "G02 low/high drift")
        for mode, suffix in MOTHERS:
            result = dispatch(name,mode,suffix,choices[mode],signature,original,trajectory)
            a = result["arm"]
            if name == "all" or a == ALIAS:
                witness(result, anchors[a])
            if name == "all":
                continue
            parent = anchors[result["parent_arm"]]
            unchanged = result["branch"] == parent["branch"]
            if unchanged:
                check(all(result[k] == parent[k] for k in bi.SOURCE), "same branch, different action evidence")
            counts[rec["dataset"],rec["role"],a,parent["branch"],result["branch"]] += 1
            if a != ALIAS:
                yield result


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["name"] == "G30"
          and cfg["parents"] == PARENTS and cfg["pred"] == PRED and cfg["arms"] == ARMS
          and cfg["kind"] == "replay" and cfg["samples"] == ["support","A","calibration"]
          and sorted(cfg["outputs"]) == sorted(OUTPUTS), "G30 configuration")
    check(state["samples"] == {k:st.sha(st.manifest(k)) for k in cfg["samples"]}, "manifest drift")
    query = {k:state["samples"][k] for k in ("A","calibration")}
    reg = {k:st.info(k) for k in ("G02","G15","G17","G18","D09","Q09")}
    # G15's registry validates the protocol and receipts of R01, G06, R12 and G11.
    base = reg["G15"][1]
    ids, specs = dm.registry(base)
    check(base["samples"] == query and state["parents"] == base["parents"]+[r[0].name for r in reg.values()]
          and state["receipts"] == {**base["receipts"], **{k:v[2]["receipt"] for k,v in reg.items()}},
          "parent identity")
    for tag, (_, frozen, _, files) in reg.items():
        wanted = ({"support":state["samples"]["support"]} if tag == "D09" else
                  state["samples"] if tag in ("Q09","G17") else query)
        check(frozen["samples"] == wanted and frozen["config"]["name"] == tag, "wrong source roles")
        for parent, hash_ in frozen.get("receipts",{}).items():
            if parent in PARENTS:
                check(hash_ == state["receipts"][parent], "divergent lineage")
        if tag in PRED:
            arms = st.get(st.path_for(tag,"out/summary.json"))["arms"]
            expected = {"G02":g.ARMS, "G15":list(dm.ARMS), "G17":sg.ARMS, "G18":list(cuts.ARMS)}
            check(files and arms == expected[tag], "wrong historical arms")
            specs[tag] = files, arms
    check(reg["G02"][1]["config"]["parents"] == ["R01"]
          and reg["G17"][1]["config"]["parents"] == sg.PARENTS
          and reg["G18"][1]["config"]["parents"] == cuts.PARENTS, "unexpected gate ancestry")
    root = st.TASKS/base["parents"][0]
    index = root/"cache_index.json"
    proof = st.get(root/"review.json")["details"]["cache_index"]
    check(st.sha(index) == proof and reg["Q09"][1]["config"]["prompt_source"] == root.name,
          "Q09 cache source")
    prompts = st.get(index)
    check(prompts.keys() == ids.keys(), "cache ID coverage")
    return ids, specs, prompts, proof


def stream(spec, ids):
    files, arms = spec
    for sid,group in sw.blocks(files,arms):
        check(sid in ids and list(group) == arms
              and all(r["role"] == ids[sid]["role"] for r in group.values()), "source order or role")
        yield sid, group


def aligned(ids, specs):
    readers = {tag:stream(specs[tag],ids) for tag in PRED}
    base = dm.align(*(readers[t] for t in dm.PARENTS))
    others = [readers[t] for t in PRED[len(dm.PARENTS):]]
    seen = set()
    for (sid,*group), *rest in zip(base,*others,strict=True):
        check(sid not in seen and all(i == sid for i,_ in rest), "source ID alignment")
        seen.add(sid)
        yield ids[sid], [*group, *(x for _,x in rest)]
    check(seen == ids.keys(), "incomplete query coverage")


def query_maps(evidence, item, entry, baseline, n):
    sid = item["id"]
    meta = evidence.index[sid]
    signature = {k:baseline[k] for k in g.SIGNATURE}
    check(meta["id"] == entry["id"] == sid and entry["image"] == item["sha256"]
          and signature == entry["signature"] and meta["signature"] == digest(signature)
          and meta["visual"] == baseline["visual_hash"] and meta["cached"] == entry["file"]
          and meta["n"] == n and meta["support_index"] is None, "Q09 input identity")
    full = maps.expand(evidence.read(item,full=True)["maxima"])
    check(meta["maps"] == g.sha_array(full) == baseline["maps_sha"], "Q09 expansion mismatch")
    return full


def main(path):
    state = st.get(path)
    ids, specs, prompts, proof = registry(state)
    out = path.parent/"out"
    counts = Counter()
    with maps.Evidence("Q09") as evidence, bi.Replay(out,ARMS) as replay:
        fitted, audit = prepare(evidence)
        paired.write(out/"fits.json",audit)
        for i,(item,blocks) in enumerate(aligned(ids,specs)):
            if i % 500 == 0:
                st.check_stop()
                print(i,flush=True)
            name = product(item)
            full = query_maps(evidence,item,prompts[item["id"]],blocks[0][g.P61],audit[name]["all"]["support"])
            replay.emit(item,derive(item,full,fitted[name],blocks,counts))
    transitions = [dict(dataset=d,role=r,arm=a,parent_branch=b,branch=c,n=n)
                   for (d,r,a,b,c),n in sorted(counts.items())]
    check(sum(counts.values()) == len(ids)*len(SPECS), "missing dispatches")
    replay.finish(state, threshold=g.old.RISK_THRESHOLD, cache_index=proof, transitions=transitions,
                  parents_checked=list(MOTHERS.values()), parent_checks=len(ids)*len(MOTHERS),
                  historical_checks=len(ids)*len(DROPS), alias=ALIAS, alias_checks=len(ids),
                  new_forwards=0, order=list(SPECS))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
