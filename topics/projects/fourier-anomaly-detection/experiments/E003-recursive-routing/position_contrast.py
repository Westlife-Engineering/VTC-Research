"""G37. Replace middle-layer reference searches with within-cell contrasts on Q09."""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
import dual_memory as dm
import gate_replay as g
import layer_drop as ld
import map_store as maps
from paired import check, write
import reference_gate as ref
from runio import grouped, product, rows
import simple_gate as sg
import study as st
import two_cuts as cuts


MODES = ("aligned", "shift", "global", "raw")
HIGH = ld.HIGH
MOTHERS = {h: ld.MOTHERS["nom", h] for h in HIGH}
SPECS = {f"r37_{mode}_{h}": (mode, h) for mode in MODES for h in HIGH}
ARMS = list(SPECS)
SAMPLES = ["support", "A", "calibration"]
WITNESSES = {"p": "r10_p_within", "s": "r10_s_within"}
WITHIN = tuple(maps.FEATURES.index(f"within_{t}") for t in (8, 16, 24))
EXTRA = {"G15": list(dm.ARMS), "G17": sg.ARMS, "G18": list(cuts.ARMS),
         "G10": list(ref.LAYER_SPECS)}
PRED = [*dm.PARENTS, *EXTRA]
PARENTS = [*PRED, "D09", "Q09"]
OUTPUTS = list(ld.OUTPUTS)
CODE = ["position_contrast.py", "test_position_contrast.py", "POSITION_CONTRAST.md",
        "layer_drop.py", "test_layer_drop.py", "stage_layer_drop.py", "test_joint_diagnostics.py",
        "binary_inputs.py", "binary_gate.py", "gate_replay.py", "switches.py", "paired.py",
        "dual_memory.py", "joint_diagnostics.py", "low_action.py", "match_gate.py",
        "map_store.py", "support_pairs.py", "reference_gate.py", "simple_gate.py", "two_cuts.py"]


def validate(x, shape):
    check(x.dtype == np.float32 and x.shape == shape and x.size > 0
          and 0 <= x.min() and x.max() <= 2, "invalid FP32 distance field")


def templates(w):
    """Only support rows are inputs. Global pools all images AND cells within each tap."""
    validate(w, (len(w), 3, 576))
    aligned = np.median(w, axis=0).astype(np.float32)
    global_m = np.median(w, axis=(0, 2)).astype(np.float32)[:, None]
    return {"aligned": aligned, "shift": np.roll(aligned, 288, axis=1),
            "global": global_m, "raw": None}


def fields(a, w, centers):
    """Construct four counterfactual fields without moving a query or an A cell."""
    validate(a, (576,))
    validate(w, (3, 576))
    result = {}
    for mode in MODES:
        m = centers[mode]
        if mode == "raw":
            check(m is None, "raw uses no template")
            x = w
        else:
            validate(m, (3, 1 if mode == "global" else 576))
            x = np.abs(w - m)
        result[mode] = np.concatenate((a[None], x), axis=0)
    return result


def loo(a, w):
    """The merger argument already excludes self. Form each median from the other images."""
    n = len(w)
    check(n >= 2, "LOO requires two or more support images")
    validate(a, (n, 576))
    validate(w, (n, 3, 576))
    data = {k: np.empty((n, 4, 576), dtype=np.float32) for k in MODES}
    for i in range(n):
        centers = templates(np.delete(w, i, axis=0))
        for mode, field in fields(a[i], w[i], centers).items():
            data[mode][i] = field
    return data


def learn(a, aux):
    """Fit each no-mean gate separately. Reconstruct G10's two distinct PKB witnesses."""
    check(aux.dtype == np.float32 and aux.shape == (len(a), maps.FIELDS, 576), "Q09 support shape")
    w = np.take(aux, WITHIN, axis=1)
    centers = templates(w)
    train = loo(a, w)
    fitted, overview, witnesses, single = {}, {}, {}, None
    for mode, x in train.items():
        models, report = sg.learn(x)
        fitted[mode] = models["p"]
        norm, _ = fitted[mode]
        m = centers[mode]
        overview[mode] = dict(n=len(x), loo_sha=g.sha_array(x),
                              center_bytes=0 if m is None else m.nbytes,
                              center_sha=None if m is None else g.sha_array(m),
                              layers=ref.as_list(norm)["layers"], no_mean=report["p"]["no_mean"])
        if mode != "raw":
            continue
        for b, arm in WITNESSES.items():
            key, indices = ref.LAYER_SPECS[arm]
            layer = ref.join(a, aux, indices)
            check(key == b and np.array_equal(layer, np.take(x, sg.bg.KEEP[b], axis=1)),
                  "G10 within field definition")
            fit = models[b][0]
            check(ref.as_list(fit) == ref.as_list(ref.estimate(layer)), "G10 PKB fit")
            witnesses[arm] = dict(fields=[maps.FEATURES[i] for i in indices], nfit=len(x),
                                  normal_sha=g.sha_array(layer), kind=b, values=ref.as_list(fit))
        single = models["s"][0]
    check(single is not None, "missing raw PKB comparison")
    return (centers, fitted, single), dict(modes=overview, witnesses=witnesses)


def prepare(evidence):
    # Reuse the support order, certified bank, whole-image merger/tap LOO and G17 checks.
    parent, _ = ld.prepare(evidence)
    previous = st.get(st.path_for("G10", "out/fits.json"))
    locked = st.get(st.R / "bank/certified.json")["products"]
    check(parent.keys() == previous.keys() == locked.keys(), "support products")
    fits, audit = {}, {}
    for name, support in grouped(rows(["support"])).items():
        st.check_stop()
        src = st.R / "bank" / name / "normal.npy"
        check(st.sha(src) == locked[name], "normal file drift")
        a = np.load(src, allow_pickle=False)[:, 0]
        aux = np.stack([evidence.read(item, shortcut=True)["aux"] for item in support])
        fits[name], report = learn(a, aux)
        old = previous[name]
        ids = st.digest([item["id"] for item in support])
        check(ids == old["ids"] and len(support) == old["n"]
              and all(old["arms"][arm] == row for arm, row in report["witnesses"].items()),
              "G10 support order, maps or PKB drift")
        audit[name] = dict(report, n=len(support), ids=ids, merger_loo_sha=g.sha_array(a),
                           within_sha=g.sha_array(np.take(aux, WITHIN, axis=1)))
    check(fits.keys() == parent.keys(), "missing support fit")
    return parent, fits, audit


def registry(state):
    cfg = state["config"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["name"] == "G37"
          and cfg["program"] == "position_contrast.py" and cfg["kind"] == "replay"
          and cfg["parents"] == PARENTS and cfg["pred"] == PRED and cfg["arms"] == ARMS
          and cfg["samples"] == SAMPLES and sorted(cfg["outputs"]) == sorted(OUTPUTS),
          "G37 design")
    samples = state["samples"]
    check(samples == {s: st.sha(st.manifest(s)) for s in SAMPLES}, "sample drift")
    query = {s: samples[s] for s in ("A", "calibration")}
    reg = {t: st.info(t) for t in (*EXTRA, "D09", "Q09")}
    base = reg["G15"][1]
    ids, specs = dm.registry(base)
    check(base["samples"] == query
          and state["parents"] == base["parents"] + [r[0].name for r in reg.values()]
          and state["receipts"] == {**base["receipts"], **{k: v[2]["receipt"] for k, v in reg.items()}},
          "G37 parent run or receipt")
    for tag, (_, frozen, _, paths) in reg.items():
        roles = ({"support": samples["support"]} if tag == "D09" else
                 query if tag in ("G15", "G18") else samples)
        src = frozen["config"]
        check(frozen["samples"] == roles and src["name"] == tag, "parent samples")
        for t, receipt in frozen.get("receipts", {}).items():
            if t in PARENTS:
                check(state["receipts"][t] == receipt, "parent lineage drift")
        if tag in EXTRA:
            arms = st.get(st.path_for(tag, "out/summary.json"))["arms"]
            check(paths and arms == EXTRA[tag], "parent output arms")
            specs[tag] = paths, arms
    r10 = reg["G10"][1]["config"]
    check(r10["program"] == "reference_gate.py" and r10["maps"] == "Q09"
          and r10["parents"] == ["R01", "G06", "D01", "D09", "Q09"]
          and reg["G17"][1]["config"]["parents"] == sg.PARENTS
          and reg["G18"][1]["config"]["parents"] == cuts.PARENTS, "gate ancestry")
    root = st.TASKS / base["parents"][0]
    index = root / "cache_index.json"
    stamp = st.get(root / "review.json")["details"]["cache_index"]
    check(st.sha(index) == stamp and reg["Q09"][1]["config"]["prompt_source"] == root.name,
          "Q09 prompt ancestry")
    prompts = st.get(index)
    check(prompts.keys() == ids.keys(), "R01 prompt IDs")
    return ids, specs, prompts, stamp


def aligned(ids, specs):
    streams = {t: ld.stream(specs[t], ids) for t in PRED}
    base = dm.align(*(streams[t] for t in dm.PARENTS))
    seen = set()
    for (sid, *physical), *others in zip(base, *(streams[t] for t in EXTRA), strict=True):
        check(sid not in seen and all(key == sid for key, _ in others), "query alignment")
        seen.add(sid)
        yield ids[sid], (*physical, *(block for _, block in others))
    check(seen == ids.keys(), "query coverage")


def verify(item, full, parent, blocks):
    original, binary, trajectory, low, g15, g17, g18, _ = blocks
    prior, models, _ = parent
    g.verify_parents(original, full, prior)
    gates = {k: binary[f"b6_{k}_bin"] for k in ld.sw.GATES}
    check(g15 == {r["arm"]: r for r in dm.derive(item, original, binary, trajectory, low)}, "G15 drift")
    check(g17 == {r["arm"]: r for r in sg.derive(full, models, original, gates, Counter())}, "G17 drift")
    check(g18 == {r["arm"]: r for r in cuts.combine(original, trajectory, g17)}, "G18 drift")
    return {**g17, **g18}


def derive(item, full, aux, parent, fit, blocks, counts):
    original, trajectory, g10 = blocks[0], blocks[2], blocks[-1]
    mothers = verify(item, full, parent, blocks)
    centers, fitted, single = fit
    # Only these four maps enter a new decision. The rest verify the source versions.
    inputs = fields(full[0], np.take(aux, WITHIN, axis=0), centers)
    for b, arm in WITNESSES.items():
        raw = ref.join(full[0], aux, ref.LAYER_SPECS[arm][1])
        check(np.array_equal(raw, np.take(inputs["raw"], sg.bg.KEEP[b], axis=0)), "G10 query maps")
        norm = fitted["raw"][0] if b == "p" else single
        check(ref.emit(arm, raw, norm, original) == g10[arm], "G10 within PKB prediction")
    for mode, x in inputs.items():
        choice = ld.decide(x, fitted[mode])
        if mode == "raw":
            prior = g10[WITNESSES["p"]]
            check(choice["pkb"] == (prior["branch"] == "H", prior["signals"]), "PKB arithmetic")
        high, signals = choice["nom"]
        signature = g.sha_array(x)
        for h, mother in MOTHERS.items():
            base = mothers[mother]
            action = HIGH[h] if high else bi.LOW
            owner = "R12" if action == dm.jd.JOINT else "R01"
            source = (trajectory if owner == "R12" else original)[action]
            arm = f"r37_{mode}_{h}"
            row = bi.copy_action(source, arm, high, action, signals)
            row.update(maps_sha=signature, parent_arm=mother, parent_branch=base["branch"],
                       action_source=owner,
                       readout_source="R01" if row["readout_arm"].startswith("@R01/") else owner)
            if row["branch"] == base["branch"]:
                check(all(row[k] == base[k] for k in bi.SOURCE), "unchanged branch readout drift")
            counts[item["dataset"], item["product"], item["role"], arm, base["branch"], row["branch"]] += 1
            yield row


def main(path):
    state = st.get(path)
    ids, specs, prompts, stamp = registry(state)
    out = path.parent / "out"
    counts = Counter()
    with maps.Evidence("Q09") as evidence, bi.Replay(out, ARMS) as replay:
        parents, fits, report = prepare(evidence)
        write(out / "fits.json", report)
        for i, (item, blocks) in enumerate(aligned(ids, specs)):
            if i % 500 == 0:
                st.check_stop()
                print(i, flush=True)
            name = product(item)
            full = ld.query_maps(evidence, item, prompts[item["id"]], blocks[0][g.P61], report[name]["n"])
            aux = evidence.read(item, shortcut=True)["aux"]
            replay.emit(item, derive(item, full, aux, parents[name], fits[name], blocks, counts))
    transitions = [dict(dataset=d, product=p, role=r, arm=a, parent_branch=b, branch=c, n=n)
                   for (d, p, r, a, b, c), n in sorted(counts.items())]
    check(sum(counts.values()) == len(ids) * len(ARMS), "missing dispatches")
    replay.finish(state, transitions=transitions, cache_index=stamp, maps="Q09",
                  threshold=g.old.RISK_THRESHOLD, mothers=MOTHERS, witnesses=WITNESSES,
                  original_checks=len(ids) * len(MOTHERS), g10_checks=len(ids) * len(WITNESSES),
                  new_forwards=0)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
