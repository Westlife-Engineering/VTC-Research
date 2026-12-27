"""R02 CPU-only replay of P61 gates on verified R01 potential actions, K=192."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
from itertools import groupby
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

import paired
from paired import check

HERE = Path(__file__).resolve().parent
POLICY = HERE.parents[2]/"efficient-industrial-vtc/experiments/E001-lightweight-routing/bank/policy.py"
POLICY_SHA = "f54dd69106673bb0e56a2eb36c9949be352d94b9de38be3be020ec25dbbe6ebf"
MODEL = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
check(paired.digest(POLICY)["sha256"] == POLICY_SHA, "policy drift")
spec = importlib.util.spec_from_file_location("historical_policy", POLICY)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

P61, MERGER = "P61-160510", "merger-only"
ACTIONS = (old.LOW_FIXED, old.LOW_LINEAR, old.SIDE, old.UP_RANK, old.UP_BASE)
PARENTS = {"p": P61, "m": MERGER}
INTERVENTIONS = ("lf", "ll", "ur", "ub", "bu", "bb")
LAYERS = {"no8": (0, 2, 3), "no16": (0, 1, 3), "no24": (0, 1, 2),
          "8": (0, 1), "16": (0, 2), "24": (0, 3), "m": (0,)}
ARMS = [f"{k}_{j}" for k in PARENTS for j in INTERVENTIONS] + [
    f"{mode}_{key}" for mode in ("z", "r") for key in LAYERS if (mode, key) != ("r", "m")]
MAP_KEYS = ("a", "layer8", "layer16", "layer24")
SIGNATURE = ("grid", "n", "text_rows", "visual_hash", "mask_hash", "ids_hash", "position_hash_full")
READOUT = ("score", "yes", "no", "selected", "position_hash", "hit", "defect", "coverage")


def sha_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def stats(normal, keep):
    """Fit retained layers and risk distribution using only normal support LOO maps."""
    x = np.asarray(np.take(normal, keep, axis=1), float)
    layer = old.location_scale(x, (0, 2))
    risk, low = old.pooled_risk(old.standardize(x, layer).mean(1))
    return dict(layers=layer, PKB0131=old.location_scale(risk), MS0297=old.location_scale(low))


def prepare(normal):
    check(normal.dtype == np.float32 and normal.shape[1:] == (4, 576) and
          np.isfinite(normal).all() and len(normal) >= 2, "invalid LOO maps")
    fitted = {k: stats(normal, ids) for k, ids in LAYERS.items()}
    fitted["all"] = stats(normal, range(4))
    for k, values in (("all", normal), ("m", normal[:, :1])):
        reference = old.fit(values)
        for key in reference:
            check(np.array_equal(fitted[k][key], reference[key]), f"fit mismatch {k}/{key}")
    return fitted


def classify(maps, fit, keep, zero):
    """Generalized policy. Zero filling happens after per-layer standardization."""
    x = maps if zero else np.take(maps, keep, axis=0)
    z = old.standardize(np.asarray(x, float)[None], fit["layers"])
    if zero:
        z[:, [j for j in range(4) if j not in keep]] = 0
    raw, aux = old.pooled_risk(z.mean(1))
    risk = float((old.standardize(raw, fit["PKB0131"]) / old.MAD_TO_SD)[0])
    signals = dict(PKB0131=risk)
    if risk < old.RISK_THRESHOLD:
        low = float((old.standardize(aux, fit["MS0297"]) / old.MAD_TO_SD)[0])
        signals["MS0297"] = low
        return "L", old.LOW_FIXED if low >= old.LOW_SWITCH else old.LOW_LINEAR, signals
    focus = z[:, 1:].mean(1) if z.shape[1] > 1 else z[:, 0]
    mass = np.cumsum(np.sort(np.maximum(focus, 0), axis=1)[:, ::-1], axis=1, dtype=float)[0]
    cp = float(mass[47] / mass[191]) if mass[191] > 0 else 0.0
    signals["CP31"] = cp
    return ("U", None, signals) if cp >= old.CONCENTRATION_THRESHOLD else ("B", old.SIDE, signals)


def disagreement(rows):
    left = rows[old.UP_RANK]["order"][:178]
    right = rows[old.UP_BASE]["order"][:178]
    return len(set(left) - set(right))


def resolve(base, x, mode=None):
    """Return new branch, executed action, and prefix difference only for active dual-track paths."""
    b, action, _ = base
    if b == "L" and mode in ("lf", "ll"):
        action = old.LOW_FIXED if mode == "lf" else old.LOW_LINEAR
    elif b == "U" and mode in ("ur", "ub"):
        action = old.UP_RANK if mode == "ur" else old.UP_BASE
    elif b == "B" and mode == "bu":
        b, action = "U", None
    elif b == "B" and mode == "bb":
        action = old.UP_BASE
    if action is None:
        check(b == "U", "dual track outside U")
        return b, old.UP_BASE if x >= 4 else old.UP_RANK, x
    return b, action, None


def verify_parents(rows, maps, fitted):
    x = disagreement(rows)
    gates = {}
    for prefix, key, keep in (("p", "all", range(4)), ("m", "m", (0,))):
        r = rows[PARENTS[prefix]]
        data = maps[:len(keep)]
        gate = classify(maps, fitted[key], keep, False)
        check(gate == old.policy(data, fitted[key], 192), f"policy mismatch {prefix}")
        b, action, value = resolve(gate, x)
        check((b, action, value) == (r["branch"], r["action"], r["x"])
              and r["signals"] == gate[2] and r["maps_sha"] == sha_array(data),
              f"parent dispatch mismatch {prefix}")
        check(all(r[k] == rows[action][k] for k in (*READOUT, "order")), f"parent action mismatch {prefix}")
        check(r["steps"] == (370 if b == "U" else 192), f"parent step mismatch {prefix}")
        gates[prefix] = gate
    return gates, x


def counterfactual(arm, gates, x, maps, fitted):
    mode, key = arm.split("_")
    if mode in PARENTS:
        return PARENTS[mode], resolve(gates[mode], x, key)
    fit = fitted["all"] if mode == "z" else fitted[key]
    gate = classify(maps, fit, LAYERS[key], mode == "z")
    return P61, resolve(gate, x)


def read_cache(path, record, index, bank_hash):
    # The hash covers all fields. Recompute the visual digest and original M-RoPE directly on CPU.
    import torch
    from safetensors import safe_open
    sid = record["id"]
    check(index["id"] == sid and index["image"] == record["sha256"]
          and paired.digest(path)["sha256"] == index["file"], f"cache drift {sid}")
    with safe_open(path, framework="pt", device="cpu") as archive:
        check(archive.metadata() == dict(id=sid, bank=bank_hash, model=MODEL), f"cache metadata {sid}")
        query = archive.get_tensor("query")
        check(query.dtype == torch.bfloat16 and query.shape == (576, 3584), "bad visual grid")
        ids, pos, mask, qpos = [archive.get_tensor(k).numpy() for k in ("inputs", "pos", "mask", "qpos")]
        maps = np.stack([archive.get_tensor(k).numpy() for k in MAP_KEYS])
        signature = dict(grid=[24,24], n=576, text_rows=37, ids_hash=sha_array(ids),
                         mask_hash=sha_array(mask), position_hash_full=sha_array(pos),
                         visual_hash=sha_array(query.view(torch.uint8).numpy()))
    check(signature == index["signature"] and pos.shape == (3, 1, 613)
          and mask.shape == ids.shape == (1, 613) and np.all(mask == 1)
          and qpos.shape == (576,) and np.all(np.diff(qpos) == 1)
          and np.array_equal(np.flatnonzero(ids[0] == 151655), qpos), f"cache prompt mismatch {sid}")
    check(maps.shape == (4, 576) and maps.dtype == np.float32 and np.isfinite(maps).all(),
          f"invalid maps {sid}")
    return maps, pos, qpos, signature


def verify_image(record, rows, pos, qpos, signature):
    sid = record["id"]
    for a in (*PARENTS.values(), *ACTIONS):
        r = rows[a]
        check((sid, record["role"], record["sha256"]) == (r["id"], r["role"], r["sha256"])
              and r["arm"] == a and all(r[k] == signature[k] for k in SIGNATURE), f"input mismatch {sid}/{a}")
        if a in ACTIONS:
            check(a == r["action"], f"wrong fixed action {sid}/{a}")
        sel = r["selected"]
        check(r["k"] == len(sel) == len(r["order"]) == 192 and sel == sorted(set(r["order"]))
              and all(type(i) is int for i in r["order"]) and 0 <= sel[0] <= sel[-1] < 576,
              f"order or budget mismatch {sid}/{a}")
        live = np.ones(613, bool)
        live[qpos] = False
        live[qpos[sel]] = True
        check(r["position_hash"] == sha_array(pos[:, :, live]), f"position mismatch {sid}/{a}")
        src = rows[r["readout_arm"]]
        check(src["arm"] == src["readout_arm"] and all(src[k] == r[k] for k in (*SIGNATURE, *READOUT))
              and math.isfinite(r["score"]) and r["score"] == r["yes"]-r["no"], f"readout mismatch {sid}/{a}")


def replay(record, rows, cached, fitted, arms, out, groups):
    maps, pos, qpos, signature = cached
    verify_image(record, rows, pos, qpos, signature)
    gates, x = verify_parents(rows, maps, fitted)
    for name in arms:
        parent, (branch, action, value) = counterfactual(name, gates, x, maps, fitted)
        original, source = rows[parent], rows[action]
        result = dict(id=record["id"], role=record["role"], arm=name, branch=branch, action=action,
                      x=value, readout_arm=source["readout_arm"], k=192,
                      **{k: source[k] for k in (*READOUT, "order", "visual_hash")})
        out.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n")
        # Use the original group ID, even if its images were assigned to different shards.
        group = (record["dataset"], record["role"], record["product"], record["group_id"])
        groups[group][name, parent].append((
            record["id"], paired.label(record), original["branch"], original["action"], branch, action,
            original["selected"] != source["selected"], original["score"] != source["score"]))


CHANGES = ("branch", "action", "selection", "score")
FIELDS = ("id", "size", "parent_branch", "parent_action", "branch", "action",
          "selection_changed", "score_changed")


def measures():
    return Counter(images=0, groups=0, **{k+suffix: 0 for k in CHANGES
                                         for suffix in ("_changes", "_changed_groups")})


def count_group(counter, rows):
    """Rows cover one original group, optionally filtered to a subpopulation or a transition."""
    if not rows:
        return
    counter.update(images=len(rows), groups=1)
    for k in CHANGES:
        n = sum(r[k+"_changed"] for r in rows)
        counter[k+"_changes"] += n
        counter[k+"_changed_groups"] += int(n > 0)


def summarize(groups, group_file, action_file):
    all_rows = defaultdict(measures)
    endpoints = defaultdict(dict)
    transitions = defaultdict(measures)
    for (ds, role, prod, gid), per_arm in sorted(groups.items()):
        for (arm, parent), batch in sorted(per_arm.items()):
            meta = dict(dataset=ds, role=role, product=prod, arm=arm, parent=parent)
            rows = [dict(zip(FIELDS, row, strict=True)) for row in sorted(batch)]
            by_action = defaultdict(list)
            key = ds, role, arm, parent
            counts = all_rows[key]
            for r in rows:
                r["branch_changed"] = r["parent_branch"] != r["branch"]
                r["action_changed"] = r["parent_action"] != r["action"]
                counts["branch_"+r["branch"]] += 1
                counts["action_"+r["action"]] += 1
                move = (r["size"], r["parent_branch"], r["parent_action"], r["branch"], r["action"])
                by_action[move].append(r)
            count_group(counts, rows)
            strata = ({"normal_calibration": ("normal",)} if role == "calibration" else
                      {"tiny_recall": ("tiny",), "recall": ("tiny", "other"), "fpr": ("normal",)})
            for endpoint, sizes in strata.items():
                sub = endpoints[key].setdefault(endpoint, measures())
                count_group(sub, [r for r in rows if r["size"] in sizes])
            for move, members in by_action.items():
                count_group(transitions[(ds, role, prod, arm, parent, *move)], members)
            group_file.write(json.dumps(dict(**meta, group_id=gid, members=rows),
                                        ensure_ascii=False, separators=(",", ":"))+"\n")
    for key, counts in sorted(transitions.items()):
        ds, role, prod, a, b, size, old_branch, old_action, branch, action = key
        line = dict(dataset=ds, role=role, product=prod, arm=a, parent=b, size=size,
                    parent_branch=old_branch, parent_action=old_action, branch=branch, action=action, **counts)
        action_file.write(json.dumps(line, ensure_ascii=False, separators=(",", ":"))+"\n")
    return [dict(dataset=k[0], role=k[1], arm=k[2], parent=k[3], endpoints=endpoints[k], **v)
            for k,v in sorted(all_rows.items())]


def main(file):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only entry")
    from study import info, get, R, manifest, sha
    state = get(file)
    cfg = state["config"]
    check(cfg["pred"] == ["R01"] and set(cfg["samples"]) == {"A", "calibration"}, "wrong sources")
    arms = cfg.get("arms", ARMS)
    check(arms and len(set(arms)) == len(arms) and set(arms) <= set(ARMS), "bad replay arms")
    root, frozen, status, paths = info("R01")
    source = frozen["config"]
    check(root.name in state["parents"] and state["receipts"]["R01"] == status["receipt"]
          and source["model"] == MODEL and source["k"] == 192 and source["write_cache"]
          and source["size"] == 672 and not source["cache_run"] and source["backend"] == "sdpa"
          and source["dtype"] == "BF16" and not source["tf32"]
          and source["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753"
          and frozen["samples"] == state["samples"], "wrong R01 protocol")
    ids = paired.manifests(manifest("A"), manifest("calibration"))
    index_path = root/"cache_index.json"
    check(sha(index_path) == get(root/"review.json")["details"]["cache_index"], "unverified cache index")
    index = get(index_path)
    check(set(index) == set(ids), "cache ID drift")
    cert = R/"bank/certified.json"
    check(sha(cert) == frozen["assets"][str(cert)], "LOO receipt drift")
    expected = get(cert)["products"]
    fitted, banks = {}, {}
    for ds, prod in sorted({paired.product(s) for s in ids.values()}):
        key = ds+"/"+prod
        directory = R/"bank"/key
        check(sha(directory/"normal.npy") == expected[key], f"support drift {key}")
        fitted[key] = prepare(np.load(directory/"normal.npy", allow_pickle=False))
        bank = get(directory/"verified.json")
        check(bank["product"] == key and bank["revision"] == MODEL, f"bank identity {key}")
        banks[key] = bank["files"]["bank.safetensors"]["sha"]
    out = Path(file).parent/"out"
    out.mkdir(exist_ok=False)
    seen, groups = set(), defaultdict(lambda: defaultdict(list))
    with (out/"predictions.jsonl").open("x") as f:
        for path in paths:
            check(Path(path).name == "predictions.jsonl", "unexpected R01 file")
            for sid, block in groupby(paired.records([path]), key=lambda r: r["id"]):
                check(sid in ids and sid not in seen, f"duplicate or unknown {sid}")
                seen.add(sid)
                items = list(block)
                check([r["arm"] for r in items] == source["arms"], f"R01 missing arms {sid}")
                record = ids[sid]
                product = "/".join(paired.product(record))
                key = hashlib.sha256(sid.encode()).hexdigest()
                cache = R/"cache/prompts"/key[:2]/(key+".safetensors")
                cached = read_cache(cache, record, index[sid], banks[product])
                replay(record, {r["arm"]: r for r in items}, cached, fitted[product], arms, f, groups)
                if len(seen) % 500 == 0:
                    print("checked", len(seen), "of", len(ids), flush=True)
    check(set(ids) == seen, "missing R01 predictions")
    with (out/"groups.jsonl").open("x") as gf, (out/"actions.jsonl").open("x") as af:
        changes = summarize(groups, gf, af)
    check(sum(x["groups"] for x in changes) == len(groups)*len(arms), "incomplete groups")
    check(sum(x["images"] for x in changes) == len(ids)*len(arms), "incomplete replay")
    paired.write(out/"summary.json", dict(images=len(ids), arms=arms, changes=changes,
                                         parent_matches={a: len(ids) for a in PARENTS.values()}))
    paired.write(out/"audit.json", dict(parent=root.name, receipt=status["receipt"],
        cache_index=paired.digest(index_path), support=paired.digest(cert), banks=banks, expected=expected,
        policy=paired.digest(POLICY), numpy=np.__version__, python=sys.version,
        predictions=[paired.digest(p) for p in paths],
        outputs=[paired.digest(out/p) for p in ("predictions.jsonl", "summary.json", "groups.jsonl", "actions.jsonl")]))
    print("verified", len(ids), "images and both original parents,", len(arms), "replayed arms")


if __name__ == "__main__":
    main(sys.argv[1])

