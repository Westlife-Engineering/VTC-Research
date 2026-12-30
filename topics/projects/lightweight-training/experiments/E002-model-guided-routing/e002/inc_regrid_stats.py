"""Z2. CPU-only paired comparison of native, broadcast and packed vision grids."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_camera_stats as camera, inc_cascade_check as audit
from . import inc_fuse as fuse, inc_geom_fuse as geom, inc_stats as stats
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import read, require, sha, TARGETS
from .inc_parent import auc
from .questions import QUADRANTS
from .runlog import write_json

DRAWS, SEED = 4000, 42
GRIDS = ("a", "b", "c")
CONTROLS = {"global": "q16.pool", "full": "full.full"}
MODES = (*GRIDS, *CONTROLS)
SUPPORTS = ("R1", "R2")
METHODS = {"m": (0,), "g16": (1,), "m+g16": (0, 1)}
LIMITS = {"batch_hit10": -.02, "within_auc": -.01, "batch_tiny_hit10": -.05,
          "V_type": -.02, "V_location": -.02, "batch_fp10": 0.}
IDENTITY = ("pair_id", "batch", "product", "camera", "bin", "code")
ANSWERS = ("V_binary", "N_binary", "V_type", "N_type", "V_location", "N_location",
           "V_joint", "N_joint", "rank")


def name(s, mode):
    arm = CONTROLS.get(mode, "core12.pool" + ("" if mode == "a" else "-" + mode))
    return arm + (".r2" if s == "R2" else "")


def controls(root, pairs, manifest, hashes):
    """The accepted short routes and geometric calibration supply independent point checks."""
    data, old = defaultdict(dict), {}
    names = {name(s, m) for s in SUPPORTS for m in ("a", *CONTROLS)}
    for z in audit.rows(root/"summary/short", manifest, hashes):
        arm, i = z["arm"], z["pair_id"]
        if arm in names:
            require(i not in data[arm], "duplicate short case")
            data[arm][i] = dict(z, batch=pairs[i]["batch"])
    require(set(data) == names and all(x.keys() == pairs.keys() for x in data.values()), "short coverage")
    for z in audit.rows(root/"summary/geom-fuse", manifest, hashes):
        s, i, method = z["support"], z["pair_id"], z["method"]
        arm = z["arm"] + (".r2" if s == "R2" else "")
        if arm in names and method in ("m", "m+g16") and z["policy"] == "batch":
            row = data[arm][i]
            require((arm, method, i) not in old and s in SUPPORTS and
                    z["support_view"] == pairs[i]["support"][s] and
                    all(z[k] == row[k] for k in IDENTITY), "misaligned control")
            old[arm, method, i] = z
            for side in ("v", "n"):
                g = z["g16_"+side]
                require(float(row[side]) == float(z["margin_"+side]) and
                        row.setdefault("g_"+side, g) == g, "control feature mismatch")
    require(len(old) == len(names)*len(pairs)*2, "incomplete control decisions")
    return data, old


def load(root, *, study="regrid", grids=GRIDS, cost_builder=None, dose_fields=("norm_ratio", "relative_l2")):
    hashes = {}
    src, folder = root/"dataset/data", root/"summary"/study
    pairs, _, manifest = fuse.cohort(src, hashes)
    require(manifest == X_MANIFEST and len(pairs) == 360, "expected X")
    questions = read(src/"questions.jsonl", hashes)
    lock = dict(line.split()[::-1] for line in read(src/"MANIFEST.sha256", hashes).decode().splitlines())
    require(sha(questions) == lock["questions.jsonl"], "question digest")
    loc = {(q["pair_id"], q["role"]): q for q in map(json.loads, questions.splitlines())
           if q["kind"] == "location"}
    data, old = controls(root, pairs, manifest, hashes)
    grid = {name(s, m): (s, m) for s in SUPPORTS for m in grids}
    seen = set()
    for z in audit.rows(folder, manifest, hashes):
        arm, i = z["arm"], z["pair_id"]
        s, mode = grid[arm]
        require((arm, i) not in seen and i in pairs and s == z["support"] and mode == z["mode"],
                "duplicate or unknown grid case")
        seen.add((arm, i))
        if mode == "a":
            require(all(z[k] == v for k, v in data[arm][i].items()), "original changed")
        data[arm][i] = z
    require(len(seen) == len(grid)*len(pairs), "incomplete grid")
    for arm, cases in data.items():
        for i, z in cases.items():
            require(all(z[k] == pairs[i][k] for k in IDENTITY) and
                    float(z["v"])-float(z["n"]) == float(z["D"]), "case mismatch")
            for role, side in audit.SIDES.items():
                q = loc.get((i, role))
                tag = side.upper()+"_location"
                require((q is not None) == bool(z[tag]) and
                        (not q or q["truth_letter"] == z[tag+"_truth"]), "location mask")
                z["answer_"+side] = q["menu"].get(z[tag+"_pred"], "invalid") if q else ""
                if arm in grid:
                    require(z["vote_"+side] in QUADRANTS and
                            z["location_"+side] == (q["truth_semantic"] if q else ""), "invalid vote or target")
            if arm in grid:
                z["vote"] = int(z["vote_v"] == z["location_v"]) if z["location_v"] else ""
    raw = list(audit.rows(folder, manifest, hashes, "cost.csv"))
    cost = (cost_builder or costs)(raw, pairs)
    for z in raw:
        case = data[z["arm"]][z["pair_id"]]
        for prefix, tag in (("query_", audit.SIDES[z["role"]]), ("ref_", "ref")):
            for field in dose_fields:
                case["dose_"+tag+"_"+field] = float(z[prefix+field])
    return hashes, data, old, cost


def costs(rows, pairs):
    """Reference views repeat across recipients. Charge each distinct view once per support and grid."""
    seen, groups = set(), defaultdict(dict)
    fields = ("original_norm", "mean_norm", "norm_ratio", "rms_ratio", "relative_l2", "changed_rows",
              "patch", "block_rows", "blocks", "merger", "layer_inputs", "h0_norm")
    for z in rows:
        s, m, i, role = (z[k] for k in ("support", "mode", "pair_id", "role"))
        key = s, m, i, role
        require(s in SUPPORTS and m in GRIDS and key not in seen and role in audit.SIDES and
                z["view_id"] == pairs[i][role]["view_id"] and z["support_view"] == pairs[i]["support"][s]
                and z["arm"] == name(s, m), "cost identity")
        seen.add(key)
        for prefix, label, view in (("query_", role, z["view_id"]), ("ref_", "reference", z["support_view"])):
            x = {k: float(z[prefix+k]) for k in fields}
            dest = groups[s, m, label]
            require(np.isfinite(list(x.values())).all() and dest.setdefault(view, x) == x and
                    x["layer_inputs"] == x["blocks"]*x["block_rows"] and
                    x["blocks"] == 32 and x["patch"] == 2304 and
                    x["block_rows"] == (576 if m == "c" else 2304), "cost or reference mismatch")
    require(len(seen) == len(pairs)*2*len(GRIDS)*len(SUPPORTS), "incomplete costs")
    out = []
    for (s, m, label), by in sorted(groups.items()):
        row = dict(support=s, mode=m, arm=name(s, m), role=label, n=len(by))
        for k in fields:
            v = np.array([r[k] for r in by.values()])
            row[k], row[k+"_min"], row[k+"_max"] = v.mean(), v.min(), v.max()
        out.append(row)
    return out


def fit(active, donor, g, batch):
    """Fit on the other products' normal images. Use the original arm as donor for fixed gates."""
    require(active.shape == donor.shape and active.shape[:2] == (len(g), 2), "feature shape")
    scores = np.empty(active.shape[:2])
    cuts = np.empty((len(g), len(TARGETS)))
    for b in np.unique(batch):
        for j in np.unique(g):
            held = (batch == b) & (g == j)
            train = (batch == b) & (g != j)
            require(held.sum() == 10 and train.sum() == 170, "unbalanced batch")
            scores[held], t, _, _ = geom.fit(donor[train, 1], active[held])
            cuts[held] = [t["t"+str(k)] for k in TARGETS]
    return scores, cuts, scores[:, :, None] > cuts[:, None, :]


def changes(y, x, key):
    """Binary 0→1 and 1→0 transitions. For fp a positive transition is an added false alarm."""
    y, x = np.asarray(y, bool), np.asarray(x, bool)
    return {key: int(y.sum()), key+"_ref": int(x.sum()), key+"_added": int((y & ~x).sum()),
            key+"_lost": int((x & ~y).sum())}


def events(rows, old, s, g, batch, tiny, out):
    base = {}
    primary = {}
    original = None
    for m, cases in rows.items():
        arm = name(s, m)
        active = np.array([[[float(z[k]), float(z["g_"+k])] for k in ("v", "n")] for z in cases])
        if m == "a":
            original = active
        for method, cols in METHODS.items():
            for policy, donor in (("batch", active), ("fixed", original)):
                if m in CONTROLS and policy == "fixed":
                    continue
                values, cuts, flags = fit(active[:, :, cols], donor[:, :, cols], g, batch)
                if m == "a":
                    base[method, policy] = flags
                ref = base[method, policy]
                if method == "m" and policy == "batch":
                    primary[m] = flags[:, :, 0]
                if m in ("a", *CONTROLS) and method != "g16":
                    for i, z in enumerate(cases):
                        check = old[arm, method, z["pair_id"]]
                        for j, t in enumerate(TARGETS):
                            require(cuts[i, j] == float(check["t"+str(t)]) and
                                    all(flags[i, k, j] == int(check[tag+str(t)])
                                        for k, tag in enumerate(("hit", "fp"))), "control gate mismatch")
                for j, t in enumerate(TARGETS):
                    key = dict(support=s, mode=m, arm=arm, reference=name(s, "a"),
                               method=method, policy=policy, target=t)
                    d, r = flags[:, :, j], ref[:, :, j]
                    out["main"].append(dict(**key, n=len(cases), tiny_n=int(tiny.sum()),
                        **changes(d[:, 0], r[:, 0], "hit"), **changes(d[:, 1], r[:, 1], "fp"),
                        **changes(d[tiny, 0], r[tiny, 0], "tiny_hit")))
                    for i, z in enumerate(cases):
                        row = dict(key, **{k: z[k] for k in IDENTITY}, v=values[i, 0], n=values[i, 1],
                                   cut=cuts[i, j], hit=int(d[i, 0]), fp=int(d[i, 1]),
                                   orig_hit=int(r[i, 0]), orig_fp=int(r[i, 1]))
                        out["cases"].append(row)
                        if not np.array_equal(d[i], r[i]):
                            out["flips"].append(row)
    return primary


def extra_rates(rows, primary, g, batch, tiny, weights):
    """Use all normal donors even when the numerator is restricted to tiny defects."""
    values = {}
    def add(key, x):
        values[key] = stats.weighted(x, g, weights), int(np.isfinite(x).sum())
    v, n, gv, gn = (np.array([float(z[k]) for z in rows]) for k in ("v", "n", "g_v", "g_n"))
    limits = camera.thresholds(n, g, batch, weights)
    rates, flags = camera.gates(n[tiny], v[tiny], g[tiny], batch[tiny], weights, limits)
    require(np.array_equal(flags["hit10"], primary[tiny, 0]), "tiny calibration mismatch")
    for t in TARGETS:
        values["batch_tiny_hit"+str(t)] = rates["hit"+str(t)], int(tiny.sum())
    for key, x in (("g16_v", gv), ("g16_n", gn), ("g16_D", gv-gn), ("g16_C", (gv+gn)/2),
                   ("g16_rank", gv > gn), ("m_v", v), ("m_n", n)):
        add(key, x)
    aucs = np.array([auc(gv[g == j], gn[g == j]) for j in range(weights.shape[1])])
    values["g16_within_auc"] = weights @ aucs / weights.shape[1], len(g)
    if "vote" in rows[0]:
        for key in ("vote", "V_location"):
            x = np.array([float(z[key]) if z[key] != "" else np.nan for z in rows])
            if key == "vote":
                add("V_vote", x)
            # Refit on all normal calibration units in every product draw.
            # A wrong location can never pass the joint decision, but remains
            # in the denominator. No target means no eligible location trial.
            eligible = np.isfinite(x)
            supported = np.where(x[eligible] == 1, v[eligible], -np.inf)
            joint, control = camera.gates(n[eligible], supported, g[eligible], batch[eligible], weights, limits)
            require(np.array_equal(control["hit10"], (x*primary[:, 0])[eligible]), "joint gate mismatch")
            values["batch_hit10_"+key] = joint["hit10"], int(eligible.sum())
    return values


def comparisons(modes=MODES, contrasts=(("c", "b"),)):
    for m in modes:
        yield m, ""
        if m != "a":
            yield m, "a"
        for left, right in contrasts:
            if m == left:
                require(right in modes and right != m and right != "a", "bad comparison")
                yield m, right
        if m not in CONTROLS:
            for r in CONTROLS:
                yield m, r


def intervals(data, s, rows, primary, g, batch, tiny, draws, contrasts=(("c", "b"),)):
    arms = {m: name(s, m) for m in rows}
    batches = {z["pair_id"]: z["batch"] for z in rows["a"]}
    keys = {(arms[m], arms.get(r, "")): m for m, r in comparisons(rows, contrasts)}
    weights = stats.bootstrap(len(np.unique(g)), draws, SEED)
    ci = stats.estimate({a: data[a] for a in arms.values()}, list(arms.values()), draws, SEED, batches=batches)
    for z in ci:
        m = keys.get((z["arm"], z["reference"]))
        if m:
            if not z["reference"] and z["metric"] in ("batch_hit10", "batch_fp10"):
                col = int(z["metric"] == "batch_fp10")
                require(np.isclose(primary[m][:, col].mean(), z["value"]), "primary calibration mismatch")
            yield dict(support=s, mode=m, **z)
    extra = {m: extra_rates(rows[m], primary[m], g, batch, tiny, weights) for m in rows}
    for m, r in comparisons(rows, contrasts):
        for metric, (x, n) in extra[m].items():
            if r and metric not in extra[r]:
                continue
            if r:
                require(n == extra[r][metric][1], "contrast denominator")
            diff = x-extra[r][metric][0] if r else x
            lo, hi = np.nanquantile(diff[1:], (.025, .975))
            yield dict(support=s, mode=m, arm=arms[m], reference=arms.get(r, ""), metric=metric,
                       value=x[0], contrast=diff[0], n=n, lo=lo, hi=hi, draws=int(np.isfinite(diff[1:]).sum()))


def decision(row):
    key = row["metric"]
    direction = -1 if key == "batch_fp10" else 1
    limit = LIMITS[key]
    bound = row["lo"] if direction == 1 else row["hi"]
    return dict(row, ref_value=row["value"]-row["contrast"], limit=limit,
                relation="<=" if direction == -1 else ">=",
                passed=int(direction*(row["contrast"]-limit) >= -1e-12),
                interval_passed=int(direction*(bound-limit) >= -1e-12))


def details(rows, flags, s, contrasts=(("c", "b"),)):
    """Pair-level changes, including the b→c comparison at identical pre-grid information."""
    for m, r in comparisons(rows, contrasts):
        if not r or r in CONTROLS:
            continue
        for i, (z, ref) in enumerate(zip(rows[m], rows[r], strict=True)):
            d = dict(support=s, mode=m, arm=name(s, m), reference=name(s, r),
                     **{k: z[k] for k in IDENTITY})
            for tag, col in (("hit", 0), ("fp", 1)):
                d[tag], d[tag+"_ref"] = int(flags[m][i, col]), int(flags[r][i, col])
            d.update({k: x for k, x in z.items() if k.startswith("dose_")})
            for tag in (*ANSWERS, "vote"):
                if tag not in z:
                    continue
                for suffix, x in (("", z), ("_ref", ref)):
                    d[tag+suffix] = int(x[tag]) if x[tag] != "" else None
                require((d[tag] is None) == (d[tag+"_ref"] is None), "changed scoring mask")
            for key in ("D", "C", "coverage", "g_v", "g_n", "v", "n"):
                d[key+"_delta"] = float(z[key])-float(ref[key])
            for side in ("v", "n"):
                for key in ("answer_", "vote_"):
                    k = key+side
                    if k in z:
                        d[k], d[k+"_ref"] = z[k], ref[k]
                if m not in CONTROLS:
                    for grid in ("anchors_", "cells_"):
                        k = grid+side
                        active, before = (set(json.loads(x[k])) for x in (z, ref))
                        d[k+"_shared"] = len(active & before)
                        d[k+"_jaccard"] = len(active & before)/len(active | before)
            yield d


def strata(details):
    groups = defaultdict(list)
    for z in details:
        axes = {k: z[k] for k in ("batch", "product", "camera", "bin", "code")}
        axes.update(all="*", product_camera=z["product"]+"/"+z["camera"])
        for k in ("hit", "fp", "V_type", "V_location"):
            if z.get(k) is not None:
                axes[k+"_change"] = str(z[k+"_ref"])+"->"+str(z[k])
        for axis, level in axes.items():
            groups[z["support"], z["mode"], z["arm"], z["reference"], axis, level].append(z)
    for (s, m, a, ref, axis, level), records in groups.items():
        first = records[0]
        d = dict(support=s, mode=m, arm=a, reference=ref, axis=axis, level=level, n=len(records))
        for tag in ("hit", "fp", *ANSWERS, "vote"):
            if tag not in first or (axis in ("bin", "code") and (tag == "fp" or tag.startswith("N_"))):
                continue
            ok = [v for v in records if v[tag] is not None]
            d[tag+"_n"] = len(ok)
            d.update(changes([v[tag] for v in ok], [v[tag+"_ref"] for v in ok], tag))
        for k in first:
            if k.endswith(("_delta", "_shared", "_jaccard")) or k.startswith("dose_"):
                d[k] = np.mean([v[k] for v in records])
        for k in ("vote_v", "vote_n", "answer_v", "answer_n"):
            if k in first:
                d[k+"_changed"] = sum(v[k] != v[k+"_ref"] for v in records)
        yield d


def summarize(data, old, cost, draws=DRAWS, *, grids=GRIDS, contrasts=(("c", "b"),)):
    out = defaultdict(list, cost=cost)
    ids = sorted(data[name("R1", "a")])
    for s in SUPPORTS:
        rows = {m: [data[name(s, m)][i] for i in ids] for m in (*grids, *CONTROLS)}
        first = rows["a"]
        _, g = np.unique([z["product"] for z in first], return_inverse=True)
        batch = np.array([z["batch"] for z in first])
        tiny = np.array([z["bin"] == "tiny" for z in first])
        flags = events(rows, old, s, g, batch, tiny, out)
        out["paired"].extend(intervals(data, s, rows, flags, g, batch, tiny, draws, contrasts))
        out["details"].extend(details(rows, flags, s, contrasts))
    out["strata"] = list(strata(out["details"]))
    out["decision"] = [decision(z) for z in out["paired"] if z["mode"] in grids[1:] and
                       z["reference"] == name(z["support"], "a") and z["metric"] in LIMITS]
    require(len(out["decision"]) == len(SUPPORTS)*(len(grids)-1)*len(LIMITS), "missing endpoints")
    return out


def run(root, out):
    require(__debug__ and not out.exists(), "use standard Python checks and a new output directory")
    hashes, data, old, cost = load(root.resolve())
    records = summarize(data, old, cost)
    out.mkdir(parents=True, exist_ok=False)
    outputs = {}
    for name_, rows in records.items():
        f = out/(name_+".csv")
        table(f, rows)
        outputs[f.name] = digest(f)
    passed = {m: all(z["passed"] for z in records["decision"] if z["mode"] == m) for m in GRIDS[1:]}
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=X_MANIFEST, inputs=hashes,
        sha=outputs, modules={str(p): digest(p) for p in (__file__, audit.__file__, stats.__file__,
            camera.__file__, geom.__file__, fuse.__file__)},
        draws=DRAWS, seed=SEED, point_criteria_both_supports=passed,
        primary="Batch m at 10%, within-product AUC across batches, actual V type and V location."
                " Batch thresholds use normals from the other 17 products. Strict >, no tie breaking.",
        paired="Paired product bootstrap, percentile 95%, thresholds refitted each draw. Rates are fractions."
               " Unprefixed hit10/fp10 and hit5/fp5 pool batches. hits/fp are first-token Yes.",
        gates="Main and cases use each arm's batch fit or reuse a's normal statistics and cutoffs (fixed)."
              " g16 alone is raw. m+g16 sums normal z scores. Additional gates are point estimates.",
        location="V vote and answer accuracy omit absent location questions. vote_n forces a quadrant on normals."
                 " Vote changes include unlabeled views. Joint hit uses all eligible V questions as denominator.",
        strata="Added and lost count 0 to 1 and 1 to 0 events. Added fp is an extra false alarm."
               " Size and defect code describe the visible member. Jaccard on cells uses physical coverage."
               " Transition strata are descriptive. Dose values use the common pre-grid perturbation,"
               " including on the c vs b contrast, and count the paired reference once per recipient.",
        cost="Counts per image. Reference views deduplicated per support and mode. Layer inputs exclude"
             " the full projection and merger. Dose compares broadcast means with original H0. No latency data."))
    print(out, {k: len(v) for k, v in records.items()}, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
