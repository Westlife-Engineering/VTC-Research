"""Z5. CPU validation and paired directional responses at fixed vs recomputed wide inputs."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
import torch

from . import field_order as fo, pixel_audit as px, reference_score as rs
from . import tile_audit as z2, vision_position as vp
from .control_score import digest, load_panels, read, stable
from .resolution import LOW, pool_groups
from .score import bootstrap, slices
from .score_io import FIELDS, NONE, check

EXP = Path(__file__).resolve().parents[1]
OPERATOR = "4ff50d4794447d5d8f6629ce1f0b6615575db3f14ac21364f8bf769de56f96f3"
SLOTS = "9db1d011107e57659fa70603302aed713e4761a07b1ca815252475d148f745a1"
PARENTS = {"m512": "20261228T015050Z-gpu41-6c61c0e04ad74a418350d61b35b65c67",
           "e1_map": "20261228T015050Z-gpu41-8e721c546e544b018f6952e5d889dbf1"}
MODES = ("global", "window", "all")
PLANS = ("identity", *(m+"_"+a for m in MODES for a in "hv"))
FIXED, ACTIVE = ROUTES = ("vp_fixed", "vp_active")
DIFF = "active_minus_fixed"


def registered(root, d):
    path = EXP/"results/runs"/(d.name+".json")
    check(path.is_file() and d.resolve() == (root/"runs"/d.name).resolve(), "missing registration")
    rec = read(path)
    check(rec["run_id"] == d.name and rec["status"] == "passed" and rec["action"] == "eval"
          and rec["acceptance"]["complete"] and rec["acceptance"]["rc"] == 0
          and rec["evidence"][0]["sha256"] == digest(d/"evidence.json")
          and rec["config_hash"] == digest(d/"config.json"), "unregistered or incomplete evaluation")
    c = read(d/"config.json")
    check(c["label"] == rec["label"] and c["source_hash"] == rec["working_tree_hash"]
          and read(d/"exit.json")["status"] == "passed", "run identity")
    return c


def jobs(root, paths):
    check(digest(Path(vp.__file__)) == OPERATOR and set(PLANS) == set(vp.PLANS)-{"zero"}, "Z5 source")
    todo = {}
    for ad, run in PARENTS.items():
        d = root/"runs"/run
        registered(root, d)
        c, got, mode, _ = z2.job(root, d, False)
        check((ad, "WW") == (got, mode), "Z2-WW identity")
        todo[ad, "WW"] = d, c
    for d in paths:
        c = registered(root, d)
        vp.validate(c)
        plan = c["vision_position"]
        ad = "e1_map" if c.get("feature") else "m512"
        check((ad, plan) not in todo and plan in PLANS and c["action"] == "eval"
              and c["label"] == f"Z5-{plan}-{ad}" and c["adapter"] == f"z5_{plan}_{ad}"
              and c["routes"] == list(ROUTES) and c["k"] == 64 and c["arch"] == "m512"
              and list(c["manifests"]) == [str(root/f"manifests/{p}.jsonl") for p in px.DEVS]
              and not any(c.get(k) for k in ("coordinate_edit", "tile_factor", "key_access", "selector")),
              "wrong or duplicate Z5 arm")
        src = Path(c["source_dir"])
        manifest = read(src/"sha256.json")
        check(digest(src/"sha256.json") == c["source_hash"] and manifest["lt/vision_position.py"] == OPERATOR
              and manifest["lt/vision_position_slots.py"] == SLOTS,
              "Z5 operator drift")
        for name, h in manifest.items():
            if name.startswith("lt/") and name.endswith(".py"):
                check(digest(src/name) == h, "source drift "+name)
        todo[ad, plan] = d, c
    check(set(todo) == {(ad, p) for ad in PARENTS for p in ("WW", *PLANS)}, "incomplete grid")
    return todo


def layout(t, row, ad, plan, route, locks):
    vid, sid = row["view_id"], row["support_view_ids"][0]
    check(set(t) == {"id", "view_id", "route", "slots", "positions"} and t["view_id"] == vid
          and t["route"] == route and len(t["positions"]) == 4, "layout identity")
    ref, q = t["slots"]
    stable(locks["ref"], sid, ref, "original pooled reference")
    mapped = ad == "e1_map"
    check(q["meta"]["name"] in ("wide", route), "route name")
    q = dict(q, meta=dict(q["meta"], name="wide"))
    z2.geometry(q, ad, "wide")
    check(set(q) == {"idx", "meta", "feature_sha256", "sources"} |
          ({"extra_sha256", "adapted_sha256"} if mapped else set()), "unexpected features")
    check(set(q["meta"]) == {"hw", "k", "name"} |
          ({"evidence", "control", "selected_wide"} if mapped else set()), "unexpected metadata")
    if mapped:
        check(q["meta"]["evidence"] == "map" and q["meta"]["control"] == "aligned", "map policy")
    if plan in ("WW", "identity"):
        stable(locks["endpoint"], (vid, ad), (q, t["positions"]), "Z2-WW packed input")
    if route == FIXED or plan in ("WW", "identity"):
        # Positions, source indices, selected values and the complete eight-column map digest
        # stay frozen. The changed merger content may change the learned projection.
        rest = {k: v for k, v in q.items() if k not in ("feature_sha256", "adapted_sha256")}
        stable(locks["fixed"], (vid, ad), (rest, t["positions"]), "fixed selection/map or M-RoPE")
    if plan != "WW":
        stable(locks["input"], (vid, plan, route), (q["idx"], q["feature_sha256"], t["positions"]),
               "cross-weight visual input")
        if mapped:
            stable(locks["map"], (vid, plan, route), q["meta"]["selected_wide"], "map values")
            stable(locks["projection"], (vid, q["feature_sha256"], q["extra_sha256"]),
                   q["adapted_sha256"], "projection")


def traces(d, plan, rows, locks, run):
    wrapper = vp.VisionPositionHost(SimpleNamespace(side=448, n=256, taps=(16,)), plan)
    ledger = read(d/"evidence.json")
    for name in ("preprocess.json", "vision_trace.json"):
        h = digest(d/name)
        check(h == ledger[name]["sha256"], "unfrozen trace "+name)
        run["hashes"][name] = h
    check(read(d/"preprocess.json") == [wrapper.trace(r) for r in rows], "incorrect position plan")
    for row, item in zip(rows, read(d/"vision_trace.json"), strict=True):
        vid = row["view_id"]
        check(item["view_id"] == vid and item["plan"] == plan
              and item["status"] == ("native" if plan == "identity" else "hit"), "unexpected tower read")
        stable(locks["trace"], (vid, plan), item, "cache receipt across weights")


def collect(root, todo):
    files, runs = [], []
    panels = load_panels(root/"manifests", px.DEVS, 1, files)
    rows = [r for p in px.DEVS for r in panels[p]]
    check(len(rows) == len({r["group_id"] for r in rows}) == len({r["view_id"] for r in rows}) == 384,
          "incomplete panels")
    check(digest(fo.TOKENIZER) == rs.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    values, locks, saved = {}, defaultdict(dict), {}
    for (ad, plan), (d, c) in todo.items():
        dest = defaultdict(dict)
        run = fo.collect(d, panels, 1, tok, defaultdict(dict), dest, files)
        stable(locks["model"], ad, run["protocol"], "Z2 checkpoint or protocol")
        if plan != "WW":
            res = read(d/"result.json")
            check(res["cache_hits"] == (2 if plan == "identity" else 3)*len(rows)
                  and res["cache_writes"] == res["position_calls"] == 0, "cache accounting")
            traces(d, plan, rows, locks, run)
        run["hashes"]["evidence.json"] = digest(d/"evidence.json")
        runs.append(dict(label=c["label"], **run))
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for row in rows:
                for route in c["routes"]:
                    t = rs.parse(next(stream))
                    if plan != "WW" or route == "wide":
                        layout(t, row, ad, plan, route, locks)
        for route in (("wide",) if plan == "WW" else ROUTES):
            block = dest[c["adapter"]+"/"+route]
            if plan in ("WW", "identity"):
                saved[ad, route] = {qid: (p["first_id"], p["logits"]) for qid, p in block.items()}
            if plan != "WW":
                values[ad, route, plan] = {r["view_id"]: px.decode(r, {
                    f: block[r["questions"][f]["question_id"]] for f in FIELDS}, "identity") for r in rows}
    replay = [dict(adapter=ad, route=route, **px.compare(saved[ad, "wide"], saved[ad, route]))
              for ad in PARENTS for route in ROUTES]
    return panels, values, locks, replay, dict(files=files, runs=runs, tokenizer=rs.TOKENIZER)


def check_trace(item, plan, native, reference, data, trace, rgb, pixels, rope):
    check(item["native"] == native and item["reference"] == reference
          and item["query"] == data and item["tower"] == trace, "cache-to-run identity")
    if plan == "identity":
        check(trace is None and data == native, "native trace")
        return
    axis, blocks = vp.PLANS[plan]
    check(trace["rgb_sha256"] == rgb and trace["pixels_sha256"] == pixels
          and trace["changed"] == list(blocks) and trace["seen"] == list(range(32))
          and trace["features"] == data and trace["direct_match"] and trace["rope_dtype"] in
          ("torch.float32", "torch.bfloat16"), "vision trace")
    stable(rope, "native", trace["native_rope"], "native rotary pair")
    stable(rope, "dtype", trace["rope_dtype"], "rotary dtype")
    stable(rope, axis, trace["applied_rope"], "rotary pair within axis")
    if "h" in rope and "v" in rope:
        check(rope["h"] != rope["v"], "H/V rotary alias")


def read_cache(root, vid, sha, plan, table):
    key = vp.cache_key(vid, sha, plan)
    ident = vp._ident(key)
    folder = root/"cache/vision-448"
    path = (folder if plan == "identity" else folder/vp.VERSION)/(ident+".pt")
    item = vp._read(path, key, ident)
    hashes = vp._hashes(item["data"])
    table.append(dict(view_id=vid, plan=plan, key=ident, sha256=digest(path), **hashes))
    return item["data"], hashes, item.get("trace")


def verify_cache(root, panels, locks):
    from .host import AutoProcessor, MODEL
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False).image_processor
    grouped = defaultdict(list)
    for panel, rows in panels.items():
        for row in rows:
            grouped[row["support_view_ids"][0]].append((panel, row))
    cache, checks, rope = [], [], {}
    groups = pool_groups(448, 16)
    for sid, members in grouped.items():
        ref, refhash, _ = read_cache(root, sid, members[0][1]["support_sha256s"][0], "identity", cache)
        check(locks["ref"][sid] == dict(idx=[g[0] for g in groups], sources=groups,
              meta=dict(name="pool", hw=[16, 16], k=16, grid=[4, 4]),
              feature_sha256=rs.signature(z2.pooled(ref["z"], 16))), "reference pool")
        for panel, row in members:
            vid = row["view_id"]
            rgb = LOW.rgb(px.load_image(row["image"]))
            inputs = proc(images=[rgb], return_tensors="pt")
            check(inputs.image_grid_thw.tolist() == [[1, 32, 32]], "native grid")
            pixels = rs.signature(inputs.pixel_values.bfloat16())
            rgb_hash = sha256(rgb.tobytes()).hexdigest()
            base_idx = locks["input"][vid, "identity", FIXED][0]
            for plan in PLANS:
                q, qhash, trace = read_cache(root, vid, row["image_sha256"], plan, cache)
                if plan == "identity":
                    native, hashes = q, qhash
                check_trace(locks["trace"][vid, plan], plan, hashes, refhash, qhash, trace, rgb_hash, pixels, rope)
                fixed_idx, fixed_sha, _ = locks["input"][vid, plan, FIXED]
                check(fixed_idx == base_idx and rs.signature(q["z"][base_idx]) == fixed_sha,
                      "fixed merger content")
                idx, feature, _ = locks["input"][vid, plan, ACTIVE]
                vals = locks["map"][vid, plan, ACTIVE]
                stats = px.wide_check(q, ref, idx, feature, vals)
                sim = torch.nn.functional.cosine_similarity
                checks.append(dict(panel=panel, view_id=vid, plan=plan, **stats,
                    z_cos=float(sim(q["z"].float(), native["z"].float(), dim=-1).mean()),
                    fixed_cos=float(sim(q["z"][base_idx].float(), native["z"][base_idx].float(), dim=-1).mean()),
                    h16_cos=float(sim(q["h16"].float(), native["h16"].float(), dim=-1).mean()),
                    rgb=rgb_hash, pixels=pixels))
    check(len({v["key"] for v in cache}) == len(cache), "cache alias")
    return cache, checks, rope


def contrasts(z, g, w, a):
    """Four conditions at a single axis, or H/V-specific responses (zero baseline)."""
    return dict(global_only=(z, g), window_only=(z, w), all_blocks=(z, a),
                global_minus_window=(w, g), all_minus_global=(g, a), all_minus_window=(w, a),
                interaction=(g-z, a-w))


def paired(values, products, draws, seed, info):
    """One observation per workpiece. Columns are shared across all paired bootstrap replicates."""
    labels = list(values[0][0])
    check(all(list(obs) == labels for row in values for obs in row), "metric order")
    matrix = np.array([[list(obs.values()) for obs in row] for row in values], float).transpose(1, 0, 2)
    effects = contrasts(*matrix)
    delta = np.column_stack([b-a for a, b in effects.values()])
    reps = bootstrap(delta, products, draws, seed)
    ci = np.percentile(reps, [2.5, 97.5], axis=0) if reps is not None else None
    for i, (effect, (a, b)) in enumerate(effects.items()):
        for j, metric in enumerate(labels):
            col = i*len(labels)+j
            d = delta[:, col]
            yield dict(**info, effect=effect, metric=metric, n=len(products), products=len(set(products)),
                       before=a[:, j].mean(), after=b[:, j].mean(), delta=d.mean(),
                       up=int((d > 0).sum()), down=int((d < 0).sum()),
                       lo=None if ci is None else ci[0, col], hi=None if ci is None else ci[1, col])


def metrics(row, answer, origin, axis):
    out = px.metrics(row, answer, origin, axis)
    out.update(px.metrics(row, answer, origin, axis, binding=True))
    for f in ("type", "loc", "binding"):
        out[f+"_alarm"] = answer[f]["raw"] not in (NONE, "invalid")
    loc = answer["loc"]
    old = origin["loc"]["forced"]
    along, across = px.mirror(old, axis), px.mirror(old, px.OTHER[axis])
    out.update(keep_prior=loc["forced"] == old, mirror_prior=loc["forced"] == along,
               orth_prior=loc["forced"] == across)
    # Exact mirrored quadrant and the two marginal axes answer different questions.
    if row["visibility"] == "visible":
        y = px.QUADS.index(row["loc"])
        s = np.array([loc["scores"][q] for q in px.QUADS])
        pred = px.QUADS.index(loc["forced"])
        out.update(forced_unique=out["forced_loc"] and not out["forced_tie"],
                   type_forced_margin=px.lead(answer["type"], True))
        for a, bit in (("h", 1), ("v", 2)):
            correct = ((np.arange(4)^y) & bit) == 0
            out["forced_correct_"+a] = int(((y^pred) & bit) == 0)
            out["logit_margin_"+a] = s[correct].mean()-s[~correct].mean()
    return out


def geometry(locks, vid, plan, axis):
    base = locks["input"][vid, "identity", ACTIVE][0]
    idx = locks["input"][vid, plan, ACTIVE][0]
    old = locks["map"][vid, "identity", ACTIVE]
    new = locks["map"][vid, plan, ACTIVE]
    p = px.quadrant(base[int(np.argmax(old))])
    q = px.quadrant(idx[int(np.argmax(new))])
    return dict(overlap_same=px.overlap(base, idx, "identity"), overlap_mirror=px.overlap(base, idx, axis),
                overlap_orth=px.overlap(base, idx, px.OTHER[axis]), peak_same=q == p,
                peak_mirror=q == px.mirror(p, axis), peak_orth=q == px.mirror(p, px.OTHER[axis]),
                selected_mean=float(np.mean(new)), peak=max(new))


def specificity(rows, by, draws, seed, info):
    """Use X2's centered directional estimand for Z5 block sets and route differences."""
    for anchor in ("truth", "raw_prior", "forced_prior", "forced_wrong"):
        if rows[0]["visibility"] != "visible" and anchor in ("truth", "forced_wrong"):
            continue
        ids, targets, products = [], [], []
        for r in rows:
            vid = r["view_id"]
            old = by[FIXED]["identity"][vid]["loc"]
            target = r["loc"] if anchor == "truth" else old["raw" if anchor == "raw_prior" else "forced"]
            if target not in px.QUADS or (anchor == "forced_wrong" and target == r["loc"]):
                continue
            ids.append(vid)
            targets.append(px.QUADS.index(target))
            products.append(r["category"])
        if not ids:
            continue
        raw = np.empty((2, 3, len(ids), 4, 3))
        for i, route in enumerate(ROUTES):
            for j, mode in enumerate(MODES):
                for k, vid in enumerate(ids):
                    h, v = [by[route][mode+"_"+axis][vid]["loc"] for axis in "hv"]
                    raw[i, j, k] = [(px.specific_response(h, y)-px.specific_response(v, y))/2 for y in px.QUADS]
        marginal = np.empty_like(raw)
        for p in set(products):
            keep = np.asarray(products) == p
            marginal[:, :, keep] = raw[:, :, keep].mean(2, keepdims=True)
        def pick(x):
            return x[:, :, np.arange(len(ids)), targets]
        obs, null = pick(raw), pick(marginal)
        labels = []
        values = []
        for basis, x in (("observed", obs), ("within_product_null", null), ("excess", obs-null)):
            for route, y in zip((*ROUTES, DIFF), (*x, x[1]-x[0]), strict=True):
                for effect, (a, b) in contrasts(np.zeros_like(y[0]), *y).items():
                    labels.append((basis, route, effect))
                    values.append(b-a)
        mat = np.column_stack(values)
        reps = bootstrap(mat, products, draws, seed)
        ci = np.percentile(reps, [2.5, 97.5], axis=0) if reps is not None else None
        for i, (basis, route, effect) in enumerate(labels):
            for j, metric in enumerate(("logit", "raw", "forced")):
                col = i*3+j
                yield dict(**info, route=route, anchor=anchor, basis=basis, effect=effect, metric=metric,
                           n=len(ids), products=len(set(products)), value=mat[:, col].mean(),
                           lo=None if ci is None else ci[0, col], hi=None if ci is None else ci[1, col])


def summarize(panels, values, locks, draws, seed):
    tables = defaultdict(list)
    pooled = [r for part in panels.values() for r in part]
    for panel, part in [*panels.items(), ("pooled", pooled)]:
        for subset in ("visible", "normal", "invisible", "tiny"):
            if subset == "tiny" and panel != "pooled":
                continue
            rows = [r for r in part if subset in slices(r)]
            if not rows:
                continue
            products = [r["category"] for r in rows]
            meta = dict(panel=panel, subset=subset)
            for ad in PARENTS:
                by = {route: {p: values[ad, route, p] for p in PLANS} for route in ROUTES}
                tables["specificity"].extend(specificity(rows, by, draws, seed, dict(**meta, adapter=ad)))
                for axis in "hv":
                    plans = ["identity", *(m+"_"+axis for m in MODES)]
                    info = dict(**meta, axis=axis)
                    if ad == "m512":
                        geo = [[geometry(locks, r["view_id"], p, axis) for p in plans] for r in rows]
                        tables["geometry"].extend(paired(geo, products, draws, seed, info))
                    matrices = []
                    for route in ROUTES:
                        observations = []
                        for r in rows:
                            answers = [by[route][p][r["view_id"]] for p in plans]
                            observations.append([metrics(r, a, answers[0], axis) for a in answers])
                        matrices.append(observations)
                        if rows[0]["visibility"] == "visible":
                            for mode in MODES:
                                for key in ("raw", "forced"):
                                    tables["moves"].extend(px.movements(rows, by[route], axis, mode, key,
                                                            dict(**info, adapter=ad, route=route)))
                    delta = [[{k: float(b[k])-float(a[k]) for k in a} for a, b in zip(before, after, strict=True)]
                             for before, after in zip(*matrices, strict=True)]
                    for route, data in zip((*ROUTES, DIFF), (*matrices, delta), strict=True):
                        details = dict(**info, adapter=ad, route=route)
                        tables["effects"].extend(paired(data, products, draws, seed, details))
    return tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs=14, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and a.bootstrap > 0 and a.seed >= 0
          and a.out.resolve().parent == (root/"scores").resolve() and not a.out.is_symlink()
          and a.out.name.startswith("vision-position-audit-")
          and (not a.out.exists() or not any(a.out.iterdir())), "CPU or new output path")
    panels, values, locks, replay, meta = collect(root, jobs(root, a.runs))
    print(replay, flush=True)
    exact = all(r["first_changed"] == r["logits_changed"] == 0 for r in replay)
    sources = ("vision_position", "vision_position_audit", "evidence", "pixel_audit", "pixel_mirror",
               "axis_audit", "reference_score", "field_order", "control_score", "score", "score_io",
               "host", "resolution", "tile_views", "tile_audit", "data")
    meta.update(groups=384, command=sys.argv, bootstrap=a.bootstrap, seed=a.seed,
                replay_exact=exact, source={m: digest(EXP/"lt"/(m+".py")) for m in sources},
                tolerance=px.TOL, slots_sha256=SLOTS)
    if not exact:
        px.save(a.out, {"replay": replay}, meta)
        raise ValueError("identity differs from Z2-WW")
    cache, checks, rope = verify_cache(root, panels, locks)
    meta.update(cache_entries=len(cache), wide_checks=len(checks), rope=rope,
                min_cpu_overlap=min(r["cpu_top64_overlap"] for r in checks),
                max_abs=max(r["max_abs"] for r in checks))
    tables = summarize(panels, values, locks, a.bootstrap, a.seed)
    tables.update(cache=cache, checks=checks, replay=replay)
    px.save(a.out, tables, meta)


if __name__ == "__main__":
    main()
