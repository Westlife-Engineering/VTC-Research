"""X4. Verify frozen X2 endpoints and estimate paired factorial and Shapley contrasts."""
import argparse
from collections import defaultdict
import gzip
from itertools import combinations, permutations
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
import torch

from . import field_order as fo, pixel_audit as x2, pixel_mirror as pm, reference_score as rs
from .axis_audit import compare
from .control_score import digest, load_panels, read, stable
from .reference_factor import POLICIES, ROLES, validate
from .resolution import pool_groups
from .score import bootstrap
from .score_io import check, FIELDS, NONE


EXP = Path(__file__).resolve().parents[1]
CONFIG = "47035bc24599243071708376c9023194835e7f195a1c0f1cd728ee681bac954c"
OPERATOR = "c4b9923a21d732b7f85c044a4ca1ebd50b48dead1a06d496d0fa249c87fef4bb"
ENDS = {"identity": "000", "ref_v": "111"}
BITS = dict(zip(ROLES, (4, 2, 1)))


def jobs(root, paths):
    spec = EXP/"configs/x4.json"
    check(digest(spec) == CONFIG and digest(EXP/"lt/reference_factor.py") == OPERATOR, "X4 version")
    cfg = read(spec)
    plan = {j["reference_factor"]: {**cfg["common"], **j} for j in cfg["jobs"]}
    parents = dict(zip(ENDS, plan["000"]["parents"], strict=True))
    check(set(plan) == set(POLICIES) and all(j["parents"] == list(parents.values()) for j in plan.values()),
          "X4 parent grid")
    todo = {}
    for d in [*(root/"runs"/run for run in parents.values()), *paths]:
        rec = read(EXP/"results/runs"/(d.name+".json"))
        c = read(d/"config.json")
        check(d.resolve() == (root/"runs"/d.name).resolve() and rec["label"] == c["label"]
              and rec["status"] == read(d/"exit.json")["status"] == "passed"
              and rec["config_hash"] == digest(d/"config.json")
              and rec["evidence"][0]["sha256"] == digest(d/"evidence.json"), "unregistered run")
        src = Path(c["source_dir"])
        manifest = read(src/"sha256.json")
        for module in ("worker", "host", "learn", "pixel_mirror", "resolution", "routes", "routes_map", "evidence"):
            f = f"lt/{module}.py"
            check(digest(src/f) == manifest[f], "worker drift")
        check(manifest["lt/pixel_mirror.py"] == x2.OPERATOR, "pixel source")
        if c.get("pixel_mirror"):
            name = c["pixel_mirror"]
            check(name in parents and parents[name] == d.name and c["label"] == "X2-e1_map-"+name
                  and not c.get("reference_factor"), "wrong X2")
        else:
            validate(c)
            name = c["reference_factor"]
            rs.expect(c, name, **{k: v for k, v in plan[name].items() if k != "parents"})
            check(digest(src/"configs/x4.json") == CONFIG and digest(src/"lt/reference_factor.py")
                  == manifest["lt/reference_factor.py"] == OPERATOR, "X4 worker")
        check(name not in todo and c["routes"] == ["wide"] and c["feature"] == "map"
              and c.get("control", "aligned") == "aligned" and c["micro_eval"] == 4
              and c["require_cache"] and c["deterministic"] and c["panels"] == list(x2.DEVS)
              and c["fields"] == list(FIELDS) and c["taps"] == [16] and c["side"] == 448
              and c["slots"] == [0] and c["ref_k"] == [16] and c["k"] == 64
              and (c["start"], c["stop"], c["stride"]) == (0, None, 1)
              and list(c["manifests"]) == [str(root/f"manifests/{p}.jsonl") for p in x2.DEVS],
              "X4 protocol")
        todo[name] = d, c
    check(set(todo) == set(POLICIES) | ENDS.keys(), "incomplete grid")
    return todo


def traces(rows, name):
    dummy = SimpleNamespace(side=448, n=256, taps=[16])
    a, b = [pm.PixelMirrorHost(dummy, p) for p in ENDS]
    result = []
    for row in rows:
        old, new = a.trace(row), b.trace(row)
        if name in ENDS:
            result.append(old if name == "identity" else new)
            continue
        ref, flipped = old["reference"], new["reference"]
        roles = {k: (flipped if name[i] == "1" else ref)["key"] for i, k in enumerate(ROLES)}
        result.append(dict(version="reference-factor-v1", pixel_version=pm.VERSION, plan=name, side=448,
                           query=old["query"], native=ref, ref_v=flipped, roles=roles))
    return result


def layout(t, name, row, locks):
    bits = ENDS.get(name, name)
    lm, pick, field = map(int, bits)
    vid, sid = row["view_id"], row["support_view_ids"][0]
    check(set(t) == {"id", "view_id", "route", "slots", "positions"} and t["route"] == "wide"
          and t["view_id"] == vid and len(t["positions"]) == 4, "layout")
    ref, q = t["slots"]
    m, idx = q["meta"], q["idx"]
    rs.expect(m, name, name="wide", hw=[16, 16], k=64, evidence="map", control="aligned")
    check(len(idx) == 64 and idx == sorted(set(idx)) and 0 <= idx[0] <= idx[-1] < 256
          and q["sources"] == [[i] for i in idx] and len(m["selected_wide"]) == 64
          and np.isfinite(m["selected_wide"]).all()
          and all(len(bytes.fromhex(q[k])) == 32 for k in ("feature_sha256", "extra_sha256", "adapted_sha256")),
          "invalid wide input")
    stable(locks["ref"], (sid, lm), ref, "language reference")
    stable(locks["pick"], (vid, pick), (idx, q["feature_sha256"], t["positions"]), "selection or M-RoPE")
    stable(locks["map"], (vid, pick, field), q, "map or adapted content")
    for i, value in zip(idx, m["selected_wide"], strict=True):
        stable(locks["point"], (vid, field, i), value, "overlapping map values")
    if bits in ENDS.values():
        stable(locks["endpoint"], (vid, bits), t, "endpoint vs X2")


def collect(root, todo):
    files, runs = [], []
    panels = load_panels(root/"manifests", x2.DEVS, 1, files)
    rows = [r for p in x2.DEVS for r in panels[p]]
    check(len(rows) == len({r["group_id"] for r in rows}) == 384, "group count")
    check(digest(fo.TOKENIZER) == rs.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    locks, saved, values = defaultdict(dict), {}, {}
    for name, (d, c) in todo.items():
        dest = defaultdict(dict)
        # field_order's same-reference and same-selection constraints hold per run.
        run = fo.collect(d, panels, 1, tok, defaultdict(dict), dest, files)
        stable(locks["weights"], "all", run["protocol"], "protocol or checkpoint")
        result = read(d/"result.json")
        check(result["cache_hits"] == (2 if name in ENDS else 3)*len(rows) and not result["cache_writes"],
              "cache accounting")
        prep = d/"preprocess.json"
        h = digest(prep)
        check(h == read(d/"evidence.json")[prep.name]["sha256"] and read(prep) == traces(rows, name),
              "X2 source keys or X4 role assignment")
        run["hashes"].update({"preprocess.json": h, "evidence.json": digest(d/"evidence.json")})
        runs.append(dict(label=c["label"], **run))
        with gzip.open(d/"layouts.jsonl.gz") as stream:
            for row, line in zip(rows, stream, strict=True):
                layout(rs.parse(line), name, row, locks)
        wide = dest[c["adapter"]+"/wide"]
        saved[name] = {qid: (p["first_id"], p["logits"]) for qid, p in wide.items()}
        if name in POLICIES:
            values[name] = {r["view_id"]: x2.decode(r, {f: wide[r["questions"][f]["question_id"]]
                                                        for f in FIELDS}, "identity") for r in rows}
    replay = [dict(x2=p, plan=b, **compare(saved[p], saved[b])) for p, b in ENDS.items()]
    return panels, values, locks, replay, dict(files=files, runs=runs, tokenizer=rs.TOKENIZER)


def verify_inputs(root, panels, locks):
    """Check selection and map against two separate CPU fields over the original 256 locations."""
    cache = {}
    def load(info):
        key = pm.cache_key(info["view_id"], info["sha256"], info["axis"])
        i = info["key"]
        check(pm._ident(key) == i, "cache key")
        folder = root/"cache/vision-448"
        file = (folder if info["axis"] == "identity" else folder/pm.VERSION)/(i+".pt")
        data = pm._read(file, key, i)["data"]
        cache[i] = dict(key=i, sha256=digest(file), axis=info["axis"], view=info["view_id"])
        return data

    def unit(data):
        return torch.nn.functional.normalize(data["h16"].float().reshape(1024, 1280), dim=1)

    groups = pool_groups(448, 16)
    entries = []
    bank = defaultdict(list)
    for panel, rows in panels.items():
        for row, info in zip(rows, traces(rows, "000"), strict=True):
            bank[row["support_view_ids"][0]].append((panel, row, info))
    for sid, group in bank.items():
        refs = []
        for bit, tag in enumerate(("native", "ref_v")):
            data = load(group[0][2][tag])
            pooled = data["z"][torch.tensor(groups)].float().mean(1).bfloat16()
            check(locks["ref"][sid, bit] == dict(idx=[g[0] for g in groups], sources=groups,
                  meta=dict(name="pool", hw=[16, 16], k=16, grid=[4, 4]),
                  feature_sha256=rs.signature(pooled)), "pooled reference")
            refs.append(unit(data))
        for panel, row, info in group:
            vid = row["view_id"]
            data = load(info["query"])
            u = unit(data)
            fields = [(1-(u@r.T).amax(1)).view(256, 4).amax(1) for r in refs]
            anchors = [locks["pick"][vid, bit][0] for bit in (0, 1)]
            shared = len(set(anchors[0]) & set(anchors[1]))
            for pick, idx in enumerate(anchors):
                check(rs.signature(data["z"][idx]) == locks["pick"][vid, pick][1], "query content")
                top = fields[pick].argsort(descending=True, stable=True)[:64].tolist()
                omitted = sorted(set(range(256))-set(idx))
                gap = float(fields[pick][idx].min()-fields[pick][omitted].max())
                check(gap >= -2*x2.TOL, "reference for selection")
                for field, scores in enumerate(fields):
                    m = locks["map"][vid, pick, field]["meta"]
                    err = float((scores[idx]-torch.tensor(m["selected_wide"])).abs().max())
                    check(err <= x2.TOL, "reference for map")
                    med = scores.median()
                    scale = (scores-med).abs().median().clamp_min(1e-4)*1.4826
                    entries.append(dict(panel=panel, group=row["group_id"], selection=pick, map=field,
                                        shared=shared, cpu_overlap=len(set(idx)&set(top)), cpu_gap=gap,
                                        cpu_median=med.item(), cpu_scale=scale.item(), max_abs=err))
    return list(cache.values()), entries


def metrics(answers, visible):
    hit = {f: answers[f]["raw"] == answers[f]["truth"] for f in FIELDS}
    loc, vis = answers["loc"], answers["vis"]
    result = dict(**hit, singles=all(hit[f] for f in FIELDS[:3]), all_four=all(hit.values()),
                  alarm=vis["raw"] == "Yes", vis_gap=vis["scores"]["Yes"]-vis["scores"]["No"],
                  loc_none=loc["raw"] == NONE, loc_margin=x2.lead(loc),
                  loc_gap=max(loc["scores"][k] for k in x2.QUADS)-loc["scores"][NONE])
    for f in FIELDS:
        raw = answers[f]["raw"]
        result[f+"_invalid"] = raw == "invalid"
        if f != "vis":
            result[f+"_alarm"] = raw not in ("invalid", NONE)
    if visible:
        result.update(forced_loc=loc["forced"] == loc["truth"], forced_margin=x2.lead(loc, True),
                      forced_tie=loc["tied"], forced_type=answers["type"]["forced"] == answers["type"]["truth"])
    return result


def coefficients():
    """Finite differences averaged over untouched factors, plus six factor insertion orders."""
    eye = np.eye(8)
    weights = {("total", "111-000"): eye[7]-eye[0]}
    for degree in (1, 2, 3):
        for roles in combinations(ROLES, degree):
            signs = [np.prod([1 if i & BITS[r] else -1 for r in roles]) for i in range(8)]
            key = "main" if degree == 1 else "interaction"
            weights[key, "*".join(roles)] = np.asarray(signs)/(2**(3-degree))
    for r in ROLES:
        weights["shapley", r] = np.zeros(8)
    for path in permutations(ROLES):
        i = 0
        for r in path:
            j = i | BITS[r]
            weights["shapley", r] += (eye[j]-eye[i])/6
            i = j
    check(np.allclose(sum(weights["shapley", r] for r in ROLES), eye[7]-eye[0]), "Shapley additivity")
    return weights


def contrasts(rows, values, tab, info, draws, seed):
    products = [r["category"] for r in rows]
    visible = info["subset"] == "visible"
    obs = [[metrics(values[b][r["view_id"]], visible) for b in POLICIES] for r in rows]
    keys = list(obs[0][0])
    data = np.array([[list(a.values()) for a in item] for item in obs], dtype=float)
    info = dict(**info, n=len(rows), products=len(set(products)))
    for i, plan in enumerate(POLICIES):
        tab["arms"].append(dict(**info, plan=plan, **dict(zip(keys, data[:, i].mean(0)))))
    coeff = coefficients()
    edges = {(r, b, f"{i|bit:03b}"): np.eye(8)[i|bit]-np.eye(8)[i]
             for r, bit in BITS.items() for i, b in enumerate(POLICIES) if not i & bit}
    edges["total", "000", "111"] = np.eye(8)[7]-np.eye(8)[0]
    matrix = np.stack([*coeff.values(), *edges.values()])
    mean = data.mean(0)
    delta = matrix@mean
    reps = bootstrap(data.reshape(len(rows), -1), products, draws, seed)
    if reps is not None:
        boot = matrix@reps.reshape(draws, 8, len(keys))
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    else:
        lo = hi = np.full_like(delta, None, dtype=object)
    for i, (kind, factor) in enumerate(coeff):
        for j, metric in enumerate(keys):
            tab["effects"].append(dict(**info, kind=kind, factor=factor, metric=metric,
                                       delta=delta[i, j], lo=lo[i, j], hi=hi[i, j]))
    for i, (factor, a, b) in enumerate(edges, start=len(coeff)):
        x, y = int(a, 2), int(b, 2)
        changes = data[:, y]-data[:, x]
        for j, metric in enumerate(keys):
            tab["edges"].append(dict(**info, factor=factor, a=a, b=b, metric=metric, before=mean[x, j],
                after=mean[y, j], delta=delta[i, j], lo=lo[i, j], hi=hi[i, j],
                up=int((changes[:, j] > 0).sum()), down=int((changes[:, j] < 0).sum())))


def summarize(panels, values, draws, seed):
    tables = defaultdict(list)
    pooled = [r for rows in panels.values() for r in rows]
    for panel, part in [*panels.items(), ("pooled", pooled)]:
        for subset in ("visible", "normal", "invisible"):
            rows = [r for r in part if r["visibility"] == subset]
            if rows:
                contrasts(rows, values, tables, dict(panel=panel, subset=subset), draws, seed)
    return tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs=8, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and a.bootstrap > 0 and a.seed >= 0
          and a.out.resolve().parent == (root/"scores").resolve() and not a.out.is_symlink()
          and a.out.name.startswith("reference-factor-audit-")
          and not any(a.out.glob("*.csv")) and not (a.out/"summary.json").exists(), "CPU or new output path")
    panels, values, locks, replay, meta = collect(root, jobs(root, a.runs))
    print(replay, flush=True)
    exact = all(r["first_changed"] == r["logits_changed"] == 0 for r in replay)
    sources = ("reference_factor_audit", "reference_factor", "pixel_audit", "pixel_mirror", "axis_audit",
               "reference_score", "field_order", "control_score", "score", "score_io", "host", "resolution")
    meta.update(groups=384, command=sys.argv, config=CONFIG, bootstrap=a.bootstrap, seed=a.seed,
                replay_exact=exact, source={m: digest(EXP/"lt"/(m+".py")) for m in sources},
                roles=ROLES, tolerance=x2.TOL)
    if not exact:
        x2.save(a.out, {"replay": replay}, meta)
        raise ValueError("X4 endpoint disagreement with X2")
    cache, checks = verify_inputs(root, panels, locks)
    meta.update(cache_entries=len(cache), wide_checks=len(checks),
                min_cpu_overlap=min(r["cpu_overlap"] for r in checks),
                max_abs=max(r["max_abs"] for r in checks))
    tables = summarize(panels, values, a.bootstrap, a.seed)
    tables.update(cache=cache, checks=checks, replay=replay)
    x2.save(a.out, tables, meta)


if __name__ == "__main__":
    main()
