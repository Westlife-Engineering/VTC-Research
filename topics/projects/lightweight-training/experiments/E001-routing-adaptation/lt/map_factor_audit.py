"""X5. Replay the two X4 endpoints, then attribute the map-only difference by input block."""
import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

from . import field_order as fo, pixel_audit as x2, pixel_mirror as pm
from . import reference_factor_audit as x4, reference_score as rs
from .axis_audit import compare
from .control_score import digest, load_panels, read, stable
from .map_factor import POLICIES, ROLES, validate
from .resolution import pool_groups
from .score_io import FIELDS, check


EXP = Path(__file__).resolve().parents[1]
CONFIG = "fbc7957b98e7cca6247b86e058ecf398182e3359d7903288a60355cb23bc4177"
OPERATOR = "ac8ff5e592e20b815ea3b491418e05385740049a31ee6c6ebcf1d7d1c29e8fb0"
EVIDENCE = "10a28baa6ded4941878a34ca04448673dd0f64280c004d4d1a74ce2b772ca021"
ENDS = {"X4-000": "000", "X4-001": "111"}
GROUPS = (slice(0, 1), slice(1, 5), slice(5, 8))


def jobs(root, paths):
    spec = EXP/"configs/x5.json"
    check(digest(spec) == CONFIG and digest(EXP/"lt/map_factor.py") == OPERATOR, "X5 version")
    cfg = read(spec)
    plan = {j["map_factor"]: {**cfg["common"], **j} for j in cfg["jobs"]}
    parents = dict(zip(ENDS, plan["000"]["parents"], strict=True))
    check(set(plan) == set(POLICIES) and all(j["parents"] == list(parents.values()) for j in plan.values()),
          "X5 parent grid")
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
        for module in ("worker", "host", "learn", "pixel_mirror", "reference_factor", "resolution",
                       "routes", "routes_map", "evidence"):
            f = f"lt/{module}.py"
            check(digest(src/f) == manifest[f], "worker drift")
        check(manifest["lt/pixel_mirror.py"] == x2.OPERATOR and manifest["lt/evidence.py"] == EVIDENCE
              and manifest["lt/reference_factor.py"] == x4.OPERATOR, "source operator")
        if c["label"] in ENDS:
            name = c["label"]
            x4.validate(c)
            check(parents[name] == d.name and c["reference_factor"] == name[-3:] and not c.get("map_factor")
                  and digest(src/"configs/x4.json") == x4.CONFIG, "wrong X4")
        else:
            validate(c)
            name = c["map_factor"]
            rs.expect(c, name, **{k: v for k, v in plan[name].items() if k != "parents"})
            check(digest(src/"configs/x5.json") == CONFIG and digest(src/"lt/map_factor.py")
                  == manifest["lt/map_factor.py"] == OPERATOR, "X5 worker")
        check(name not in todo and c["deterministic"] and (c["start"], c["stop"], c["stride"]) == (0, None, 1)
              and list(c["manifests"]) == [str(root/f"manifests/{p}.jsonl") for p in x2.DEVS], "protocol")
        todo[name] = d, c
    check(set(todo) == set(POLICIES) | ENDS.keys(), "incomplete grid")
    return todo


def traces(rows, name):
    if name in ENDS:
        return x4.traces(rows, name[-3:])
    pre = x4.traces(rows, "000")
    for item in pre:
        native, mirror = item["native"]["key"], item["ref_v"]["key"]
        roles = dict(language=native, selection=native)
        for factor, bit in zip(ROLES, name, strict=True):
            roles[factor] = mirror if bit == "1" else native
        item.update(version="map-factor-v1", plan=name, roles=roles)
    return pre


def profile(field, idx):
    """Independent, lower-median reconstruction over a full recorded FP32 comparison."""
    ordered = field.sort().values
    med = ordered[127]
    scale = (field-med).abs().sort().values[127].clamp_min(1e-4)*1.4826
    v = field[idx]
    rel = ((v-med)/scale).clamp(-4, 12)
    constants = torch.stack([ordered[-2:].mean(), med, scale]).expand(len(idx), 3)
    levels = torch.stack([rel, rel.clamp_min(0), (rel-2).clamp_min(0), (rel-4).clamp_min(0)], 1)/4
    return torch.cat([v[:, None], levels, constants], 1)


def layout(t, name, row, locks):
    vid, sid = row["view_id"], row["support_view_ids"][0]
    check(set(t) == {"id", "view_id", "route", "slots", "positions"} and t["route"] == "wide"
          and t["view_id"] == vid and len(t["positions"]) == 4, "layout")
    ref, q = t["slots"]
    idx, m = q["idx"], q["meta"]
    rs.expect(m, name, name="wide", hw=[16, 16], k=64, evidence="map", control="aligned")
    check(idx == sorted(set(idx)) and len(idx) == 64 and 0 <= idx[0] <= idx[-1] < 256
          and q["sources"] == [[i] for i in idx] and len(m["selected_wide"]) == 64
          and all(len(bytes.fromhex(q[k])) == 32 for k in ("feature_sha256", "extra_sha256", "adapted_sha256")),
          "invalid wide input")
    stable(locks["ref"], sid, ref, "original language reference")
    stable(locks["pick"], vid, (idx, q["feature_sha256"], t["positions"]), "original selection and M-RoPE")
    plan = ENDS.get(name, name)
    stable(locks["raw"], (vid, plan[0]), m["selected_wide"], "raw score block")
    if name in ENDS:
        check("map_factor" not in m, "unexpected X4 metadata")
        stable(locks["end"], (vid, plan), t, "X4 endpoint")
        return
    audit = m["map_factor"]
    check(audit["plan"] == plan, "plan")
    fields = torch.tensor(audit["fields"], dtype=torch.float32)
    observed = torch.tensor(audit["channels"], dtype=torch.float32)
    check(fields.shape == (2, 256) and observed.shape == (64, 8)
          and torch.isfinite(fields).all() and torch.isfinite(observed).all()
          and rs.signature(observed) == q["extra_sha256"], "observed map digest or shape")
    stable(locks["fields"], vid, audit["fields"], "field drift")
    check(fields[0].argsort(descending=True, stable=True)[:64].sort().values.tolist() == idx,
          "unexpected top64")
    check(observed[:, 0].tolist() == m["selected_wide"], "selected_wide")
    profiles = [profile(f, idx) for f in fields]
    for j, (bit, block) in enumerate(zip(plan, GROUPS, strict=True)):
        actual = observed[:, block]
        err = float((actual-profiles[int(bit)][:, block]).abs().max())
        check(err <= (2e-6 if j == 1 else 0.), f"channel source {ROLES[j]}")
        stable(locks["block"], (vid, j, bit), rs.signature(actual), "block across other factors")
        locks["error"][vid] = max(locks["error"].get(vid, 0.), err)
    if plan in ENDS.values():
        # The new audit payload is the only permitted difference in layout.
        clean = dict(q, meta={k: v for k, v in m.items() if k != "map_factor"})
        stable(locks["end"], (vid, plan), dict(t, slots=[ref, clean]), "X4 endpoint")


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
        run = fo.collect(d, panels, 1, tok, defaultdict(dict), dest, files)
        stable(locks["weights"], "all", run["protocol"], "protocol or checkpoint")
        result = read(d/"result.json")
        check(result["cache_hits"] == 3*len(rows) and not result["cache_writes"], "cache accounting")
        prep = d/"preprocess.json"
        h = digest(prep)
        check(h == read(d/"evidence.json")[prep.name]["sha256"] and read(prep) == traces(rows, name),
              "reference or channel role assignment")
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
    replay = [dict(x4=p, plan=b, **compare(saved[p], saved[b])) for p, b in ENDS.items()]
    return panels, values, locks, replay, dict(files=files, runs=runs, tokenizer=rs.TOKENIZER)


def verify_inputs(root, panels, locks):
    """Verify all 256 recorded scores per support version, including discarded locations."""
    base = root/"cache/vision-448"
    cache = {}
    def load(info):
        key = pm.cache_key(info["view_id"], info["sha256"], info["axis"])
        ident = info["key"]
        check(pm._ident(key) == ident, "cache key")
        path = (base if info["axis"] == "identity" else base/pm.VERSION)/(ident+".pt")
        data = pm._read(path, key, ident)["data"]
        cache[ident] = dict(key=ident, sha256=digest(path), axis=info["axis"], view=info["view_id"])
        z = torch.nn.functional.normalize(data["h16"].float().reshape(1024, 1280), dim=1)
        return data["z"], z

    groups = pool_groups(448, 16)
    entries = []
    bank = defaultdict(list)
    for panel, rows in panels.items():
        for row, info in zip(rows, traces(rows, "000"), strict=True):
            bank[row["support_view_ids"][0]].append((panel, row, info))
    for sid, group in bank.items():
        original, native = load(group[0][2]["native"])
        _, vertical = load(group[0][2]["ref_v"])
        pooled = original[torch.tensor(groups)].float().mean(1).bfloat16()
        check(locks["ref"][sid] == dict(idx=[g[0] for g in groups], sources=groups,
              meta=dict(name="pool", hw=[16, 16], k=16, grid=[4, 4]),
              feature_sha256=rs.signature(pooled)), "pooled reference")
        for panel, row, info in group:
            vid = row["view_id"]
            z, u = load(info["query"])
            cpu = torch.stack([(1-(u@r.T).amax(1)).view(256, 4).amax(1) for r in (native, vertical)])
            fields = torch.tensor(locks["fields"][vid], dtype=torch.float32)
            error = float(abs(fields-cpu).max())
            check(error <= x2.TOL, "dense field drift")
            idx, sig, _ = locks["pick"][vid]
            check(rs.signature(z[idx]) == sig, "original query content")
            overlap = len(set(idx) & set(cpu[0].argsort(descending=True, stable=True)[:64].tolist()))
            a, b = [profile(field, idx) for field in fields]
            entries.append(dict(panel=panel, group=row["group_id"], cpu_overlap=overlap,
                                field_error=error, channel_error=locks["error"][vid],
                                raw_delta=float((b[:, 0]-a[:, 0]).mean()),
                                rel_delta=float((b[:, 1]-a[:, 1]).mean()*4),
                                top_delta=float(b[0, 5]-a[0, 5]), median_delta=float(b[0, 6]-a[0, 6]),
                                scale_delta=float(b[0, 7]-a[0, 7])))
    return list(cache.values()), entries


def summarize(panels, values, draws, seed):
    """X4's bit algebra is identical. Translate role labels only after computing all contrasts."""
    check(tuple(POLICIES) == x4.POLICIES and x4.ROLES == ("language", "selection", "map"), "axis order")
    results = x4.summarize(panels, values, draws, seed)
    labels = dict(zip(x4.ROLES, ROLES, strict=True))
    for name in ("effects", "edges"):
        for r in results[name]:
            parts = r["factor"].split("*")
            r["factor"] = "*".join(labels.get(p, p) for p in parts)
    return results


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
          and a.out.name.startswith("map-factor-audit-")
          and not any(a.out.glob("*.csv")) and not (a.out/"summary.json").exists(), "CPU or new output path")
    panels, values, locks, replay, meta = collect(root, jobs(root, a.runs))
    print(replay, flush=True)
    exact = all(r["first_changed"] == r["logits_changed"] == 0 for r in replay)
    sources = ("map_factor", "map_factor_audit", "evidence", "reference_factor_audit", "reference_factor",
               "pixel_audit", "pixel_mirror", "axis_audit", "reference_score", "field_order",
               "control_score", "score", "score_io", "host", "resolution")
    meta.update(groups=384, command=sys.argv, config=CONFIG, bootstrap=a.bootstrap, seed=a.seed,
                replay_exact=exact, source={m: digest(EXP/"lt"/(m+".py")) for m in sources},
                roles=ROLES, tolerance=x2.TOL)
    if not exact:
        x2.save(a.out, {"replay": replay}, meta)
        raise ValueError("X5 endpoint disagreement with X4")
    cache, checks = verify_inputs(root, panels, locks)
    meta.update(cache_entries=len(cache), wide_checks=2*len(checks),
                min_cpu_overlap=min(r["cpu_overlap"] for r in checks),
                max_abs=max(r["field_error"] for r in checks),
                channel_error=max(r["channel_error"] for r in checks))
    tables = summarize(panels, values, a.bootstrap, a.seed)
    tables.update(cache=cache, checks=checks, replay=replay)
    x2.save(a.out, tables, meta)


if __name__ == "__main__":
    main()
