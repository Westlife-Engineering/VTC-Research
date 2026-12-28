"""X6. Validate native X5 selection and estimate rank, value and normalization effects."""
import argparse
from collections import defaultdict
import gzip
import os
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from . import field_order as fo, map_factor_audit as x5, pixel_audit as x2
from . import reference_factor_audit as x4, reference_score as rs
from .axis_audit import compare
from .control_score import digest, load_panels, read, stable
from .rank_transport import POLICIES, ROLES, validate
from .score import bootstrap
from .score_io import FIELDS, check

EXP = Path(__file__).resolve().parents[1]
CONFIG = "b522b34e096ac5b5100602ef8a59eb2710a6e3d425f27707cbec78eb07afdff7"
OPERATOR = "0817e02ea15d16944d04f13f14cb1a33618cfd94b80df78098e443998cda1117"
ENDS = {"X5-000": "000", "X5-010": "111"}
PAIRS = (("rank", "distribution", 4, 3), ("local", "normalization", 6, 1))


def jobs(root, paths):
    spec = EXP/"configs/x6.json"
    check(digest(spec) == CONFIG and digest(EXP/"lt/rank_transport.py") == OPERATOR, "X6 version")
    cfg = read(spec)
    plans = {j["rank_transport"]: {**cfg["common"], **j} for j in cfg["jobs"]}
    parents = dict(zip(ENDS, plans["000"]["parents"], strict=True))
    check(set(plans) == set(POLICIES) and all(j["parents"] == list(parents.values())
          for j in plans.values()), "X6 parent grid")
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
        for module in ("worker", "host", "learn", "pixel_mirror", "reference_factor", "map_factor",
                       "resolution", "routes", "routes_map", "evidence"):
            f = f"lt/{module}.py"
            check(digest(src/f) == manifest[f], "worker drift")
        check(manifest["lt/pixel_mirror.py"] == x2.OPERATOR and manifest["lt/evidence.py"] == x5.EVIDENCE
              and manifest["lt/reference_factor.py"] == x4.OPERATOR
              and manifest["lt/map_factor.py"] == x5.OPERATOR, "source operator")
        if c["label"] in ENDS:
            name = c["label"]
            x5.validate(c)
            check(parents[name] == d.name and c["map_factor"] == name[-3:] and not c.get("rank_transport")
                  and digest(src/"configs/x5.json") == x5.CONFIG, "wrong X5")
        else:
            validate(c)
            name = c["rank_transport"]
            rs.expect(c, name, **{k: v for k, v in plans[name].items() if k != "parents"})
            check(digest(src/"configs/x6.json") == CONFIG and digest(src/"lt/rank_transport.py")
                  == manifest["lt/rank_transport.py"] == OPERATOR, "X6 worker")
        check(name not in todo and c["deterministic"] and (c["start"], c["stop"], c["stride"]) == (0, None, 1)
              and list(c["manifests"]) == [str(root/f"manifests/{p}.jsonl") for p in x2.DEVS], "protocol")
        todo[name] = d, c
    check(set(todo) == set(POLICIES) | ENDS.keys(), "incomplete grid")
    return todo


def traces(rows, name):
    if name in ENDS:
        return x5.traces(rows, name[-3:])
    pre = x5.traces(rows, "000")
    for item in pre:
        native, mirror = item["native"]["key"], item["ref_v"]["key"]
        roles = item["roles"]
        del roles["relative"]
        for role, bit in zip(ROLES, name, strict=True):
            roles[role] = mirror if bit == "1" else native
        item.update(version="rank-transport-v1", plan=name)
    return pre


def reference(fields, idx, plan):
    """Independent Python order and exact lower-median indices on the recorded FP32 fields."""
    rank, value, norm = map(int, plan)
    orders = [sorted(idx, key=lambda j: (-field[j], j)) for field in fields]
    by_rank = dict(zip(orders[rank], orders[value], strict=True))
    donors = [by_rank[i] for i in idx]
    source = torch.tensor(fields, dtype=torch.float32)
    base = x5.profile(source[0], idx)
    stats = x5.profile(source[norm], idx)[0]
    rel = ((source[value, donors]-stats[6])/stats[7]).clamp(-4, 12)
    base[:, 1:5] = torch.stack([rel, rel.clamp_min(0), (rel-2).clamp_min(0), (rel-4).clamp_min(0)], 1)/4
    return donors, base, [idx.index(i) for i in orders[rank]]


def layout(t, name, row, locks):
    vid = row["view_id"]
    ref, q = t["slots"]
    idx, meta = q["idx"], q["meta"]
    parent = name in ENDS
    plan = ENDS.get(name, name)
    payload = "map_factor" if parent else "rank_transport"
    audit = meta[payload]
    if parent:
        x5.layout(t, name[-3:], row, locks)
    check(set(q) == {"idx", "sources", "feature_sha256", "extra_sha256", "adapted_sha256", "meta"}
          and len(bytes.fromhex(q["adapted_sha256"])) == 32 and t["view_id"] == vid, "query keys")
    # Every archived field except the changed channels and their downstream projection is fixed.
    clean = dict(q, meta={k: v for k, v in meta.items() if k != payload})
    fixed = {k: v for k, v in clean.items() if k not in ("extra_sha256", "adapted_sha256")}
    stable(locks["fixed"], vid, dict(t, slots=[ref, fixed]), "non-relative layout")
    stable(locks["fields"], vid, audit["fields"], "source fields")
    if plan in ENDS.values():
        stable(locks["endpoint"], (vid, plan), dict(t, slots=[ref, clean]), "X5 endpoint")
    if parent:
        return
    check(set(audit) == {"plan", "fields", "channels", "donors"} and audit["plan"] == name, "plan")
    expected, base, order = reference(audit["fields"], idx, plan)
    check(expected == audit["donors"], "donor mismatch")
    actual = torch.tensor(audit["channels"], dtype=torch.float32)
    check(actual.shape == (64, 8) and bool(actual.isfinite().all())
          and rs.signature(actual) == q["extra_sha256"], "matrix digest")
    check(torch.equal(actual[:, [0, 5, 6, 7]], base[:, [0, 5, 6, 7]]), "raw/global changed")
    rel = actual[:, 1:5]
    error = float(abs(rel-base[:, 1:5]).max())
    check(error <= 2.e-6, "relative mismatch")
    locks["error"][vid] = max(locks["error"].get(vid, 0.), error)
    # Identical value/normalization must have a byte-identical multiset of four-tuples.
    stable(locks["multiset"], (vid, plan[1:]), rs.signature(rel[order]), "rank changed multiset")
    stable(locks["assignment"], (vid, plan[:2]), expected, "normalization changed donor")
    stable(locks["projection"], (vid, q["extra_sha256"]), q["adapted_sha256"], "projection drift")
    locks["rel"][vid, plan] = rel[:, 0]*4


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
              "reference or score role assignment")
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
    replay = [dict(x5=p, plan=b, **compare(saved[p], saved[b])) for p, b in ENDS.items()]
    return panels, values, locks, replay, dict(files=files, runs=runs, tokenizer=rs.TOKENIZER)


def movements(panels, locks):
    """Quantify the actual perturbation, including raw-score ties and saturation."""
    stats = []
    for panel, rows in panels.items():
        for row in rows:
            vid = row["view_id"]
            idx = locks["pick"][vid][0]
            fields = locks["fields"][vid]
            order = [sorted(idx, key=lambda j: (-v[j], j)) for v in fields]
            a, b = order
            distance = np.array([b.index(j)-rank for rank, j in enumerate(a)])
            quadrant = lambda j: int(j % 16 >= 8) + 2*int(j >= 128)
            common = dict(panel=panel, group=row["group_id"], visibility=row["visibility"],
                          native_ties=64-len(set(fields[0][i] for i in idx)),
                          ref_v_ties=64-len(set(fields[1][i] for i in idx)),
                          top_changed=int(a[0] != b[0]), top8_shared=len(set(a[:8]) & set(b[:8])),
                          rank_correlation=1-6*float(distance@distance)/(64*(64**2-1)),
                          rank_moved=int(np.count_nonzero(distance)),
                          rank_cross_quad=sum(quadrant(i) != quadrant(j) for i, j in zip(a, b)))
            for plan in POLICIES:
                rel, base = (locks["rel"][vid, name] for name in (plan, "000"))
                stats.append(dict(**common, plan=plan, changed=int((rel != base).sum()),
                                  mean_abs=float((rel-base).abs().mean()), mean=float(rel.mean()),
                                  peak=float(rel.max()), above2=int((rel > 2).sum()),
                                  above4=int((rel > 4).sum()), saturated=int(((rel == -4) | (rel == 12)).sum())))
    return stats


def paired_contrasts(rows, values, panel, subset, draws, seed):
    """Two predeclared four-corner comparisons. Preserve product pairing across every corner."""
    products = [r["category"] for r in rows]
    data = [[x4.metrics(values[p][r["view_id"]], subset == "visible") for p in POLICIES] for r in rows]
    metrics = list(data[0][0])
    y = np.array([[list(v.values()) for v in obs] for obs in data], float)
    reps = bootstrap(y.reshape(len(rows), -1), products, draws, seed)
    for left, right, i, j in PAIRS:
        # The main effect averaged over the two settings of the other block
        # is also this block's two-factor Shapley allocation.
        edges = [(left, 0, i), (left, j, 7), (right, 0, j), (right, i, 7)]
        eye = np.eye(8)
        e = [eye[b]-eye[a] for _, a, b in edges]
        coeffs = [("edge", f, f"{a:03b}", f"{b:03b}", w) for (f, a, b), w in zip(edges, e)]
        coeffs.extend([("shapley", left, "", "", (e[0]+e[1])/2),
                       ("shapley", right, "", "", (e[2]+e[3])/2),
                       ("interaction", left+"*"+right, "", "", e[1]-e[0])])
        matrix = np.stack([x[4] for x in coeffs])
        delta = matrix@y.mean(0)
        if reps is not None:
            boot = matrix@reps.reshape(draws, 8, len(metrics))
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        else:
            lo = hi = np.full_like(delta, None, dtype=object)
        for h, (kind, factor, a, b, _) in enumerate(coeffs):
            if kind == "edge":
                diff = y[:, int(b, 2)]-y[:, int(a, 2)]
            for t, m in enumerate(metrics):
                yield dict(panel=panel, subset=subset, n=len(rows), products=len(set(products)),
                           pair=left+"+"+right, kind=kind, factor=factor, a=a, b=b, metric=m,
                           delta=delta[h, t], lo=lo[h, t], hi=hi[h, t],
                           up=int((diff[:, t] > 0).sum()) if a else None,
                           down=int((diff[:, t] < 0).sum()) if a else None)


def summarize(panels, values, draws, seed):
    check(tuple(POLICIES) == x4.POLICIES and x4.ROLES == ("language", "selection", "map"), "factor order")
    tables = x4.summarize(panels, values, draws, seed)
    rename = dict(zip(x4.ROLES, ROLES, strict=True))
    for key in ("effects", "edges"):
        for r in tables[key]:
            r["factor"] = "*".join(rename.get(p, p) for p in r["factor"].split("*"))
    pooled = [r for part in panels.values() for r in part]
    for panel, part in [*panels.items(), ("pooled", pooled)]:
        for subset in ("visible", "normal", "invisible"):
            rows = [r for r in part if r["visibility"] == subset]
            if rows:
                tables["pairs"].extend(paired_contrasts(rows, values, panel, subset, draws, seed))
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
          and a.out.name.startswith("rank-transport-audit-")
          and not any(a.out.glob("*.csv")) and not (a.out/"summary.json").exists(), "CPU or new output path")
    panels, values, locks, replay, meta = collect(root, jobs(root, a.runs))
    print(replay, flush=True)
    exact = all(r["first_changed"] == r["logits_changed"] == 0 for r in replay)
    sources = ("rank_transport", "rank_transport_audit", "map_factor", "map_factor_audit", "evidence",
               "reference_factor_audit", "reference_factor", "pixel_audit", "pixel_mirror", "axis_audit",
               "reference_score", "field_order", "control_score", "score", "score_io", "host", "resolution")
    meta.update(groups=384, command=sys.argv, config=CONFIG, bootstrap=a.bootstrap, seed=a.seed,
                replay_exact=exact, source={m: digest(EXP/"lt"/(m+".py")) for m in sources},
                roles=ROLES, tolerance=x2.TOL)
    if not exact:
        x2.save(a.out, {"replay": replay}, meta)
        raise ValueError("X6 endpoint disagreement with X5")
    cache, checks = x5.verify_inputs(root, panels, locks)
    meta.update(cache_entries=len(cache), wide_checks=2*len(checks),
                min_cpu_overlap=min(r["cpu_overlap"] for r in checks),
                max_abs=max(r["field_error"] for r in checks),
                channel_error=max(r["channel_error"] for r in checks))
    tables = summarize(panels, values, a.bootstrap, a.seed)
    tables.update(cache=cache, checks=checks, replay=replay, movements=movements(panels, locks))
    x2.save(a.out, tables, meta)


if __name__ == "__main__":
    main()
