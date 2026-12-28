"""CPU replay and paired predictive audit of the X3 scan orders."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from . import axis_audit as x1
from . import reference_score as rs
from .control_score import digest, load_panels, read, run_predictions, stable
from .field_order import TOKENIZER
from .paired_reference_audit import DEVS, EXP
from .score import bootstrap
from .score_io import FIELDS, NONE, check


POLICIES = ("identity", "column", "column_rev", "quad", "quad_rev", "random", "half", "half_rev")
FAMILIES = ("column", "quad", "half")
GRID = [(k, ad) for k in (16, 64) for ad in ("m512", "e1_map")]
SPECS = {"x1": "8ac6d22e4900342c538e2632fc0d649f45e213dd83009e2f0e55f8bb3d901e17",
         "x3": "42dc10cb7b7bb94e8bc1191b7572da390372c4bf44eb1d8394b22f2c85d2fc62"}
WORKERS = {"scan_order": "e3c6ed952ce68fe3b751b736ecf1e55030c07eafb00b86d0483b18b72463d4b5",
           "spatial_intervention": "61f0b083cc3c23d3bb8a802eb364bdc65d21bd0a8bb09bce6e103fc0c12222f4"}


def plans():
    plan, parents = {}, {}
    for batch, expected in SPECS.items():
        path = EXP/"configs"/(batch+".json")
        check(digest(path) == expected, "grid drift")
        spec = read(path)
        for j in spec["jobs"]:
            if batch == "x1" and not j["label"].endswith("-0"):
                continue
            plan[j["label"]] = {**spec["common"], **j}
            if batch == "x3":
                parent, = j["parents"]
                name = j["label"][:-1].replace("X3-", "X1-")+"0"
                stable(parents, name, parent, "X1 parent")
                n = int(j["label"][-1])
                check(j["routes"] == ["wide__"+p for p in POLICIES[4*n:4*n+4]], "route order")
    check(len(set(parents.values())) == 4 and len(plan) == 12 and parents.keys() <= plan.keys(), "arm grid")
    return plan, parents


def jobs(root, paths):
    plan, parents = plans()
    todo = {}
    for d in [*(root/"runs"/name for name in parents.values()), *paths]:
        check(d.resolve() == (root/"runs"/d.name).resolve(), "unexpected run path")
        rec = read(EXP/"results"/"runs"/(d.name+".json"))
        check(rec["status"] == read(d/"exit.json")["status"] == "passed"
              and rec["config_hash"] == digest(d/"config.json")
              and rec["evidence"][0]["sha256"] == digest(d/"evidence.json"), "unregistered run")
        c = read(d/"config.json")
        label = c["label"]
        check(label not in todo and label in plan, "unexpected or duplicate job")
        check(all(c[key] == v for key, v in plan[label].items() if key != "parents"), "job changed")
        old = label in parents
        check(not old or parents[label] == d.name, "wrong X1 identity")
        check(c["side"] == 448 and c["slots"] == [0] and c["ref_k"] == [16] and c["taps"] == [16]
              and c["fields"] == list(FIELDS) and c["micro_eval"] == 4
              and (c["start"], c["stop"], c["stride"]) == (0, None, 1)
              and list(c["manifests"]) == [str(root/"manifests"/(n+".jsonl")) for n in DEVS]
              and c.get("feature") == plan[label].get("feature")
              and not any(c.get(k) for k in ("mass_base", "pool", "bridge", "route_k", "pixel_mirror",
                                            "resolution", "prefix_distance", "scan_order" if old else "spatial")),
              "input controls")
        src = Path(c["source_dir"])
        manifest = read(src/"sha256.json")
        spec = "x1" if old else "x3"
        check(digest(src/f"configs/{spec}.json") == SPECS[spec], "worker grid changed")
        for module in ("host", "learn", "routes", "evidence", *WORKERS):
            if old and module == "scan_order":
                continue
            f = f"lt/{module}.py"
            check(digest(src/f) == manifest[f] == WORKERS.get(module, manifest[f]), "worker module drift")
        todo[label] = d, c
    check(plan.keys() == todo.keys(), "incomplete run grid")
    return todo


def order(idx, policy):
    """Enumerate dense coordinates by blocks independently of the worker's sort key."""
    k = len(idx)
    check(policy in POLICIES and k in (16, 64) and idx == sorted(set(idx))
          and 0 <= idx[0] < idx[-1] < 256, "dense anchors or policy")
    if policy == "random":
        return sorted(range(k), key=lambda j: sha256(f"X3/scan/v1/20261228/{k}/{j}".encode()).digest())
    if policy == "identity":
        return list(range(k))
    column = policy.startswith("column")
    blocks = range(16 if column else 2)
    if policy.endswith("_rev"):
        blocks = list(reversed(blocks))
    height = 8 if policy.startswith("quad") else 16
    width = 1 if column else 8
    rank = dict(zip(idx, range(k)))
    return [rank[v] for base in range(0, 16, height) for block in blocks
            for y in range(base, base+height) for x in range(block*width, (block+1)*width)
            if (v := 16*y+x) in rank]


def spatial(meta, policy, seq, ref, q, sig, length):
    idx = q["idx"]
    p = order(idx, policy)
    source = [idx[j] for j in p]
    old = rs.position(seq, [ref, q])
    check(rs.position(seq, [ref, {"idx": source}]) == (sig, length) and old[1] == length,
          "final M-RoPE or length")
    r, a = seq[0][0], seq[0][1]+15
    rs.expect(meta, policy, policy=policy, permutation=p, inverse=np.argsort(p).tolist(),
              source_idx=source, input_idx=idx, rope_idx=source, source_yx=[list(divmod(i, 16)) for i in source],
              axis="none" if policy in ("identity", "random") else "h", origin=a,
              reference_span=[r, r+16], reference_idx=ref["idx"], query_span=[a, a+len(idx)],
              reference_sha256=ref["feature_sha256"], positions_before_sha256=old[0],
              positions_after_sha256=sig, restored_sha256=meta["before_sha256"])
    if policy == "random":
        rs.expect(meta, policy, random_domain="X3/scan/v1/20261228")
    before, after = meta["before_sha256"], meta["after_sha256"]
    check(len(bytes.fromhex(before)) == len(bytes.fromhex(after)) == 32, "tensor digest")
    check(q.get("adapted_sha256", before) == before, "adapted tensor")
    check(source != idx or before == after, "identity content mismatch")
    return p


def collect(root, todo):
    files = []
    panels = load_panels(root/"manifests", DEVS, 1, files)
    rows = [r for p in DEVS for r in panels[p]]
    check(len(rows) == len({r["group_id"] for r in rows}) == 384, "group coverage")
    check(digest(TOKENIZER) == rs.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(TOKENIZER))
    runs, locks, values, saved = [], defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for label, (d, c) in todo.items():
        old = label.startswith("X1-")
        k, ad = c["k"], "e1_map" if c.get("feature") else "m512"
        run = run_predictions(d, panels, 1, set(), defaultdict(dict), {}, files)
        stable(locks["model"], (k, ad), run["protocol"], "X1 protocol")
        stable(locks["weights"], ad, run["protocol"]["weights"], "cross-budget weights")
        runs.append(dict(label=label, **run))
        with gzip.open(d/"layouts.jsonl.gz") as traces, (d/"pred.jsonl").open("rb") as preds:
            for row in rows:
                vid = row["view_id"]
                for route in c["routes"]:
                    t = rs.parse(next(traces))
                    pred = {f: rs.parse(next(preds)) for f in FIELDS}
                    if old and route != "wide__identity":
                        continue
                    policy = "x1" if old else route.removeprefix("wide__")
                    check(t["route"] == route and t["view_id"] == vid
                          and len(t["positions"]) == len(t["spatial"]) == 4, "order or count")
                    ref, q = t["slots"]
                    check(ref["meta"]["name"] == "pool" and ref["meta"]["grid"] == [4, 4]
                          and q["meta"]["name"] == "wide" and q["meta"]["k"] == k
                          and q["meta"]["hw"] == [16, 16] and q["sources"] == [[i] for i in q["idx"]],
                          "reference or query route")
                    if ad == "e1_map":
                        check(q["meta"]["evidence"] == "map" and q["meta"]["control"] == "aligned"
                              and len(q["meta"]["selected_wide"]) == k and len(q["extra_sha256"]) == 64
                              and len(q["adapted_sha256"]) == 64, "map input")
                    else:
                        check("extra_sha256" not in q and "adapted_sha256" not in q, "unexpected map")
                    stable(locks["ref"], row["support_view_ids"][0], ref, "support")
                    stable(locks["raw"], (vid, k), (q["idx"], q["feature_sha256"]), "raw input")
                    stable(locks["project"], (vid, k, ad), q, "adapter input and output")
                    for i, f in enumerate(FIELDS):
                        p, question = pred[f], row["questions"][f]
                        qid = question["question_id"]
                        check(p["question_id"] == qid and p["layout_id"] == t["id"] and p["route"] == route
                              and tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"],
                              "prediction order")
                        seq = rs.sequence(tok, question["prompt"], 1)
                        m, sig = t["spatial"][i], t["positions"][i]
                        args = seq, ref, q, sig, p["length"]
                        perm = (x1.spatial(m, "identity", *args)["permutation"] if old
                                else spatial(m, policy, *args))
                        stable(locks["before"], (vid, k, ad), m["before_sha256"], "packed source")
                        key = vid, k, ad, tuple(perm)
                        stable(locks["after"], key, m["after_sha256"], "permutation-dependent output")
                        obs = p["first_id"], p["logits"]
                        if not old:
                            stable(locks["noop"], (key, f), obs, "same permutation predictions")
                        saved[k, ad, policy][qid] = obs
                    check(vid not in values[k, ad, policy], "duplicate view")
                    answer = x1.answer(row, pred)
                    answer["binding"] = pred["binding"]["pred"] == row["questions"]["binding"]["answer"]
                    values[k, ad, policy][vid] = answer
    check(set(values) == {(k, a, p) for k, a in GRID for p in ("x1", *POLICIES)}, "missing arm")
    replay = [dict(k=k, adapter=ad, **x1.compare(saved[k, ad, "x1"], saved[k, ad, "identity"]))
              for k, ad in GRID]
    return panels, values, locks["raw"], replay, dict(files=files, runs=runs, tokenizer=rs.TOKENIZER)


def structure(idx, name):
    p = np.asarray(order(idx, name))
    k = len(idx)
    y, x = divmod(np.asarray(idx)[p], 16)
    inv = int(np.triu(p[:, None] > p, 1).sum())

    def first(bits):
        n = int(bits.sum())
        if n == 0 or n == k:
            return None
        return (np.flatnonzero(bits).sum()-n*(n-1)//2)/(n*(k-n))

    return dict(inversions=inv, inversion_fraction=2*inv/(k*(k-1)),
                moved=int((p != np.arange(k)).sum()), left_first=first(x >= 8), top_first=first(y >= 8),
                step=(np.abs(np.diff(y))+np.abs(np.diff(x))).mean())


def metrics(a, truth):
    result = {k: a[k] for k in ("vis", "type", "binding", "vis_gap", "alarm", "loc_gap")}
    correct = a["raw"] == (NONE if truth is None else truth)
    result.update(loc=correct, three=a["vis"] and a["type"] and correct,
                  none=a["raw"] == NONE, invalid=a["raw"] == "invalid")
    if truth is None:
        return result
    result.update(forced=a["forced"] == truth, tie=a["tie"], forced_type=a["forced_type"])
    s = np.asarray([a["scores"][q] for q in x1.QUADS]).reshape(2, 2)
    # Collapse the orthogonal coordinate with logsumexp. Exclude the empty class.
    for bit, axis, labels in ((1, "h", "left"), (2, "v", "top")):
        first, last = np.logaddexp.reduce(s, axis=bit-1)
        side = x1.QUADS.index(truth) & bit
        forced = x1.QUADS.index(a["forced"]) & bit
        result["margin_"+axis] = (last-first) if side else (first-last)
        result["forced_"+axis] = forced == side
        result["loc_"+axis] = a["raw"] in x1.QUADS and x1.QUADS.index(a["raw"]) & bit == side
        result["forced_"+labels] = forced == 0
        result[labels+"_bias"] = first-last
    result["margin_h_minus_v"] = result["margin_h"] - result["margin_v"]
    return result


def contrasts(tab, info, rows, by, order_stats, draws, seed):
    positive = info["subset"] == "visible"
    ids = [r["view_id"] for r in rows]
    products = np.array([r["category"] for r in rows])
    arrays = {}
    for policy in POLICIES:
        results = [metrics(by[policy][r["view_id"]], r["loc"] if positive else None) for r in rows]
        keys = list(results[0])
        arrays[policy] = np.array([list(v.values()) for v in results], float)
    pairs = [("identity", p) for p in POLICIES[1:]]
    pairs += [(p+"_rev", p) for p in FAMILIES]
    pairs += [("random", p) for p in POLICIES if p not in ("identity", "random")]
    pairs += [("half", "column"), ("quad", "half")]
    full = np.ones(len(rows), dtype=bool)
    for a, b in pairs:
        def inv(p):
            return np.array([order_stats[vid, p]["inversions"] for vid in ids])
        left, right = inv(a), inv(b)
        gaps = abs(right-left)
        selections = [("all", full)]
        if positive and (a.endswith("_rev") or (a == "random" and b.startswith("column"))):
            k = info["k"]
            near = 40*gaps <= k*(k-1)
            selections.append(("near", near))
            tab["match"].append(dict(**info, a=a, b=b, n=len(ids), exact=int((gaps == 0).sum()),
                                     near=int(near.sum()), near_products=len(set(products[near])),
                                     mean_abs_gap=gaps.mean()*2/(k*(k-1))))
        for match, keep in selections:
            if not keep.any():
                continue
            x, y = arrays[a][keep], arrays[b][keep]
            diff = y-x
            sel = products[keep]
            reps = bootstrap(diff, sel, draws, seed)
            bounds = (np.percentile(reps, [2.5, 97.5], axis=0).T if reps is not None
                      else [(None, None)]*len(keys))
            for i, key in enumerate(keys):
                lo, hi = bounds[i]
                tab["effects"].append(dict(**info, a=a, b=b, match=match, metric=key, n=len(diff),
                    products=len(set(sel)), before=x[:, i].mean(), after=y[:, i].mean(),
                    delta=diff[:, i].mean(), up=int((diff[:, i] > 0).sum()),
                    down=int((diff[:, i] < 0).sum()), lo=lo, hi=hi))
        if positive:
            for field in ("raw", "forced"):
                moves = Counter(tuple(x1.category(by[p][r["view_id"]][field], r["loc"], "h")
                                      for p in (a, b)) for r in rows)
                for (u, v), n in sorted(moves.items()):
                    tab["moves"].append(dict(**info, a=a, b=b, field=field, source=u, target=v, n=n,
                        source_n=sum(w for (i, _), w in moves.items() if i == u), total=len(rows)))


def summarize(panels, values, raw, draws, seed):
    tables = defaultdict(list)
    pooled = [r for rows in panels.values() for r in rows]
    for k in (16, 64):
        stats = {}
        for panel, rows in panels.items():
            for r in rows:
                vid = r["view_id"]
                idx, sig = raw[vid, k]
                for p in POLICIES:
                    stats[vid, p] = v = structure(idx, p)
                    tables["order"].append(dict(panel=panel, group=r["group_id"], k=k, policy=p,
                                                feature_sha256=sig, **v))
        for ad in ("m512", "e1_map"):
            by = {p: values[k, ad, p] for p in POLICIES}
            for panel, part in [*panels.items(), ("pooled", pooled)]:
                for subset in ("visible", "normal", "invisible"):
                    rows = [r for r in part if r["visibility"] == subset]
                    if rows:
                        info = dict(k=k, adapter=ad, panel=panel, subset=subset)
                        contrasts(tables, info, rows, by, stats, draws, seed)
    return tables


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.out.parent.resolve() == (root/"scores").resolve() and a.out.name.startswith("scan-audit-")
          and not a.out.is_symlink() and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and a.bootstrap > 0 and a.seed >= 0, "CPU audit")
    panels, values, raw, replay, meta = collect(root, jobs(root, a.runs))
    tables = summarize(panels, values, raw, a.bootstrap, a.seed)
    tables["replay"] = replay
    a.out.mkdir(exist_ok=True)
    hashes = {}
    for name, rows in tables.items():
        path = a.out/(name+".csv")
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        hashes[path.name] = digest(path)
    exact = all(r["first_changed"] == r["logits_changed"] == 0 for r in replay)
    sources = {n: digest(Path(__file__).with_name(n+".py")) for n in ("scan_audit", "axis_audit",
        "reference_score", "paired_reference_audit", "control_score", "field_order", "score", "score_io")}
    summary = dict(**meta, config=SPECS["x3"], configs=SPECS, outputs=hashes, command=sys.argv,
                   source=sources, groups=384, replay_exact=exact, seed=a.seed, bootstrap=a.bootstrap)
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(replay)
    check(exact, "identity vs X1: see replay.csv")


if __name__ == "__main__":
    main()
