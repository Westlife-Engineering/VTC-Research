"""U1 audit. Independently replay query-conditioned reference selection and compare G1."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import field_order as fo
from .control_score import digest, load_panels, read, run_predictions, stable
from .score import bootstrap, interval, slices, specific
from .score_io import check, FIELDS, NONE

EXP = Path(__file__).resolve().parents[1]
SPECS = {"u1": "8f193ad7c2794460a2e8fe9692e783e936d93a34b4800b737cfa5947ffd84b9b",
         "g1": "f93f24073e3c168a63e7e07a19eb52e9f3ebdc493e00a2210ad285327a8d9bdb"}
SOURCE = "0481c2d5a2f2c74891658fbe355448d90688d284cba3f4745d13f1cb54b87232"
G1 = {"G1-16-m": "20261227T225129Z-gpu41-abf73c15d24f45b49fe19eee0be2370e",
      "G1-16-p": "20261227T225129Z-gpu41-b0c3fb7720ab446b8d47c1ff84577180",
      "G1-64-p": "20261227T225130Z-gpu41-4baa4a99ae844527b90bb881f3771d04",
      "G1-64-m": "20261227T225130Z-gpu41-2c0ae71b5d0f4176a26ca3eeb5511890"}
DEVS = ("dev1", "dev2")
ROUTES = ("pool", "grid", "aligned", "offset", "match", "ring", "shuffle", "blur")
TOL = 5e-6


def jobs(root, paths):
    plan, todo = {}, {}
    for batch, sha in SPECS.items():
        file = EXP/"configs"/(batch+".json")
        check(digest(file) == sha, "configuration drift")
        spec = read(file)
        for j in spec["jobs"]:
            if batch == "u1" or j["label"] in G1:
                plan[j["label"]] = {**spec["common"], **j}
    for d in [*(root/"runs"/name for name in G1.values()), *paths]:
        index = read(EXP/"results"/"runs"/(d.name+".json"))
        check(index["status"] == read(d/"exit.json")["status"] == "passed"
              and index["config_hash"] == digest(d/"config.json")
              and index["evidence"][0]["sha256"] == digest(d/"evidence.json"), "unregistered output")
        c = read(d/"config.json")
        tag = c["label"]
        check(tag in plan and tag not in todo and all(c[k] == v for k,v in plan[tag].items() if k != "parents")
              and c.get("feature") == plan[tag].get("feature") and (tag not in G1 or d.name == G1[tag]),
              "arm identity")
        check(c["side"] == 448 and c["slots"] == [0] and c["taps"] == [16] and c["ref_k"] == [16]
              and c["fields"] == list(FIELDS) and c.get("micro_eval",4) == 4
              and list(c["manifests"]) == [str(root/"manifests"/(s+".jsonl")) for s in DEVS]
              and (c["start"], c["stop"], c["stride"]) == (0, None, 1), "protocol drift")
        todo[tag] = d, c
    check(todo.keys() == plan.keys(), "missing run")
    return todo


def outcomes(row, pred):
    q = row["questions"]
    answers = {f: q[f]["option_ids"].get(p["pred"]) for f, p in pred.items()}
    out = dict(alarm=answers["vis"] == "Yes", loc_response=answers["loc"] not in (None, NONE))
    if row["visibility"] == "visible":
        out.update(loc=answers["loc"] == row["loc"], forced_loc=specific(q["loc"], pred["loc"]["logits"])["specific_top1"])
    return out


def comparison(a, b):
    check(a.keys() == b.keys(), "replay question coverage")
    for key in a:
        check(a[key]["question_id"] == b[key]["question_id"], "replay identity")
    return dict(n=len(a), first_changes=sum(a[f]["first_id"] != b[f]["first_id"] for f in a),
                logit_changes=sum(a[f]["logits"] != b[f]["logits"] for f in a),
                max_abs=max(abs(x-y) for f in a for x,y in zip(a[f]["logits"], b[f]["logits"], strict=True)))


def lock_protocol(locks, arch, k, protocol):
    # U1 crosses 16 and 64 within the same weights. Bind k separately to the pinned spec.
    check(k in (16,64) and protocol["k"] == k, "U1 token budget drift")
    stable(locks["model"], arch, {a:b for a,b in protocol.items() if a!="k"},
           "weights, template or host")


def collect(root, todo):
    from tokenizers import Tokenizer
    files, runs, locks, answers = [], [], defaultdict(dict), defaultdict(dict)
    panels = load_panels(root/"manifests", DEVS, 1, files)
    rows = [r for p in DEVS for r in panels[p]]
    check(len({r["group_id"] for r in rows}) == len(rows) == 384, "duplicate group")
    tokenizer = digest(fo.TOKENIZER)
    check(tokenizer == read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0], "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    for label, (d, c) in sorted(todo.items()):
        k, arch = c["k"], "e1_map" if c.get("feature") else "m512"
        # Keep all ledger and question checks. U1 has per-query support layouts, validated below.
        run = run_predictions(d, panels, 1, set(), defaultdict(dict), {}, files)
        src = Path(c["source_dir"])
        archive = read(src/"sha256.json")
        for module in ("host", "learn", "evidence", "routes", "routes_geometry", "paired_reference"):
            if label in G1 and module == "paired_reference":
                continue
            f = "lt/"+module+".py"
            check(digest(src/f) == archive[f], "worker module drift")
            if label not in G1:
                stable(locks["code"], f, archive[f], "worker mismatch")
        if label not in G1:
            check(locks["code"]["lt/paired_reference.py"] == SOURCE, "reference implementation")
        lock_protocol(locks, arch, k, run["protocol"])
        runs.append(dict(label=label, evidence=digest(d/"evidence.json"), **run))
        with gzip.open(d/"layouts.jsonl.gz") as layouts, (d/"pred.jsonl").open() as stream:
            for row in rows:
                vid, gid = row["view_id"], row["group_id"]
                for route in c["routes"]:
                    trace = json.loads(next(layouts))
                    check(trace["view_id"] == vid and trace["route"] == route, "layout order")
                    pred = {f: json.loads(next(stream)) for f in FIELDS}
                    if label in G1 and route != "wide":
                        continue
                    ref, q = trace["slots"]
                    name = "pool" if label in G1 else route.removeprefix("ref_")
                    stable(locks["ref"], (vid, name), ref, "reference across budgets or weights")
                    stable(locks["query"], (k, vid, arch), q, "query, map or adapted output drift")
                    check(q["meta"]["name"] == "wide" and q["sources"] == [[i] for i in q["idx"]],
                          "query not raw wide")
                    stable(locks["raw"], (k, vid), (q["idx"], q["feature_sha256"]), "query features")
                    if arch == "e1_map":
                        check(q["meta"]["control"] == "aligned" and q["meta"]["evidence"] == "map"
                              and all(len(bytes.fromhex(q[key])) == 32 for key in ("adapted_sha256", "extra_sha256")),
                              "map features")
                    else:
                        check("extra_sha256" not in q and "adapted_sha256" not in q, "unexpected map")
                    for f, sig in zip(FIELDS, trace["positions"], strict=True):
                        p, question = pred[f], row["questions"][f]
                        check(p["question_id"] == question["question_id"] and p["route"] == route and
                              p["layout_id"] == trace["id"] and tok.decode([p["first_id"]],
                              skip_special_tokens=False) == p["pred"], "order or first token")
                        offsets = fo.tokens(tok, question["prompt"], 1)
                        expected = fo.positions(offsets, [ref, q], 16)
                        check(expected == (sig, p["length"]), "actual mixed M-RoPE")
                        # Replace only reference coordinates by a fixed grid to compare the rest.
                        norm = fo.positions(offsets, [{"idx": list(range(16))}, q], 16)
                        stable(locks["outside"], (k, vid, f), norm, "non-reference M-RoPE")
                        stable(locks["position"], (k, vid, tuple(ref["idx"]), f), expected, "equal anchors")
                    if name == "pool":
                        slot = "old" if label in G1 else "new"
                        locks[slot].setdefault((k, arch), {}).update({p["question_id"]: p for p in pred.values()})
                    if label not in G1:
                        answers[k, arch, name][gid] = outcomes(row, pred)
    replay = [dict(k=k, adapter=a, **comparison(old, locks["new"][k,a]))
              for (k,a),old in locks["old"].items()]
    check(len(replay) == 4 and all(r["n"] == 1536 for r in replay), "G1 overlap")
    return panels, answers, locks, replay, dict(files=files, runs=runs, tokenizer=tokenizer)


def affinities(q, ref, ordered):
    """Independent FP64 block comparison and concatenated, zero-padded oriented ring."""
    def normalized(x):
        return torch.nn.functional.normalize(x.double(), dim=-1)
    a, b = normalized(q), normalized(ref)
    sims = a[ordered].flatten(0, 1) @ b.flatten(0, 1).T
    match = sims.reshape(16, 4, 256, 4).amax(3).amin(1)

    def around(x, ids):
        z = normalized(x.mean(1)).reshape(16, 16, -1)
        pad = torch.nn.functional.pad(z, (0, 0, 1, 1, 1, 1))
        features = torch.cat([pad[i:i+16, j:j+16] for i in range(3) for j in range(3)
                              if (i,j) != (1,1)], dim=-1).reshape(256, -1)
        return normalized(features[ids])
    ring = around(a, ordered) @ around(b, slice(None)).T
    return {"match": match.numpy(), "ring": ring.numpy()}


def assignment(scores, meta):
    ids = meta["ordered_support"]
    check(len(ids) == len(set(ids)) == 16 and min(ids) >= 0 and max(ids) < 256, "assignment")
    matrix = scores.copy()
    gaps, near, changed = [], 0, 0
    for i, chosen in enumerate(ids):
        row = matrix[i]
        best = np.argmax(row)
        close = int((row >= row[best]-TOL).sum())
        near += close > 1
        changed += chosen != best
        gaps.append(row[best]-row[chosen])
        matrix[:, chosen] = -np.inf
    check(max(gaps) <= TOL, "greedy assignment changed")
    error = np.abs(scores[np.arange(16), ids]-meta["quality"]).max()
    check(error <= TOL, "recorded quality")
    collisions = 16-len(set(scores.argmax(1)))
    uncertain = int(((scores >= scores.max(1, keepdims=True)-TOL).sum(1)>1).sum())
    check(0 <= meta["collisions"] < 16 and abs(meta["collisions"]-collisions) <= uncertain, "collisions")
    return dict(quality_error=error, near_ties=near, cpu_diff=changed, collisions=meta["collisions"],
                cpu_collisions=collisions, top_ambiguous=uncertain)


def expected(name, ordered, anchors=None):
    """Rebuild raster positions and independent lists of donors for each value."""
    grid = np.arange(256).reshape(16, 16)
    blocks = grid.reshape(4,4,4,4).transpose(0,2,1,3).reshape(16,16).tolist()
    if name == "pool":
        return [b[0] for b in blocks], blocks
    if name == "grid":
        indices = [b[10] for b in blocks]
    elif name == "offset":
        indices = sorted(i ^ 136 for i in ordered)
    elif name in ("match", "ring"):
        indices = sorted(anchors)
    else:
        check(name in ("aligned", "shuffle", "blur"), "unexpected route")
        indices = sorted(ordered)
    if name == "blur":
        return indices, [blocks[(i//64)*4 + i%16//4] for i in indices]
    donors = indices[8:]+indices[:8] if name == "shuffle" else indices
    return indices, [[v] for v in donors]


def metrics(indices, sources, query):
    cells = {v for block in sources for v in block}
    bins = lambda a: len({(i//64, i%16//4) for i in a})
    coords = np.asarray([(i//16, i%16) for i in indices])
    return dict(source_cells=len(cells), source_area=len(cells)/256, distinct_values=len(set(map(tuple, sources))),
                anchor_bins=bins(indices), source_bins=bins(cells), bbox_area=int(np.prod(np.ptp(coords, axis=0)+1)),
                query_anchor_overlap=len(set(query)&set(indices)), query_source_overlap=len(set(query)&cells))


def replay(panels, locks):
    from .host import tensor_hash
    from .routes_map_extract import load
    summary, receipt = [], []
    for panel, rows in panels.items():
        for row in rows:
            vid = row["view_id"]
            q, qid, qsha = load(vid, row["image_sha256"])
            ref, rid, rsha = load(row["support_view_ids"][0], row["support_sha256s"][0])
            indices, order = {}, {}
            for k in (16, 64):
                ids, sha = locks["raw"][k, vid]
                check(tensor_hash(q["z"][ids]) == sha, "query original features")
                values = locks["query"][k, vid, "e1_map"]["meta"]["selected_wide"]
                check(len(ids) == len(values) and np.isfinite(values).all(), "wide scores")
                ranked = sorted(zip(ids, values), key=lambda item: (-item[1], item[0]))
                stable(order, "top", ranked[:16], "different top 16")
                indices[k] = ids
            ordered = [i for i,_ in order["top"]]
            quality = affinities(q["h16"], ref["h16"], ordered)
            receipt.append(dict(group=row["group_id"], query=qid, query_sha256=qsha,
                                support=rid, support_sha256=rsha))
            for name in ROUTES:
                slot = locks["ref"][vid, name]
                m = slot["meta"]
                check(m["name"] == ("pool" if name=="pool" else "ref_"+name) and m["hw"] == [16,16]
                      and m["k"] == 16 and m.get("diagnostic", False) == (name in ("shuffle","blur")),
                      "reference role")
                audit = dict(quality_error=None, near_ties=None, cpu_diff=None, collisions=None,
                             cpu_collisions=None, top_ambiguous=None)
                if name in quality:
                    audit = assignment(quality[name], m)
                if name not in ("pool", "grid"):
                    support = [i ^ 136 for i in ordered] if name == "offset" else ordered
                    check(m["ordered_query"] == ordered and (name in quality or m["ordered_support"] == support),
                          "assignment order")
                idx, src = expected(name, ordered, m.get("ordered_support"))
                check(idx == slot["idx"] and src == slot["sources"], "wrong support anchors or values")
                z = ref["z"][torch.tensor(src)].float().mean(1).to(ref["z"].dtype)
                check(tensor_hash(z) == slot["feature_sha256"], "reference value digest")
                for k in (16,64):
                    summary.append(dict(panel=panel, group=row["group_id"], k=k, route=name,
                                        **metrics(idx, src, indices[k]), **audit))
    return summary, receipt


def strata(row):
    yield row["visibility"]
    if row["visibility"] == "visible":
        yield "code_"+row["code"]
        if row["code"] in ("HS", "CH"):
            yield "surface_HS_CH"
        if "tiny" in slices(row):
            yield "tiny"


def contrasts(panels, answers, draws, seed):
    comparisons = [(s, "pool") for s in ROUTES[1:]] + [(s, "aligned") for s in ROUTES[3:]]
    pooled = [r for p in panels.values() for r in p]
    for panel, part in [*panels.items(), ("pooled", pooled)]:
        groups = defaultdict(list)
        for row in part:
            for subset in strata(row):
                if panel == "pooled" or subset in ("visible", "normal", "invisible"):
                    groups[subset].append(row)
        for (k, ad) in sorted({key[:2] for key in answers}):
            for subset, rows in groups.items():
                products = [r["category"] for r in rows]
                ids = [r["group_id"] for r in rows]
                fields = list(answers[k, ad, "pool"][ids[0]])
                values = {s: np.asarray([[answers[k, ad, s][g][f] for f in fields] for g in ids], float)
                          for s in ROUTES}
                changes = np.column_stack([values[s]-values[b] for s, b in comparisons])
                draws_by_group = bootstrap(changes, products, draws, seed)
                for i, (s,b) in enumerate(comparisons):
                    for j, field in enumerate(fields):
                        index = i*len(fields)+j
                        yield dict(panel=panel, k=k, adapter=ad, subset=subset, route=s, base=b, metric=field,
                            n=len(ids), products=len(set(products)), before=int(values[b][:, j].sum()),
                            after=int(values[s][:, j].sum()), up=int((changes[:, index]>0).sum()),
                            down=int((changes[:, index]<0).sum()), delta=float(changes[:, index].mean()),
                            **interval(None if draws_by_group is None else draws_by_group[:, index]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.out.parent.resolve() == (root/"scores").resolve()
          and a.out.name.startswith("paired-reference-audit-") and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
          and a.bootstrap > 0 and a.seed >= 0, "CPU audit settings")
    panels, answers, locks, baseline, meta = collect(root, jobs(root, a.runs))
    spatial, receipt = replay(panels, locks)
    means = []
    for k in (16,64):
        for route in ROUTES:
            part = [r for r in spatial if r["k"] == k and r["route"] == route]
            fields = [f for f in part[0] if f not in ("panel","group","k","route")]
            means.append(dict(k=k, route=route, n=len(part), **{f: np.mean([r[f] for r in part])
                              if part[0][f] is not None else None for f in fields}))
    tables = dict(replay=baseline, cache=receipt, spatial=spatial, means=means,
                  paired=list(contrasts(panels, answers, a.bootstrap, a.seed)))
    a.out.mkdir(exist_ok=True)
    outputs = {}
    for name, records in tables.items():
        path = a.out/(name+".csv")
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        outputs[path.name] = digest(path)
    sources = {n: digest(Path(__file__).with_name(n+".py")) for n in ("paired_reference_audit",
        "control_score", "field_order", "score", "score_io", "score_compare", "host", "routes_map_extract")}
    exact = all(not r["first_changes"] and not r["logit_changes"] for r in baseline)
    summary = dict(**meta, replay_exact=exact, groups=len(receipt), configs=SPECS, source=sources,
                   tolerance=TOL, command=sys.argv, bootstrap=a.bootstrap, seed=a.seed, outputs=outputs)
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary, f, allow_nan=False, indent=2)
    print(baseline)
    check(exact, "G1 replay changed: see replay.csv")


if __name__ == "__main__":
    main()
