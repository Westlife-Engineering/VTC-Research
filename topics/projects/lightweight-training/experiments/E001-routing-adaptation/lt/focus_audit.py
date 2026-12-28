"""L2. Do paired changes of the text-to-image prior move quadrant answers?"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import field_order as fo
from .control_score import digest, load_panels, read, stable
from .merge_audit import quadrant, QUADS
from .score import bootstrap, interval, slices
from .score_io import check, NONE

CONFIG = Path(__file__).resolve().parents[1]/"configs/l2.json"
SHA = "4184c166ffd37fb284ed101dda68d031f71c8b51ed45a75b82d0379ca5321bb8"
MASS = "809c201a22558d144345b28f1e1712577c81dba42700b98a65c2bd1078c749a9"
DEVS = ("dev1", "dev2")
CTRL = {1: "zero", 4: "tail4"}
MODES = ("focus", "roll", "reverse")


def layout(t, k, ad, values):
    ref, q = t["slots"]
    vid, idx, meta = t["view_id"], q["idx"], q["meta"]
    policy = t["route"].removeprefix("wide__")
    spec = meta["multiplicity"]
    check(spec["policy"] == policy and spec["reference"] == 1.
          and spec["scope"] == ("all" if policy == "zero" else "tail")
          and meta["name"] == "wide" and meta["k"] == k and meta["hw"] == [16, 16]
          and len(idx) == k and idx == sorted(set(idx)) and q["sources"] == [[i] for i in idx],
          "bias scope or layout")
    stable(values["base"], (k, vid), (idx, q["feature_sha256"], t["positions"], ref), "base input")
    if ad == "e1_map":
        check(len(meta["selected_wide"]) == k and "adapted_sha256" in q, "map output")
        stable(values["map"], (k, vid), (meta["selected_wide"], q["extra_sha256"],
                                           q["adapted_sha256"]), "map features")
    stable(values["mass"], (k, vid, policy), spec["query"], "adapter changed coefficient")


def collect(root, paths):
    from tokenizers import Tokenizer
    check(digest(CONFIG) == SHA, "L2 configuration")
    spec = read(CONFIG)
    jobs = {j["label"]: {**spec["common"], **j} for j in spec["jobs"]}
    todo = {}
    for d in paths:
        check(read(d/"exit.json")["status"] == "passed", "incomplete run")
        receipt = read(d/"evidence.json")
        for f in ("config.json", "pred.jsonl", "layouts.jsonl.gz", "result.json"):
            check(digest(d/f) == receipt[f]["sha256"], "changed predictions")
        c = read(d/"config.json")
        label = c["label"]
        check(label not in todo and label in jobs and all(c[key] == value for key, value in jobs[label].items()
              if key != "parents") and c.get("feature") == jobs[label].get("feature"), "L2 grid")
        check(c["side"] == 448 and c.get("micro_eval", 4) == 4 and c["slots"] == [0] and c["ref_k"] == [16]
              and c["taps"] == [16] and (c["start"], c["stop"], c["stride"]) == (0, None, 1)
              and list(c["manifests"]) == [str(root/"manifests"/(s+".jsonl")) for s in DEVS], "protocol")
        todo[label] = (d, c)
    check(todo.keys() == jobs.keys(), "missing L2 runs")
    files, runs, shared = [], [], {}
    panels = load_panels(root/"manifests", DEVS, 1, files)
    check(len({r["group_id"] for part in panels.values() for r in part}) == 384, "duplicate object")
    token_hash = digest(fo.TOKENIZER)
    check(token_hash == read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0], "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    values, answers = defaultdict(dict), {}
    locks = {16: defaultdict(dict), 64: defaultdict(dict)}
    locks[16]["reference"] = locks[64]["reference"] = {}
    for name, (d, c) in sorted(todo.items()):
        k, ad = c["k"], c["adapter"].split("_", 1)[1]
        pred = defaultdict(dict)
        run = fo.collect(d, panels, 1, tok, locks[k], pred, files)
        stable(shared, ad, (run["protocol"]["weights"], c["init_sha256"]), "model weights")
        src = Path(c["source_dir"])
        archive = read(src/"sha256.json")
        for f in ("lt/mass.py", "lt/learn.py", "lt/host.py", "lt/routes.py", "lt/evidence.py"):
            check(archive[f] == digest(src/f), "snapshot drift")
            stable(shared, f, archive[f], "mixed workers")
        check(shared["lt/mass.py"] == MASS and run["batches"] == [4], "intervention code")
        with gzip.open(d/"layouts.jsonl.gz") as f:
            for line in f:
                layout(json.loads(line), k, ad, values)
        for route in c["routes"]:
            arm = pred[c["adapter"]+"/"+route]
            answers[k, ad, route.split("__")[1]] = {r["view_id"]: answer(r, arm)
                for part in panels.values() for r in part}
        runs.append(dict(label=name, **run))
    return panels, answers, values, dict(files=files, runs=runs, tokenizer=token_hash)


def verify(masses, d):
    """Verify the actual Float32 permutations. Use the selected GPU scores for tie order."""
    k = len(d)
    check(np.all(np.isfinite(d)), "nonfinite wide")
    for gain, control in CTRL.items():
        check(np.array_equal(masses[control], np.full(k, gain)), "nonuniform control")
        f, r, v = (np.asarray(masses[m+str(gain)]) for m in MODES)
        opposite = np.empty_like(f)
        opposite[np.argsort(d, kind="stable")] = np.sort(f)[::-1]
        check(f.shape == (k,) and np.isfinite(f).all() and f.min() >= gain*.5
              and abs(f.mean()-gain) < 1e-5 and np.array_equal(r, np.roll(f, k//2))
              and np.array_equal(v, opposite) and np.array_equal(f/gain, masses["focus1"]),
              "permutation, gain or weight drift")


def peaks(idx, x):
    peak = max(x)
    points = [pos for pos, v in zip(idx, x, strict=True) if v == peak]
    labels = {quadrant(i) for i in points}
    return " ".join(map(str, points)), next(iter(labels)) if len(labels) == 1 else None


def profile(idx, mass):
    """Reconstruct the BF16 log bias on CPU, retaining raw and quantized ties."""
    m = torch.tensor(mass, dtype=torch.float32)
    log = m.log()
    bias = log.bfloat16().float()
    w = np.exp(bias.numpy().astype(float))
    raw = m.numpy().astype(float)
    p, r = w/w.sum(), raw/raw.sum()
    fp, pre = peaks(idx, raw)
    bp, target = peaks(idx, w)
    quadrants = np.asarray([quadrant(i) for i in idx])
    return dict(fp32_peaks=fp, fp32_pointer=pre, peaks=bp, pointer=target,
                fp32_n=len(fp.split()), n_peaks=len(bp.split()), fp32_sum=raw.sum(), bf16_sum=w.sum(),
                max_log_error=float((bias-log).abs().max()), sum_relative=w.sum()/raw.sum()-1,
                raw_peak_share=r.max(), peak_share=p.max(), effective=1/np.dot(p, p),
                max_quadrant_share=max(p[quadrants == q].sum() for q in QUADS))


def replay(panels, values):
    from .host import tensor_hash
    from .routes_map_extract import load
    profiles, receipt = {}, []
    for panel, rows in panels.items():
        for row in rows:
            vid = row["view_id"]
            q, qid, qsha = load(vid, row["image_sha256"])
            ref, rid, rsha = load(row["support_view_ids"][0], row["support_sha256s"][0])
            x, y = (torch.nn.functional.normalize(t["h16"].float().flatten(0, 1), dim=1) for t in (q, ref))
            wide = (1-(x@y.T).amax(1)).reshape(256, 4).amax(1).numpy()
            median = np.sort(wide)[127]
            scale = max(np.sort(abs(wide-median))[127], 1e-4)*1.4826
            for k in (16, 64):
                idx, sha, _, _ = values["base"][k, vid]
                d = np.asarray(values["map"][k, vid][0])
                err = float(np.abs(wide[idx]-d).max())
                check(tensor_hash(q["z"][idx]) == sha and err <= 5e-6, "cache or wide mismatch")
                modes = [*CTRL.values(), *(m+str(g) for g in CTRL for m in MODES)]
                masses = {m: values["mass"][k, vid, m] for m in modes}
                verify(masses, d)
                rel = np.clip((d-median)/scale, -4., 12.)
                expected = .5 + .5*k*np.exp(rel)/np.exp(rel).sum()
                relative = float(np.abs(expected/np.asarray(masses["focus1"])-1).max())
                check(relative < .005, "unexpected concentration")
                positions, origin = peaks(idx, d)
                receipt.append(dict(panel=panel, group=row["group_id"], k=k, query=qid, query_sha256=qsha,
                    ref=rid, ref_sha256=rsha, max_abs_wide=err, max_relative_focus=relative))
                for m in modes:
                    profiles[k, vid, m] = dict(panel=panel, group=row["group_id"], k=k, policy=m,
                        visibility=row["visibility"], truth=row["loc"], wide_peaks=positions, wide_pointer=origin,
                        **profile(idx, masses[m]))
    return profiles, receipt


def answer(row, pred):
    vis, loc = [row["questions"][f] for f in ("vis", "loc")]
    a, b = [pred[q["question_id"]] for q in (vis, loc)]
    scores = dict(zip(b["option_order"], b["logits"], strict=True))
    null = scores.pop(NONE)
    top = max(scores.values())
    raw = loc["option_ids"].get(b["pred"])
    yes = dict(zip(a["option_order"], a["logits"], strict=True))
    return dict(raw=raw, forced=max(scores, key=scores.get), tie=sum(v == top for v in scores.values()) > 1,
                scores=scores, alarm=vis["option_ids"].get(a["pred"]) == "Yes",
                vis_gap=yes["Yes"]-yes["No"], loc_gap=top-null)


def relation(source, dest, truth):
    if source is None or dest is None:
        return "ambiguous"
    if source == dest:
        return "same_true" if dest == truth else "same_wrong"
    if source == truth:
        return "true_to_wrong"
    return "wrong_to_true" if dest == truth else "wrong_to_wrong"


def response(a, truth, source=None, dest=None):
    def lead(q):
        return a["scores"][q] - max(v for r, v in a["scores"].items() if r != q)
    out = dict(alarm=a["alarm"], vis_gap=a["vis_gap"], loc_gap=a["loc_gap"],
               specific=a["raw"] not in (None, NONE))
    if truth is not None:
        out.update(raw=a["raw"] == truth, forced=a["forced"] == truth, truth_lead=lead(truth))
    if dest is not None:
        out.update(raw_target=a["raw"] == dest, forced_target=a["forced"] == dest, target_lead=lead(dest))
        if source is not None and source != dest:
            out["target_minus_source"] = a["scores"][dest]-a["scores"][source]
    return out


def paired(a, b, truth, source=None, dest=None):
    left, right = [response(z, truth, source, dest) for z in (a, b)]
    if None not in (source, dest) and source != dest:
        for key in ("raw", "forced"):
            # Exact exchange: count reverse switches in the left column and forward in the right.
            left[key+"_switch"] = a[key] == dest and b[key] == source
            right[key+"_switch"] = a[key] == source and b[key] == dest
    return left, right


def summarize(panels, profiles, answers, draws, seed):
    tables = defaultdict(list)
    tables["profiles"] = list(profiles.values())
    distribution = defaultdict(list)
    for item in profiles.values():
        distribution[item["k"], item["policy"]].append(item)
    for (k, policy), items in distribution.items():
        quantities = ("raw_peak_share", "peak_share", "effective", "max_quadrant_share", "sum_relative")
        tables["concentration"].append(dict(k=k, policy=policy, n=len(items),
            **{q: np.mean([r[q] for r in items]) for q in quantities},
            tied_fp32=sum(r["fp32_n"] > 1 for r in items), tied=sum(r["n_peaks"] > 1 for r in items),
            ambiguous=sum(r["pointer"] is None for r in items),
            max_abs_sum_relative=max(abs(r["sum_relative"]) for r in items),
            max_log_error=max(r["max_log_error"] for r in items)))

    def report(info, records, interaction=False):
        if not records:
            return
        keys = list(records[0][1][0])
        labels = [r[0] for r in records]
        data = np.asarray([[[side[key] for key in keys] for side in pair] for _, pair in records], float)
        before, after = data[:, 0], data[:, 1]
        delta = after-before
        reps = bootstrap(delta, labels, draws, seed)
        for i, key in enumerate(keys):
            tables["interaction" if interaction else "paired"].append(dict(**info, n=len(records),
                products=len(set(labels)), metric=key, before=float(before[:, i].mean()),
                after=float(after[:, i].mean()), delta=float(delta[:, i].mean()), up=int((delta[:, i]>0).sum()),
                down=int((delta[:, i]<0).sum()), **interval(None if reps is None else reps[:, i])))

    all_rows = [r for rows in panels.values() for r in rows]
    for k, ad in sorted({(k, ad) for k, ad, _ in answers}):
        for mode in ("uniform", *MODES):
            split, both = defaultdict(list), defaultdict(list)
            for r in all_rows:
                vid, cat = r["view_id"], r["category"]
                truth = r["loc"] if r["visibility"] == "visible" else None
                panel = profiles[k, vid, "zero"]["panel"]
                primary = [("pooled", r["visibility"]), (panel, r["visibility"])]
                if "tiny" in slices(r):
                    primary.append(("pooled", "tiny"))
                matching, previous = {}, {}
                for g in ((4,) if mode == "uniform" else (1, 4)):
                    focus = "focus"+str(g)
                    if mode == "uniform":
                        old, new = "zero", "tail4"
                    else:
                        old = CTRL[g] if mode == "focus" else focus
                        new = mode+str(g)
                    a, b = [answers[k, ad, p][vid] for p in (old, new)]
                    common = paired(a, b, truth)
                    for group in primary:
                        split[(g, *group)].append((cat, common))
                        matching.setdefault(group, []).append(common)
                    if truth is None or mode == "uniform":
                        continue
                    src = profiles[k, vid, focus]["pointer"]
                    dst = profiles[k, vid, new]["pointer"]
                    origin = profiles[k, vid, focus]["wide_pointer"]
                    reason = relation(src, dst, truth)
                    if mode == "focus":
                        reason = "ambiguous" if dst is None else "point_true" if truth == dst else "point_wrong"
                    tables["views"].append(dict(k=k, adapter=ad, panel=panel, group=r["group_id"],
                        mean=g, mode=mode, truth=truth, wide=origin, source=src, target=dst, stratum=reason,
                        raw_before=a["raw"], raw_after=b["raw"], forced_before=a["forced"],
                        forced_after=b["forced"], tie_before=a["tie"], tie_after=b["tie"],
                        gap_before=None if not dst else response(a, truth, src, dst)["target_lead"],
                        gap_after=None if not dst else response(b, truth, src, dst)["target_lead"]))
                    if mode == "focus":
                        anchor = "wide_ambiguous" if origin is None else "wide_true" if origin == truth else "wide_wrong"
                        split[g, "pooled", anchor].append((cat, common))
                    if reason == "ambiguous":
                        split[g, "pooled", reason].append((cat, common))
                        continue
                    specific = paired(a, b, truth, src, dst)
                    split[g, "pooled", reason].append((cat, specific))
                    if src != dst:
                        split[g, "pooled", "moved"].append((cat, specific))
                    # Directional gain interaction uses identical source and destination across gains.
                    if g == 1:
                        previous[src, dst] = specific
                    elif (src, dst) in previous:
                        matching[("pooled", "same_endpoints" if src == dst else "moved")] = [previous[src, dst], specific]
                for group, observations in matching.items():
                    if len(observations) == 2:
                        effects = [{m: float(y[m])-float(x[m]) for m in x} for x, y in observations]
                        both[group].append((cat, effects))
            for (g, panel, part), observations in split.items():
                report(dict(panel=panel, k=k, adapter=ad, mean=g, mode=mode, subset=part), observations)
            for (panel, part), observations in both.items():
                report(dict(panel=panel, k=k, adapter=ad, mode=mode, subset=part), observations, True)
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261228)
    a = p.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.out.parent.resolve() == (root/"scores").resolve() and a.out.name.startswith("focus-audit-")
          and a.bootstrap > 0 and a.seed >= 0 and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU audit")
    panels, answers, values, meta = collect(root, a.runs)
    profiles, receipt = replay(panels, values)
    tables = summarize(panels, profiles, answers, a.bootstrap, a.seed)
    tables["cache"] = receipt
    a.out.mkdir(exist_ok=True)
    outputs = {}
    for name, table in tables.items():
        path = a.out/(name+".csv")
        with path.open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        outputs[path.name] = digest(path)
    sources = {n: digest(Path(__file__).with_name(n+".py")) for n in ("focus_audit", "merge_audit",
        "control_score", "field_order", "score", "score_io", "score_compare", "host", "routes_map_extract")}
    summary = dict(**meta, outputs=outputs, config=SHA, source=sources, command=sys.argv,
                   bootstrap=a.bootstrap, seed=a.seed, groups=len(receipt)//2,
                   max_relative_focus=max(r["max_relative_focus"] for r in receipt))
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(outputs)


if __name__ == "__main__":
    main()
