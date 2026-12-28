"""G1 post-hoc selection audit. Read frozen development outputs before mask access."""
import argparse
from collections import defaultdict
import csv
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from . import field_order as fo
from .control_score import digest, load_panels, read, stable
from .data import read_member
from .score import bootstrap, interval, slices, specific
from .score_io import FIELDS, NONE, check

CONFIG = Path(__file__).resolve().parents[1] / "configs/g1.json"
SHA = "f93f24073e3c168a63e7e07a19eb52e9f3ebdc493e00a2210ad285327a8d9bdb"
ROUTES = ("wide", "knn4", "innovation", "geometry")
PAIRS = [(route, "wide") for route in ROUTES[1:]] + [("innovation", "knn4")]
DEVS = ("dev1", "dev2")


def frozen(paths, root):
    check(digest(CONFIG) == SHA, "G1 config drift")
    spec = read(CONFIG)
    jobs = {j["label"]: {**spec["common"], **j} for j in spec["jobs"]}
    dirs = {}
    for d in paths:
        check(read(d/"exit.json")["status"] == "passed", "incomplete run")
        ledger = read(d/"evidence.json")
        for f in ("config.json", "layouts.jsonl.gz", "pred.jsonl", "result.json"):
            check(ledger[f]["sha256"] == digest(d/f), "unfrozen output")
        c = read(d/"config.json")
        name = c["label"]
        check(name in jobs and name not in dirs and all(c[k] == v for k, v in jobs[name].items()
              if k != "parents"), "unexpected G1 job")
        check(list(c["manifests"]) == [str(root/"manifests"/(s+".jsonl")) for s in DEVS]
              and c["fields"] == list(FIELDS) and c.get("micro_eval", 4) == 4 and c["side"] == 448
              and c["ref_k"] == [16] and c["taps"] == [16] and c["slots"] == [0]
              and c.get("feature") == jobs[name].get("feature")
              and (c["start"], c["stop"], c["stride"]) == (0, None, 1), "G1 protocol")
        dirs[name] = (d, c)
    check(dirs.keys() == jobs.keys(), "missing G1 run")
    return dirs


def audit_slot(slot, k, route, vid, is_map, trace):
    idx, meta = slot["idx"], slot["meta"]
    check(idx == sorted(set(idx)) and len(idx) == k and idx[0] >= 0 and idx[-1] < 256
          and slot["sources"] == [[i] for i in idx] and meta["name"] == route
          and meta["k"] == k and meta["hw"] == [16, 16], "non-point or invalid source")
    key = (k, route, vid)
    score = None if route == "wide" else meta["selected_"+route]
    if route != "wide":
        check(len(score) == k and np.isfinite(score).all(), "invalid route score")
    stable(trace["query"], key, (idx, slot["feature_sha256"], score), "query layout")
    if is_map:
        v = meta["selected_wide"]
        check(len(v) == k and np.isfinite(v).all() and meta["control"] == "aligned"
              and meta["evidence"] == "map" and "donors" not in meta, "map alignment")
        stable(trace["map"], key, (v, slot["extra_sha256"]), "map values")
        for pos, val in zip(idx, v):
            stable(trace["wide"], (vid, pos), val, "same position, different wide value")
    else:
        check("selected_wide" not in meta and "extra_sha256" not in slot, "unexpected map")


def collect(root, dirs):
    from tokenizers import Tokenizer
    files, runs, shared = [], [], {}
    panels = load_panels(root/"manifests", DEVS, 1, files)
    rows = [r for name in DEVS for r in panels[name]]
    check(len(rows) == len({r["group_id"] for r in rows}) == 384, "development coverage")
    token_hash = digest(fo.TOKENIZER)
    check(token_hash == read(root/"provenance/model.json")["files"][str(fo.TOKENIZER)][0], "tokenizer")
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    trace, answers, locks = defaultdict(dict), {}, defaultdict(lambda: defaultdict(dict))
    locks[16]["reference"] = locks[64]["reference"] = {}
    for label, (d, c) in sorted(dirs.items()):
        k, ad = c["k"], c["adapter"]
        dest = defaultdict(dict)
        run = fo.collect(d, panels, 1, tok, locks[k], dest, files)
        check(run["batches"] == [4], "expected B4")
        stable(shared, "source", run["source_sha256"], "worker snapshot")
        stable(shared, c["init"], (c["init_sha256"], run["protocol"]["weights"]), "weight identity")
        src = Path(c["source_dir"])
        manifest = read(src/"sha256.json")
        for module in ("learn", "evidence", "routes", "routes_map", "routes_map_mix",
                       "routes_geometry", "routes_geometry_residual"):
            f = f"lt/{module}.py"
            check(digest(src/f) == manifest[f], "worker code changed")
        with gzip.open(d/"layouts.jsonl.gz") as layouts:
            for row in rows:
                for route in ROUTES:
                    entry = json.loads(next(layouts))
                    check(entry["route"] == route and entry["view_id"] == row["view_id"], "trace")
                    audit_slot(entry["slots"][-1], k, route, row["view_id"], c.get("feature") == "map", trace)
        for route in ROUTES:
            pred = dest[ad+"/"+route]
            answers[k, ad, route] = {r["group_id"]: outcome(r, pred) for r in rows}
        runs.append(dict(label=label, adapter=ad, k=k, **run))
    check(trace["query"].keys() == trace["map"].keys() and len(trace["query"]) == len(rows)*8,
          "incomplete route/map grid")
    return panels, answers, trace, dict(runs=runs, files=files, tokenizer=token_hash)


def replay(rows, trace):
    """No model inference or reselection. Recompute wide at actual indices only for comparison."""
    import torch
    from torch.nn.functional import normalize
    from .host import tensor_hash
    from .routes_map_extract import load
    receipt = []
    for row in rows:
        vid = row["view_id"]
        q, qid, qsha = load(vid, row["image_sha256"])
        ref, rid, rsha = load(row["support_view_ids"][0], row["support_sha256s"][0])
        x, y = (normalize(t["h16"].float().flatten(0, 1), dim=-1) for t in (q, ref))
        wide = (1 - (x @ y.T).amax(1)).reshape(256, 4).amax(1).numpy()
        error = 0.
        for route in ROUTES:
            small, big = (trace["query"][k, route, vid][0] for k in (16, 64))
            check(set(small) <= set(big), "non-nested selection")
            for k in (16, 64):
                idx, sha, _ = trace["query"][k, route, vid]
                check(tensor_hash(q["z"][idx]) == sha, "source feature mismatch")
                scores = trace["map"][k, route, vid][0]
                error = max(error, float(np.abs(wide[idx] - scores).max()))
        check(error <= 5e-6, "map differs from wide")
        receipt.append(dict(group=row["group_id"], query=qid, query_sha256=qsha, support=rid,
                            support_sha256=rsha, max_abs=error))
    return receipt


def mask_grid(image, row):
    check(image.format == "PNG" and image.mode in ("L", "1") and image.size == (1024, 1024),
          "mask format")
    mass = (np.asarray(image) > 0).reshape(16, 64, 16, 64).sum((1, 3))
    check(mass.sum() == row["mask_pixels"] and mass.sum() > 0
          and mass.reshape(2, 8, 2, 8).sum((1, 3)).ravel().tolist() == row["quadrant_counts"],
          "mask or quadrant mismatch")
    return mass.ravel()


def mask(row):
    check(row["role"] == "design" and row["visibility"] == "visible", "positive dev view required")
    uri = row["image"].rsplit("#", 1)[0].removesuffix(".jpg") + ".png#" + row["mask_sha256"]
    with Image.open(BytesIO(read_member(uri))) as im:
        return mask_grid(im, row)


def footprint(pixels, idx):
    touched = pixels > 0
    selected = np.zeros(256, dtype=bool)
    selected[idx] = True

    def dilate(a):
        padded = np.pad(a.reshape(16, 16), 1)
        return np.logical_or.reduce([padded[i:i+16, j:j+16] for i in range(3) for j in range(3)]).ravel()

    covered = int(pixels[selected].sum())
    total = int(pixels.sum())
    near = int(pixels[dilate(selected)].sum())
    return dict(hit=int(covered > 0), half=int(2*covered >= total), mass=covered/total,
                cells=int((selected & touched).sum()), ring=int((selected & ~touched & dilate(touched)).sum()),
                near_mass=near/total, near_only=int(covered == 0 and near > 0))


def state(before, after):
    if before["hit"] and after["hit"]:
        diff = after["mass"] - before["mass"]
        return "both_more" if diff > 0 else "both_less" if diff < 0 else "both_equal"
    return "new" if after["hit"] else "lost" if before["hit"] else "neither"


def outcome(row, pred):
    answers, positive = {}, row["visibility"] == "visible"
    result = {}
    for field in FIELDS:
        q = row["questions"][field]
        p = pred[q["question_id"]]
        answers[field] = q["option_ids"].get(p["pred"])
        if positive and field in ("type", "loc"):
            result["forced_"+field] = specific(q, p["logits"])["specific_top1"]
    result["alarm"] = answers["vis"] == "Yes"
    result["invalid"] = answers["vis"] is None
    if positive:
        result.update(loc=answers["loc"] == row["loc"], type=answers["type"] == row["code"],
                      loc_response=answers["loc"] not in (NONE, None))
        result["singles"] = result["alarm"] and result["loc"] and result["type"]
        result["forced_both"] = result["forced_loc"] and result["forced_type"]
    return result


def effect(tab, meta, rows, before, after, states, metrics, draws, seed):
    keys = [r["group_id"] for r in rows]
    a, b = [np.asarray([[d[g][m] for m in metrics] for g in keys], float) for d in (before, after)]
    delta = b-a
    products = [r["category"] for r in rows]
    reps = bootstrap(delta, products, draws, seed)
    status = np.asarray([states[g] for g in keys])
    for j, m in enumerate(metrics):
        up, down = delta[:, j] > 0, delta[:, j] < 0
        tab["effects"].append(dict(**meta, metric=m, n=len(rows), products=len(set(products)),
            before_sum=a[:, j].sum(), after_sum=b[:, j].sum(),
            before=a[:, j].mean(), after=b[:, j].mean(), delta=delta[:, j].mean(),
            up=int(up.sum()), down=int(down.sum()), up_new=int((up & (status == "new")).sum()),
            down_lost=int((down & (status == "lost")).sum()),
            **interval(None if reps is None else reps[:, j])))
    if meta["adapter"] == "layout" or meta["subset"] in ("normal", "invisible"):
        return
    strata = {s: status == s for s in ("new", "lost", "both_more", "both_less", "both_equal", "neither")}
    for cond in ("alarm", "loc_response"):
        strata["both_"+cond] = np.asarray([before[g][cond] and after[g][cond] for g in keys])
    for s, idx in strata.items():
        for m in ("loc", "forced_loc", "alarm", "type", "forced_type", "singles"):
            j = metrics.index(m)
            tab["flow"].append(dict(**meta, condition=s, metric=m, n=int(idx.sum()),
                    before=int(a[idx, j].sum()), after=int(b[idx, j].sum()),
                    up=int((delta[idx, j] > 0).sum()), down=int((delta[idx, j] < 0).sum())))


def summarize(panels, trace, answers, draws, seed, mask_fn=mask):
    rows = [r for name in DEVS for r in panels[name]]
    masks = {r["group_id"]: mask_fn(r) for r in rows if r["visibility"] == "visible"}
    tab = defaultdict(list)
    points = defaultdict(dict)
    row_info = {r["group_id"]: dict(panel=p, product=r["category"], visibility=r["visibility"])
                for p in DEVS for r in panels[p]}
    for k, ad, route in answers:
        for g, flags in answers[k, ad, route].items():
            tab["outcomes"].append(dict(k=k, adapter=ad, route=route, group=g, **row_info[g],
                **{m: flags.get(m) for m in ("alarm", "invalid", "loc", "type", "singles", "forced_loc",
                                             "forced_type", "forced_both", "loc_response")}))
    for panel in DEVS:
        for row in panels[panel]:
            g, vid = row["group_id"], row["view_id"]
            if g not in masks:
                continue
            for k in (16, 64):
                for route in ROUTES:
                    idx = trace["query"][k, route, vid][0]
                    res = footprint(masks[g], idx)
                    points[k, route][g] = res
                    tab["footprints"].append(dict(group=g, panel=panel, product=row["category"],
                        mask_pixels=row["mask_pixels"], tiny="tiny" in slices(row), k=k, route=route, **res))
    for k in (16, 64):
        for route, base in PAIRS:
            prior, current = points[k, base], points[k, route]
            states = {g: state(prior[g], current[g]) if g in masks else "negative"
                      for g in (r["group_id"] for r in rows)}
            for r in rows:
                g, v = r["group_id"], r["view_id"]
                if g not in masks:
                    continue
                a, b = [set(trace["query"][k, method, v][0]) for method in (base, route)]
                tab["changes"].append(dict(k=k, group=g, route=route, base=base, state=states[g],
                    replaced=len(b-a), added_pixels=int(masks[g][list(b-a)].sum()),
                    dropped_pixels=int(masks[g][list(a-b)].sum())))
            for panel, part in [*panels.items(), ("pooled", rows)]:
                for subset in ("visible", "tiny", "normal", "invisible"):
                    keep = [r for r in part if subset in slices(r)]
                    if not keep:
                        continue
                    info = dict(panel=panel, k=k, route=route, base=base, subset=subset)
                    if subset in ("visible", "tiny"):
                        effect(tab, dict(**info, adapter="layout"), keep, prior, current, states,
                               list(next(iter(prior.values()))), draws, seed)
                    for key, ad, rname in answers:
                        if key == k and rname == route:
                            a, b = answers[k, ad, base], answers[k, ad, route]
                            effect(tab, dict(**info, adapter=ad), keep, a, b, states,
                                   list(a[keep[0]["group_id"]]), draws, seed)
    return tab


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--bootstrap", type=int, default=2000)
    cli.add_argument("--seed", type=int, default=20261228)
    a = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(a.out.parent.resolve() == (root/"scores").resolve() and a.out.name.startswith("selection-audit-")
          and a.bootstrap > 0 and a.seed >= 0 and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU audit")
    panels, answers, trace, meta = collect(root, frozen(a.runs, root))
    receipt = replay([r for name in DEVS for r in panels[name]], trace)
    tab = summarize(panels, trace, answers, a.bootstrap, a.seed)
    tab["cache"] = receipt
    outputs = {}
    a.out.mkdir(exist_ok=True)
    for name, rows in tab.items():
        path = a.out/(name+".csv")
        with path.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        outputs[path.name] = digest(path)
    source = {n: digest(Path(__file__).with_name(n+".py")) for n in ("selection_audit", "control_score",
              "field_order", "score", "score_io", "score_compare", "data", "host", "routes_map_extract")}
    summary = dict(**meta, source=source, config=SHA, outputs=outputs, bootstrap=a.bootstrap, seed=a.seed,
                   command=[sys.executable, "-B", "-m", "lt.selection_audit", *sys.argv[1:]],
                   groups=len(receipt), max_abs_wide=max(r["max_abs"] for r in receipt),
                   masks=sum(r["visibility"] == "visible" for rows in panels.values() for r in rows),
                   tiny=sum("tiny" in slices(r) for rows in panels.values() for r in rows))
    with (a.out/"summary.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(outputs)


if __name__ == "__main__":
    main()
