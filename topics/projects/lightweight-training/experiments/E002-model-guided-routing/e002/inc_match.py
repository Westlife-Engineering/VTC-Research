"""R1-only, post-hoc spatial matching in the frozen E002 discovery pool.

No model execution. A fixed mask cell can select different worst subpatches
across taps, images or models. A top-5 cache never supplies a complete
realignment. The aligned subset below is identifiable for the *old* chosen
subpatch only, not the worst one after shifting the search window.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import math
import os
from pathlib import Path
import shlex
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from .cohort import read_lines, view_key
from types import SimpleNamespace
from .config import digest, load_pilot
from .inc_parent import G, baseline_rows, emit, m, yes
from .runlog import now, write_json

LAYERS = (8, 16, 24, 32, "merger")
CELLS = np.arange(576)


def rank(x):
    """Empirical mid-percentile; high = conspicuously far from normal."""
    order = np.sort(x)
    return (np.searchsorted(order, x, "left") + np.searchsorted(order, x, "right")) / (2*len(x))


def shifted(cells, shift):
    """The QC shift (dx,dy) moves the donor to the target. Invert for donor lookup."""
    dx, dy = np.rint(shift).astype(int)
    return np.stack((cells // 24 - dy, cells % 24 - dx), axis=-1)


def near(coords, indices):
    return np.maximum(abs(coords[..., :1] - indices//24), abs(coords[..., 1:] - indices%24)) <= 1


def maps(features, layer, shift):
    if layer == "merger":
        d = features["merger_dev"].numpy()
        return dict(local=d, local_rank=rank(d))
    k = features["taps"].index(layer)
    d = features["dev"][k].numpy()
    pos = features["top5_pos"][k].numpy() // 4
    cos = features["top5_cos"][k].numpy()
    glob = 1 - cos[:, 0]
    gap = d - glob
    if (np.min(gap) < -5e-5 or not np.isfinite(gap).all() or np.any(np.diff(cos, axis=1) > 0)
            or pos.min() < 0 or pos.max() >= 576):
        raise ValueError("invalid nearest matches")
    centers = shifted(CELLS, shift)
    original = shifted(CELLS, (0, 0))
    ev = features["match_cell"][k].numpy()[:, None]
    if not near(original, ev).all():
        raise ValueError("local match outside original 3x3")
    eligible = near(centers, pos)
    best = np.where(eligible, 1-cos, np.inf).min(1)
    observed = eligible.any(1)
    # Top-5 censoring: if no candidate falls in the moved window, its
    # distance is >= the fifth distance. Never impute it as observed.
    valid = ((centers >= -1) & (centers <= 24)).all(1)
    bound = np.where(valid, np.where(observed, best, 1-cos[:, 4]), np.nan)
    return dict(local=d, local_rank=rank(d), global_dist=glob, global_rank=rank(glob),
                gap=gap, global_near=near(original, pos)[:, 0], global_near_shifted=eligible[:, 0],
                top5_unique=1+(np.diff(np.sort(pos, axis=1)) != 0).sum(1),
                local_near_shifted=near(centers, ev)[:, 0], shifted_valid=valid, shifted_known=observed,
                shifted_lower_bound=bound, shifted_identified=np.where(observed, best, np.nan))


def average(values, w):
    keep = np.isfinite(values) & (w > 0)
    if not keep.any():
        return None
    return float(np.average(values[keep], weights=w[keep]))


def z_context(v, n, cells, w, offset):
    """Native merger only. Compare mask queries to their own unmasked context
    and the paired normal workpiece, not the independent support R1.
    """
    v, n = (F.normalize(x["z"].float(), dim=1) for x in (v, n))
    query = v[cells]
    same, opposite = ((1 - query @ x.T).numpy() for x in (v, n))
    delta = np.maximum(abs(cells[:, None]//24 - CELLS//24), abs(cells[:, None]%24 - CELLS%24))
    free = ~np.isin(CELLS, cells)
    aligned = near(shifted(cells, offset), CELLS)
    measures = {}
    for name, dist, use in (("near_other", same, free & (delta <= 1)),
                            ("far_other", same, free & (delta >= 3)),
                            ("paired_N", opposite, delta <= 1),
                            ("paired_N_shifted", opposite, aligned)):
        chosen = np.where(use, dist, np.inf).min(1)
        measures[name] = average(chosen, w)
        measures[name+"_mass"] = float(w[np.isfinite(chosen)].sum())
    return measures


def load_baselines(source, casefile, sample):
    with casefile.open() as f:
        cases = list(csv.DictReader(f))
    by_pair = {r["pair_id"]: r for r in cases}
    if len(cases) != 180 or set(by_pair) != {r["pair_id"] for r in sample.pairs}:
        raise ValueError("case IDs mismatch")
    rows = {}
    for arm, row in baseline_rows(source):
        if row["kind"] != "binary":
            continue
        key = row["pair_id"], row["role"], arm
        if key in rows or row["support"] != "R1" or row["status"] != "passed":
            raise ValueError("invalid or duplicate parent answer")
        rows[key] = row
    arms = load_pilot()["main"]["qwen_pooled_72"]
    for pair in sample.pairs:
        pid = pair["pair_id"]
        d = by_pair[pid]
        item = sample.items[pair["visible"]["view_id"]]
        cov = np.asarray(item["coverage"]).ravel()
        v = lambda arm: rows[pid, "visible", arm]
        n = lambda arm: rows[pid, "normal", arm]
        for arm in arms:
            sel = v(arm)["selection"]["query_cells"]
            if not math.isclose(cov[sel].sum()/cov.sum(), float(d["cov_"+arm]), abs_tol=1e-9):
                raise ValueError("coverage mismatch")
        ad, g = yes(v("ad-paired")), yes(v(G))
        hits = sum(yes(v(a)) for a in arms)
        tag = ("ad_only14" if ad else "all_miss") if not hits else ("reverse" if g and not ad else "other")
        if (d["tag"] != tag or d["question_id"] != v(G)["question_id"] or d["bin"] != item["area_bin"]
                or d["product"] != pair["product"] or d["camera"] != pair["camera"]
                or int(d["ad_hit"]) != ad or int(d["global_hit"]) != g or int(d["dense_hit"]) != yes(v("qwen"))
                or int(d["ref_hit"]) != yes(v("full+"+G))):
            raise ValueError("case reconstruction mismatch")
        group = tag if tag != "other" else ("both_hit" if g else "other_ad" if ad else "other_miss")
        d.update(group=group, fraction=float(item["fg_fraction"]), hit_count14=hits)
        for arm in ("ad-paired", "qwen", G, "ad16", "full+"+G):
            d[arm+"_normal_alarm"] = int(yes(n(arm)))
            d[arm+"_D"] = m(v(arm)) - m(n(arm))
            d[arm+"_V_m"] = m(v(arm))
    if Counter(d["group"] for d in cases) != Counter(ad_only14=34, reverse=5, all_miss=15,
                                                        both_hit=100, other_ad=24, other_miss=2):
        raise ValueError("wrong cohort counts")
    return by_pair, rows


def process_pair(source, sample, pair, case, rows, qc, files):
    pid = pair["pair_id"]
    v, n = [sample.items[pair[s]["view_id"]] for s in ("visible", "normal")]
    coverage = np.asarray(v["coverage"]).ravel()
    idx = np.flatnonzero(coverage)
    w = coverage[idx]/coverage.sum()
    direct = qc[v["view_id"], n["view_id"]]
    coords = shifted(idx, direct["shift_cells"])
    use = ((coords >= 0) & (coords < 24)).all(1)
    paired = coords[:, 0]*24 + coords[:, 1]
    case.update(direct_dx=direct["shift_cells"][0], direct_dy=direct["shift_cells"][1],
                direct_ncc_gain=direct["ncc_aligned"]-direct["ncc"], aligned_mass=float(w[use].sum()))
    output = []
    for model in ("qwen", "ad"):
        feats = []
        for item in (v, n):
            path = source/"features"/model/(view_key(item["view_id"])+".pt")
            files[str(path.relative_to(source))] = digest(path)
            obj = torch.load(path, map_location="cpu", weights_only=True)
            if (obj["view_id"], obj["support_view_id"], obj["support"]) != (item["view_id"], pair["support"]["R1"], "R1"):
                raise ValueError("wrong feature provenance")
            feats.append(obj)
        if model == "qwen":
            case.update(z_context(*feats, idx, w, direct["shift_cells"]))
        for layer in LAYERS:
            a, b = [maps(f, layer, item["alignment"]["shift_cells"]) for f, item in zip(feats, (v, n))]
            suffix = "-merger" if layer == "merger" else str(layer)
            arm = G if model == "qwen" and layer == 16 else ("q" if model == "qwen" else "ad")+suffix
            row = dict(pair_id=pid, group=case["group"], model=model, layer=layer, coverage=float(case["cov_"+arm]))
            for values, side in ((a, "visible"), (b, "normal")):
                order = np.argsort(-values["local"], kind="stable")
                if sorted(order[:72]) != rows[pid, side, arm]["selection"]["query_cells"]:
                    raise ValueError("selection does not match cache")
            for key in a:
                row["V_"+key] = average(a[key][idx], w)
                row["N_"+key] = average(b[key][idx], w)
                if key in ("shifted_identified", "shifted_lower_bound"):
                    continue
                row["VN_"+key] = row["V_"+key] - row["N_"+key]
                row["aligned_"+key] = average(a[key][idx[use]].astype(float) -
                                              b[key][paired[use]].astype(float), w[use])
            output.append(row)
    return output


def match(cases, source_group, control_group):
    """Same-product comparisons with replacement, exact matches always first.
    Relaxed matches are separate sensitivity records, not exact controls.
    """
    for row in cases:
        if row["group"] != source_group:
            continue
        pool = [x for x in cases if x["group"] == control_group and x["product"] == row["product"]]
        details = dict(case=row["pair_id"], product=row["product"], contrast=source_group+"-"+control_group)
        if not pool:
            yield dict(details, control="", tier="unmatched")
            continue

        def differences(x):
            return (x["bin"] != row["bin"], x["camera"] != row["camera"],
                    abs(math.log(x["fraction"]/row["fraction"])), x["pair_id"])
        chosen = min(pool, key=differences)
        size, camera, _, cid = differences(chosen)
        kind = { (False, False): "exact", (False, True): "other_camera",
                 (True, False): "other_size", (True, True): "product_only"}[size, camera]
        yield dict(details, control=cid, tier=kind, area_ratio=row["fraction"]/chosen["fraction"],
                   case_bin=row["bin"], control_bin=chosen["bin"], case_cam=row["camera"],
                   control_cam=chosen["camera"], same_code=int(row["code"] == chosen["code"]),
                   shift_gap=float(row["offset_V"])-float(chosen["offset_V"]))


def summaries(by_pair, layers, matched):
    metrics = {pid: {k: float(d[k]) for k in ("cov_q16-global", "cov_ad16", "fraction", "aligned_mass",
                "ad-paired_D", "q16-global_D", "qwen_D", "ad16_D", "full+q16-global_D",
                "ad-paired_V_m", "q16-global_V_m", "qwen_V_m")} for pid, d in by_pair.items()}
    for pid, d in by_pair.items():
        for k in ("near_other", "near_other_mass", "far_other", "paired_N", "paired_N_shifted", "paired_N_shifted_mass"):
            metrics[pid][k] = d[k]
    for row in layers:
        dest = metrics[row["pair_id"]]
        model, layer = row["model"], row["layer"]
        for key, val in row.items():
            if key.startswith(("V_", "N_", "VN_", "aligned_")) or key == "coverage":
                dest[f"{model}.{layer}.{key}"] = val
    for pid, d in metrics.items():
        for layer in LAYERS:
            for field in ("V_local_rank", "VN_local_rank", "aligned_local_rank", "coverage",
                          "V_global_rank", "VN_global_rank", "aligned_global_rank"):
                a, b = (d.get(f"{model}.{layer}.{field}") for model in ("ad", "qwen"))
                if a is not None and b is not None:
                    d[f"ad_minus_qwen.{layer}.{field}"] = a - b
    groups = defaultdict(list)
    for pid, row in by_pair.items():
        groups["all"].append(pid)
        groups[row["group"]].append(pid)
        for extra in (row["bin"], "high_both16" if min(float(row["cov_ad16"]),float(row["cov_q16-global"])) > .9
                      else "low_either16"):
            groups[row["group"] + "/" + extra].append(pid)
    for r in matched:
        if r["control"]:
            groups[r["contrast"]+"/"+r["tier"]].append((r["case"],r["control"]))
    fields = sorted(set().union(*(values.keys() for values in metrics.values())))
    for label, ids in groups.items():
        for key in fields:
            v = []
            for item in ids:
                if isinstance(item,tuple):
                    a, b = [metrics[p].get(key) for p in item]
                    z = a-b if a is not None and b is not None else None
                else:
                    z = metrics[item].get(key)
                if z is not None:
                    v.append(z)
            if v:
                yield dict(group=label, metric=key, n=len(v), missing=len(ids)-len(v),
                           median=float(np.median(v)), mean=float(np.mean(v)), positive=sum(x>0 for x in v))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--cases", required=True, type=Path)
    args = p.parse_args()
    if os.getenv("CUDA_VISIBLE_DEVICES", "") or torch.get_num_threads() > 2:
        raise RuntimeError("use CPU only and <=2 threads")
    source, casefile = args.source.resolve(), args.cases.resolve()
    out = casefile.parent/"match"
    if out.resolve().is_relative_to(source):
        raise ValueError("read-only source")
    start, begin = now(), time.monotonic()
    data = source/"data"
    tracked = ["data/MANIFEST.sha256", "data/items.jsonl", "data/pairs.jsonl", "data/qc.json",
               "answers/main.jsonl", "answers/reference.jsonl"]
    files = {k:digest(source/k) for k in tracked}
    frozen = dict(line.split("  ", 1)[::-1] for line in (data/"MANIFEST.sha256").read_text().splitlines() if line)
    for name in ("items.jsonl", "pairs.jsonl", "qc.json"):
        if files["data/"+name] != frozen[name]:
            raise ValueError("bad manifest digest")
    import json
    sample = SimpleNamespace(pairs=read_lines(data/"pairs.jsonl"),
                             items={x["view_id"]:x for x in read_lines(data/"items.jsonl")})
    qc = {(r["a"],r["b"]):r for r in json.loads((data/"qc.json").read_text())["comparisons"]
          if r["relation"] == "pair-visible-vs-normal"}
    cases, rows = load_baselines(source, casefile, sample)
    layers = []
    for pair in sample.pairs:
        layers.extend(process_pair(source, sample, pair, cases[pair["pair_id"]], rows, qc, files))
    matched = [r for source_group, control in (("ad_only14","both_hit"), ("ad_only14","all_miss"),
               ("ad_only14","reverse"), ("reverse","both_hit"), ("all_miss","both_hit"))
               for r in match(cases.values(),source_group,control)]
    for name, items in (("cases", list(cases.values())), ("layers", layers), ("matches", matched),
                        ("metrics", list(summaries(cases,layers,matched)))):
        emit(out/(name+".csv"), items)
    write_json(out/"sources.json", files)
    stats = {}
    for g in sorted({r["group"] for r in cases.values()}):
        data = [d for d in cases.values() if d["group"]==g]
        stats[g] = dict(n=len(data), high_ad16=sum(float(d["cov_ad16"])>.9 for d in data),
                        high_global=sum(float(d["cov_q16-global"])>.9 for d in data),
                        high_both16=sum(min(float(d["cov_ad16"]),float(d["cov_q16-global"]))>.9 for d in data),
                        normal_ad=sum(d["ad-paired_normal_alarm"] for d in data),
                        normal_global=sum(d["q16-global_normal_alarm"] for d in data))
    tiers = {}
    for k in sorted({r["contrast"] for r in matched}):
        subset = [r for r in matched if r["contrast"]==k]
        tiers[k] = dict(counts=dict(Counter(r["tier"] for r in subset)),
                        unique_controls=len({r["control"] for r in subset if r["control"]}))
    cmd = shlex.join([sys.executable, "-B", "-m", "e002.inc_match", *sys.argv[1:]])
    env = {k:os.getenv(k,"") for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","CUDA_VISIBLE_DEVICES")}
    write_json(out/"audit.json", dict(start=start,end=now(),seconds=time.monotonic()-begin, cwd=str(Path.cwd()),
               command=cmd, env=env, threads=torch.get_num_threads(), source=str(source), cases=str(casefile),
               case_sha256=digest(casefile), script_sha256=digest(__file__), groups=stats, matching=tiers,
               hashes={k:digest(out/k) for k in ("sources.json","cases.csv","layers.csv","matches.csv","metrics.csv")},
               layer_rows=len(layers), files=len(files), versions=dict(torch=torch.__version__, numpy=np.__version__)))
    print(stats,tiers)


if __name__=="__main__":
    main()
