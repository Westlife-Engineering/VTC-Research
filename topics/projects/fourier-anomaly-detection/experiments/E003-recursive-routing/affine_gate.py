"""G60. Refit a cut on uncentred pooled maps and audit both original FP64 gates."""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

import binary_inputs as bi
from control import E, R, digest, get, sha
import gate_replay as g
import map_store as maps
from paired import check, write
from runio import grouped, product, rows
import simple_gate as sg
from study import check_stop, info, path_for
from switches import blocks


CHANNELS = ("merger", "eight", "sixteen", "twentyfour")
SPECS = {f"r60_{r}{p}{b}": (r, p, b) for r in "ru" for p in "pe" for b in "bn"}
ARMS = list(SPECS)
WITNESSES = {"r60_rpb": ("pkb", "b6_p_bin", "PKB0131"),
             "r60_rpn": ("no_mean", "e17_p_no_mean", "gate_value")}
PARENTS = [*sg.PARENTS, "G17"]
FILES = ["predictions.jsonl", "summary.json", "audit.json", "fits.json"]
OLD = g.old


def config():
    c = get(E/"configs/G17.json")
    return dict(c, name="G60", program="affine_gate.py", decision="records/R60.md",
                parents=PARENTS, arms=ARMS, outputs=FILES,
                code=list(dict.fromkeys([*c["code"], "simple_gate.py", "configs/G17.json",
                                         "stage_affine_gate.py", "test_affine_gate.py", "AFFINE_GATE.md"])))


def _fields(x):
    check(isinstance(x, np.ndarray) and x.ndim == 3 and x.shape[1:] == (4, 576)
          and len(x) > 0 and x.dtype in (np.float32, np.float64)
          and np.isfinite(x).all() and 0 <= x.min() <= x.max() <= 2, "invalid distance maps")
    return np.asarray(x, dtype=np.float64)


def pools(x, ratio):
    """One FP64 value per arm per image. T accumulates in merger, 8, 16, 24 order."""
    d = _fields(x)
    w = np.asarray(ratio, dtype=np.float64)
    check(w.shape == (3,) and np.isfinite(w).all() and (w > 0).all(), "invalid MAD ratios")
    result = {}
    for code, weights in (("r", w), ("u", (1., 1., 1.))):
        t = d[:, 0].copy()
        for j, v in enumerate(weights, 1):
            t += v * d[:, j]
        peak = np.sort(t, axis=1)[:, -2:]
        mean = t.mean(axis=1)
        for mode, a, b in (("p", 5., 11.), ("e", 8., 8.)):
            pair = a * peak[:, 1] + b * peak[:, 0]
            check(np.isfinite(pair + mean).all(), "nonfinite pooled score")
            result[f"r60_{code}{mode}b"] = pair + mean
            result[f"r60_{code}{mode}n"] = pair
    return result


def classify(value, cut):
    check(np.isfinite(value).all() and np.isfinite(cut), "nonfinite affine gate")
    return value >= cut


def fit(normal):
    """LOO maps only. Keep original layer floors, never floor the new pooled MAD."""
    x = _fields(normal)
    check(len(x) in (12, 32) and normal.dtype == np.float32, "support map count or dtype")
    center, s = OLD.location_scale(x, (0, 2))
    mad = np.median(np.abs(x - center), axis=(0, 2))
    s = s.reshape(4)
    ratio = s[0] / s[1:]
    report = dict(n=len(x), order=CHANNELS, layer_median=center.reshape(4).tolist(),
                  layer_mad=mad.tolist(), layer_floor=(mad < OLD.MAD_FLOOR).tolist(),
                  s=s.tolist(), ratio=ratio.tolist(), arms={})
    for arm, v in pools(x, ratio).items():
        loc = float(np.median(v))
        spread = float(np.median(np.abs(v - loc)))
        cut = loc + OLD.RISK_THRESHOLD * OLD.MAD_TO_SD * spread
        high = classify(v, cut)
        report["arms"][arm] = dict(median=loc, mad=spread, cut=cut, support_high=int(high.sum()))
    return report


def _observe(stats, role, item, value, original):
    """Record distances to both boundaries. No tolerance or rounding in branch comparisons."""
    high = bool(classify(value, item["cut"]))
    check(np.isfinite(original) and high == (original >= OLD.RISK_THRESHOLD),
          f"affine witness mismatch on {role}")
    row = stats.setdefault(role, dict(n=0, high=0, equal_cut=0, equal_original=0,
                                      min_abs_margin=None, min_abs_original_margin=None,
                                      min_abs_raw_margin=None, max_abs_risk_delta=None))
    row["n"] += 1
    row["high"] += int(high)
    row["equal_cut"] += int(value == item["cut"])
    row["equal_original"] += int(original == OLD.RISK_THRESHOLD)

    def track(key, v, fn=min):
        check(np.isfinite(v), "invalid numeric witness")
        row[key] = float(v) if row[key] is None else fn(row[key], float(v))

    track("min_abs_raw_margin", abs(value - item["cut"]))
    track("min_abs_original_margin", abs(original - OLD.RISK_THRESHOLD))
    if item["mad"] > 0:
        normalized = (value - item["median"]) / item["mad"] / OLD.MAD_TO_SD
        track("min_abs_margin", abs(normalized - OLD.RISK_THRESHOLD))
        track("max_abs_risk_delta", abs(normalized - original), max)


def verify_support(normal, model, report):
    """Recreate old statistics in the G06/G17 operand order, including MAD floors."""
    x = _fields(normal)
    norm, stats = model["p"]
    loc, spread = norm["layers"]
    check(loc.ravel().tolist() == report["layer_median"] and spread.ravel().tolist() == report["s"],
          "old layer fit mismatch")
    field = OLD.standardize(x, norm["layers"]).mean(1)
    previous = sg.raw(field)
    check(np.array_equal(previous["pkb"], OLD.pooled_risk(field)[0]), "old support pooling")
    values = pools(x, report["ratio"])
    for arm, (mode, parent, _) in WITNESSES.items():
        item = report["arms"][arm]
        raw = previous[mode]
        loc, spread = stats[mode]["mad"]
        mad = float(np.median(np.abs(raw - loc)))
        check(loc[0] == np.median(raw) and spread[0] == max(mad, OLD.MAD_FLOOR), "old pooled fit")
        high, risk = sg.classify(stats[mode], raw)
        floor = mad < OLD.MAD_FLOOR
        item.update(parent=parent, original_median=float(loc[0]), original_mad=mad,
                    original_spread=float(spread[0]), original_floor=floor,
                    no_floor=not any(report["layer_floor"]) and not floor, checks={})
        for v, orig in zip(values[arm], risk, strict=True):
            _observe(item["checks"], "support", item, float(v), float(orig))
        check(int(high.sum()) == item["support_high"], "support dispatch")


def support(source):
    models, report = sg.prepare()
    check(report == get(path_for("G17", "out/fits.json")), "G17 fit drift")
    d09 = get(path_for("D09", "out/summary.json"))["products"]
    cert = get(R/"bank/certified.json")["products"]
    archive = {}
    for name, records in grouped(rows(["support"])).items():
        check_stop()
        folder = R/"bank"/name
        check(sha(folder/"normal.npy") == d09[name]["normal"] == cert[name]
              and sha(folder/"verified.json") == d09[name]["source"], "LOO bank drift")
        refs = get(folder/"verified.json")["refs"]
        check(len(records) == len(refs) == d09[name]["n"], "support size")
        for i, (rec, ref) in enumerate(zip(records, refs, strict=True)):
            sr = source.index[rec["id"]]
            check(sr["key"] == name and sr["role"] == "support" and sr["support_index"] == i
                  and sr["id"] == ref["id"] == rec["id"] and sr["image"] == rec["sha256"]
                  and sr["visual"] == ref["visual_hash"], "support identity")
        normal = np.load(folder/"normal.npy", allow_pickle=False)
        check(len(normal) == len(records), "support coverage")
        item = fit(normal)
        verify_support(normal, models[name], item)
        item.update(source=cert[name], ids=digest([r["id"] for r in records]))
        archive[name] = item
    check(set(archive) == set(models) and len(archive) == 27 and
          sum(v["n"] for v in archive.values()) == 844, "support bank coverage")
    return models, archive


def derive(full, report, group, parent, no_mean):
    """Only choose between already verified LF/UB predictions of this image."""
    check(full.shape == (4, 576) and full.dtype == np.float32, "query map shape or dtype")
    values = pools(full[None], report["ratio"])
    anchor = dict(r60_rpb=parent, r60_rpn=no_mean)
    for arm in ARMS:
        item = report["arms"][arm]
        value = float(values[arm][0])
        high = bool(classify(value, item["cut"]))
        action = bi.HIGH if high else bi.LOW
        r = bi.copy_action(group[action], arm, high, action, dict(pool=value, cut=item["cut"]))
        r["maps_sha"] = parent["maps_sha"]
        if arm in WITNESSES:
            _, expected, key = WITNESSES[arm]
            witness = anchor[arm]
            check(witness["arm"] == expected and all(witness[k] == r[k] for k in
                  (*bi.SOURCE, "branch", "action", "maps_sha", "x")), "witness action or input drift")
            _observe(item["checks"], r["role"], item, value, witness["signals"][key])
        yield r


def overview(archive):
    totals = {}
    for arm in WITNESSES:
        items = [v["arms"][arm] for v in archive.values()]
        roles = {}
        for role, expected in (("support", 844), ("A", 2381), ("calibration", 9840)):
            obs = [v["checks"][role] for v in items]
            summary = {key: sum(r[key] for r in obs) for key in ("n", "high", "equal_cut", "equal_original")}
            check(summary["n"] == expected, "incomplete witness coverage")
            for key in ("min_abs_margin", "min_abs_original_margin", "min_abs_raw_margin", "max_abs_risk_delta"):
                vals = [r[key] for r in obs]
                op = min if key.startswith("min") else max
                summary[key] = None if None in vals else op(vals)
            roles[role] = summary
        totals[arm] = dict(roles=roles, no_floor=all(v["no_floor"] for v in items),
                           pooled_floor_products=sum(v["original_floor"] for v in items),
                           zero_mad_products=sum(v["mad"] == 0 for v in items))
    return totals


def main(path):
    state = get(path)
    check(state["config"] == config() and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "G60 config or CPU")
    runs = {k: info(k) for k in PARENTS}
    check(state["receipts"] == {k: v[2]["receipt"] for k, v in runs.items()}
          and state["parents"] == [v[0].name for v in runs.values()], "receipt lineage")
    prev = runs["G17"][1]
    check(prev["receipts"] == {k: state["receipts"][k] for k in sg.PARENTS}
          and prev["samples"] == runs["Q09"][1]["samples"] == state["samples"]
          and runs["D09"][1]["samples"] == {"support": state["samples"]["support"]}
          and prev["config"]["arms"] == sg.ARMS, "G17 or map provenance")
    old = blocks(runs["G17"][3], sg.ARMS)
    out = path.parent/"out"
    audit = Counter()
    with maps.Evidence("Q09") as source, bi.Replay(out, ARMS) as replay:
        models, archive = support(source)
        for i, ((rec, group, gates), (sid, witness)) in enumerate(zip(bi.sources(state), old, strict=True)):
            if i % 500 == 0:
                check_stop()
                print(i, flush=True)
            name = product(rec)
            sr = source.index[sid]
            check(sid == rec["id"] and sr["visual"] == group[bi.LOW]["visual_hash"]
                  and sr["signature"] == digest({k: group[bi.LOW][k] for k in g.SIGNATURE})
                  and sr["support_index"] is None and sr["n"] == archive[name]["n"], "Q09 query mismatch")
            full = maps.expand(source.read(rec, full=True)["maxima"])
            check(g.sha_array(full) == sr["maps"], "Q09 map drift")
            # sg.derive recomputes all four G06 gates and every G17 risk, before comparison.
            traced = {v["arm"]: v for v in sg.derive(full, models[name], group, gates, audit)}
            check(traced == witness, "G17 signal, input or readout drift")
            replay.emit(rec, derive(full, archive[name], group, gates["p"], witness["e17_p_no_mean"]))
    totals = overview(archive)
    write(out/"fits.json", archive)
    replay.finish(state, witnesses=totals, layer_floor_products=sum(any(v["layer_floor"]) for v in archive.values()),
                  original_checks=4*12221, simple_checks=len(sg.ARMS)*12221, support_queries=844,
                  new_forwards=0, threshold=OLD.RISK_THRESHOLD, mad_to_sd=OLD.MAD_TO_SD, mad_floor=OLD.MAD_FLOOR)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
