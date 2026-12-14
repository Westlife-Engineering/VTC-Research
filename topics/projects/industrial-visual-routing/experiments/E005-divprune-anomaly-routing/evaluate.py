"""Validate one elected set of E005 shards. Emit a private freeze, thresholds or test report."""
import argparse
from collections import defaultdict
import gzip
import json
import math
import os
import re
from pathlib import Path
from statistics import mean, median

from protocol import (DATASETS, GRID, TUNED, VISUAL, arms, choose, hashfile, identity,
                      jobs, require, check_cuts)


def auc(rows):
    """(label, score) with half credit for ties."""
    bins = defaultdict(lambda: [0, 0])
    for y, s in rows:
        require(y in (0, 1) and math.isfinite(s), "invalid AUROC input")
        bins[s][y] += 1
    pos = neg = twice = 0
    for score in sorted(bins):
        n, p = bins[score]
        twice += p * (2 * neg + n)
        neg += n
        pos += p
    require(pos and neg, "one-class AUROC")
    return twice / (2 * pos * neg)


def cutoff(scores):
    require(scores and all(map(math.isfinite, scores)), "empty/nonfinite calibration")
    return sorted(scores)[(95 * len(scores) - 1) // 100]


def at_five(neg, pos):
    """Randomize at one negative score to spend exactly 5% FPR. Descriptive only."""
    threshold = cutoff(neg)
    frac = (.05 * len(neg) - sum(s > threshold for s in neg)) / neg.count(threshold)
    require(-1e-10 <= frac <= 1 + 1e-10, "invalid tie fraction")
    return sum((s > threshold) + frac * (s == threshold) for s in pos)


def fraction(target, selected):
    ids, mass = target
    return sum(v for i, v in zip(ids, mass, strict=True) if i in selected) / sum(mass)


def localization(anomaly, target):
    """Within one defective image, any positive mask overlap defines a positive cell."""
    mask = set(target[0])
    require(mask and mask <= set(range(len(anomaly))), "invalid mask cells")
    if len(mask) == len(anomaly):
        return None
    return auc((int(i in mask), value) for i, value in enumerate(anomaly))


def scale_diagnostics(row):
    """Compare A and D on identical remaining candidates along the frozen DY path."""
    result = {}
    order = row["selection_order"]
    for step in (0, 32, 64, 191):
        distances = row["diversity_before_pick"][str(step)]
        require(len(distances) == 576 and all(map(math.isfinite, distances)), "bad D trace")
        remaining = set(range(576)).difference(order[:step])
        a = sorted(row["anomaly"][i] for i in remaining)
        d = sorted(distances[i] for i in remaining)
        for q in (50, 90, 99):
            idx = (q * len(d) - 1) // 100
            den, num = d[idx], a[idx]
            result[f"after_{step}_q{q}"] = (den, num, num / den if den > 0 else None)
    return result


def summarize_scales(scales):
    out = defaultdict(dict)
    for (category, key), values in scales.items():
        d, a, ratios = zip(*values)
        ratios = [r for r in ratios if r is not None]
        out[category][key] = dict(n=len(values), D=median(d), A=median(a),
                                  A_over_D=median(ratios) if ratios else None, valid=len(ratios))
    return dict(out)


def prefix_diagnostics(diag, sample, method, order):
    if not sample["gold"]:
        return
    target = sample["target"]
    mask = set(target[0])
    for k in (32, 64, 192):
        keep = set(order[:k])
        for group in (("positive", "micro") if sample["micro"] else ("positive",)):
            key = f"{group}_top{k}_"
            diag[method, key + "area"].append(fraction(target, keep))
            diag[method, key + "hit"].append(bool(mask & keep))
            diag[method, key + "full_grid"].append(mask <= keep)


def compare_orders(diag, sample, first, second):
    step = next((j for j, (a, b) in enumerate(zip(first, second, strict=True), 1) if a != b), None)
    diag["DY", "different_order"].append(step is not None)
    if step is not None:
        diag["DY", "first_changed_step_when_different"].append(step)
    groups = ["all"]
    if sample["gold"] and sample["micro"]:
        groups.append("micro")
    start = 0
    for k in (32, 64, 192):
        a, b = set(first[:k]), set(second[:k])
        for group in groups:
            key = f"{group}_top{k}_"
            diag["DY", key + "jaccard_vs_same_weight_ST"].append(len(a & b) / len(a | b))
            diag["DY", key + "different_set"].append(a != b)
            diag["DY", key + "first_change_in_block"].append(step is not None and start < step <= k)
        start = k
    diag["DY", "jaccard_vs_same_weight_ST"].append(len(a & b) / len(a | b))


def read_shards(dataset, phase, folder, freeze):
    refs, query = jobs(dataset, phase)
    labels = arms(phase, freeze)
    samples = {r["id"]: r for r in query}
    fp = identity(dataset, phase, freeze)
    scores, banks, visuals, shards = defaultdict(dict), {}, {}, {}
    diagnostic = defaultdict(list)
    scales = defaultdict(list)
    offline = phase in ("cal", "test")
    cut_hashes = set()
    matched = "ST_match" if "ST_match" in labels else "ST"
    paired_orders = {}
    parts, seen = None, set()
    for path in sorted(folder.glob("*.jsonl.gz")):
        receipt = json.loads(Path(str(path) + ".done.json").read_bytes())
        part = receipt["part"]
        if parts is None:
            parts = receipt["parts"]
        require(parts == receipt["parts"] and 0 <= part < parts and part not in seen,
                "duplicate or mismatched partition")
        seen.add(part)
        require(receipt["protocol"] == fp and receipt["sha256"] == hashfile(path)
                and receipt["dataset"] == dataset and receipt["phase"] == phase, "bad receipt")
        shards[path.name] = receipt["sha256"]
        cut_hashes.add(receipt.get("calibration_sha256"))
        for c, rec in receipt["banks"].items():
            require([(r["id"], r["group_id"], r["image"]) for r in rec["references"]] ==
                    [(r["id"], r["group_id"], r["sha256"]) for r in refs[c]], "bank source drift")
            require(banks.setdefault(c, rec["bank_hash"]) == rec["bank_hash"], "bank drift")
        order = []
        # A shard is strictly image-major with fixed arm order, checked below.
        reference = {}
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for r in map(json.loads, stream):
                i, m, c = r["id"], r["arm"], r["category"]
                order.append((i, m))
                s = samples[i]
                require(r["protocol"] == fp and r["source"] == dataset and r["phase"] == phase
                        and r["bank_hash"] == banks[c] and r["split"] == s["split"]
                        and r["image"] == s["sha256"] and r["gold"] == s["gold"]
                        and c == s["category"] and r["group_id"] == s["group_id"], "misaligned row")
                require(m not in scores[i] and labels[m] == (r["method"], r["lam"]), "arm drift")
                v = r["mapping"]["visual_hash"]
                require(visuals.setdefault(i, v) == v, "unpaired input")
                require(math.isfinite(r["s"]) and r["s"] == r["yes"] - r["no"], "bad score")
                scores[i][m] = r["s"]
                keep = set(r["selected"])
                require(r["n"] == 576 and r["k"] == len(keep) == (576 if m == "D" else 192)
                        and r["selected"] == sorted(keep) and 0 <= min(keep) <= max(keep) < 576,
                        "budget drift")
                if offline and m != "D":
                    order_ids = r["selection_order"]
                    require(sorted(order_ids) == r["selected"], "order drift")
                    if m == "V":
                        reference = {"id": i, "V": keep}
                    require(reference.get("id") == i, "unpaired routing trace")
                    if r["method"] in ("AN", "ST", "DY"):
                        anomaly = r["anomaly"]
                        require(len(anomaly) == 576 and all(0 <= x <= 2 for x in anomaly),
                                "bad anomaly map")
                        if m == "AN":
                            reference.update(AN=keep, anomaly=anomaly)
                            scores[i][VISUAL] = max(anomaly)
                            if phase == "test" and s["gold"]:
                                value = localization(anomaly, s["target"])
                                for group in (("positive", "micro") if s["micro"] else ("positive",)):
                                    diagnostic[VISUAL, group + "_one_class"].append(value is None)
                                    if value is not None:
                                        diagnostic[VISUAL, group + "_token_auroc"].append(value)
                        else:
                            require(reference.get("anomaly") == anomaly, "anomaly map drift")
                    if phase == "cal" and m == "DY":
                        for key, values in scale_diagnostics(r).items():
                            scales[c, key].append(values)
                        for other in ("V", "AN"):
                            ids = reference[other]
                            diagnostic["DY", f"{c}_jaccard_vs_{other}"].append(len(keep & ids) / len(keep | ids))
                    if phase == "test":
                        prefix_diagnostics(diagnostic, s, m, order_ids)
                if phase == "test":
                    if m in ("DY", matched):
                        if i in paired_orders:
                            compare_orders(diagnostic, s, order_ids, paired_orders.pop(i))
                        else:
                            paired_orders[i] = order_ids
                    word = r["raw"].strip().lower()
                    valid = bool(re.fullmatch(r"(yes|no)[.!]?", word)) and r.get("stop") != "limit"
                    diagnostic[m, "invalid_answer"].append(not valid)
                    diagnostic[m, "natural_accuracy"].append(valid and word.startswith("yes") == s["gold"])
                if phase == "test" and s["gold"]:
                    ma = fraction(s["target"], keep)
                    comp = [fraction(t["grid"], keep) for t in s["components"]]
                    diagnostic[m, "area"].append(ma)
                    diagnostic[m, "full_grid"].append(set(s["target"][0]) <= keep)
                    if len(comp) >= 2:
                        diagnostic[m, "multi_hit"].append(mean(u > 1e-8 for u in comp))
                        diagnostic[m, "multi_half"].append(mean(u >= .5 for u in comp))
        _, expected = jobs(dataset, phase, part, parts)
        require(len(order) == receipt["count"] and
                order == [(r["id"], m) for r in expected for m in labels], "shard order or count")
    methods = list(labels) + ([VISUAL] if offline else [])
    require(parts and seen == set(range(parts)) and set(scores) == set(samples) and
            all(set(t) == set(methods) for t in scores.values()), "incomplete matrix")
    require(not paired_orders and len(cut_hashes) == 1, "unmatched selectors or mixed calibrations")
    report = dict(protocol=fp, banks=banks, shards=shards, labels=labels, images=len(samples),
                  calibration_sha256=cut_hashes.pop(),
                  diagnostics={m: {k: [mean(v), len(v)] for (a, k), v in diagnostic.items() if a == m}
                            for m in methods})
    if offline:
        report["offline_scores"] = {VISUAL: "max(AN.anomaly)"}
    if phase == "cal":
        report["normal_scale"] = summarize_scales(scales)
    return samples, scores, report


def tune(samples, scores):
    values = {m: auc((s["gold"], scores[i][m]) for i, s in samples.items())
              for m in next(iter(scores.values()))}
    curves = {m: [values["V"]] + [values[f"{m}@{v:g}"] for v in GRID[1:]] for m in TUNED}
    return dict(auroc=values, curves=curves, chosen={m: choose(curves[m]) for m in TUNED})


def calibrate(samples, scores):
    out = {}
    for i, s in samples.items():
        require(not s["gold"], "calibration must be normal")
        cat = out.setdefault(s["category"], defaultdict(list))
        for m, val in scores[i].items():
            cat[m].append(val)
    cuts = {}
    for c, methods in out.items():
        cuts[c] = {}
        for m, vals in methods.items():
            t = cutoff(vals)
            cuts[c][m] = dict(value=t, n=len(vals), ties=vals.count(t), fp=sum(v > t for v in vals))
    return cuts


def summarize(samples, scores, cuts):
    all_ids = set(samples)
    pos = {i for i, r in samples.items() if r["gold"]}
    neg = all_ids - pos
    textured = {i for i in neg if samples[i].get("texture") == "high"}
    micro = {i for i in pos if samples[i]["micro"]}
    out, alarms = {}, {}
    for m in next(iter(scores.values())):
        alarm = {i for i, r in samples.items() if scores[i][m] > cuts[r["category"]][m]["value"]}
        alarms[m] = alarm
        cats, hits = {}, 0.
        for c in sorted(cuts):
            ids = {i for i, r in samples.items() if r["category"] == c}
            hits += at_five([scores[i][m] for i in ids & neg], [scores[i][m] for i in ids & micro])
            cats[c] = dict(auc=auc((samples[i]["gold"], scores[i][m]) for i in ids),
                           positive=len(pos & ids), normal=len(neg & ids), micro=len(micro & ids),
                           tp=len(pos & ids & alarm), fp=len(neg & ids & alarm),
                           micro_tp=len(micro & ids & alarm))
        out[m] = dict(auroc=mean(t["auc"] for t in cats.values()), recall=len(alarm & pos)/len(pos),
                      macro_recall=mean(t["tp"]/t["positive"] for t in cats.values()),
                      macro_fpr=mean(t["fp"]/t["normal"] for t in cats.values()),
                      high_texture_fp=len(alarm & textured), high_texture_n=len(textured),
                      micro_recall=len(alarm & micro)/len(micro), fpr=len(alarm & neg)/len(neg),
                      micro_at_05=hits/len(micro), categories=cats)
    moves = {m: {name: dict(dy_only=len((alarms["DY"] - alarm) & ids),
                            other_only=len((alarm - alarms["DY"]) & ids), n=len(ids))
                 for name, ids in (("positive", pos), ("micro", micro), ("normal", neg))}
             for m, alarm in alarms.items() if m != "DY"}
    # Compare counts first so exactly +1 pp is accepted even with float roundoff.
    gate = {}
    for m in ("V", "ST", "ST_match"):
        if m in alarms:
            delta = len(alarms["DY"] & neg) - len(alarms[m] & neg)
            gate[m] = dict(delta_fp=delta, n=len(neg), delta_fpr=delta/len(neg),
                           within_1pp=100 * delta <= len(neg))
    return dict(metrics=out, moves=moves, fpr_gate=gate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("smoke", "dev", "cal", "test"))
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    for flag in ("folder", "out", "freeze", "cuts"):
        parser.add_argument("--" + flag, type=Path, required=flag in ("folder", "out"))
    a = parser.parse_args()
    root = Path(os.environ["R"]).resolve(strict=True)
    dest = a.out.resolve()
    require(root.name == "e005" and root.parent.name == ".tmp" and dest.is_relative_to(root)
            and dest.relative_to(root).parts[0] not in ("inputs", "public", "code"), "private output")
    samples, scores, report = read_shards(a.dataset, a.phase, a.folder, a.freeze)
    if a.phase == "dev":
        report.update(tune(samples, scores))
    if a.phase in ("cal", "test") and a.dataset == "KSDD2":
        require(report["banks"] == json.loads(a.freeze.read_bytes())["banks"], "dev bank drift")
    if a.phase == "cal":
        report["cuts"] = calibrate(samples, scores)
    if a.phase == "test":
        require(a.cuts, "missing calibration")
        cal = json.loads(a.cuts.read_bytes())
        require(cal["protocol"] == identity(a.dataset, "cal", a.freeze)
                and cal["banks"] == report["banks"], "calibration drift")
        require(report["calibration_sha256"] == check_cuts(a.dataset, a.freeze, a.cuts),
                "wrong calibration fingerprint")
        report.update(summarize(samples, scores, cal["cuts"]))
    payload = json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n"
    with dest.open("x", encoding="utf-8") as f:
        f.write(payload)
    print(a.phase, a.dataset, len(samples), dest, hashfile(dest))


if __name__ == "__main__":
    main()
