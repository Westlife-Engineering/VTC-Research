"""CPU-only paired audit of E1/E2 development predictions and frozen visual caches."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import mean

import torch

ROOT = Path(os.environ.get("LT_ROOT", Path.home() / "vtc-runs/lightweight-training/E001-routing-adaptation"))
DEV = {"dev1": "688bb78b027d5c9e7b74ff832893d28f587949f1520cf456bf5bf69e3cac8fdc",
       "dev2": "b4ca7277a0595e98c3504deba7f00918db7f052e039119e5734786614c652eb6"}
INIT = {"map": "f0fea9803dcc077e071e62515907f169abc8fc5afe29cf38c3235ddba4bc331d",
        "level": "b87a74fa8a008a0271af48122d3f5e2e2b86150ebd9a949d86a688479d95d1f9"}
ROUTES = ["wide", "global"]
ARMS = ["e1_map", "e1_level", "e2_shift", "e2_within", "e2_mean", "e2_postmean"]
QUADS = ("upper-left", "upper-right", "lower-left", "lower-right")
NONE = "no-visible-defect"
EPS = 5e-5


def quadrant(i):
    assert 0 <= i < 256
    return QUADS[2 * (i >= 128) + (i % 16 >= 8)]


def destinations(idx, control):
    """Return receiver slot for each source. The recorded permutation has the inverse sense."""
    assert control in ("aligned", "shift", "within")
    groups = defaultdict(list)
    for slot, cell in enumerate(idx):
        groups[quadrant(cell) if control == "within" else None].append(slot)
    result = list(range(len(idx)))
    for members in groups.values():
        for j, slot in enumerate(members):
            if control != "aligned":
                result[slot] = members[(j + len(members) // 2) % len(members)]
    return result


def check_meta(q, arm):
    idx, meta = q["idx"], q["meta"]
    control = arm[3:] if arm.startswith("e2_") else "aligned"
    assert meta["evidence"] == ("level" if arm == "e1_level" else "map")
    assert meta["control"] == control and len(bytes.fromhex(q["extra_sha256"])) == 32
    if control in ("shift", "within"):
        dest = destinations(idx, control)
        assert sorted(meta["donors"]) == list(range(len(idx)))
        assert all(meta["donors"][receiver] == src for src, receiver in enumerate(dest))
    else:
        assert "donors" not in meta
    if arm.startswith("e2_"):
        values = meta["selected_wide"]
        assert len(values) == len(idx) and all(map(math.isfinite, values))


def inputs():
    from tokenizers import Tokenizer
    from .score_audit import FIELDS, MODEL, PROV, digest, panel, read, tokenize

    assert ROOT == PROV.parent
    tok = Path.home() / "vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct/tokenizer.json"
    receipt = read(PROV / "model.json")
    assert receipt["revision"] == MODEL and digest(tok) == receipt["files"][str(tok)][0]
    tokenizer = Tokenizer.from_file(str(tok))
    data, sequences = [], {}
    for name, value in DEV.items():
        assert digest(ROOT / f"manifests/{name}.jsonl") == value
        rows = panel(name)
        assert Counter(r["visibility"] for r in rows) == dict(visible=96, normal=48, invisible=48)
        for r in rows:
            assert r["role"] == "design" and r["support_role"] == "bank"
            for field in FIELDS:
                q = r["questions"][field]
                sequences[q["question_id"]] = tokenize(tokenizer, q)
            data.append((name, r))
    assert len(sequences) == 4 * len(data) and len({r["group_id"] for _, r in data}) == len(data)
    return data, tokenizer, sequences


@lru_cache(maxsize=2)
def weight_hash(path, feature):
    from .score_audit import digest, signature

    assert digest(path) == INIT[feature]
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["arch"] == "m512+" + feature and state["step"] == 48
    all_weights, base = sha256(), sha256()
    for k, value in state["weights"].items():
        blob = k.encode() + bytes.fromhex(signature(value))
        all_weights.update(blob)
        if k.startswith("base."):
            base.update(blob)
    assert base.digest() != sha256().digest()
    return all_weights.hexdigest(), base.hexdigest()


def run_info(d):
    from .score_audit import FIELDS, MODEL, PROV, digest, read

    c = read(d / "config.json")
    arm = c["adapter"]
    assert arm in ARMS and c["panels"] == list(DEV)
    feature = "level" if arm == "e1_level" else "map"
    assert c["label"] == ("E2-" if arm.startswith("e2_") else "E1-dev-") + arm[3:]
    assert c["feature"] == feature and c["init_sha256"] == INIT[feature]
    assert c.get("control", "aligned") == (arm[3:] if arm.startswith("e2_") else "aligned")
    assert c["manifests"] == {str(ROOT / f"manifests/{n}.jsonl"): h for n, h in DEV.items()}
    assert c["action"] == "eval" and c["fields"] == FIELDS and c["routes"] == ROUTES
    assert c["model_revision"] == MODEL and c["dataset_revision"] == "6713deac4c5fb286c2139b2d674258a25af5ddde"
    assert c["arch"] == "m512" and c["require_cache"] and c["deterministic"] and c["attention"] == "sdpa"
    assert c["taps"] == [16] and c["slots"] == [0] and c["side"] == 448 and c["ref_k"] == [16] and c["k"] == 64
    assert c.get("micro_eval", 4) == 4 and c["precision"] == "BF16 host / FP32 adapter"
    assert c["env_hash"] == digest(PROV / "pip.freeze")
    src = Path(c["source_dir"])
    assert digest(src / "sha256.json") == c["source_hash"]
    assert all(digest(src / p) == h for p, h in read(src / "sha256.json").items())
    request, result = read(d / "request.json"), read(d / "result.json")
    assert request["config_sha256"] == digest(d / "config.json") and str(src) in request["command"]
    assert read(d / "exit.json")["status"] == "passed" and result["complete"]
    assert result["processed"] == 384 and result["cache_hits"] == 768 and result["cache_writes"] == 0
    assert result["layouts"] == 768 and result["predictions"] == 3072
    evidence = read(d / "evidence.json")
    for p in ("config.json", "pred.jsonl", "layouts.jsonl.gz", "request.json", "result.json", "exit.json", "stdout.log"):
        assert evidence[p]["sha256"] == digest(d / p)
    assert digest(PROV / "model.json") in (d / "stdout.log").read_text()
    weights, base = weight_hash(Path(c["init"]), feature)
    assert weights == result["weights"]
    return arm, dict(run=d.name, source=c["source_hash"], weights=weights, base=base,
                     init=c["init_sha256"], evidence=digest(d / "evidence.json")), result["correct"]


def read_run(d, data, tok, sequences, groups):
    from .score_audit import FIELDS, layout, position_signature

    arm, info, correct = run_info(d)
    hits = defaultdict(Counter)
    with gzip.open(d / "layouts.jsonl.gz") as logs, (d / "pred.jsonl").open() as preds:
        for i, (_, r) in enumerate(data):
            for j, route in enumerate(ROUTES):
                log = json.loads(next(logs))
                assert (log["id"], log["view_id"], log["route"]) == (i*2+j, r["view_id"], route)
                slots = ref, query = log["slots"]
                layout(slots, route)
                check_meta(query, arm)
                item = groups[i, route]
                fixed = ref, query["idx"], query["feature_sha256"], log["positions"]
                assert item.setdefault("fixed", fixed) == fixed, "layout or native feature changed"
                if arm.startswith("e2_"):
                    vals = query["meta"]["selected_wide"]
                    assert item.setdefault("wide", vals) == vals, "selected_wide changed across controls"
                extras = item.setdefault("extras", {})
                assert arm not in extras
                extras[arm] = query["extra_sha256"]
                answers = {}
                for field, position in zip(FIELDS, log["positions"], strict=True):
                    p = json.loads(next(preds))
                    q = r["questions"][field]
                    assert all(p[k] == r[k] for k in ("group_id", "view_id", "object_id"))
                    assert p["support_view_ids"] == r["support_view_ids"][:1]
                    assert (p["field"], p["target"], p["question_id"]) == (field, q["target"], q["question_id"])
                    assert p["option_order"] == list(q["option_ids"].values())
                    assert p["prompt_sha256"] == sha256(q["prompt"].encode()).hexdigest()
                    assert (p["layout_id"], p["run_id"], p["adapter"], p["route"]) == (log["id"], d.name, arm, route)
                    assert (p["kq"], p["kr"], p["kextra"]) == (64, [16], 0)
                    assert position_signature(sequences[p["question_id"]], slots) == (position, p["length"])
                    assert tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"]
                    values = p["logits"]
                    assert len(values) == len(q["letters"]) and all(map(math.isfinite, values))
                    if p["pred"] in q["letters"]:
                        assert values[q["letters"].index(p["pred"])] == max(values)
                    hits[route][field] += int(p["pred"] == q["answer"])
                    answers[field] = (q["option_ids"].get(p["pred"], "invalid"), dict(zip(p["option_order"], values)))
                item[arm] = answers
        assert not logs.read() and not preds.read() and hits == correct
    print("verified", arm, info, flush=True)
    return arm, info


@lru_cache(maxsize=12)
def cached(vid, sha):
    from .score_audit import MODEL

    key = dict(view=vid, sha256=sha, model=MODEL, image_processor="RGB+PIL-bicubic-square-v1",
               side=448, precision="bf16", backend="sdpa", batch=1, taps=[16], merger="native",
               layout="window-inverse-once-v1", pillow="10.4.0", transformers="4.49.0", torch="2.4.1+cu121")
    ident = sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    obj = torch.load(ROOT / "cache/vision-448" / (ident + ".pt"), map_location="cpu", weights_only=True)
    assert obj["key"] == key and obj["id"] == ident
    data = obj["data"]
    assert tuple(data["hw"]) == (16, 16) and data["h16"].shape[:2] == (256, 4)
    x = data["h16"].float().flatten(0, 1)
    return data["z"], x / x.norm(dim=1, keepdim=True)


def verify_features(data, groups):
    from .score_audit import signature

    ids = torch.arange(256)
    far = ((ids[:, None] // 16 - ids // 16).abs() > 1) | ((ids[:, None] % 16 - ids % 16).abs() > 1)
    metric = Counter()
    for i, (_, r) in enumerate(data):
        z, x = cached(r["view_id"], r["image_sha256"])
        s, y = cached(r["support_view_ids"][0], r["support_sha256s"][0])
        match = (x @ y.T).view(256, 4, 256, 4).amax(-1)
        wide = (1 - match.amax(-1)).amax(-1)
        local = (1 - match.masked_fill(far[:, None], -torch.inf).amax(-1)).amax(-1)
        assert torch.isfinite(wide).all() and torch.isfinite(local).all()
        for route, score in zip(ROUTES, (wide, local), strict=True):
            item = groups[i, route]
            ref, idx, feature, _ = item["fixed"]
            assert signature(z[idx]) == feature
            assert signature(s[torch.tensor(ref["sources"])].float().mean(1).bfloat16()) == ref["feature_sha256"]
            cutoff_gap = float(score[sorted(set(range(256)) - set(idx))].max() - score[idx].min())
            assert cutoff_gap <= EPS
            metric["cutoff_inversions"] += int(cutoff_gap > 0)
            cpu = wide[idx]
            if "wide" in item:
                error = (cpu - torch.tensor(item["wide"])).abs().max().item()
                assert error <= EPS
                metric["max_abs_error"] = max(error, metric["max_abs_error"])
                metric["selected_verified"] += len(idx)
            else:
                item["wide"] = cpu.tolist()
            extras = item["extras"]
            assert extras["e1_map"] != extras["e1_level"]
            assert extras.get("e2_postmean", extras["e1_map"]) == extras["e1_map"]
            assert extras.get("e2_mean", extras["e1_level"]) == extras["e1_level"]
            assert len({extras[k] for k in ("e1_map", "e1_level", "e2_shift", "e2_within") if k in extras}) == 2 + sum(
                k in extras for k in ("e2_shift", "e2_within"))
            metric["layouts"] += 1
        if (i+1) % 96 == 0:
            print("verified images", i+1, dict(metric), flush=True)
    return dict(metric)


def peak(idx, vals, precise):
    order = sorted(range(len(idx)), key=vals.__getitem__, reverse=True)
    src = order[0]
    gap = vals[src] - vals[order[1]]
    cell = idx[src]
    return dict(cell=cell, slot=src, value=vals[src], gap=gap, quad=quadrant(cell),
                unique=gap > (0 if precise else 2 * EPS), avg=mean(vals))


def evaluate(answers, truth):
    vis, scores = answers["vis"]
    loc, logits = answers["loc"]
    assert set(scores) == {"Yes", "No"} and set(logits) == set(QUADS) | {NONE}
    four = {q: value for q, value in logits.items() if q != NONE}
    # dict order is the displayed letter order. Retain fractional credit for ties as a sensitivity check.
    winner = max(four, key=four.get)
    n_top = sum(v == four[winner] for v in four.values())
    result = dict(loc=loc, alarm=vis == "Yes", yes_no=scores["Yes"] - scores["No"], top=winner,
                  called=loc in QUADS, loc_ok=loc == truth, tied=n_top > 1, logits=logits,
                  invalid=vis == "invalid" or loc == "invalid", best_none=four[winner] - logits[NONE])
    if truth != NONE:
        v = four[truth]
        result.update(forced=winner == truth, credit=float(v == four[winner])/n_top,
                      rank=1 + sum(s > v for s in four.values()) + (sum(s == v for s in four.values()) - 1)/2,
                      true_other=v - max(s for q, s in four.items() if q != truth),
                      true_none=v - logits[NONE], joint=result["alarm"] and loc == truth)
    return result


def case(panel, row, route, item, arms):
    truth = row["questions"]["loc"]["semantic_answer"]
    vis = row["visibility"]
    assert (truth != NONE) == (vis == "visible") == (row["mask_pixels"] > 0)
    _, idx, _, _ = item["fixed"]
    p = peak(idx, item["wide"], "e2_shift" in arms)
    answers = {arm: evaluate(item[arm], truth) for arm in arms}
    for arm in ("e2_shift", "e2_within"):
        if arm in arms:
            cell = idx[destinations(idx, arm[3:])[p["slot"]]]
            p[arm] = dict(cell=cell, quad=quadrant(cell))
    return dict(panel=panel, route=route, group=row["group_id"], visibility=vis, truth=truth, peak=p,
                tiny=0 < row["mask_pixels"] * 400 < 1024**2, answers=answers)


def strata(c, a, b):
    yield c["visibility"]
    if c["truth"] == NONE:
        return
    if c["tiny"]:
        yield "tiny"
    if a["alarm"]:
        yield "alarm_before"
    if a["alarm"] and b["alarm"]:
        yield "alarm_both"
    if a["called"] and b["called"]:
        yield "quadrant_both"
    p = c["peak"]
    if not p["unique"]:
        yield "peak_ambiguous"
    elif p["quad"] == c["truth"]:
        yield "peak_right"
        if c["tiny"]:
            yield "tiny_peak_right"
        if "e2_shift" in p and p["e2_shift"]["quad"] != c["truth"]:
            yield "right_to_wrong"
    else:
        yield "peak_wrong"


def paired(before, after):
    """Counts for identical workpieces. Positive direction is the named event increasing."""
    pairs = list(zip(before, after, strict=True))
    return dict(before=sum(before), after=sum(after), gain=sum(not a and b for a, b in pairs),
                loss=sum(a and not b for a, b in pairs))


def loc_status(answer):
    if answer["loc_ok"]:
        return "hit"
    if answer["called"]:
        return "wrong"
    return "none" if answer["loc"] == NONE else "invalid"


def summarize(cases, before, after):
    buckets = defaultdict(list)
    for c in cases:
        a, b = c["answers"][before], c["answers"][after]
        for split in strata(c, a, b):
            buckets[c["panel"], c["route"], split].append((a, b, c))
    rows = []
    for (panel, route, split), items in sorted(buckets.items()):
        visible = split not in ("normal", "invisible")
        row = dict(panel=panel, route=route, before=before, after=after, split=split, n=len(items))
        events = ["alarm", "called", "loc_ok", "invalid", "tied"]
        scores = ["yes_no", "best_none"]
        if visible:
            events += ["forced", "joint"]
            scores += ["rank", "credit", "true_other", "true_none"]
            transitions = Counter((loc_status(a), loc_status(b)) for a, b, _ in items)
            row["none_to_hit_already_top"] = sum(
                a["loc"] == NONE and b["loc_ok"] and a["forced"] for a, b, _ in items)
            row["hit_to_none_still_top"] = sum(
                a["loc_ok"] and b["loc"] == NONE and b["forced"] for a, b, _ in items)
            row["top_changed"] = sum(a["top"] != b["top"] for a, b, _ in items)
            for f in ("hit", "wrong", "none", "invalid"):
                for t in ("hit", "wrong", "none", "invalid"):
                    row[f + "_to_" + t] = transitions[f, t]
        left, right, selected = zip(*items)
        for event in events:
            counts = paired([x[event] for x in left], [x[event] for x in right])
            row.update({event + "_" + k: v for k, v in counts.items()})
        for key in scores:
            row[key + "_before"] = mean(x[key] for x in left)
            row[key + "_after"] = mean(x[key] for x in right)
            row[key + "_delta"] = row[key + "_after"] - row[key + "_before"]
        for k in ("value", "avg", "gap"):
            row["peak_" + k] = mean(c["peak"][k] for c in selected)
        rows.append(row)
    return rows


def follow(cases):
    """Test whether the receiver of a once-correct peak becomes a specific new error."""
    groups = defaultdict(list)
    for c in cases:
        p, truth = c["peak"], c["truth"]
        if not p["unique"] or truth == NONE:
            continue
        a, b = c["answers"]["e1_map"], c["answers"]["e2_shift"]
        dest = p["e2_shift"]["quad"]
        if dest == p["quad"]:
            continue
        if p["quad"] == truth:
            splits = ["right_to_wrong"]
            if c["tiny"]:
                splits.append("tiny_right_to_wrong")
            if a["alarm"] and b["alarm"]:
                splits.append("alarm_both_right_to_wrong")
            if a["called"] and b["called"]:
                splits.append("quadrant_both_right_to_wrong")
        else:
            splits = ["wrong_to_right" if dest == truth else "wrong_to_wrong"]
        for split in splits:
            groups[c["panel"], c["route"], split].append((a, b, dest, truth))
    results = []
    for (panel, route, split), observations in sorted(groups.items()):
        row = dict(panel=panel, route=route, split=split, n=len(observations))
        for key in ("loc", "top"):
            counts = paired([a[key] == d for a, _, d, _ in observations], [b[key] == d for _, b, d, _ in observations])
            row.update({key + "_dest_" + k: v for k, v in counts.items()})
            row[key + "_truth_to_dest"] = sum(a[key] == t and b[key] == d and d != t for a, b, d, t in observations)
            row[key + "_dest_to_truth"] = sum(a[key] == d and b[key] == t and d != t for a, b, d, t in observations)
            row[key + "_truth_to_other_wrong"] = sum(
                a[key] == t and b[key] in QUADS and b[key] not in (d, t) for a, b, d, t in observations)
        for name, j in (("before", 0), ("after", 1)):
            margins, other = [], []
            for obs in observations:
                logits, d, t = obs[j]["logits"], obs[2], obs[3]
                if d != t:
                    margins.append(logits[d] - logits[t])
                    other.append(logits[d] - mean(logits[q] for q in QUADS if q not in (d, t)))
            if margins:
                row["dest_minus_truth_" + name] = mean(margins)
                row["dest_minus_other_wrong_" + name] = mean(other)
        results.append(row)
    return results


def write_csv(path, rows):
    with path.open("x", newline="") as fh:
        columns = dict.fromkeys(k for r in rows for k in r)
        writer = csv.DictWriter(fh, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("source env.sh and run without -O")
    from .score_audit import digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, tok, sequences = inputs()
    groups = defaultdict(dict)
    receipt = dict(read_run(d, data, tok, sequences, groups) for d in args.runs)
    assert len(receipt) == len(args.runs) and set(receipt) in (set(ARMS[:2]), set(ARMS))
    arms = [a for a in ARMS if a in receipt]
    assert len({info["base"] for info in receipt.values()}) == 1
    assert len({receipt[a]["weights"] for a in arms if a != "e1_level"}) == 1
    assert receipt["e1_map"]["weights"] != receipt["e1_level"]["weights"]
    metrics = verify_features(data, groups)
    cases = [case(panel, r, route, groups[i, route], arms) for i, (panel, r) in enumerate(data) for route in ROUTES]
    paired_rows = [row for arm in arms[1:] for row in summarize(cases, arm, "e1_map")]
    if "e2_mean" in arms:
        paired_rows.extend(summarize(cases, "e2_mean", "e2_postmean"))
        paired_rows.extend(summarize(cases, "e1_level", "e2_mean"))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "paired.csv", paired_rows)
    if "e2_shift" in arms:
        write_csv(out / "follow.csv", follow(cases))
    with (out / "cases.jsonl").open("x") as stream:
        for c in cases:
            print(json.dumps(c, allow_nan=False), file=stream)
    summary = dict(arms=receipt, manifests=DEV, peak_source="selected_wide" if "e2_shift" in arms else "cpu",
                   checks=metrics, sources={p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("score_audit.py"))},
                   outputs={p.name: digest(p) for p in sorted(out.iterdir())})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for r in paired_rows:
        if r["split"] == "visible":
            print(r["panel"], r["route"], r["before"], "->", r["after"],
                  "actual +{} -{} | forced +{} -{} | rank {:+.3f}".format(
                      r["loc_ok_gain"], r["loc_ok_loss"], r["forced_gain"], r["forced_loss"], r["rank_delta"]))


if __name__ == "__main__":
    main()
