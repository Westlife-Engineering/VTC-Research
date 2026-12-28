"""Strict four-question E001 order audit. One panel and one microbatch size per report."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

from .control_score import digest, load_panels, read, run_predictions, stable
from .score import JOINT, bootstrap, interval, slices
from .score_io import FIELDS, NONE, check

SHIFTS = dict(vis=1, type=4, loc=2, binding=2)
TOKENIZER = Path.home() / "vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct/tokenizer.json"


def validate_menus(rows, reverse):
    rev = {r["view_id"]: r for r in reverse}
    check(len(rev) == len(reverse) == len(rows), "order coverage")
    for row in rows:
        other = rev[row["view_id"]]
        check(all(row[k] == other[k] for k in ("group_id", "object_id", "image_sha256", "visibility",
              "camera", "category", "mask_pixels", "support_view_ids", "support_sha256s")), "view drift")
        for field, shift in SHIFTS.items():
            a, b = (r["questions"][field] for r in (row, other))
            ids = [a["option_ids"][l] for l in a["letters"]]
            left, right = (q["prompt"].splitlines() for q in (a, b))
            check(b["order_shift"] == shift and a["question_id"] == b["parent_question_id"]
                  == b["prompt_question_id"] and a["semantic_answer"] == b["semantic_answer"]
                  and ids[shift:]+ids[:shift] == [b["option_ids"][l] for l in b["letters"]]
                  and len(left) == len(right) == len(ids)+2 and left[0] == right[0] and left[-1] == right[-1],
                  f"menu mismatch {field} {row['view_id']}")
    return rev


@lru_cache(maxsize=8192)
def tokens(tok, prompt, shot):
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    refs = ("Normal reference:\n"+image if shot == 1 else
            "Normal reference 1:\n"+image+"\nNormal reference 2:\n"+image)
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            + refs + "\nInspection image:\n" + image + "\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(text, add_special_tokens=False).ids
    offsets = [i for i, t in enumerate(ids) if t == 151655]
    check(len(offsets) == shot+1, "image placeholders")
    return offsets + [len(ids)]


def positions(offsets, slots, width):
    """Each original square visual grid advances text by width, independent of compression."""
    start, parts = 0, []
    for j, offset in enumerate(offsets):
        parts.append(np.tile(np.arange(start, offset) + j*(width-1), (3, 1)))
        if j < len(slots):
            idx = np.asarray(slots[j]["idx"])
            check(idx.tolist() == sorted(set(idx.tolist())) and idx.min() >= 0 and idx.max() < width**2,
                  "invalid raster positions")
            parts.append(np.stack([idx*0, idx//width, idx%width]) + offset + j*(width-1))
        start = offset+1
    p = np.concatenate(parts, axis=1).astype("<i8")
    return sha256(p.tobytes()).hexdigest(), p.shape[1]


def collect(d, panels, shot, tok, locks, dest, files):
    c = read(d/"config.json")
    check(c["fields"] == list(FIELDS), "expected four questions in frozen order")
    batch = c.get("micro_eval", 4)
    check(batch in (1, 4), "expected B1 or B4")
    stable(locks["shared"], "micro_eval", batch, "mixed B1 and B4")
    names = [Path(f).stem for f in c["manifests"]]
    arms = [c["adapter"]+"/"+route for route in c["routes"]]
    # Reuse strict checks on evidence, every field, source, checkpoint, slots and repeat features.
    run = run_predictions(d, panels, shot, set(arms), locks, defaultdict(lambda: defaultdict(dict)), files)
    run["request_panels"] = names
    for key in ("model_revision", "dataset_revision", "precision", "attention", "side", "template_sha256"):
        stable(locks["shared"], key, run["protocol"][key], key)
    for arm in arms:
        stable(locks["shared"], "budget", locks["budget"][arm], "mixed budgets")
    raw = [row for name in names for row in panels[name]]
    rows = raw[c["start"]:c["stop"]:c["stride"]]
    with gzip.open(d/"layouts.jsonl.gz") as layout, (d/"pred.jsonl").open() as stream:
        for row in rows:
            for arm in arms:
                trace = json.loads(next(layout))
                for slot in trace["slots"]:
                    check(len(bytes.fromhex(slot["feature_sha256"])) == 32
                          and slot["idx"] == [src[0] for src in slot["sources"]], "feature or source index")
                query = trace["slots"][-1]
                if c.get("feature"):
                    check(query["meta"]["evidence"] == c["feature"]
                          and query["meta"]["control"] == c.get("control", "aligned")
                          and len(bytes.fromhex(query["extra_sha256"])) == 32, "auxiliary features")
                else:
                    check("extra_sha256" not in query, "unexpected auxiliary features")
                signature = [query[k] for k in ("idx", "sources", "feature_sha256")]
                stable(locks["route"], (trace["route"], row["view_id"]), signature, "same-route inputs")
                for slot, vid in zip(trace["slots"][:-1], row["support_view_ids"]):
                    stable(locks["reference"], vid, slot, "cross-arm reference")
                for f, observed in zip(FIELDS, trace["positions"], strict=True):
                    p = json.loads(next(stream))
                    q = row["questions"][f]
                    qid = q["question_id"]
                    check(p["question_id"] == qid and p["layout_id"] == trace["id"]
                          and p["adapter"]+"/"+p["route"] == arm and qid not in dest[arm], "request order")
                    check(tok.decode([p["first_id"]], skip_special_tokens=False) == p["pred"], "first token")
                    expected = positions(tokens(tok, q["prompt"], shot), trace["slots"], c["side"]//28)
                    check(expected == (observed, p["length"]), "position signature or input length")
                    stable(locks["positions"], (arm, row["view_id"], f), expected, "position across orders")
                    dest[arm][qid] = p
        check(not stream.read() and not layout.read(), "unexpected tail")
    return run


def top(scores):
    # Semantic tie-break avoids favoring a particular option position on averaged logits.
    return min(scores, key=lambda x: (-scores[x], x))


def field_scores(field, q, a, b):
    target = q["semantic_answer"]
    negative = "No" if field == "vis" else NONE
    x, y = [dict(zip(p["option_order"], p["logits"], strict=True)) for p in (a, b)]
    check(x.keys() == y.keys(), "different semantic menus")
    mean = {k: (x[k]+y[k])/2 for k in x}
    u, v = [(p["option_order"][q["letters"].index(p["pred"])] if p["pred"] in q["letters"]
             else None) for p in (a, b)]
    z = top(mean)
    stats = dict(original_ok=u == target, reverse_ok=v == target, both_ok=u == v == target,
                 rescued=u != target == v, lost=u == target != v,
                 semantic_flip=None not in (u, v) and u != v, any_invalid=None in (u, v),
                 original_alarm=u not in (None, negative), reverse_alarm=v not in (None, negative),
                 mean_alarm=z != negative, mean_ok=z == target, mean_tie=list(mean.values()).count(mean[z]) > 1)
    if field != "vis" and target != negative:
        # Per-order choices follow lt.score's letter-order tie rule.
        choices = [{k: val for k, val in scores.items() if k != negative} for scores in (x, y, mean)]
        left, right = [max(vals, key=vals.get) for vals in choices[:2]]
        chosen = top(choices[2])
        stats.update(specific_original=left == target, specific_reverse=right == target,
                     specific_both=left == right == target, specific_mean=chosen == target,
                     specific_flip=left != right,
                     specific_mean_tie=list(choices[2].values()).count(choices[2][chosen]) > 1)
    return stats


def view_scores(row, other, records):
    scores = {}
    for f in FIELDS:
        a, b = row["questions"][f], other["questions"][f]
        scores[f] = field_scores(f, a, records[a["question_id"]], records[b["question_id"]])
    for name, fields in JOINT.items():
        joint = {key: all(scores[f][key] for f in fields)
                 for key in ("original_ok", "reverse_ok", "both_ok", "mean_ok")}
        joint.update(rescued=not joint["original_ok"] and joint["reverse_ok"],
                     lost=joint["original_ok"] and not joint["reverse_ok"])
        if row["visibility"] == "visible":
            for mode in ("original", "reverse", "both", "mean"):
                key = "specific_"+mode
                joint[key] = all(scores[f][mode+"_ok" if f == "vis" else key] for f in fields)
        scores[name] = joint
    return scores


def tables(rows, reverse, arms, base, draws, seed):
    rev = validate_menus(rows, reverse)
    names = list(arms)
    required = {q["question_id"] for r in rows+reverse for q in r["questions"].values()}
    check(names and all(required <= records.keys() for records in arms.values()), "missing arm questions")
    check(base is None or base in names, f"missing baseline {base}")
    result = dict(arm=[], paired=[])
    all_scores = [[view_scores(r, rev[r["view_id"]], records) for records in arms.values()] for r in rows]
    # Stack metrics for each eligible subset to reuse the same resampling indices.
    for subset in ("all", "visible", "tiny", "normal", "invisible"):
        indices = [i for i, r in enumerate(rows) if subset in slices(r)]
        if not indices:
            continue
        groups = [rows[i]["group_id"] for i in indices]
        fields = [(f, k) for f, stats in all_scores[indices[0]][0].items() for k in stats
                  if not k.startswith("specific_") or subset in ("tiny", "visible")]
        data = np.asarray([[[s[f][k] for s in all_scores[i]] for f, k in fields] for i in indices], dtype=float)
        reps = bootstrap(data.reshape(len(indices), -1), groups, draws, seed)
        if reps is not None:
            reps = reps.reshape(draws, len(fields), len(names))
        for col, (field, metric) in enumerate(fields):
            meta = dict(subset=subset, field=field, metric=metric, n=len(indices), groups=len(set(groups)))
            for j, arm in enumerate(names):
                x = data[:, col, j]
                ci = interval(None if reps is None else reps[:, col, j])
                result["arm"].append(dict(arm=arm, **meta, count=int(x.sum()), value=x.mean(), **ci))
                if base and arm != base:
                    i = names.index(base)
                    delta = x-data[:, col, i]
                    up, down = int((delta > 0).sum()), int((delta < 0).sum())
                    ci = interval(None if reps is None else reps[:, col, j]-reps[:, col, i])
                    quality = metric.endswith("_ok") or metric in (
                        "specific_original", "specific_reverse", "specific_both", "specific_mean")
                    result["paired"].append(dict(base_arm=base, arm=arm, **meta, delta=delta.mean(),
                                                 up=up, down=down, rescued=up if quality else None,
                                                 lost=down if quality else None, **ci))
    return result


def main(argv=None):
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", choices=("dev1", "dev2", "dev3a"), required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shot", type=int, choices=(1, 2), default=1)
    parser.add_argument("--base")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args(argv)
    check(args.bootstrap >= 0 and args.seed >= 0, "invalid bootstrap")
    root = Path(os.environ["LT_ROOT"])
    names = {Path(f).stem for d in args.runs for f in read(d/"config.json")["manifests"]}
    check({args.dev, args.dev+"_rev"} <= names <= {"dev1", "dev1_rev", "dev2", "dev2_rev", "dev3a", "dev3a_rev"}, "panel coverage")
    files, locks, arms = [], defaultdict(dict), defaultdict(dict)
    panels = load_panels(root/"manifests", names, args.shot, files)
    token_hash = digest(TOKENIZER)
    check(token_hash == read(root/"provenance/model.json")["files"][str(TOKENIZER)][0], "tokenizer drift")
    tok = Tokenizer.from_file(str(TOKENIZER))
    runs = [collect(d, panels, args.shot, tok, locks, arms, files) for d in args.runs]
    for name in ("dev1", "dev2", "dev3a"):
        if name in panels and name+"_rev" in panels and name != args.dev:
            validate_menus(panels[name], panels[name+"_rev"])
    rows = panels[args.dev]
    batch = locks["shared"]["micro_eval"]
    result = tables(rows, panels[args.dev+"_rev"], arms, args.base, args.bootstrap, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, table in result.items():
        if table:
            path = args.out/(name+".csv")
            with path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["micro_eval", *table[0]], lineterminator="\n")
                writer.writeheader()
                writer.writerows(dict(micro_eval=batch, **r) for r in table)
            outputs[path.name] = digest(path)
    metadata = [dict(arm=name, adapter=name.split("/")[0], route=name.split("/")[1],
                     greedy_conflicts=0, lengths=locks["budget"][name], weights=locks["model"][name]["weights"])
                for name in arms]
    scorer = {f: digest(Path(__file__).with_name(f)) for f in
              ("score.py", "score_compare.py", "control_score.py", "score_io.py", "field_order.py")}
    summary = dict(panel=dict(name=args.dev, groups=len(rows), shot=args.shot), micro_eval=batch,
                   arms=metadata, runs=runs, files=files, outputs=outputs, scorer=scorer, tokenizer=token_hash,
                   base=args.base, bootstrap=args.bootstrap, seed=args.seed, python=sys.version, numpy=np.__version__,
                   command=[sys.executable, "-m", "lt.field_order", *(sys.argv[1:] if argv is None else argv)])
    with (args.out/"summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(panel=summary["panel"], arms=list(arms), micro_eval=batch)))


if __name__ == "__main__":
    main()
