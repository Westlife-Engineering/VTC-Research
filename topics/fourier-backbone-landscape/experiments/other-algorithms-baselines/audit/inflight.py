"""Check units that are still running against accepted traces of the same items.

Inputs must be item-for-item identical to an accepted reference, and every row must carry the
visual length its arm is supposed to feed the language model. The reference is the accepted
Vanilla unit of the same dataset: this round's when it exists, otherwise last round's, which ran
on cards no other user was computing on. Vanilla units themselves are always compared to last round.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from common import DEFAULT_OUTPUT, OLD, OLD_REFCOCO, OLD_UNITS, lines

FIELDS = ("source_rgb", "size", "pixels", "prompt", "mask")
ROOTS = {"gqa": "full-gqa", "scienceqa_img": "full-scienceqa", "ocrbench": "full-ocrbench",
         "docvqa_val": "full-docvqa"}
REC = "refcoco_val_offline_rec"


def pick(row, *names):
    return next((row[name] for name in names if name in row), None)


def budget(row):
    value = pick(row, "max_new_tokens", "options")
    return value["max_new_tokens"] if isinstance(value, dict) else value


def by_doc(path):
    rows, torn = {}, False
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            torn = True
            continue
        rows.setdefault(int(row["doc_id"]), row)
    return rows, torn


def running(root, seconds):
    """Attempts whose trace was written moments ago and that have not ended."""
    now, found = time.time(), []
    for started in root.glob("*/*/*/started.json"):
        attempt = started.parent
        if (attempt / "failed.json").exists():
            continue
        trace = attempt / "trace.jsonl"
        if trace.exists() and now - trace.stat().st_mtime < seconds:
            found.append((json.loads(started.read_text()), trace))
    return found


def reference(meta):
    """(label, trace path, projected tokens of the reference arm)."""
    if meta["chunk"]:
        parent = OLD_REFCOCO / "vanilla" / meta["chunk"]
        return "old vanilla", parent / (parent / "completed").read_text().strip() / "trace.jsonl", 576
    task = meta["unit"].split("quality-")[1]
    if meta["arm"] == "vanilla":
        done = json.loads((OLD / OLD_UNITS[task].format(arm="vanilla") / "done.json").read_text())
        return "old vanilla", Path(done["path"]) / "trace.jsonl", 576
    current = DEFAULT_OUTPUT / ROOTS[task] / "vanilla" / f"quality-{task}" / "done.json"
    if current.is_file():
        return "new vanilla", Path(json.loads(current.read_text())["path"]) / "trace.jsonl", 576
    done = json.loads((OLD / OLD_UNITS[task].format(arm="vanilla") / "done.json").read_text())
    return "old vanilla", Path(done["path"]) / "trace.jsonl", 576


def compare(meta, rows, ref_rows, ref_projected):
    arm, problems, deltas = meta["arm"], Counter(), Counter()
    # Tokens the language model sees, and tokens the projector emits: CDPruner projects all 576
    # and selects with the prompt text on the way into the language model.
    fed = 576 if arm == "vanilla" else 144
    projected = 576 if arm in ("vanilla", "cdpruner") else fed
    tower = 144 if arm == "visionzip" else 576
    missing = 0
    for doc_id, row in rows.items():
        ref = ref_rows.get(doc_id)
        if ref is None:
            missing += 1
            continue
        for field in FIELDS:
            if row.get(field) != ref.get(field):
                problems[field] += 1
        if budget(row) != budget(ref):
            problems["max_new_tokens"] += 1
        ref_projected_row = pick(ref, "projected_tokens", "projected")
        deltas[pick(ref, "prefill") - row["prefill"]] += 1
        if row["prefill"] + ref_projected_row - fed != ref["prefill"]:
            problems["prefill"] += 1
        if (row.get("clip_sequence"), row.get("tower_tokens"), row.get("projected_tokens")) != (
                577, tower, projected):
            problems["visual_lengths"] += 1
        if (row.get("selector_text") is not None) != (arm == "cdpruner"):
            problems["selector_text"] += 1
    return dict(fed=fed, projected=projected, compared=len(rows) - missing, not_in_reference=missing,
                mismatches=dict(problems), prefill_minus_reference=dict(deltas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="*", type=Path,
                        default=[DEFAULT_OUTPUT / name for name in ("full-ocrbench", "full-docvqa", "full-refcoco")])
    parser.add_argument("--seconds", type=float, default=240)
    parser.add_argument("--strict", action="store_true")
    opts = parser.parse_args()
    bad, checked = [], 0
    for root in opts.roots:
        refs = {}
        for meta, trace in sorted(running(root, opts.seconds), key=lambda item: item[0]["unit"]):
            key = meta["chunk"] or meta["unit"]
            if key not in refs:
                label, path, ref_projected = reference(meta)
                refs[key] = (label, path, ref_projected, by_doc(path)[0])
            label, path, ref_projected, ref_rows = refs[key]
            rows, torn = by_doc(trace)
            if not rows:
                print(f"WAIT {meta['unit']} cards={meta['cards']} still loading")
                continue
            report = compare(meta, rows, ref_rows, ref_projected)
            checked += 1
            ok = report["compared"] and not report["mismatches"] and not report["not_in_reference"]
            bad += [] if ok else [f"{meta['unit']}"]
            print(f"{'OK  ' if ok else 'BAD '} {meta['unit']} cards={meta['cards']} rows={len(rows)} "
                  f"torn_last_line={torn} reference={label}:{path.parent.name} compared={report['compared']} "
                  f"not_in_reference={report['not_in_reference']} fed={report['fed']} "
                  f"projected={report['projected']} "
                  f"mismatches={report['mismatches']} prefill_minus_reference={report['prefill_minus_reference']}")
    if not checked:
        print("no running unit found")
    if opts.strict and bad:
        raise SystemExit("FAILED: " + ", ".join(bad))


if __name__ == "__main__":
    main()
