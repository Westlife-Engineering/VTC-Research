"""Build two offline, unlabeled Real-IAD review forms and reconcile independent returns."""
from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image

from diagnostics.questions import order_key

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "manual_form.html"
DESIGN = "23aef23296a2e2b0ec73b70846a14428c8dfc94c66ac2acdbcd7ab59b6cce256"
DRAFTS = "9b2f0c62783de53a83112ddf71607072bc71f66b9432951573784181f8f69e76"
SCHEMA = "realiad-two-reader-pilot-v1"
REASONS = ("ambiguous", "not_visible", "options", "unclear")
AXES = {"horizontal": ["To the left", "To the right"], "vertical": ["Above", "Below"]}
SLOT = ("A", "B")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def unique_items(items):
    out = dict(items)
    check(len(out) == len(items), "duplicate key")
    return out


def locked(path, pin):
    raw = path.read_bytes()
    check(sha(raw) == pin and not path.is_symlink(), "unverified file")
    return raw


def lines(path, pin):
    return [json.loads(line, object_pairs_hook=unique_items) for line in locked(path, pin).splitlines()]


def question(identity, task, text, choices):
    check(text.isascii() and 8 < len(text) < 250 and text.endswith("?") and text.isprintable(),
          "invalid question")
    check(type(choices) is list and 2 <= len(choices) <= 5 and
          all(isinstance(x, str) and x.strip() == x and 0 < len(x) < 100 and x.isascii() and x.isprintable()
              for x in choices) and len(set(x.lower() for x in choices)) == len(choices), "invalid options")
    ordered = sorted(choices, key=lambda x: order_key(42, "manual-menu", identity, task, x))
    return dict(task=task, stem=text, options=ordered)


def candidate(d):
    check(set(d) == {"annotation_id", "structure", "axis", "reference"}
          and set(d["structure"]) == {"stem", "options"} and d["axis"] in AXES, "unexpected candidate fields")
    key = d["annotation_id"]
    ref = d["reference"]
    check(ref.startswith("the ") and len(ref) < 100 and "defect" not in ref.lower(), "invalid anchor")
    # Do not suggest the answer to the other question via a shape or a presumed count.
    if ref == "the rounded end of the bristle base":
        ref = "the end of the bristle base opposite the handle"
    if ref == "the upper woven band":
        ref = "the woven band (if several are visible, use the one nearest the top edge of the image)"
    axis = d["axis"]
    text = f"Along the {axis} axis, where is the center of the visible defect relative to the center of {ref}?"
    structure = question(key, "structure", d["structure"]["stem"], d["structure"]["options"])
    relation = question(key, "relation", text, AXES[axis] + ["No visible defect"])
    return [structure, relation]


def prepare(root, drafts):
    lock = json.loads(locked(root / "summary.json", DESIGN))
    check((lock["manual_items"], lock["manual_categories"], lock["manual_status"]) ==
          (32, 16, "pending-blind-annotation") and lock["joint_metric_status"] == "missing-structure-ground-truth"
          and not any(lock["overlap_groups"][k] for k in ("manual_s0", "manual_design")), "unexpected pilot")
    requests, private = [lines(root / f, lock["files"][f]) for f in ("manual_requests.jsonl", "manual_pending.jsonl")]
    proposed = lines(drafts, DRAFTS)
    check(len(requests) == 32 and len({x["annotation_id"] for x in requests}) == len(requests)
          and len({r["group_id"] for r in private}) == len(private)
          and len({r["rgb_sha256"] for r in private}) == len(private), "duplicate image or physical group")
    result, groups = [], defaultdict(list)
    for public, src, d in zip(requests, private, proposed, strict=True):
        ident, rel = public["annotation_id"], public["native_image"]
        check(set(public) == {"annotation_id", "native_image"} and ident == src["annotation_id"] == d["annotation_id"]
              and re.fullmatch("m-[a-f0-9]{64}", ident) and rel == src["native_image"]
              and re.fullmatch("native/[a-f0-9]{64}\\.jpg", rel), "misaligned or unsafe identity")
        check((src["review_status"], src["reviewers_required"], src["role"]) == ("pending", 2, "design")
              and not src["overlaps_automatic_design"] and not src["overlaps_s0_design"], "wrong pilot split")
        path = root / rel
        check(path.resolve() == path and path.is_relative_to(root), "file outside design")
        raw = locked(path, src["source_sha256"])
        with Image.open(BytesIO(raw)) as img:
            check(img.format == "JPEG" and img.mode == "RGB" and img.size == (1024, 1024)
                  and set(img.info) <= {"jfif", "jfif_density", "jfif_unit", "jfif_version"}
                  and sha(b"1024x1024\n" + img.tobytes()) == src["rgb_sha256"], "changed image or extra metadata")
        items = candidate(d)
        fields = [(q["stem"], sorted(q["options"])) for q in items]
        groups[src["category"]].append((src["camera"], src["visibility"], fields))
        result.append({"id": ident, "tasks": items, "jpeg": b64encode(raw).decode("ascii")})
    check(len(groups) == 16 and all(len(g) == 2 and g[0][0] == g[1][0] and g[0][2] == g[1][2]
          and {v[1] for v in g} == {"normal", "visible"} for g in groups.values()),
          "paired items must use identical questions, anchor and possible answers")
    return result


def manifest(records):
    return [{"id": r["id"], "tasks": r["tasks"], "payload_sha256": sha(r["jpeg"].encode())} for r in records]


def build(root, drafts, out):
    check(not out.exists() and not out.is_relative_to(HERE.parents[4]) and not out.is_relative_to(root),
          "use a new private directory outside the checkout and frozen cohort")
    records = prepare(root, drafts)
    title = manifest(records)
    batch = sha(pack(title))
    template = TEMPLATE.read_text(encoding="utf-8")
    check(template.count("__IVT_PAYLOAD__") == 1, "missing static template marker")
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"private"
        stage.mkdir(mode=0o700)
        files = {}
        for slot in SLOT:
            seq = sorted(records, key=lambda r: order_key(42, "reader", slot, r["id"]))
            data = pack(dict(schema=SCHEMA, batch=batch, slot=slot, records=seq)).decode().replace("<", "\\u003c")
            html = template.replace("__IVT_PAYLOAD__", data).encode()
            name = f"reader-{slot}.html"
            (stage/name).write_bytes(html)
            files[name] = dict(sha256=sha(html), bytes=len(html))
        evidence = dict(schema=SCHEMA, proposal_only=True, design=DESIGN, drafts=DRAFTS, batch=batch,
                        seed=42, forms=files, images=len(records), pairs=16, items=2*len(records),
                        independent_human_returns=0, status="pending-blind-annotation",
                        generator=sha(Path(__file__).read_bytes()), template=sha(TEMPLATE.read_bytes()),
                        source_order=sha(pack([r["id"] for r in title])))
        (stage/"evidence.json").write_bytes(pack(evidence) + b"\n")
        stage.rename(out)
    return sha((out / "evidence.json").read_bytes())


def validate_answer(record, task):
    check(set(record) == {"letter", "reason", "boxes"}, "incomplete answer")
    letter, reason, boxes = record["letter"], record["reason"], record["boxes"]
    if reason is not None:
        check(reason in REASONS and letter is None and boxes == [], "invalid exclusion")
        return None
    check(type(letter) is str and len(letter) == 1 and letter in "ABCDE"[:len(task["options"])],
          "invalid choice")
    value = task["options"][ord(letter)-65]
    expected = {"structure"} if task["task"] == "structure" else {"reference"}
    if task["task"] == "relation" and value != "No visible defect":
        expected.add("defect")
    check(type(boxes) is list and len(boxes) <= 32 and {b["kind"] for b in boxes} == expected,
          "incorrect or missing evidence roles")
    for box in boxes:
        check(set(box) == {"kind", "xyxy"} and type(box["xyxy"]) is list and len(box["xyxy"]) == 4
              and all(type(v) is int for v in box["xyxy"]), "invalid evidence box")
        x, y, x2, y2 = box["xyxy"]
        check(0 <= x < x2 <= 1024 and 0 <= y < y2 <= 1024, "box outside native image")
    if task["task"] == "relation":
        check(sum(b["kind"] == "reference" for b in boxes) == 1, "a unique reference is required")
    return value


def compare(records, returns):
    table = {r["id"]: r["tasks"] for r in records}
    check(len(records) == len(table) and len(returns) == len(SLOT), "duplicate item or missing reader")
    batch = sha(pack(manifest(records)))
    for slot, obj in zip(SLOT, returns, strict=True):
        check(set(obj) == {"schema", "slot", "reader", "batch", "independent", "answers"}
              and obj["schema"] == SCHEMA and obj["slot"] == slot and obj["batch"] == batch
              and obj["independent"] is True and re.fullmatch("[a-zA-Z0-9_-]{2,32}", obj["reader"])
              and obj["answers"].keys() == table.keys(), "wrong form, attestation, task list or reader")
    check(len({o["reader"].casefold() for o in returns}) == len(SLOT), "readers must be distinct")
    flags, totals = [], defaultdict(Counter)
    for identity, tasks in table.items():
        pair = [o["answers"][identity] for o in returns]
        check(all(set(row) == {t["task"] for t in tasks} for row in pair), "wrong task coverage")
        for task in tasks:
            name = task["task"]
            readings = [validate_answer(row[name], task) for row in pair]
            state = ("excluded-by-reviewer" if None in readings else "answer-disagreement"
                     if len(set(readings)) != 1 else "pending-region-review")
            totals[name][state] += 1
            flags.append(dict(id=identity, task=name, status=state,
                              exclusions={slot: a[name]["reason"] for slot, a in zip(SLOT, pair)
                                          if a[name]["reason"] is not None}))
    return flags, dict(totals)


def reconcile(root, drafts, evidence, pin, paths, out):
    check(not out.exists() and not out.is_relative_to(HERE.parents[4]) and not out.is_relative_to(root),
          "new private directory required")
    info = json.loads(locked(evidence, pin), object_pairs_hook=unique_items)
    records = prepare(root, drafts)
    check(info["schema"] == SCHEMA and info["design"] == DESIGN and info["drafts"] == DRAFTS
          and info["batch"] == sha(pack(manifest(records))) and info["template"] == sha(TEMPLATE.read_bytes())
          and info["generator"] == sha(Path(__file__).read_bytes()) and info["proposal_only"] is True,
          "wrong kit evidence")
    for slot in SLOT:
        name = f"reader-{slot}.html"
        locked(evidence.parent / name, info["forms"][name]["sha256"])
    raw = [f.read_bytes() for f in paths]
    flags, totals = compare(records, [json.loads(b, object_pairs_hook=unique_items) for b in raw])
    review = dict(status="not-ground-truth", batch=info["batch"], form_evidence=pin, counts=totals,
                  responses=[sha(b) for b in raw], code=sha(Path(__file__).read_bytes()), flags=flags)
    out.mkdir(mode=0o700)
    (out/"flags.json").write_bytes(pack(review) + b"\n")
    return sha((out/"flags.json").read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--drafts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_subparsers(dest="action", required=True)
    mode.add_parser("build")
    result = mode.add_parser("reconcile")
    result.add_argument("--evidence", type=Path, required=True)
    result.add_argument("--sha256", required=True)
    result.add_argument("--returns", nargs=2, type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    root, out = args.design.resolve(strict=True), args.output.resolve()
    check(not args.output.is_symlink(), "use a new private directory")
    if args.action == "build":
        print(build(root, args.drafts, out))
    else:
        print(reconcile(root, args.drafts, args.evidence, args.sha256, args.returns, out))


if __name__ == "__main__":
    main()
