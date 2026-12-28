"""Independent validation for E001 Real-IAD question and prediction JSONL."""
import hashlib
import json
import math
import re
import string
from pathlib import Path


FIELDS = ("vis", "type", "loc", "binding")
NONE = "no-visible-defect"
CODES = {"AK": "Pit", "BX": "Deformation", "CH": "Abrasion", "HS": "Scratch",
         "PS": "Damage", "QS": "Missing parts", "YW": "Foreign objects", "ZW": "Contamination"}
QUADS = {"upper-left": "Upper left", "upper-right": "Upper right",
         "lower-left": "Lower left", "lower-right": "Lower right"}
NEG = {NONE: "No visible defect"}
STEMS_V1 = {
    "train": dict(vis="Is any defect visible in the inspection image?",
                  type="What type of defect, if any, is visible in the inspection image?",
                  loc="Which quadrant contains most of the visible defect, if any?",
                  binding="Which description matches the visible defect and its main quadrant, if any?"),
    "design": dict(vis="Can you see a defect in this view of the inspected item?",
                   type="Choose the defect category shown in this view, or indicate none is visible.",
                   loc="Where in this view is the largest part of the defect, if one is visible?",
                   binding="Select the correct defect type and main image quadrant for this view, or indicate none is visible."),
}
NAMES = {"vis": {"Yes": "Yes", "No": "No"}, "type": {**CODES, **NEG}, "loc": {**QUADS, **NEG},
         "binding": {**{t + "@" + l: name + " in the " + loc.lower()
                        for t, name in CODES.items() for l, loc in QUADS.items()}, **NEG}}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique_keys(items):
    obj = dict(items)
    check(len(obj) == len(items), "duplicate JSON key")
    return obj


def read_jsonl(path, files):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        check(stream.peek(1), f"empty file {path}")
        for line, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                row = json.loads(raw, object_pairs_hook=unique_keys)
                check(isinstance(row, dict), "expected JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            yield row
    files.append(dict(path=str(Path(path).resolve()), sha256=digest.hexdigest(), rows=line))


def identifier(value):
    return isinstance(value, str) and value and value.strip() == value


def validate_question(row, field, q):
    qid = q["question_id"]
    letters, ids, names = q["letters"], q["option_ids"], q["options"]
    check(identifier(qid) and isinstance(ids, dict) and isinstance(names, dict), f"bad question {qid}")
    check(letters == list(string.ascii_uppercase[:len(ids)]) and set(letters) == ids.keys()
          == names.keys(), f"letter map {qid}")
    values = set(ids.values())
    if field == "binding":
        pairs = values - {NONE}
        check(len(ids) == len(values) == 5 and NONE in values and values <= NAMES[field].keys(),
              f"binding options {qid}")
        types, locs = map(set, zip(*(s.split("@") for s in pairs)))
        check(len(types) == len(locs) == 2, f"binding grid {qid}")
    else:
        check(len(values) == len(ids) and values == NAMES[field].keys(), f"option set {qid}")
    menu = []
    for letter in letters:
        check(names[letter] == NAMES[field][ids[letter]], f"semantic option {qid}")
        menu.append(f"{letter}. {names[letter]}")
    lines = q["prompt"].splitlines()
    check([line for line in lines if re.match(r"^[A-Z]\. ", line)] == menu, f"prompt options {qid}")
    target = q["target"]
    check(type(target) is int and 0 <= target < len(letters) and letters[target] == q["answer"]
          and ids[letters[target]] == q["semantic_answer"], f"target {qid}")
    visible = row["visibility"] == "visible"
    negative = "No" if field == "vis" else NONE
    check((q["semantic_answer"] != negative) == visible, f"visibility label {qid}")
    if field == "binding" and visible:
        truth = "@".join(row["questions"][f]["semantic_answer"] for f in ("type", "loc"))
        check(q["semantic_answer"] == truth, f"binding truth {qid}")


def load_manifest(path, fields, files, shot=1):
    """Retain the frozen order and the exact question-to-view map, even for shuffled predictions."""
    rows, questions = [], {}
    support_by_camera, objects, support_views, product_supports = {}, {}, {}, {}
    query_ids, query_groups, query_images = set(), set(), set()
    support_groups, support_images = set(), set()
    used_views, used_groups, templates = set(), set(), {}
    qids, configs = set(), set()
    for row in read_jsonl(path, files):
        vid, gid, obj = (row[k] for k in ("view_id", "group_id", "object_id"))
        camera = row["category"], row["camera"]
        check(all(map(identifier, [vid, gid, obj, *camera, row["image"]])), f"query fields {vid}")
        check(vid not in query_ids and row["image"] not in query_images, f"duplicate query {vid}")
        check(objects.setdefault(obj, gid) == gid, f"object in multiple groups {obj}")
        query_ids.add(vid)
        query_groups.add(gid)
        query_images.add(row["image"])
        views, groups, refs = (row[k] for k in ("support_view_ids", "support_group_ids", "supports"))
        check(isinstance(views, list) and len(views) in (1, 2) and
              all(isinstance(x, list) and len(x) == len(views) == len(set(x)) and all(map(identifier, x))
                  for x in (views, groups, refs)), f"support slots {vid}")
        check(shot in (1, 2) and len(views) >= shot, f"missing support {vid}")
        used_views.update(views[:shot])
        used_groups.update(groups[:shot])
        config = row["scope"], row["seed"], len(views), row.get("role")
        configs.add(config)
        check(len(configs) == 1 and identifier(config[0]) and type(config[1]) is int,
              f"mixed or invalid scope/seed/shot {vid}")
        slots = list(zip(views, groups, refs))
        check(support_by_camera.setdefault(camera, slots) == slots, f"support drift {vid}")
        for view, group, ref in slots:
            key = camera, group, ref
            check(support_views.setdefault(view, key) == key, f"support ID collision {view}")
        support_groups.update(groups)
        support_images.update(refs)
        row.update(support_view_ids=views[:shot], support_group_ids=groups[:shot], supports=refs[:shot])
        if row.get("version") == "lt-real-v1":
            check(product_supports.setdefault(camera[0], groups) == groups, f"product support drift {vid}")
            check(row.get("role") in STEMS_V1 and row["scope"] == "per-camera" and row["seed"] == 42,
                  f"invalid v1 split or support setup {vid}")
            check(row["support_role"] == ("bank" if row["role"] == "design" else "train"),
                  f"support role {vid}")
        state, pixels = row["visibility"], row["mask_pixels"]
        check(state in ("normal", "visible", "invisible") and type(pixels) is int
              and 0 <= pixels <= 1024**2 and (state == "visible") == (pixels > 0), f"mask {vid}")
        qs = row["questions"]
        check("vis" in qs and qs.keys() <= set(FIELDS), f"question fields {vid}")
        for field, q in qs.items():
            validate_question(row, field, q)
            if field in ("loc", "type"):
                truth = row.get("code" if field == "type" else "loc", q["semantic_answer"])
                check(truth == q["semantic_answer"], f"source truth mismatch {vid}")
            lines = q["prompt"].splitlines()
            stem = (lines[0], lines[-1])
            check(templates.setdefault(field, stem) == stem, f"mixed templates {vid}")
            if row.get("version") == "lt-real-v1":
                expected = hashlib.sha256(f"{row['seed']}/v1/{vid}/{field}".encode()).hexdigest()
                check(q["question_id"] == expected, f"wrong question ID {vid} {field}")
                check(len(lines) == 2 + len(q["letters"]) and lines[0] == STEMS_V1[row["role"]][field]
                      and lines[-1] == "Answer with one option letter only.",
                      f"prompt template {vid} {field}")
            qid = q["question_id"]
            check(qid not in qids, f"duplicate question {qid}")
            qids.add(qid)
            if field in fields:
                questions[qid] = row, field, q
        rows.append(row)
    check(query_groups.isdisjoint(support_groups) and query_ids.isdisjoint(support_views) and
          query_images.isdisjoint(support_images), "support/query overlap")
    check(questions, "empty evaluation after field selection")
    scope, seed, available, role = configs.pop()
    meta = dict(views=len(rows), groups=len(query_groups), objects=len(objects), scope=scope,
                support_seed=seed, shot=shot, available=available, distinct_support_views=len(used_views),
                support_groups=len(used_groups), questions=len(questions), fields=list(fields),
                role=role, templates=templates)
    return rows, questions, meta


def load_predictions(paths, questions, files):
    arms = {}
    hashes = {qid: hashlib.sha256(q["prompt"].encode()).hexdigest()
              for qid, (_, _, q) in questions.items()}
    for path in paths:
        for p in read_jsonl(path, files):
            key = p["adapter"], p["route"]
            qid = p["question_id"]
            check(all(map(identifier, key)) and qid in questions, f"unexpected arm or question {key} {qid}")
            arm = arms.setdefault(key, {})
            check(qid not in arm, f"duplicate prediction {key} {qid}")
            row, field, q = questions[qid]
            for name in ("group_id", "view_id", "support_view_ids"):
                check(p[name] == row[name], f"{key} {qid} {name}")
            check(p["field"] == field and type(p["target"]) is int and p["target"] == q["target"]
                  and p["prompt_sha256"] == hashes[qid], f"{key} {qid} field/target/prompt mismatch")
            logits, kr = p["logits"], p["kr"]
            check(isinstance(p["pred"], str) and isinstance(logits, list)
                  and len(logits) == len(q["letters"])
                  and all(type(x) in (int, float) and math.isfinite(x) for x in logits),
                  f"{key} {qid} malformed prediction or logits")
            check(isinstance(kr, list) and len(kr) == len(row["supports"])
                  and all(type(x) is int and x > 0 for x in [*kr, p["kq"]])
                  and type(p.get("kextra", 0)) is int and p.get("kextra", 0) >= 0,
                  f"{key} {qid} invalid visual token counts")
            arm[qid] = p
    for key, arm in arms.items():
        missing = questions.keys() - arm.keys()
        check(not missing, f"{key} missing {len(missing)} predictions {sorted(missing)[:3]}")
    return arms
