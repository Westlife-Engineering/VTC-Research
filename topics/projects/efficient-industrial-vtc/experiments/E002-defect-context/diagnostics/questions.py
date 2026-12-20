"""Frozen automatic Real-IAD question templates and label-only scoring records."""

from collections import Counter, defaultdict
from hashlib import sha256
from string import ascii_uppercase

import numpy as np


DEFECT_LABELS = {
    "AK": "Pit", "BX": "Deformation", "CH": "Abrasion", "HS": "Scratch",
    "PS": "Damage", "QS": "Missing parts", "YW": "Foreign objects", "ZW": "Contamination",
}
NONE = "no-visible-defect"
TYPE_OPTIONS = {**DEFECT_LABELS, NONE: "No visible defect"}
QUADRANTS = {"upper-left": "Upper left", "upper-right": "Upper right",
             "lower-left": "Lower left", "lower-right": "Lower right"}
LOCATION_OPTIONS = {**QUADRANTS, NONE: "No visible defect"}
OPTIONS = {"type": TYPE_OPTIONS, "location": LOCATION_OPTIONS}
STEMS = {"type": "What type of visible defect, if any, is present in the image?",
         "location": "Which quadrant of the image contains most of the visible defect, if any?"}
BINARY_PROMPT = "Does this image show a defective product or surface? Answer yes or no only."
LETTER_INSTRUCTION = "Answer with one option letter only."


def fingerprint(value):
    return sha256(value.encode("utf-8")).hexdigest()


def order_key(seed, *values):
    return fingerprint("\0".join([str(seed), *map(str, values)]))


def quadrant(mask):
    """Count native mask pixels in UL, UR, LL and LR order, with a unique >=60% winner."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.bool_:
        raise ValueError("expected a two-dimensional binary native mask")
    height, width = mask.shape
    if min(height, width) < 2:
        raise ValueError("mask is too small for four quadrants")
    y, x = height // 2, width // 2
    counts = tuple(int(np.count_nonzero(block)) for block in
                   (mask[:y, :x], mask[:y, x:], mask[y:, :x], mask[y:, x:]))
    total, largest = sum(counts), max(counts)
    if not total:
        raise ValueError("visible defect requires a nonempty mask")
    winner = next((name for name, count in zip(QUADRANTS, counts) if count == largest), None)
    return (winner if counts.count(largest) == 1 and largest * 5 >= total * 3 else None), counts


def labels(row, mask, *, conflicting_group=False):
    """Resolve only audited, eligible per-view targets and record absent automatic tasks."""
    visibility = row["visibility"]
    code = row["official_view_code"]
    object_code = row["object_defect_code"]
    if not row["visibility_evidence"]:
        raise ValueError("visibility requires an audit locator")
    if visibility in {"normal", "invisible"}:
        expected = "normal" if object_code == "OK" else "invisible"
        if (code != "OK" or visibility != expected or mask is not None or row["mask_member"]
                or row["mask_sha256"] is not None
                or object_code not in {"OK", *DEFECT_LABELS}):
            raise ValueError("inconsistent audited negative view")
        return {"binary": "No", "type": NONE, "location": NONE}, {}, {}
    if visibility != "visible" or code not in DEFECT_LABELS or object_code not in DEFECT_LABELS:
        raise ValueError("view lacks an eligible label")
    location, counts = quadrant(mask)
    if not row["mask_member"] or not row["mask_sha256"] or sum(counts) != row["mask_pixels"]:
        raise ValueError("native mask differs from the audited positive view")
    truth = {"binary": "Yes"}
    unavailable = {}
    expected_type = DEFECT_LABELS[code].casefold()
    if (code == object_code and row.get("filename_code", code) == code and not conflicting_group
            and (row.get("defect_type") or "").casefold() == expected_type):
        truth["type"] = code
    else:
        unavailable["type"] = "unresolved-defect-code"
    if location is None:
        unavailable["location"] = "no-unique-quadrant-with-60-percent"
    else:
        truth["location"] = location
    return truth, unavailable, dict(zip(QUADRANTS, counts))


def _render(kind, menu):
    if kind == "binary":
        return BINARY_PROMPT
    choices = [f"{letter}. {OPTIONS[kind][value]}" for letter, value in menu.items()]
    return "\n".join([STEMS[kind], *choices, LETTER_INSTRUCTION])


def _letter(kind, menu, semantic_answer):
    if kind == "binary":
        return semantic_answer
    return next(letter for letter, value in menu.items() if value == semantic_answer)


def make_questions(truth_by_image, quick_views, *, seed):
    """Balance letters within each kind, both for the nested quick batch and overall."""
    by_kind = defaultdict(list)
    for view_id, labels_by_kind in truth_by_image.items():
        for kind, semantic in labels_by_kind.items():
            question_id = "r-" + order_key(0, "question-v1", kind, view_id)
            by_kind[kind].append((view_id, question_id, semantic))

    records = []
    for kind, group in sorted(by_kind.items()):
        counts = Counter()
        group.sort(key=lambda q: (q[0] not in quick_views, order_key(seed, "question-order", q[1])))
        for view_id, question_id, semantic in group:
            menu = {}
            if kind in OPTIONS:
                values = OPTIONS[kind]
                letters = ascii_uppercase[:len(values)]
                correct = min(letters, key=lambda c: (counts[c], order_key(seed, question_id, "target", c)))
                counts[correct] += 1
                alternatives = iter(sorted(values.keys() - {semantic},
                                           key=lambda val: order_key(seed, question_id, "distractor", val)))
                menu = {c: semantic if c == correct else next(alternatives) for c in letters}
            records.append(dict(question_id=question_id, view_id=view_id, kind=kind,
                                prompt=_render(kind, menu), answer=_letter(kind, menu, semantic),
                                semantic_answer=semantic, option_ids=menu,
                                options={c: OPTIONS[kind][value] for c, value in menu.items()}))
    return records


def make_controls(questions, mates, native_paths, *, seed):
    """Freeze text-only, image swap, and choice permutation controls on identical base IDs."""
    by_image_kind = {(q["view_id"], q["kind"]): q for q in questions}
    records = []
    gaps = []
    for question in questions:
        qid, kind, view_id = (question[k] for k in ("question_id", "kind", "view_id"))
        paired = mates[view_id]
        common = dict(question_id=qid, kind=kind, source_view_id=view_id)
        records.append(dict(common, variant="text-only", input_view_id=None, native_image=None,
                            prompt=question["prompt"], answer=question["answer"]))
        swapped = by_image_kind.get((paired, kind))
        if swapped is None or swapped["semantic_answer"] == question["semantic_answer"]:
            gaps.append(dict(common, variant="swapped-image", paired_view_id=paired,
                             reason="missing-eligible-peer-question" if swapped is None else "same-answer"))
        else:
            records.append(dict(common, variant="swapped-image", input_view_id=paired,
                                native_image=native_paths[paired], prompt=question["prompt"],
                                answer=_letter(kind, question["option_ids"], swapped["semantic_answer"])))
        if kind in OPTIONS:
            keys = list(question["option_ids"])
            values = list(question["option_ids"].values())
            shift = 1 + int(order_key(seed, kind, "reordered"), 16) % (len(values) - 1)
            menu = dict(zip(keys, values[shift:] + values[:shift]))
            records.append(dict(common, variant="reordered-options", input_view_id=view_id,
                                native_image=native_paths[view_id], prompt=_render(kind, menu),
                                answer=_letter(kind, menu, question["semantic_answer"]), option_ids=menu,
                                options={c: OPTIONS[kind][value] for c, value in menu.items()}))
    return records, gaps


def model_request(record, native_image):
    """Whitelist input fields so answers, source paths, masks and category metadata stay offline."""
    request = {key: record[key] for key in ("question_id", "kind", "prompt")}
    if "variant" in record:
        request["variant"] = record["variant"]
    return dict(request, native_image=native_image)
