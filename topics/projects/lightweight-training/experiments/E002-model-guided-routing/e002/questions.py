"""Frozen English question texts, pair-shared menus and label rules for the E002 pilot."""
from __future__ import annotations

from collections import defaultdict
from string import ascii_uppercase

import numpy as np

from .config import hkey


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
KINDS = ("binary", "type", "location")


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


def code_conflicts(rows):
    """Groups whose usable rows carry a filename-code conflict or more than one defect code."""
    codes = defaultdict(set)
    conflicts = set()
    for row in rows:
        if row["object_defect_code"] in DEFECT_LABELS:
            group = row["group_id"]
            codes[group].add(row["object_defect_code"])
            if row["official_view_code"] in DEFECT_LABELS:
                codes[group].add(row["official_view_code"])
            if row.get("filename_code") is not None:
                conflicts.add(group)
    return conflicts | {group for group, values in codes.items() if len(values) > 1}


def labels(row, mask, *, conflicting_group=False):
    """Resolve only audited, eligible per-view targets and name every absent automatic task."""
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
        return {"binary": "No", "type": NONE, "location": NONE}, {}, {}, None
    if visibility != "visible" or code not in DEFECT_LABELS or object_code not in DEFECT_LABELS:
        raise ValueError("view lacks an eligible label")
    location, counts = quadrant(mask)
    if not row["mask_member"] or not row["mask_sha256"] or sum(counts) != row["mask_pixels"]:
        raise ValueError("native mask differs from the audited positive view")
    truth = {"binary": "Yes"}
    unavailable = {}
    expected_type = DEFECT_LABELS[code].casefold()
    if code != object_code:
        unavailable["type"] = "view-code-differs-from-object-code"
    elif row.get("filename_code", code) != code:
        unavailable["type"] = "filename-code-conflict"
    elif conflicting_group:
        unavailable["type"] = "filename-code-or-multiple-codes-in-group"
    elif (row.get("defect_type") or "").casefold() != expected_type:
        unavailable["type"] = "defect-type-name-mismatch"
    else:
        truth["type"] = code
    if location is None:
        unavailable["location"] = "no-unique-quadrant-with-60-percent"
    else:
        truth["location"] = location
    return truth, unavailable, dict(zip(QUADRANTS, counts)), location


def menu_for(pair_id, kind, seed):
    """Letter order per (pair, kind) from the e002-menu hash; both items of a pair share it."""
    if kind == "binary":
        return {}
    order = sorted(OPTIONS[kind], key=lambda value: hkey(seed, "e002-menu", [pair_id, kind, value]))
    return dict(zip(ascii_uppercase, order))


def letter(menu, semantic):
    return next(name for name, value in menu.items() if value == semantic)


def body(kind, menu):
    if kind == "binary":
        return BINARY_PROMPT
    return "\n".join([STEMS[kind], *(f"{name}. {OPTIONS[kind][value]}" for name, value in menu.items()),
                      LETTER_INSTRUCTION])


def shift_menu(menu):
    """Cyclic left shift by one: B's option moves to A, and A's option wraps to the last letter."""
    order = sorted(menu)
    return {name: menu[order[(index + 1) % len(order)]] for index, name in enumerate(order)}


def make_question(item, pair_id, kind, truth, menu, pilot):
    prefix = pilot["qa"]["prefix"]
    stem = BINARY_PROMPT if kind == "binary" else STEMS[kind]
    return dict(
        question_id=f"{item['view_id']}::{kind}", view_id=item["view_id"], pair_id=pair_id,
        product=item["product"], camera=item["camera"], role=item["role"], kind=kind,
        defect_code=item["defect_code"], area_bin=item["area_bin"], small_batch=item["small_batch"],
        prefix=prefix, stem=stem, body=body(kind, menu),
        prompt=f"{prefix}\n{body(kind, menu)}",
        options={name: OPTIONS[kind][value] for name, value in menu.items()}, menu=dict(menu),
        truth_semantic=truth[kind],
        truth_letter=truth[kind] if kind == "binary" else letter(menu, truth[kind]),
        max_new_tokens=pilot["qa"]["max_new_tokens"][kind])


def reordered(question):
    """The same image and stem with the menu shifted left by one and the truth letter remapped."""
    menu = shift_menu(question["menu"])
    kind = question["kind"]
    return dict(question, variant="reordered", parent=question["question_id"],
                question_id=f"{question['question_id']}::reordered", body=body(kind, menu),
                prompt=f"{question['prefix']}\n{body(kind, menu)}",
                options={name: OPTIONS[kind][value] for name, value in menu.items()}, menu=menu,
                truth_letter=letter(menu, question["truth_semantic"]))
