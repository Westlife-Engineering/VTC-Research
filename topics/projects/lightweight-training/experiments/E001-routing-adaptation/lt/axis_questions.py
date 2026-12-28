"""DScale7. Three training questions per replay image, with answer-blind axis menus."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import permutations
import json

from . import view_diversity as vd
from .data_build import LOC, NONE, NEG, key, render
from .score_io import check

ARMS = ("coarse_first", "coarse_last", "factored", "reword")
VERSION = "DScale7-v1"
AXES = ("left_right", "upper_lower")
OPTIONS = {
    "left_right": {"left": "Left half", "right": "Right half", **NEG},
    "upper_lower": {"upper": "Upper half", "lower": "Lower half", **NEG},
}
STEMS = {
    "left_right": "Which half of the inspection image, left or right, contains more than half of the visible defect area, if any?",
    "upper_lower": "Which half of the inspection image, upper or lower, contains more than half of the visible defect area, if any?",
    "vis": "Does the inspection image show a visible defect?",
    "loc": "Which quadrant of the inspection image contains most of the visible defect area, if any?",
}


def design(n, window=vd.WINDOW):
    """No images or labels. Randomize within 96-step windows and each of three routes."""
    check(n % window == 0 and window % 6 == 0, "incomplete design window")
    result = [{} for _ in range(n)]
    for start in range(0, n, window):
        for route in range(3):
            indices = sorted(range(start+route, start+window, 3), key=lambda i: key(VERSION,"order",i))
            for parity in range(2):
                for slot,axis in zip(("vis","loc"),AXES[::1-2*parity],strict=True):
                    group = sorted(indices[parity::2],key=lambda i: key(VERSION,"menu",axis,i))
                    menus = list(permutations(OPTIONS[axis]))
                    for j,i in enumerate(group):
                        result[i][slot] = (axis,menus[(j+2*route)%6])
    return result


def answers(row):
    """Independently verify the quadrant-derived labels against the train mask counts."""
    check(row["role"] == row["support_role"] == "train", "train only")
    area, counts, loc = row["mask_pixels"], row["quadrant_counts"], row["loc"]
    visible = row["visibility"] == "visible"
    truth = ("Yes" if visible else "No",row["code"],loc)
    check(tuple(row["questions"][f]["semantic_answer"] for f in vd.FIELDS) == truth,
          "source semantic labels")
    if not visible:
        check(row["visibility"] in ("normal","invisible") and area == 0 and counts == []
              and row["code"] == loc == NONE, "negative labels")
        return dict.fromkeys(AXES,NONE)
    check(loc in LOC and row["code"] != NONE and len(counts) == 4 and min(counts) >= 0
          and sum(counts) == area > 0 and counts[list(LOC).index(loc)]*5 >= 3*area,
          "missing unique dominant quadrant")
    tl,tr,bl,br = counts
    vertical,horizontal = loc.split("-")
    check(2*(tl+bl if horizontal == "left" else tr+br) > area and
          2*(tl+tr if vertical == "upper" else bl+br) > area, "half-area mismatch")
    return dict(left_right=horizontal,upper_lower=vertical)


def transform_one(row, layout, arm):
    check(arm in ARMS, "unsupported axis arm")
    labels = answers(row)
    result = deepcopy(row)
    fields = ("vis",) if arm == "coarse_first" else ("loc",) if arm == "coarse_last" else ("vis","loc")
    for f in fields:
        kind = f
        if arm != "reword":
            kind,menu = layout[f]
            check(set(menu) == OPTIONS[kind].keys() and len(menu) == 3, "bad axis menu")
            render(result,f,OPTIONS[kind],menu,labels[kind])
        q = result["questions"][f]
        q["prompt"] = STEMS[kind]+"\n"+q["prompt"].split("\n",1)[1]
        q["question_id"] = key(VERSION,row["view_id"],kind)
        q["semantic_field"] = kind
    return result


def transform(rows,arm):
    check(len(rows) == vd.N and vd.rows_hash(rows) == vd.REPLAY, "requires locked train replay")
    return [transform_one(r,layout,arm) for r,layout in zip(rows,design(len(rows)),strict=True)]


def summarize(rows):
    """Counts by actual semantic task, including the answer conditional on menu order."""
    tasks = defaultdict(list)
    for r in rows:
        for f in vd.FIELDS:
            q = r["questions"][f]
            tasks[q.get("semantic_field",f)].append(q)
    stats = {}
    for kind,questions in tasks.items():
        menus = defaultdict(Counter)
        for q in questions:
            order = ",".join(q["option_ids"][a] for a in q["letters"])
            menus[order][q["semantic_answer"]] += 1
        stats[kind] = dict(count=len(questions), letters=Counter(q["answer"] for q in questions),
                           answers=Counter(q["semantic_answer"] for q in questions),
                           prompts=len({q["prompt"] for q in questions}))
        if kind in AXES:
            stats[kind]["menu_answers"] = dict(menus)
    return stats


def inventory(rows):
    layout = design(len(rows))
    windows = {}
    for start in range(0,len(rows),vd.WINDOW):
        for route,name in enumerate(vd.ROUTES):
            group = layout[start+route:start+vd.WINDOW:3]
            first = Counter(x["vis"][0] for x in group)
            check(first == dict.fromkeys(AXES,128), "axis order balance")
            for slot in ("vis","loc"):
                for axis in AXES:
                    counts = Counter(x[slot][1] for x in group if x[slot][0] == axis)
                    check(len(counts) == 6 and set(counts.values()) == {21,22}, "menu balance")
            windows[f"{start//8}-{name}"] = first
    report = {}
    for arm in ("replay",*ARMS):
        updated = rows if arm == "replay" else transform(rows,arm)
        report[arm] = dict(transformed=vd.rows_hash(updated),tasks=summarize(updated))
    return dict(arms=report,axis1=windows,layout=vd.rows_hash(layout))


if __name__ == "__main__":
    from .locks import ROOT
    print(json.dumps(inventory(vd.paired_train(ROOT)),sort_keys=True,indent=2))
