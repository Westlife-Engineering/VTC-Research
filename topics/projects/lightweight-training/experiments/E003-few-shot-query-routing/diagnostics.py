"""Post-hoc evidence coverage on the locked E003 development views."""

from collections import Counter
from hashlib import sha256
from html import escape
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from lt.data import read_member
from lt.data_build import LOC
from lt.score import classify


_SIDE = 16
_RASTER = _SIDE**2
_SOURCE = 1024
_FIELDS = ("vis", "type", "loc")
_STATES = ("visible", "normal", "invisible")
_QUADRANTS = tuple(LOC)
_QUADRANT = tuple(2 * (i // _SIDE >= _SIDE // 2) + (i % _SIDE >= _SIDE // 2) for i in range(_RASTER))
_EDGE = frozenset(i for i in range(_RASTER) if i // _SIDE in (0, _SIDE - 1)
                  or i % _SIDE in (0, _SIDE - 1))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _rate(numerator, denominator):
    return dict(numerator=numerator, n=denominator, rate=numerator / denominator if denominator else None)


def _cells(cells):
    cells = list(cells)
    _check(cells and all(type(i) is int and 0 <= i < _RASTER for i in cells)
           and cells == sorted(set(cells)), "invalid original raster indices")
    return frozenset(cells)


def _answers(rows, selection, preds):
    ids, views, questions = set(), set(), set()
    for row in rows:
        group, view = row["group_id"], row["view_id"]
        _check(group not in ids and view not in views and row["role"] == "design"
               and row["visibility"] in _STATES, "expected one locked development view per workpiece")
        ids.add(group)
        views.add(view)
        for field in _FIELDS:
            qid = row["questions"][field]["question_id"]
            _check(qid not in questions, "duplicate question in development manifest")
            questions.add(qid)

    _check(ids and selection and selection.keys() == preds.keys(), "selection and prediction arms differ")
    arms = {}
    for name, by_group in selection.items():
        _check(by_group.keys() == ids and preds[name].keys() == questions,
               f"incomplete selection or first-token evidence for {name}")
        cases, budgets = {}, set()
        for row in rows:
            gid = row["group_id"]
            chosen = _cells(by_group[gid])
            budgets.add(len(chosen))
            answers = {}
            for field in _FIELDS:
                q = row["questions"][field]
                p = preds[name][q["question_id"]]
                _check(p["question_id"] == q["question_id"] and p["field"] == field
                       and p["route"] == name and p["view_id"] == row["view_id"]
                       and p["group_id"] == gid and p["kq"] == len(chosen) and p["target"] == q["target"],
                       f"prediction or budget differs from the locked row: {name}/{gid}/{field}")
                answers[field] = dict(state=classify(q, p["pred"]),
                                      correct=p["pred"] == q["answer"],
                                      semantic=q["option_ids"].get(p["pred"]))
            cases[gid] = dict(selected=chosen, answers=answers)
        _check(len(budgets) == 1, f"mixed selection budgets in {name}")
        arms[name] = dict(k=budgets.pop(), cases=cases)
    return arms


def _locked_masks(rows, path):
    raw = Path(path).read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    by_group = {record["group_id"]: record for record in records}
    visible = {r["group_id"]: r for r in rows if r["visibility"] == "visible"}
    _check(len(records) == len(by_group) and by_group.keys() == visible.keys(),
           "mask manifest does not contain exactly the visible development views")
    for gid, row in visible.items():
        record = by_group[gid]
        _check(all(record[key] == row[key] for key in ("view_id", "mask_sha256", "mask_pixels"))
               and record["mask_uri"].endswith("#" + record["mask_sha256"])
               and 0 < record["mask_pixels"] <= _SOURCE**2, f"locked mask identity differs for {gid}")

    output = {}
    patch = _SOURCE // _SIDE
    for gid, row in visible.items():
        record = by_group[gid]
        with Image.open(BytesIO(read_member(record["mask_uri"]))) as image:
            _check(image.format == "PNG" and image.mode in ("1", "L")
                   and image.size == (_SOURCE, _SOURCE), f"invalid mask image for {gid}")
            pixels = np.asarray(image) > 0
        counts = pixels.reshape(_SIDE, patch, _SIDE, patch).sum(axis=(1, 3))
        _check(int(counts.sum()) == record["mask_pixels"], f"foreground count differs for {gid}")
        quadrants = counts.reshape(2, _SIDE // 2, 2, _SIDE // 2).sum(axis=(1, 3)).ravel().tolist()
        if "quadrant_counts" in row:
            _check(quadrants == row["quadrant_counts"], f"locked quadrant counts differ for {gid}")
        main = int(np.argmax(quadrants))
        _check(row["questions"]["loc"]["semantic_answer"] == _QUADRANTS[main],
               f"main-quadrant label differs from mask for {gid}")
        cells = {i: n for i, n in enumerate(counts.ravel().tolist()) if n}
        output[gid] = dict(cells=cells, pixels=record["mask_pixels"], quadrant_counts=quadrants,
                           main=main, tiny=record["mask_pixels"] * 400 < _SOURCE**2,
                           mask_sha256=record["mask_sha256"], view_id=row["view_id"])
    return output, sha256(raw).hexdigest()


def _coverage(selected, mask):
    cells = mask["cells"]
    hit = selected & cells.keys()
    main = mask["main"]
    pixels = sum(cells[idx] for idx in hit)
    main_pixels = sum(cells[idx] for idx in hit if _QUADRANT[idx] == main)
    occupancy = Counter(_QUADRANT[idx] for idx in selected)
    max_occupancy = max(occupancy.values())
    modal = [_QUADRANTS[i] for i in range(4) if occupancy[i] == max_occupancy]
    return dict(covered=bool(hit), cell_recall=_rate(len(hit), len(cells)),
                pixel_recall=_rate(pixels, mask["pixels"]),
                main_quadrant_pixels=_rate(main_pixels, mask["quadrant_counts"][main]),
                modal_selection_quadrants=modal)


def _arm_report(arm, rows, masks):
    cases = arm["cases"]
    for row in rows:
        gid = row["group_id"]
        case = cases[gid]
        case["boundary_count"] = len(case["selected"] & _EDGE)
        if gid in masks:
            case["coverage"] = _coverage(case["selected"], masks[gid])

    boundary = {}
    for state in _STATES:
        subset = [cases[row["group_id"]] for row in rows if row["visibility"] == state]
        boundary[state] = _rate(sum(c["boundary_count"] for c in subset), arm["k"] * len(subset))

    coverage = {}
    for name, gids in (("visible", list(masks)), ("tiny", [gid for gid, m in masks.items() if m["tiny"]])):
        evidence = [cases[gid]["coverage"] for gid in gids]
        scope = dict(covered_images=_rate(sum(c["covered"] for c in evidence), len(evidence)))
        scope["covered_main_quadrant_images"] = _rate(
            sum(c["main_quadrant_pixels"]["numerator"] > 0 for c in evidence), len(evidence),
        )
        for metric in ("cell_recall", "pixel_recall", "main_quadrant_pixels"):
            values = [c[metric] for c in evidence]
            scope[metric] = dict(
                pooled=_rate(sum(v["numerator"] for v in values), sum(v["n"] for v in values)),
                mean_per_image=sum(v["rate"] for v in values) / len(values) if values else None,
            )
        coverage[name] = scope
    return dict(k=arm["k"], boundary_slots=boundary, coverage=coverage)


def _paired_answers(cases, field):
    changes = Counter((c["before_answers"][field]["state"], c["after_answers"][field]["state"])
                      for c in cases)
    return dict(
        rescued=sum(not c["before_answers"][field]["correct"] and c["after_answers"][field]["correct"]
                    for c in cases),
        lost=sum(c["before_answers"][field]["correct"] and not c["after_answers"][field]["correct"]
                 for c in cases),
        negative_to_specific=sum(n for (a, b), n in changes.items()
                                 if a == "negative" and b.startswith("specific_")),
        answer_state_transitions=[dict(before=a, after=b, n=n) for (a, b), n in sorted(changes.items())],
    )


def _pair_report(name, target, left, right, rows, masks):
    _check(left["k"] == right["k"], f"mechanism contrast requires matched budgets: {name}/{target}")
    cases = []
    for row in rows:
        gid = row["group_id"]
        before, after = left["cases"][gid], right["cases"][gid]
        case = dict(group_id=gid, view_id=row["view_id"], visibility=row["visibility"],
                    before_answers=before["answers"], after_answers=after["answers"],
                    before_boundary=before["boundary_count"], after_boundary=after["boundary_count"])
        if gid in masks:
            mask = masks[gid]
            a, b = before["coverage"], after["coverage"]
            case.update(
                tiny=mask["tiny"], main_quadrant=_QUADRANTS[mask["main"]],
                coverage_transition="".join("1" if covered else "0" for covered in (a["covered"], b["covered"])),
                before_coverage=a, after_coverage=b,
                mask_pixels_in_entered_cells=sum(mask["cells"].get(i, 0) for i in
                                                 after["selected"] - before["selected"]),
                mask_pixels_in_dropped_cells=sum(mask["cells"].get(i, 0) for i in
                                                 before["selected"] - after["selected"]),
            )
        cases.append(case)

    positive = [c for c in cases if c["visibility"] == "visible"]
    mechanism = {}
    for scope, subset in (("visible", positive), ("tiny", [c for c in positive if c["tiny"]])):
        mechanism[scope] = {}
        for label in ("00", "01", "10", "11"):
            selected = [c for c in subset if c["coverage_transition"] == label]
            mechanism[scope][label] = dict(
                n=len(selected), fields={field: _paired_answers(selected, field) for field in _FIELDS},
                covered_at_both_still_wrong={field: sum(
                    not c["before_answers"][field]["correct"] and not c["after_answers"][field]["correct"]
                    for c in selected
                ) for field in _FIELDS} if label == "11" else None,
            )
    boundary_alarms = {}
    for scope in ("normal", "invisible"):
        subset = [c for c in cases if c["visibility"] == scope]
        boundary_alarms[scope] = {}
        for label in ("increased", "decreased", "same"):
            contrasts = {"increased": lambda a, b: b > a, "decreased": lambda a, b: b < a,
                         "same": lambda a, b: b == a}
            selected = [c for c in subset if contrasts[label](c["before_boundary"], c["after_boundary"])]
            boundary_alarms[scope][label] = dict(
                n=len(selected),
                alarm_gained=sum(c["before_answers"]["vis"]["semantic"] != "Yes"
                                 and c["after_answers"]["vis"]["semantic"] == "Yes" for c in selected),
                alarm_lost=sum(c["before_answers"]["vis"]["semantic"] == "Yes"
                               and c["after_answers"]["vis"]["semantic"] != "Yes" for c in selected),
            )
    return dict(base=name, other=target, k=left["k"], mask_hit_transitions=mechanism,
                no_visible_defect_alarms_by_boundary=boundary_alarms, cases=cases)


def summarize(rows, selections, pair_names, preds, mask_path):
    """Link first-token transitions to the defect evidence reached by each routing arm."""
    rows = list(rows)
    arms = _answers(rows, selections, preds)
    pairs = list(pair_names)
    _check(all(a in arms and b in arms and a != b and arms[a]["k"] == arms[b]["k"] for a, b in pairs),
           "each contrast must name two available arms with the same budget")
    masks, digest = _locked_masks(rows, mask_path)
    coverage = {name: _arm_report(arm, rows, masks) for name, arm in arms.items()}
    output = [_pair_report(a, b, arms[a], arms[b], rows, masks) for a, b in pairs]
    # Keep the occupied cell IDs only; the PNG and full image remain at the source.
    mask_grid = {
        row["group_id"]: dict(
            view_id=row["view_id"], visibility=row["visibility"],
            occupied=sorted(masks.get(row["group_id"], {}).get("cells", {})),
        )
        for row in rows
    }
    return dict(mask_manifest=dict(path=str(mask_path), sha256=digest, visible_rows=len(masks)),
                coverage_transition_order=["base", "other"], arms=coverage, pairs=output, mask_grid=mask_grid)


def selection_svg(summary, selections, group_ids, *, arms=None):
    """Render a panel of identical raster grids without embedding source images."""
    arms = list(selections) if arms is None else list(arms)
    groups = list(group_ids)
    grid_data = summary["mask_grid"]
    _check(arms and groups and all(name in selections for name in arms)
           and all(gid in grid_data for gid in groups), "unknown selection arms or workpieces")
    cell = 9
    grid = _SIDE * cell
    left = max(105, 8 * max(map(len, groups)) + 14)
    column = max(grid, 7 * max(map(len, arms))) + 18
    header = 56
    width, height = left + column * len(arms), header + (grid + 17) * len(groups)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        '<title>Selected visual tokens and occupied defect cells</title>',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="11" fill="#1f2937">',
        '<rect x="12" y="11" width="11" height="11" fill="#f5ad65"/>',
        '<text x="28" y="21">Mask cell</text>',
        '<rect x="105" y="11" width="11" height="11" fill="none" stroke="#195e9c" stroke-width="1.8"/>',
        '<text x="122" y="21">Selected cell</text>',
    ]
    for j, name in enumerate(arms):
        out.append(f'<text x="{left + j * column}" y="45">{escape(name)}</text>')
    for i, gid in enumerate(groups):
        y = header + i * (grid + 17)
        mask = set(grid_data[gid]["occupied"])
        out.append(f'<text x="12" y="{y + 13}">{escape(gid)}</text>')
        for j, name in enumerate(arms):
            x = left + j * column
            chosen = _cells(selections[name][gid])
            mask_count = len(chosen & mask)
            out.append(f'<g data-group="{escape(gid, quote=True)}" data-arm="{escape(name, quote=True)}">')
            out.append(f'<title>{mask_count} selected mask cells out of {len(mask)}</title>')
            for idx in range(_RASTER):
                cy, cx = divmod(idx, _SIDE)
                fill = "#f5ad65" if idx in mask else "#f9fafb"
                out.append(f'<rect x="{x + cx * cell}" y="{y + cy * cell}" width="{cell}" height="{cell}" '
                           f'fill="{fill}" stroke="#d1d5db" stroke-width="0.6"/>')
            for idx in sorted(chosen):
                cy, cx = divmod(idx, _SIDE)
                out.append(f'<rect x="{x + cx * cell + 1}" y="{y + cy * cell + 1}" '
                           f'width="{cell - 2}" height="{cell - 2}" fill="none" '
                           'stroke="#195e9c" stroke-width="1.8"/>')
            out.append('</g>')
    out.append('</g></svg>')
    return "\n".join(out) + "\n"
