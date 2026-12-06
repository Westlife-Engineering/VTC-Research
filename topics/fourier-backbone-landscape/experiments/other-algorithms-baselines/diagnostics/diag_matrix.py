"""RefCOCO: token set x position scheme on the frozen 955 expressions (CPU only).

Usage: diag_matrix.py            -> writes records/refcoco-position-matrix.json and prints the table

Every cell is the intervention pass of an accepted unit, taken from its ``paired.jsonl`` next to the
control of the same row (the archived answer of the original method). Scoring is the padded-box
restoration of diag_accept_refcoco. A cell run twice (first pass, then again with the final entry code)
is compared answer by answer; the table reports the rerun and the identity with the first pass.

One cell changes features instead of positions: ``anchors`` (VisionZip) keeps the positions of the true-position
scheme and reduces each of the 24 contextual tokens to its anchor's own feature. It is recorded next to the matrix
with its transitions against the true-position cell, by stratum and by the referent's share of the image.

``shuffle``, ``spread`` and ``uniform`` are layouts that do not require a token to return to its own
position: the kept tokens' own positions as a set in a seeded random order; distinct positions drawn at
random over the image; or the kept sequence stretched evenly over the image. For every cell the record
carries how far, counted in positions, the tokens are numbered from their own positions and whether the
positions ascend along the sequence (VisionZip's own order drops once, where the 24 merged tokens follow the
120 dominant ones). ``offset_matched`` compares every scheme on one set of expressions: those whose RPME
positions are 20-50 positions from the tokens' own.
"""

import json
import sys
import time
from pathlib import Path

import diag_common as common
from diag_analysis import arm_samples, paired_bootstrap
import diag_accept_refcoco as ref

SCHEMES = ("contiguous", "gap", "tail", "spread", "uniform", "shuffle", "true", "rpme")
# "true": the original grid positions. CDPruner keeps 0-based patch numbers, so LayerPos's 35 + index is
# the exact Vanilla numbering (``sparse``). VisionZip numbers the 577-token CLIP sequence, so its original
# positions are those of ``clip`` (a uniform shift of one, which RoPE does not see).
DESIGN = {  # each position computed from the token's own index / the set of positions is the tokens' own
    "contiguous": (False, False), "gap": (False, False), "tail": (False, False), "spread": (False, False),
    "uniform": (False, False), "shuffle": (False, True), "true": (True, True),
    "rpme": (True, False),  # rescaled onto the whole range
    "anchors": (True, True),  # the positions of "true"; the features of the 24 contextual tokens differ
}
CELLS = {
    "cdpruner": {"contiguous": ["diag-refcoco-cdpruner-control"],
                 "gap": ["diag-refcoco-cdpruner-gap"], "tail": ["diag-refcoco-cdpruner-tail"],
                 "spread": ["diag-refcoco-cdpruner-spread"], "uniform": ["diag-refcoco-cdpruner-uniform"],
                 "shuffle": ["diag-refcoco-cdpruner-shuffle"],
                 "true": ["diag-refcoco-cdpruner", "diag-refcoco-cdpruner-sparse-recheck"],
                 "rpme": ["diag-refcoco-cdpruner-rpme"]},
    "visionzip": {"contiguous": ["diag-refcoco-visionzip-control"], "gap": ["diag-refcoco-visionzip-gap"],
                  "tail": ["diag-refcoco-visionzip-tail"], "spread": ["diag-refcoco-visionzip-spread"],
                  "uniform": ["diag-refcoco-visionzip-uniform"], "shuffle": ["diag-refcoco-visionzip-shuffle"],
                  "true": ["diag-refcoco-visionzip-clip"],
                  "rpme": ["diag-refcoco-visionzip", "diag-refcoco-visionzip-rpme-recheck"],
                  "anchors": ["diag-refcoco-visionzip-anchors"]},
}


def paired(unit):
    found = sorted(p for p in (common.RUNS / unit).glob("formal-*/") if (p / "paired.jsonl").exists() and "-pre-" not in p.name)
    return None if not found else {r["subset_doc"]: r for r in common.lines(found[-1] / "paired.jsonl")}


def offsets_and_order(unit):
    """From the intervention rows of the accepted attempts of a unit: per expression the mean offset, in
    positions, between each visual token's own position and the position it is given; and whether the positions
    ascend along the sequence (rows with a descent, and whether every descent sits where VisionZip's 24 merged
    tokens follow its 120 dominant ones)."""
    accepted = sorted(p for p in (common.RUNS / unit).glob("formal-*/")
                      if (p / "acceptance.json").exists() and "-pre-" not in p.name)
    if not accepted:
        return None, None
    record = json.loads((accepted[-1] / "acceptance.json").read_text())
    name = "continuous" if record["mode"] == "control" else record["mode"].split("+")[0]
    per, seen = {}, set()
    order = dict(rows=0, rows_with_descent=0, rows_descending_only_between_dominant_and_contextual=0,
                 tokens=0, tokens_at_own_position=0, rows_with_a_token_at_its_own_position=0)
    for attempt in record["attempts"]:
        for row in common.lines(Path(attempt["path"]) / "diag-trace.jsonl"):
            if row["pass_name"] != name or row["subset_doc"] in seen:
                continue
            seen.add(row["subset_doc"])
            p = row["p"]
            given = row["prefill_positions"][p:p + row["k"]]
            here = [abs(position - p - index) for position, index in zip(given, row["sequence_indices"])]
            per[row["subset_doc"]] = sum(here) / len(here)
            drops = [i for i in range(len(given) - 1) if given[i + 1] < given[i]]
            order["rows"] += 1
            order["rows_with_descent"] += bool(drops)
            order["rows_descending_only_between_dominant_and_contextual"] += (
                bool(drops) and drops == [119] and row["arm"] == "visionzip")
            order["tokens"] += len(here)
            order["tokens_at_own_position"] += here.count(0)
            order["rows_with_a_token_at_its_own_position"] += 0 in here
    order["ascending_in_every_row"] = order["rows_with_descent"] == 0
    return per, order


def main():
    expressions = json.loads((common.RECORDS / "refcoco-sample.json").read_text())["expressions"]
    ids = [e["subset_id"] for e in expressions]
    image = {e["subset_id"]: e["image_id"] for e in expressions}
    stratum = {e["subset_id"]: e["stratum"] for e in expressions}
    by_id = {e["subset_id"]: e for e in expressions}
    n = len(ids)
    cells, missing, offsets_of, largest = {}, [], {}, {}
    for arm, schemes in CELLS.items():
        for scheme, units in schemes.items():
            runs = []
            for unit in units:
                rows = paired(unit)
                if rows is None:
                    missing.append(unit)
                    continue
                if sorted(rows) != sorted(ids):
                    raise ValueError(f"{unit}: {len(rows)} paired rows for {n} expressions")
                runs.append((unit, rows))
            if runs:
                cells[arm, scheme] = runs
    controls = {arm: [rows[i]["control"]["text"] for i in ids]
                for (arm, _), runs in cells.items() for _, rows in runs[:1]}
    for (arm, _), runs in cells.items():
        for unit, rows in runs:
            if [rows[i]["control"]["text"] for i in ids] != controls[arm]:
                raise ValueError(f"{unit}: the control column differs from the other units of {arm}")
    out = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), expressions=n, images=len(set(image.values())),
               cells_not_run_yet=missing,
               design={k: dict(from_own_index=v[0], own_set=v[1]) for k, v in DESIGN.items()},
               cells={}, identity={}, strata={})
    values = {}
    # Vanilla on the same expressions: the archived answers, scored with the same restoration
    scorer, vanilla = common.pinned_scorer(), arm_samples("vanilla", expressions)
    values["vanilla", "full"] = []
    for e in expressions:
        sample = vanilla[e["subset_id"]]
        values["vanilla", "full"].append(bool(ref.restored(scorer, common.answer(sample), sample["refcoco_IoU"]["bbox"],
                                                             e["width"], e["height"])["hit"]))
    for (arm, scheme), runs in sorted(cells.items()):
        unit, rows = runs[-1]
        hit = [bool(rows[i]["new"]["hit"]) for i in ids]
        iou = [rows[i]["new"]["iou"] for i in ids]
        control = [bool(rows[i]["control"]["hit"]) for i in ids]
        text = [rows[i]["new"]["text"] for i in ids]
        values[arm, scheme] = hit
        # how far the positions are from the tokens' own positions, and whether they ascend (none without a trace)
        found, order = offsets_and_order(unit)
        offsets = [round(10 * found[i]) for i in ids] if found and sorted(found) == sorted(ids) else None
        if offsets is not None:
            offsets_of[arm, scheme] = found
        largest.setdefault(arm, {i: rows[i]["largest_index"] for i in ids})
        # as scored in the campaign: the answer's coordinates are compared with the truth of the original image
        raw = []
        for i in ids:
            try:
                pred = [float(x) for x in json.loads(rows[i]["new"]["text"])]
            except (ValueError, TypeError):
                pred = [0, 0, 0, 0]
            raw.append(bool(scorer.compute_accuracy(vanilla[by_id[i]["subset_id"]]["refcoco_IoU"]["bbox"], pred, 0.5)))
        out["cells"][f"{arm} · {scheme}"] = dict(
            unit=unit, runs=len(runs), correct=sum(hit), acc=100 * sum(hit) / n, iou=100 * sum(iou) / n,
            wrong_to_right=sum(not c and h for c, h in zip(control, hit)),
            right_to_wrong=sum(c and not h for c, h in zip(control, hit)),
            answers_changed_vs_control=sum(a != b for a, b in zip(text, controls[arm])),
            unparsable=sum(rows[i]["new"]["pred"] == [0, 0, 0, 0] for i in ids),
            correct_as_scored_in_the_campaign=sum(raw), acc_as_scored_in_the_campaign=100 * sum(raw) / n,
            hit_ids=[i for i, h in zip(ids, hit) if h],
            **({} if offsets is None else dict(offset_positions_tenths=offsets, order=order)))
        out["strata"][f"{arm} · {scheme}"] = {
            s: dict(expressions=sum(stratum[i] == s for i in ids), correct=sum(h for h, i in zip(hit, ids) if stratum[i] == s),
                    control_correct=sum(c for c, i in zip(control, ids) if stratum[i] == s))
            for s in common.STRATA}
        if len(runs) > 1:
            first = runs[0][1]
            changed = [dict(subset_id=i, first=first[i]["new"]["text"], rerun=rows[i]["new"]["text"],
                            first_hit=first[i]["new"]["hit"], rerun_hit=rows[i]["new"]["hit"])
                       for i in ids if first[i]["new"]["text"] != rows[i]["new"]["text"]]
            out["identity"][f"{arm} · {scheme}"] = dict(first_pass=runs[0][0], rerun=unit, same_answer=n - len(changed),
                                                     changed=changed)

    def contrast(a, b):
        """b minus a in percentage points with an image-level paired bootstrap interval."""
        rows = [dict(image_id=image[i], a=x, b=y) for i, x, y in zip(ids, values[a], values[b])]
        return dict(a=f"{a[0]} · {a[1]}", b=f"{b[0]} · {b[1]}", delta_pp=100 * (sum(values[b]) - sum(values[a])) / n,
                    b_minus_a_wrong_to_right=sum(not x and y for x, y in zip(values[a], values[b])),
                    b_minus_a_right_to_wrong=sum(x and not y for x, y in zip(values[a], values[b])),
                    delta_95=paired_bootstrap(rows))

    contrasts = []
    for arm in CELLS:
        for scheme in ("true", "rpme", "gap", "tail", "spread", "uniform", "shuffle", "anchors"):
            if (arm, scheme) in values:
                contrasts.append(dict(kind=f"{arm}: {scheme} vs contiguous", **contrast((arm, "contiguous"), (arm, scheme))))
        for first, second in (("true", "rpme"), ("true", "gap"), ("true", "tail"), ("gap", "tail"), ("true", "spread"), ("true", "uniform"),
                              ("true", "shuffle"), ("shuffle", "tail"), ("spread", "tail"), ("shuffle", "spread"),
                              ("uniform", "spread"), ("anchors", "true")):
            if (arm, first) in values and (arm, second) in values:
                contrasts.append(dict(kind=f"{arm}: {first} vs {second}", **contrast((arm, second), (arm, first))))
    for scheme in SCHEMES:
        if ("cdpruner", scheme) in values and ("visionzip", scheme) in values:
            contrasts.append(dict(kind=f"{scheme}: cdpruner vs visionzip", **contrast(("visionzip", scheme), ("cdpruner", scheme))))
    for (arm, scheme) in sorted(cells):
        contrasts.append(dict(kind=f"{arm}: {scheme} vs vanilla", **contrast(("vanilla", "full"), (arm, scheme))))
    out["contrasts"] = contrasts
    # one set of expressions for every scheme: those whose RPME positions are 20-50 positions from the tokens' own
    out["offset_matched"] = {}
    for arm in CELLS:
        found = offsets_of.get((arm, "rpme"))
        if found is None:
            continue
        sel = [i for i in range(n) if 200 < round(10 * found[ids[i]]) <= 500]  # the offset table's (20, 50] bin
        if len(sel) < 10:
            continue
        acc = {scheme: round(100 * sum(values[arm, scheme][i] for i in sel) / len(sel), 2)
               for scheme in SCHEMES if (arm, scheme) in values}

        def interval(a, b, sel=sel, arm=arm):
            return paired_bootstrap([dict(image_id=image[ids[i]], a=values[arm, a][i], b=values[arm, b][i]) for i in sel])
        whole = sorted(largest[arm][i] for i in ids)
        out["offset_matched"][arm] = dict(
            expressions=len(sel), images=len({image[ids[i]] for i in sel}), accuracy=acc,
            median_largest_index=sorted(largest[arm][ids[i]] for i in sel)[len(sel) // 2],
            median_largest_index_all=whole[len(whole) // 2],
            rpme_minus_spread=dict(delta_pp=round(acc["rpme"] - acc["spread"], 2), delta_95=interval("spread", "rpme")),
            rpme_minus_true=dict(delta_pp=round(acc["rpme"] - acc["true"], 2), delta_95=interval("true", "rpme")))
    # the anchor-only control against the true positions with the original contextual tokens
    if ("visionzip", "anchors") in values:
        a, t = values["visionzip", "anchors"], values["visionzip", "true"]
        groups, borders = common.size_groups()

        def tally(sel):
            both, lost, gained = sum(t[i] and a[i] for i in sel), sum(t[i] and not a[i] for i in sel), sum(a[i] and not t[i] for i in sel)
            return dict(expressions=len(sel), reference_correct=both + lost, anchors_correct=both + gained,
                        both_right=both, reference_only=lost, anchors_only=gained, neither=len(sel) - both - lost - gained)
        out["anchors"] = dict(
            expressions=n, reference_correct=sum(t), anchors_correct=sum(a),
            strata={s: tally([i for i in ids if stratum[i] == s]) for s in common.STRATA},
            size={name: tally(sel) for name, sel in groups}, borders=borders)
    (common.RECORDS / "refcoco-position-matrix.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{n} expressions, {out['images']} images; not run yet: {missing}")
    for key, c in out["cells"].items():
        d = c.get("offset_positions_tenths")
        far = f"  own-position offset median {sorted(d)[len(d) // 2] / 10:.1f} positions" if d else ""
        o = c.get("order")
        if o:
            far += f"  descending rows {o['rows_with_descent']}/{o['rows']} (boundary only {o['rows_descending_only_between_dominant_and_contextual']})"
        print(f"{key:22s} correct {c['correct']:4d}  {c['acc']:6.2f}%  IoU {c['iou']:6.2f}  vs control +{c['wrong_to_right']}/-{c['right_to_wrong']}"
              f"  runs {c['runs']}  unit {c['unit']}{far}")
    for key, v in out["identity"].items():
        print(f"identity {key:22s} same {v['same_answer']}/{n} changed {len(v['changed'])}")
        for c in v["changed"][:12]:
            print("    ", c)
    for arm, mm in out["offset_matched"].items():
        print(f"matched offset 20-50 ({arm}): n={mm['expressions']}, images={mm['images']}, median largest index {mm['median_largest_index']} "
              f"(all {mm['median_largest_index_all']}) {mm['accuracy']} rpme-spread {mm['rpme_minus_spread']}")
    for c in contrasts:
        lo, hi = c["delta_95"]
        print(f"{c['kind']:34s} {c['delta_pp']:+7.2f} pp  [{lo:+.2f}, {hi:+.2f}]  {c['b_minus_a_wrong_to_right']}/{c['b_minus_a_right_to_wrong']}")
    for key, s in out["strata"].items():
        print(f"{key:22s}", {k: (v["correct"], v["control_correct"], v["expressions"]) for k, v in s.items()})
    if "anchors" in out:
        a = out["anchors"]
        print(f"anchors vs true positions: both right {a['strata'] and sum(v['both_right'] for v in a['strata'].values())}, "
              f"reference only {sum(v['reference_only'] for v in a['strata'].values())}, anchors only "
              f"{sum(v['anchors_only'] for v in a['strata'].values())}; by size", a["size"])


if __name__ == "__main__":
    sys.exit(main())
