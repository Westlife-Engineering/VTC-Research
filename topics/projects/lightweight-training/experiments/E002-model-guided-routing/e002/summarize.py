"""Report tables from the stored records only. No model access: `python -m e002.summarize`.

Everything is written under <run>/summary/ as CSV (one row per group) or JSON. Per-question records stay in
<run>/answers/; the summary never copies them.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import csv
import json
import os
import time

import torch

from . import signals
from .cohort import Sample, facts
from .features import ALL_ARMS, AD_ARMS, Features, QWEN_ARMS, TAPS
from .questions import reordered
from .records import Store
from .runlog import now, progress, write_json
from .scoring import READINGS, binary_reading, flatten, rank_of_truth, table, transitions

SELECT_ARMS = (*QWEN_ARMS[1:], *AD_ARMS, "q-attn", "ad-attn")
SIGNAL_ARMS = (*QWEN_ARMS[1:], *AD_ARMS)
REFERENCES = ("qwen", "full-576", "q16-global", "div")
BANDS = ((1, 7), (8, 14), (15, 21), (22, 28))
READERS = ("pred", "stem", "options")
TESTS = ("d2-swap", "d4-replace", "d6-block", "d7-gradxact", "d7-swap")
CELLS = 576
ROLES = ("normal", "visible")
PRIMARY = "first-token"  # replaced by the accepted parse rule when acceptance/parse-rule.json exists


def write_csv(path, rows: list[dict]) -> None:
    rows = [row for row in rows if row is not None]
    if not rows:
        return
    names = list(rows[0]) + sorted({key for row in rows for key in row} - set(rows[0]))
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def load(sample: Sample, reading: str, records: list[dict] | None = None):
    """Main-table records and their questions; a shifted question gets its own id and remapped truth."""
    questions = facts(sample)
    records = list(Store(sample.run / "answers" / "main.jsonl").all()) if records is None else records
    kept = []
    for row in records:
        if row.get("status", "passed") != "passed":
            continue
        if row.get("variant") == "shift":
            key = row["question_id"] + "::shift"
            moved = reordered(questions[row["question_id"]])
            questions[key] = dict(questions[row["question_id"]], question_id=key, truth_letter=moved["truth_letter"], menu=moved["menu"],
                                  options=moved["options"])
            row = dict(row, question_id=key)
        kept.append(row)
    return kept, questions


def _flips(rows: list[dict], arm: str, reference: str) -> list[dict]:
    lookup = {(row["arm"], row["question_id"]): row for row in rows}
    groups = defaultdict(Counter)
    for row in rows:
        if row["arm"] != arm:
            continue
        other = lookup.get((reference, row["question_id"]))
        key = (row["kind"], row["role"])
        if other is None:
            groups[key]["unpaired"] += 1
        elif row["correct"] != other["correct"]:
            groups[key]["rescued" if row["correct"] else "lost"] += 1
        else:
            groups[key]["both-correct" if row["correct"] else "both-wrong"] += 1
        groups[key]["n"] += 1
    return [dict(kind=kind, role=role, arm=arm, **counter) for (kind, role), counter in sorted(groups.items())]


# ---------------------------------------------------------------- main table
def main_tables(records, questions, reading: str, out) -> list[str]:
    present = [arm for arm in ALL_ARMS if any(row["arm"] == arm and row["variant"] == "base" for row in records)]
    base = [row for row in records if row["variant"] == "base"]
    wide = []
    for rule in READINGS:
        binary = [row for row in flatten(base, questions, rule) if row["kind"] == "binary"]
        wide += [dict(kind="binary", reading=rule, **entry) for entry in table(binary, present, by=("role",))]
        wide += [dict(kind="binary", reading=rule, **entry) for entry in table(binary, present, by=("product",))]
    choice = [row for row in flatten(base, questions) if row["kind"] != "binary"]
    wide += [dict(reading="plan", **entry) for entry in table(choice, present, by=("role", "kind"))]
    wide += [dict(reading="plan", **entry) for entry in table(choice, present, by=("product", "kind"))]
    write_csv(out / "main_table.csv", wide)

    binary = [row for row in flatten(base, questions, reading) if row["kind"] == "binary"]
    same, moves = [], []
    for reference in REFERENCES:
        for arm in present:
            if arm == reference:
                continue
            same += [dict(reference=reference, **entry) for entry in _flips(binary, arm, reference)]
            same += [dict(reference=reference, **entry) for entry in _flips(choice, arm, reference)]
            for role, matrix in transitions(choice, reference, arm).items():
                for before, targets in matrix.items():
                    for after, n in targets.items():
                        moves.append(dict(reference=reference, arm=arm, role=role, **{"from": before}, **{"to": after}, n=n))
    write_csv(out / "same_question.csv", same)
    write_csv(out / "choice_transitions.csv", moves)
    both = defaultdict(dict)
    for row in choice:
        if row["role"] == "visible":
            both[row["arm"]][row["view_id"], row["kind"]] = row["correct"]
    summary = []
    for arm in present:
        # Only views asked both a type and a location question enter; three visible items have no location question.
        views = sorted({view for view, _ in both[arm] if (view, "type") in both[arm] and (view, "location") in both[arm]})
        if not views:
            continue
        types = [both[arm][view, "type"] for view in views]
        locations = [both[arm][view, "location"] for view in views]
        summary.append(dict(arm=arm, views=len(views), both_correct=sum(a and b for a, b in zip(types, locations)),
                            type_only=sum(a and not b for a, b in zip(types, locations)),
                            location_only=sum(not a and b for a, b in zip(types, locations)),
                            neither=sum(not a and not b for a, b in zip(types, locations))))
    write_csv(out / "both_correct.csv", summary)
    return present


def digest(out, present: list[str], reading: str) -> None:
    """One line per arm: correct/n by role and kind, binary read with the accepted rule."""
    if not (out / "main_table.csv").exists():
        print("no main-table records yet")
        return
    with open(out / "main_table.csv", newline="") as stream:
        wide = list(csv.DictReader(stream))

    def cell(arm, rule, kind, role):
        for row in wide:
            if row["arm"] == arm and row["reading"] == rule and row["kind"] == kind and row.get("role") == role:
                extra = f", fa {row['false_alarms']}" if kind == "binary" and role == "normal" else f", miss {row['misses']}" if kind == "binary" else ""
                return f"{row['correct']}/{row['n']}{extra}"
        return "-"

    lines = ["arm | binary normal | binary visible | type normal | type visible | location normal | location visible"]
    lines += [" | ".join([arm] + [cell(arm, reading, "binary", role) for role in ROLES]
                         + [cell(arm, "plan", kind, role) for kind in ("type", "location") for role in ROLES]) for arm in present]
    text = "\n".join(lines)
    (out / "digest.txt").write_text(f"binary reading: {reading}\n{text}\n")
    print(text)


# ---------------------------------------------------------------- selections (directions 1, 3, 8)
def _coverage(item: dict) -> list[float]:
    return [float(value) for row in item["coverage"] for value in row]


def _defect(selection, item: dict) -> dict:
    coverage, (chosen, order) = _coverage(item), selection
    return dict(recall=sum(coverage[c] for c in chosen) / sum(coverage), any=any(coverage[c] > 0 for c in chosen),
                top=bool(order) and coverage[order[0]] > 0, cells=sum(coverage[c] > 0 for c in chosen))


def selections(records, sample: Sample, out, reading: str) -> None:
    cells = defaultdict(dict)
    for row in records:
        chosen = (row.get("selection") or {}).get("query_cells")
        if row["variant"] == "base" and row["arm"] in SELECT_ARMS and row["kind"] == "binary" and chosen is not None:
            cells[row["view_id"]][row["arm"]] = (set(chosen), list(row["selection"].get("order", [])))
    if not cells:
        return
    views = sorted(cells)

    def group(role: str, area: str = "all") -> list[str]:
        return [view for view in views if (role == "all" or sample.items[view]["role"] == role)
                and (area == "all" or sample.items[view]["area_bin"] == area)]

    overlap = []
    for a in SIGNAL_ARMS:
        for b in SIGNAL_ARMS:
            if a >= b:
                continue
            for role in ("all", *ROLES):
                common = [len(cells[v][a][0] & cells[v][b][0]) for v in group(role) if a in cells[v] and b in cells[v]]
                if common:
                    overlap.append(dict(a=a, b=b, role=role, items=len(common), common=round(sum(common) / len(common), 2)))
    write_csv(out / "selection_overlap.csv", overlap)
    exchange, per_item = [], {}
    for reference in ("q16-global", "div"):
        for arm in SELECT_ARMS:
            if arm == reference:
                continue
            for role in ROLES:
                used = [v for v in group(role) if reference in cells[v] and arm in cells[v]]
                if used:
                    mean = sum(len(cells[v][reference][0] & cells[v][arm][0]) for v in used) / len(used)
                    exchange.append(dict(arm=arm, reference=reference, role=role, items=len(used), common=round(mean, 2),
                                         added=round(72 - mean, 2), yielded=round(72 - mean, 2)))
            for view in group("all"):
                if reference in cells[view] and arm in cells[view]:
                    shared = cells[view][reference][0] & cells[view][arm][0]
                    per_item.setdefault(view, {})[f"{arm}|{reference}"] = dict(
                        common=sorted(shared), added=sorted(cells[view][arm][0] - shared),
                        yielded=sorted(cells[view][reference][0] - shared))
    write_csv(out / "selection_exchange.csv", exchange)
    write_json(out / "selection_cells_per_item.json", per_item)
    reach, hits = [], defaultdict(Counter)
    for arm in SIGNAL_ARMS:
        for area in ("tiny", "larger", "all"):
            used = [v for v in group("visible", area) if arm in cells[v]]
            if used:
                found = [_defect(cells[v][arm], sample.items[v]) for v in used]
                reach.append(dict(arm=arm, area_bin=area, items=len(used),
                                  **{name: round(sum(f[name] for f in found) / len(found), 4) for name in ("recall", "any", "top", "cells")}))
    write_csv(out / "defect_reach.csv", reach)
    for row in records:
        chosen = (row.get("selection") or {}).get("query_cells")
        if (row["variant"] == "base" and row["arm"] in SIGNAL_ARMS and row["kind"] == "binary" and row["role"] == "visible"
                and chosen is not None):
            hit = _defect(cells[row["view_id"]][row["arm"]], sample.items[row["view_id"]])["any"]
            yes = binary_reading(row["answer"], reading) == "Yes"
            hits[row["arm"]][f"{'defect-cell-selected' if hit else 'defect-cell-missed'} -> {'Yes' if yes else 'No'}"] += 1
    write_json(out / "defect_reach_and_answer.json", {arm: dict(counter) for arm, counter in sorted(hits.items())})


# ---------------------------------------------------------------- attention (direction 5)
def attention(sample: Sample, out) -> None:
    totals = defaultdict(list)
    for host in ("qwen", "ad"):
        for path in sorted((sample.run / "answers" / "attention").glob(f"{host}-base-*.pt")):
            record = torch.load(path, weights_only=True)
            for reader in READERS:
                if record.get(reader) is None:
                    continue
                for slot, mass in record["mass"][reader].items():
                    for low, high in BANDS:
                        totals[host, record["kind"], record["role"], reader, slot, f"{low}-{high}"].append(
                            (float(mass[low - 1:high].sum()), record["slot_rows"][slot]))
    write_csv(out / "attention.csv", [dict(
        zip(("model", "kind", "role", "reader", "slot", "band"), key), questions=len(values),
        rows_per_slot=values[0][1], mean_mass=round(sum(mass for mass, _ in values) / len(values), 5),
        mean_mass_per_row=round(sum(mass for mass, _ in values) / len(values) / values[0][1], 8)) for key, values in sorted(totals.items())])


# ---------------------------------------------------------------- merger (direction 3)
def merger_distances(sample: Sample, out) -> None:
    """Direction 3: how the first 72 cells change between the three distances measured at the same position."""
    feats = Features(sample.run)
    names = dict(subblock=lambda data: data["dev"][TAPS.index(32)], concat=lambda data: data["concat_dev"],
                 merger=lambda data: data["merger_dev"])
    rows = []
    for model in ("qwen", "ad"):
        if not feats.index[model]:
            continue
        per_view = {}
        for entry in feats.index[model].values():
            data = feats.get(model, entry["view_id"])
            per_view[entry["view_id"]] = dict(role=entry["role"], **{name: signals.topk_stable(pick(data), CELLS)
                                                                     for name, pick in names.items()})
        for a, b in combinations(names, 2):
            for role in ("all", *ROLES):
                used = [view for view, found in per_view.items() if role == "all" or found["role"] == role]
                if not used:
                    continue
                common = [len(set(per_view[v][a][:72]) & set(per_view[v][b][:72])) for v in used]
                shift = [sum(abs(order_a.index(cell) - order_b.index(cell)) for cell in order_a[:72]) / 72
                         for order_a, order_b in ((per_view[v][a], per_view[v][b]) for v in used)]
                rows.append(dict(model=model, first=a, second=b, role=role, items=len(used),
                                 common72=round(sum(common) / len(common), 2), mean_rank_shift_of_first72=round(sum(shift) / len(shift), 2)))
    write_csv(out / "merger_distances.csv", rows)


# ---------------------------------------------------------------- score-only read-out of choice questions
def truth_rank(records, questions, out) -> None:
    """Visible choice questions: rank of the truth among the concrete options by candidate score, no-defect option removed."""
    rows = []
    for row in records:
        if row["variant"] != "base" or row["kind"] == "binary" or row["role"] != "visible":
            continue
        found = rank_of_truth(row["scores"], questions[row["question_id"]])
        if found:
            rows.append(dict(arm=row["arm"], kind=row["kind"], rank=found["rank"], of=found["of"], margin=found["margin"]))
    grouped_ = defaultdict(list)
    for row in rows:
        grouped_[row["arm"], row["kind"]].append(row)
    write_csv(out / "truth_rank.csv", [dict(arm=arm, kind=kind, questions=len(items), mean_rank=round(sum(r["rank"] for r in items) / len(items), 3),
                                             truth_on_top=sum(r["rank"] == 1 for r in items),
                                             mean_margin=round(sum(r["margin"] for r in items) / len(items), 4))
                                        for (arm, kind), items in sorted(grouped_.items())])


# ---------------------------------------------------------------- variants (direction 8)
def variants(records, questions, reading: str, out) -> None:
    rows = []
    for variant, kinds in (("r2", ("binary",)), ("shift", ("type", "location"))):
        flat = flatten([row for row in records if row["variant"] in ("base", variant) and row["small_batch"]], questions, reading)
        base = {(row["arm"], row["view_id"], row["kind"]): row for row in flat if row["variant"] == "base"}
        seen = defaultdict(Counter)
        for row in flat:
            other = base.get((row["arm"], row["view_id"], row["kind"])) if row["variant"] == variant and row["kind"] in kinds else None
            if other is not None:
                counter = seen[row["arm"], row["kind"]]
                counter["n"] += 1
                def meaning(entry):
                    if entry["kind"] == "binary":
                        return entry["parsed"]
                    return questions[entry["question_id"]]["menu"].get(entry["parsed"])
                counter["same_letter_or_token"] += row["parsed"] == other["parsed"]
                counter["same_answer"] += row["valid"] and other["valid"] and meaning(row) == meaning(other)
                counter["rescued"] += row["correct"] and not other["correct"]
                counter["lost"] += other["correct"] and not row["correct"]
                counter["base_correct"] += other["correct"]
                counter["variant_correct"] += row["correct"]
        rows += [dict(variant=variant, arm=arm, kind=kind, **counter) for (arm, kind), counter in sorted(seen.items())]
    write_csv(out / "variants.csv", rows)


# ---------------------------------------------------------------- small-batch interventions
def _short(view: str) -> str:
    return "/".join(view.split("/")[3:])[:40]


def nested(sample: Sample, out) -> list[str]:
    done = []
    for model in ("qwen", "ad"):
        path = sample.run / "answers" / f"nested-{model}.jsonl"
        if not path.exists():
            continue
        rows = list(Store(path).all())
        for row in rows:
            if row["arm"] == "d7-gradxact":
                q = sample.by_question[row["key"][2]]
                row.update(view_id=q["view_id"], role=q["role"])
        for test in TESTS:
            part = [row for row in rows if row["arm"] == test]
            if not part:
                continue
            done.append(f"{model}:{test}")
            if test == "d2-swap":
                table_ = [dict(pair=row["key"][2][:12], product=row["product"], setting=row["setting"], cell=row["cell"],
                               input_change=f"{row['input_change']:.4g}", identity_exact=row["identity_exact"],
                               **{f"{side}_{name}": f"{row[side][name]:.3g}" for side in ROLES for name in
                                  ("swapped", "inside_mean", "inside_max", "outside_mean", "outside_max")},
                               outside_above_1e3=f"{row['normal']['outside_above_1e3']}/{row['visible']['outside_above_1e3']}",
                               output_over_input="/".join("na" if row["output_over_input"][side] is None else f"{row['output_over_input'][side]:.3g}"
                                                         for side in ("a", "b")),
                               seconds=row["seconds"]) for row in part]
            elif test == "d4-replace":
                table_ = [dict(view=_short(row["view_id"]), role=row["role"], setting=row["setting"], n_cells=row["n_cells"],
                               rows_changed=row["rows"]["changed"], rows_cos_mean=f"{row['rows']['cos_mean']:.3g}",
                               rows_cos_max=f"{row['rows']['cos_max']:.3g}", yes=f"{row['scores']['Yes']:.4f}",
                               no=f"{row['scores']['No']:.4f}", delta=row["delta"], answer=row["answer"]["text"],
                               distinguishable=row["distinguishable"], endpoint_rows_exact=row["endpoint"]["rows_exact"],
                               seconds=row["seconds"]) for row in part]
            elif test == "d6-block":
                table_ = [dict(view=_short(row["view_id"]), role=row["role"], setting=row["setting"], target=row["selection"]["target"],
                               n_cells=len(row["selection"]["cells"]), layers="-".join(map(str, row["selection"]["layers"])),
                               blocked_total=f"{row['blocked_total']:.3g}", delta=row["delta"], changed=row["changed"],
                               yes=f"{row['scores']['Yes']:.4f}", no=f"{row['scores']['No']:.4f}", seconds=row["seconds"]) for row in part]
            elif test == "d7-gradxact":
                table_ = [dict(view=_short(row["view_id"]), role=row["role"], target=row["target"],
                               target_logprob=f"{row['target_logprob']:.4f}", target_matches_answer=row["target_matches_answer"],
                               **{f"{name}_{stat}": stats[stat] if stat == "spearman" else stats["overlap"][stat]
                                  for name, stats in row["comparisons"].items() for stat in ("spearman", "4", "72")},
                               repeat_spearman=(row.get("repeat") or {}).get("spearman"),
                               repeat_top72=((row.get("repeat") or {}).get("overlap") or {}).get("72"),
                               seconds=row["seconds"], peak_alloc_mib=row["peak_alloc_mib"]) for row in part]
            else:
                table_ = [dict(view=_short(row["view_id"]), role=row["role"], A=row["plan"]["A"], B=row["plan"]["B"], U=row["plan"]["U"],
                               V=row["plan"]["V"], dropped=row["plan"]["dropped"], rank_A_in_global=row["plan"]["ranks"]["A_in_global"],
                               rank_B_in_ad_compare=row["plan"]["ranks"]["B_in_ad_compare"], match_error_U=row["plan"]["match"]["U"]["objective"],
                               match_error_V=row["plan"]["match"]["V"]["objective"],
                               **{f"margin_{name}": round(value, 4) for name, value in row["margins"].items()},
                               **{f"margin_{name}": round(value, 4) for name, value in row["reference"].items()},
                               **{f"effect_{name}": value for name, value in row["effects"].items()},
                               interaction=row["interaction"]) for row in part if row["setting"] == "summary" and "margins" in row]
            write_csv(out / f"{test}_{model}.csv", table_)
    return done


# ---------------------------------------------------------------- timing and resources
def timing(sample: Sample, out) -> dict:
    events = [json.loads(line) for line in (sample.run / "logs" / "timing.jsonl").open() if line.strip()]
    stages, opened = [], defaultdict(list)
    for event in events:
        if event["event"] == "start":
            opened[event["pid"]].append(event)
        elif opened.get(event["pid"]):
            start = opened[event["pid"]].pop(0)
            stages.append(dict(name=start["name"], gpus=",".join(start.get("gpus", [])), status=event["status"], start=start["t"][:19],
                               end=event["t"][:19], seconds=event["seconds"], peak_alloc_mib=event.get("peak_alloc_mib"),
                               counts=json.dumps(event["counts"], sort_keys=True), notes=json.dumps(event["notes"], ensure_ascii=False)[:200]))
    stages += [dict(name=start["name"], gpus=",".join(start.get("gpus", [])), status="no-end", start=start["t"][:19], end=None,
                    seconds=None, peak_alloc_mib=None, counts="{}", notes="{}")
               for pending in opened.values() for start in pending]
    stages.sort(key=lambda stage: stage["start"])
    write_csv(out / "timing_stages.csv", stages)
    sizes = {name: sum(os.path.getsize(os.path.join(root, file)) for root, _, files in os.walk(sample.run / name) for file in files)
             for name in sorted(os.listdir(sample.run)) if (sample.run / name).is_dir()}
    gpus = defaultdict(lambda: dict(samples=0, all_users_util_seconds=0.0, own_seconds=0.0, own_samples=0,
                                    max_own_mib=0, max_used_mib=0))
    samples_path = sample.run / "logs" / "gpu-samples.jsonl"
    if samples_path.exists():
        previous = {}
        with samples_path.open() as stream:
            for line in stream:
                row = json.loads(line)
                for index, gpu in row.get("gpus", {}).items():
                    if index not in ("6", "7"):
                        continue
                    stats = gpus[index]
                    span = min(60.0, max(0.0, row["t"] - previous.get(index, row["t"])))
                    stats["all_users_util_seconds"] += gpu["util"] / 100 * span
                    stats["own_seconds"] += span if gpu["mine"] else 0.0
                    previous[index] = row["t"]
                    stats["samples"] += 1
                    stats["own_samples"] += bool(gpu["mine"])
                    stats["max_own_mib"] = max(stats["max_own_mib"], sum(p["mib"] for p in gpu["mine"]))
                    stats["max_used_mib"] = max(stats["max_used_mib"], gpu["used_mib"])
    gpu_stages = [stage for stage in stages if stage["gpus"] in ("6", "7") and stage["status"] == "passed"]
    by_name = lambda jobs: {name: round(sum(stage["seconds"] for stage in jobs if stage["name"] == name), 1)
                            for name in sorted({stage["name"] for stage in jobs})}
    overview = dict(
        run_id=sample.run.name, written_at=now(), stages=len(stages),
        failed_or_interrupted=[dict(name=stage["name"], start=stage["start"], status=stage["status"]) for stage in stages if stage["status"] != "passed"],
        gpu_stage_seconds=round(sum(stage["seconds"] for stage in gpu_stages), 1), gpu_stage_seconds_by_name=by_name(gpu_stages),
        cpu_stage_seconds_by_name=by_name([stage for stage in stages if not stage["gpus"] and stage["status"] == "passed"]),
        gpu_span=dict(first=min((stage["start"] for stage in stages if stage["gpus"] in ("6", "7")), default=None),
                      last=max((stage["end"] for stage in gpu_stages), default=None)),
        sampled=dict(gpus), run_dir_bytes=sizes, run_dir_total_gib=round(sum(sizes.values()) / 2**30, 3),
        disk_free_gib=round(os.statvfs(sample.run).f_bavail * os.statvfs(sample.run).f_frsize / 2**30, 1))
    write_json(out / "timing_overview.json", overview)
    return overview


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    sample = Sample()
    out = sample.run / "summary"
    out.mkdir(exist_ok=True)
    rule_path = sample.run / "acceptance" / "parse-rule.json"
    rule = json.loads(rule_path.read_text()) if rule_path.exists() else {}
    reading = rule.get("primary") or PRIMARY
    if not rule.get("primary"):
        print(f"WARNING: the binary reading rule is not decided yet ({'no parse-rule.json' if not rule else 'small batch incomplete'}); "
              f"tables use '{PRIMARY}' provisionally")
    records, questions = load(sample, reading)
    present = main_tables(records, questions, reading, out)
    selections(records, sample, out, reading)
    merger_distances(sample, out)
    attention(sample, out)
    truth_rank(records, questions, out)
    variants(records, questions, reading, out)
    done = nested(sample, out)
    from .overlays import cases
    write_json(out / "cases.json", cases(records, reading))
    timing(sample, out)
    progress(f"summary written ({time.strftime('%H:%M:%S')}); arms {len(present)}, nested: {','.join(done) or 'none'}")
    print(f"binary reading: {reading}{' (default; no parse-rule.json yet)' if not rule_path.exists() else ''}")
    digest(out, present, reading)


if __name__ == "__main__":
    main()
