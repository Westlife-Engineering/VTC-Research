"""Everything the diagnostics report quotes, read from the acceptance files and the GPU ledger (CPU only).

Usage: diag_facts.py            -> writes records/report-facts.json and prints a compact summary

No number in the report is typed by hand from a log: it comes from an ``acceptance.json`` next to the
attempt, from the ledger, or from another record under ``records/``. ``diag_report_tables.py --check``
compares the report with this record.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import diag_common as common

HERE = Path(__file__).resolve().parent
RUNS = common.RUNS
LEDGER = RUNS / "diag-gpu-ledger.jsonl"
REFCOCO_UNITS = ("diag-refcoco-cdpruner", "diag-refcoco-visionzip", "diag-refcoco-cdpruner-control",
                 "diag-refcoco-visionzip-control", "diag-refcoco-cdpruner-rpme", "diag-refcoco-visionzip-clip",
                 "diag-refcoco-cdpruner-sparse-recheck", "diag-refcoco-visionzip-rpme-recheck",
                 "diag-refcoco-cdpruner-gap", "diag-refcoco-cdpruner-tail", "diag-refcoco-visionzip-gap",
                 "diag-refcoco-visionzip-tail", "diag-refcoco-cdpruner-clip", "diag-refcoco-visionzip-sparse",
                 "diag-refcoco-cdpruner-shuffle", "diag-refcoco-visionzip-shuffle",
                 "diag-refcoco-cdpruner-spread", "diag-refcoco-visionzip-spread",
                 "diag-refcoco-cdpruner-uniform", "diag-refcoco-visionzip-uniform",
                 "diag-refcoco-visionzip-anchors")
SCIENCEQA_UNITS = ("diag-scienceqa-vanilla-crop", "diag-scienceqa-vanilla-pad", "diag-scienceqa-vanilla-pad-eager",
                   "diag-scienceqa-vanilla-crop-eager", "diag-scienceqa-vanilla-crop-recheck",
                   "diag-scienceqa-official", "diag-scienceqa-official-eager", "diag-scienceqa-square-eager")
RECORDS = ("refcoco-sample.json", "scienceqa-prep.json", "scienceqa-official-prep.json", "scienceqa-square-prep.json",
           "diagnostics-analysis.json", "scienceqa-protocol-variants.json", "refcoco-position-matrix.json",
           "position-selftest.json", "anchors-selftest.json", "acceptance-regression.json", "original-methods.json")
# the anchor-only control unit run after the third review (20:45 on 2026-12-06)
ANCHOR_UNIT = "refcoco-visionzip-anchors"
# the six control units appended after the second review (18:52-19:41)
APPENDED_UNITS = {"refcoco-cdpruner-shuffle", "refcoco-visionzip-shuffle", "refcoco-cdpruner-spread",
                  "refcoco-visionzip-spread", "refcoco-cdpruner-uniform", "refcoco-visionzip-uniform"}
CODE = ("diag_entry.py", "diag_common.py", "diag_run.py", "diag_resume.py", "diag_prepare_refcoco.py",
        "diag_plan_refcoco.py", "diag_prepare_scienceqa.py", "diag_fix_scienceqa_subset.py", "diag_restate.py",
        "diag_accept_refcoco.py", "diag_accept_scienceqa.py", "diag_accept_official.py", "diag_accept_square.py",
        "diag_prepare_official.py", "diag_prepare_square.py", "diag_analysis.py", "diag_decompose.py",
        "diag_matrix.py", "diag_selftest_positions.py", "diag_selftest_anchors.py", "diag_accept_regression.py",
        "diag_facts.py", "diag_report_tables.py", "diag_original_methods.py")


def stamp(seconds):
    return time.strftime("%H:%M:%S", time.localtime(seconds))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ledger_rows():
    return [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()] if LEDGER.exists() else []


def attempts(unit):
    """Every attempt directory of a unit with its started/done metadata."""
    out = []
    for path in sorted((RUNS / unit).glob("*/")):
        if not (path / "started.json").exists():
            continue
        started = json.loads((path / "started.json").read_text())
        done = json.loads((path / "done.json").read_text()) if (path / "done.json").exists() else {}
        out.append((path, started, done))
    return out


def attempt_meta(path, started, done, rows):
    """Placement, time and code of one attempt; an attempt without done.json is still running."""
    entry = next((e for e in rows if e.get("attempt") == str(path)), {})
    end = done.get("ended") or entry.get("ended")
    seconds = done.get("gpu_seconds")
    if seconds is None:
        seconds = entry.get("gpu_seconds")
    tail = path.name.rsplit("-", 1)[-1]  # the attempt name carries the launch time in nanoseconds
    begin = done.get("started") or entry.get("started") or (int(tail) / 1e9 if tail.isdigit() else None)
    trace = entry.get("trace") or (f"{done['diag_trace_lines']}/{done.get('expected_trace_lines')}" if "diag_trace_lines" in done else None)
    cotenancy = done.get("cotenancy") or {}
    return dict(
        path=str(path), name=path.name, tag=started["tag"], state=done.get("state", entry.get("state", "no done.json")),
        cards=started["cards"], split=started["split"], foreign_at_launch=started["foreign_at_launch"],
        started=stamp(begin) if begin else None, ended=stamp(end) if end else None, trace=trace,
        wall_minutes=round(done["wall_seconds"] / 60, 2) if done.get("wall_seconds") else None,
        gpu_hours=round(seconds / 3600, 4) if seconds is not None else None,
        cotenancy_samples=cotenancy.get("samples"), cotenancy_with_foreign=cotenancy.get("samples_with_foreign_process"),
        limit=done.get("limit"), code=dict(started.get("code") or {}), snapshot=snapshot_status(path, started.get("code") or {}),
        **log_facts(path))


def log_facts(path):
    """Two things an attempt's run.log records: the text-only probe of an eager load, and a load stopped by
    the accepted entry's free-memory floor (a co-tenant's process had reached one of the cards)."""
    log, out = path / "run.log", dict(probe=None, floor_abort=False)
    if not log.exists():
        return out
    with log.open(errors="replace") as handle:
        for line in handle:
            if '"stage": "attention"' in line and out["probe"] is None:
                out["probe"] = json.loads(line[line.index("{"):])
            if "GPU free-memory floor" in line:
                out["floor_abort"] = True
    return out


def snapshot_status(path, code):
    """Is the code copy next to the attempt the code that was launched? (equal / differs / missing per file)"""
    out = {}
    for name, launched in code.items():
        copy = path / "code" / name
        if not copy.exists():
            out[name] = "missing"
        else:
            out[name] = "equal" if sha(copy) == launched else "differs"
    return out


def refcoco_unit(unit, rows):
    accepted, meta = None, []
    for path, started, done in attempts(unit):
        meta.append(attempt_meta(path, started, done, rows))
        if (path / "acceptance.json").exists() and "-pre-" not in path.name:
            accepted = path
    if accepted is None:
        return dict(attempts=meta, accepted=None), None
    a = json.loads((accepted / "acceptance.json").read_text())
    positions = a["positions"]["intervention"]
    return dict(attempts=meta, accepted=str(accepted), mode=a["mode"], arm=a["arm"], problems=len(a["problems"]),
                overall=a["overall"], strata=a["strata"], bootstrap=a["bootstrap"], largest_index=a["largest_index"],
                same_session_control=a["coverage"].get("same_session_control"),
                replay=dict(expressions=a["coverage"]["replay_expressions"], problems=a["coverage"]["replay_problems"]),
                positions={k: positions[k] for k in ("rows", "visual_min", "visual_max", "text_after_image_starts_at",
                                                     "decode_position_rule", "visual_positions_monotone_in_every_row",
                                                     "tokens", "tokens_at_own_position", "mean_offset_from_own_position")
                           if k in positions},
                acceptance_script=a.get("acceptance_script"),
                anchors=dict(a["anchors"], paired=a["anchors"]["paired"]) if "anchors" in a else None,
                used_attempts=[x["path"] for x in a["attempts"]],
                accepted_attempts=[dict(path=x["path"], cards=x["cards"], split=x["split"],
                                        wall_minutes=round(x["wall_seconds"] / 60, 2),
                                        gpu_hours=round(x["gpu_seconds"] / 3600, 4), state=x["state"])
                                   for x in a["attempts"]]), a


def scienceqa_unit(unit, rows):
    accepted, meta = None, []
    for path, started, done in attempts(unit):
        meta.append(attempt_meta(path, started, done, rows))
        if (path / "acceptance.json").exists() and "-pre-" not in path.name:
            accepted = path
    if accepted is None:
        return dict(attempts=meta, accepted=None), None
    a = json.loads((accepted / "acceptance.json").read_text())
    out = dict(attempts=meta, accepted=str(accepted), mode=a.get("mode"), attention=a.get("attention"),
               problems=len(a["problems"]))
    if "questions" in a:  # official question text, or the square questions
        out.update(questions=a["questions"], complete=a.get("complete"), parser_disagreements=a.get("parser_disagreements"),
                   overall=a.get("overall"), by_shape=a.get("by_shape"), same_answer_as_archive=a.get("same_answer_as_archive"),
                   changed=len(a.get("changed") or []), correct=a.get("correct"), official_correct=a.get("official_correct"),
                   archived_correct=a.get("archived_correct"), used_attempts=[x["path"] for x in a["attempts"]])
    else:
        out.update(kind=a["kind"], overall=a["overall"], by_shape=a["by_shape"], identity=a["same_session_control"],
                   limit_hits=a["coverage"]["hit_16_token_limit"], crop_minus_pad_pp=a["crop_minus_pad_pp"],
                   crop_minus_historical=a["crop_minus_historical_66_8"],
                   used_attempts=[x["path"] for x in a["attempts"]])
    return out, a


def ledger_summary():
    """GPU time of every ledger entry, by unit; the formal attempts that passed are listed separately."""
    rows = ledger_rows()
    by_unit = {}
    for r in rows:
        g = by_unit.setdefault(r["unit"], dict(entries=0, gpu_seconds=0.0, formal_passed=0.0, states={}))
        g["entries"] += 1
        g["gpu_seconds"] += r["gpu_seconds"]
        key = f"{r['tag']}:{r['state']}"
        g["states"][key] = g["states"].get(key, 0) + 1
        if r["tag"] == "formal" and r["state"] == "passed":
            g["formal_passed"] += r["gpu_seconds"]
    appended = sum(r["gpu_seconds"] for r in rows if r["unit"] in APPENDED_UNITS)
    control = sum(r["gpu_seconds"] for r in rows if r["unit"] == ANCHOR_UNIT)
    return dict(entries=len(rows), zero_gpu_rows=sum(1 for r in rows if not r["gpu_seconds"]),
                gpu_hours=round(sum(r["gpu_seconds"] for r in rows) / 3600, 4),
                gpu_hours_appended_units=round(appended / 3600, 4),
                gpu_hours_before_appended_units=round((sum(r["gpu_seconds"] for r in rows) - appended - control) / 3600, 4),
                gpu_hours_anchor_unit=round(control / 3600, 4),
                formal_passed_hours=round(sum(r["gpu_seconds"] for r in rows if r["tag"] == "formal" and r["state"] == "passed") / 3600, 4),
                first=stamp(min(r["started"] for r in rows)), last=stamp(max(r["ended"] for r in rows)),
                units={u: dict(entries=g["entries"], gpu_hours=round(g["gpu_seconds"] / 3600, 4),
                               formal_passed_hours=round(g["formal_passed"] / 3600, 4), states=g["states"])
                       for u, g in sorted(by_unit.items())})


def main():
    rows = ledger_rows()
    out = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), refcoco={}, scienceqa={}, ledger=ledger_summary(),
               files={name: sha(HERE / name) for name in CODE if (HERE / name).exists()},
               records={name: sha(common.RECORDS / name) for name in RECORDS if (common.RECORDS / name).exists()})
    accepted = {}
    for unit in REFCOCO_UNITS + SCIENCEQA_UNITS:
        if not (RUNS / unit).exists():
            continue
        is_refcoco = unit.startswith("diag-refcoco")
        info, a = (refcoco_unit if is_refcoco else scienceqa_unit)(unit, rows)
        out["refcoco" if is_refcoco else "scienceqa"][unit] = info
        if a is not None:
            accepted[unit] = a
    for name in ("diagnostics-analysis", "scienceqa-protocol-variants", "refcoco-position-matrix", "anchors-selftest",
                 "position-selftest", "acceptance-regression", "original-methods"):
        if (common.RECORDS / f"{name}.json").exists():
            out[name] = json.loads((common.RECORDS / f"{name}.json").read_text())
    # the standard UNC val the frozen subset was drawn from must be the one the archived predictions were re-scored on
    if (common.RECORDS / "refcoco-sample.json").exists():
        out["population"] = json.loads((common.RECORDS / "refcoco-sample.json").read_text())["population"]
    if "original-methods" in out and out.get("population", {}).get("multiset_sha256") != out["original-methods"]["refcoco"]["unc_members_sha256"]:
        raise SystemExit("the frozen subset and the re-scored archive are not members of the same standard UNC val")
    out["accepted_problems"] = {u: len(a["problems"]) for u, a in accepted.items()}
    # GPU time of the formal attempts an acceptance used, per diagnostic; everything else is smokes, failed and restated tries
    used = {}
    for group, key in (("refcoco", "cdpruner"), ("refcoco", "visionzip"), ("scienceqa", "scienceqa")):
        hours = [a["gpu_hours"] or 0.0 for unit, info in out[group].items()
                 if (key in unit if group == "refcoco" else True) for a in info["attempts"] if a["path"] in info.get("used_attempts", [])]
        used[key] = dict(attempts=len(hours), gpu_hours=round(sum(hours), 4))
    out["ledger"]["accepted"] = used
    out["floor_aborts"] = sorted(a["name"] for info in list(out["refcoco"].values()) + list(out["scienceqa"].values())
                                 for a in info["attempts"] if a["floor_abort"])
    out["accepted_count"] = len(accepted)
    (common.RECORDS / "report-facts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"accepted attempts with an acceptance record: {len(accepted)}; problems {out['accepted_problems']}")
    print(f"ledger: {out['ledger']['entries']} entries, {out['ledger']['gpu_hours']} GPU h "
          f"(formal passed {out['ledger']['formal_passed_hours']}), {out['ledger']['first']} to {out['ledger']['last']}")
    for group in ("refcoco", "scienceqa"):
        for unit, info in out[group].items():
            if info.get("accepted"):
                o = info.get("overall") or {}
                print(f"{unit:40s} accepted {Path(info['accepted']).name} problems {info['problems']} "
                      f"mode {info.get('mode')} {info.get('attention') or info.get('kind') or ''} "
                      f"correct {o.get('intervention_correct', o.get('crop_correct', info.get('correct')))}")
            else:
                print(f"{unit:40s} not accepted; attempts {[(m['name'][:15], m['state']) for m in info['attempts']]}")


if __name__ == "__main__":
    sys.exit(main())
