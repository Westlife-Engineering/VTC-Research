"""Acceptance and paired scoring of the ScienceQA-IMG centre-crop run (CPU only).

Usage: diag_accept_scienceqa.py <attempt> [<attempt> ...] [--partial]

Control = the accepted Vanilla padding predictions of this round; crop = the new run on the
non-square images, with square images reusing the control only where both paths feed bit-identical
pixel tensors to the vision tower. Documents flagged ``replay`` (smoke plans) are first generated
with the padding path so that the placement can be checked against the archive.

Supplementary units (``control``: the padding path run again; ``+eager``: the eager attention of the
2023 stack): every new answer is compared with the archive and the differences are listed, not
flagged, because they are the measurement. With the SDPA attention a replayed document must still
equal the archive.

Several attempts are accepted when the run was interrupted and continued; without ``--partial`` they
must cover the 1,750 run documents exactly and ``acceptance.json`` / ``paired.jsonl`` are written.
With ``--partial`` any plan is checked on its own and the result goes to ``check.json``.
"""

import json
import sys
from pathlib import Path

import diag_common as common

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "audit"))

import common as audit  # noqa: E402  (native re-scoring helpers of the accepted audits)

TASK = "scienceqa_img"
N = 2017
RUN_DOCUMENTS = 1750
PAD_BASELINE = 1401 / N
HISTORICAL = 0.668
LAYERS = {"0", "16", "31"}
CONTROL = common.RUNS / "full-scienceqa/vanilla/quality-scienceqa_img"


def load(path):
    """Trace rows, samples and lmms results of one attempt. A failed attempt may end mid-line."""
    path = Path(path)
    done = json.loads((path / "done.json").read_text())
    plan = json.loads(Path(done["plan"]).read_text())
    trace, truncated = [], 0
    file = path / "diag-trace.jsonl"
    if file.exists():
        pieces = file.read_text(encoding="utf-8").split("\n")
        for n, line in enumerate(pieces):
            if not line.strip():
                continue
            try:
                trace.append(json.loads(line))
            except json.JSONDecodeError:
                if n != len(pieces) - 1 or done["state"] == "passed":
                    raise
                truncated += 1
    sample_files, result_files = sorted(path.glob("*_samples_*.jsonl")), sorted(path.glob("*_results.json"))
    if done["state"] == "passed" and (len(sample_files) != 1 or len(result_files) != 1):
        raise ValueError(f"{path}: a passed attempt needs one samples file and one results file")
    return dict(
        path=path, done=done, plan=plan, trace=trace, truncated_lines=truncated,
        samples={int(r["doc_id"]): r for r in common.lines(sample_files[0])} if len(sample_files) == 1 else {},
        results=json.loads(result_files[0].read_text()) if len(result_files) == 1 else None)


def summary(ids, correct):
    if not ids:
        return None
    n = len(ids)
    right = sum(correct[i]["crop"] for i in ids)
    base = sum(correct[i]["pad"] for i in ids)
    return dict(documents=n, crop_correct=right, pad_correct=base, crop_acc=100 * right / n, pad_acc=100 * base / n,
                crop_minus_pad=100 * (right - base) / n,
                wrong_to_right=sum(not correct[i]["pad"] and correct[i]["crop"] for i in ids),
                right_to_wrong=sum(correct[i]["pad"] and not correct[i]["crop"] for i in ids),
                answers_changed=sum(correct[i]["pad_text"] != correct[i]["crop_text"] for i in ids))


def position_problems(row, label):
    """The crop keeps the contiguous Vanilla numbering: RoPE positions and KV write indices."""
    out = []
    length = row["length"]
    if row["p"] != 35 or row["k"] != 576 or row["n_ids"] - 1 + 576 != length:
        return [f"{label}: unexpected lengths p={row['p']} k={row['k']} L={length}"]
    if row["prefill_positions"] != list(range(length)):
        out.append(f"{label}: prefill positions are not contiguous")
    if row["rope_prefill_equal"] != {layer: True for layer in LAYERS}:
        out.append(f"{label}: RoPE prefill positions differ at some layer")
    if row["cache_position_prefill"] != list(range(length)):
        out.append(f"{label}: prefill cache positions are not contiguous")
    for layer, kv in row["kv_write_prefill"].items():
        if kv["write"] != [0, length] or kv["cache_position"] != 0:
            out.append(f"{label}: prefill KV write {kv} at layer {layer}")
    if set(row["kv_write_prefill"]) != LAYERS:
        out.append(f"{label}: prefill KV write not recorded for every sampled layer")
    decode = row["decode"]
    if len(decode) != len(row["output_tokens"]) - 1:
        return out + [f"{label}: {len(decode)} decode steps for {len(row['output_tokens'])} tokens"]
    for step in decode:
        s = step["step"]
        if step["position"] != [length + s] or step["rope_layers_equal"] != {layer: True for layer in LAYERS}:
            out.append(f"{label}: decode step {s} position {step['position']} expected {[length + s]}")
        if step["cache_position"] != [length + s]:
            out.append(f"{label}: decode step {s} cache position {step['cache_position']}")
        for layer, kv in step["kv_write"].items():
            if kv["write"] != [length + s, length + s + 1] or kv["cache_position"] != length + s:
                out.append(f"{label}: decode step {s} KV write {kv} at layer {layer}")
    return out


def attempt_rows(attempt, formal, run_ids):
    """Rows of one attempt by their id in the frozen run plan, with the structural problems."""
    problems, rows, planned = [], {}, {}
    keys = list(attempt["plan"]["docs"])
    if attempt["done"]["limit"]:  # a limited (smoke) attempt evaluates only the first documents
        keys = keys[:attempt["done"]["limit"]]
    kind = attempt["done"]["mode"].split("+")[0]
    new = "crop" if kind == "crop" else "continuous"  # the pass that carries the run's answers
    for key in keys:
        pd = attempt["plan"]["docs"][key]
        j = int(pd.get("origin", int(key)))
        base = formal["docs"].get(str(j))
        if base is None or any(pd[field] != base[field] for field in ("doc", "expect")) or j not in run_ids:
            problems.append(f"{attempt['path'].name}: document {key} does not match the frozen run document {j}")
        planned[int(key)] = (j, bool(pd["replay"]) and kind == "crop")
    for row in attempt["trace"]:
        if row["subset_doc"] not in planned:
            problems.append(f"{attempt['path'].name}: unexpected trace row for document {row['subset_doc']}")
            continue
        j, replay = planned[row["subset_doc"]]
        crop = row["pass_name"] == "crop"
        if (row["pass_name"] not in {new} | ({"continuous"} if replay else set())
                or int(row.get("origin", row["subset_doc"])) != j or (crop and row.get("crop_mode") is None)):
            problems.append(f"{attempt['path'].name}: document {row['subset_doc']} has id {row.get('origin')}, "
                            f"pass {row['pass_name']} or crop mode {row.get('crop_mode')}")
            continue
        slot = (row["pass_name"], j)
        if slot in rows:
            problems.append(f"{attempt['path'].name}: duplicate {row['pass_name']} record for run document {j}")
        rows[slot] = dict(row, attempt=attempt["path"].name)
    passed = attempt["done"]["state"] == "passed"
    missing = [str(k) for k, (j, replay) in planned.items()
               if (new, j) not in rows or (replay and ("continuous", j) not in rows)]
    if passed and missing:
        problems.append(f"{attempt['path'].name}: passed without rows for documents {missing[:8]}")
    if passed and (sorted(attempt["samples"]) != sorted(planned) or attempt["results"] is None):
        problems.append(f"{attempt['path'].name}: samples or lmms results do not match the plan")
    elif passed:
        if attempt["results"]["n-samples"][attempt["plan"]["task"]]["effective"] != len(planned):
            problems.append(f"{attempt['path'].name}: lmms-eval did not score every planned document")
    return rows, problems


def check(paths, partial=False):
    attempts = [load(path) for path in paths]
    if not partial and any(a["done"]["limit"] for a in attempts):
        raise ValueError("A limited (smoke) attempt cannot contribute to the formal acceptance")
    parts = attempts[0]["done"]["mode"].split("+")
    kind, eager = parts[0], "eager" in parts
    attention = "eager" if eager else "sdpa"
    if kind not in ("crop", "control") or any(
            (a["done"]["mode"].split("+")[0], "eager" in a["done"]["mode"].split("+")) != (kind, eager)
            for a in attempts):
        raise ValueError("Attempts mix run kinds or attention implementations")
    new = "crop" if kind == "crop" else "continuous"  # control: the padding path, in the continuous pass
    record = json.loads((common.RECORDS / "scienceqa-prep.json").read_text())
    formal = json.loads((common.INPUTS / "scienceqa" / "plan.json").read_text())
    control = audit.Run(TASK, json.loads((CONTROL / "done.json").read_text()))
    if len(control.ids) != N or record["archived_vanilla"]["path"] != str(control.folder):
        raise ValueError("The archived Vanilla run differs from the preparation record")
    run_ids = {int(j): i for j, i in record["run_ids"]}
    docs = record["documents"]
    if len(run_ids) != RUN_DOCUMENTS or len(set(run_ids.values())) != RUN_DOCUMENTS:
        raise ValueError("The preparation record does not list 1,750 distinct run documents")
    by_name = {a["path"].name: a for a in attempts}
    merged, problems, repeated = {}, [], []
    for a in attempts:
        rows, found = attempt_rows(a, formal, run_ids)
        problems += found
        for slot, row in rows.items():
            if slot in merged:
                if merged[slot]["raw_text"] != row["raw_text"]:
                    problems.append(f"run document {slot[1]} differs between {merged[slot]['attempt']} and {row['attempt']}")
                repeated.append(dict(run_document=slot[1], attempts=[merged[slot]["attempt"], row["attempt"]]))
            merged[slot] = row

    correct, reused = {}, []
    wanted = sorted(run_ids) if not partial else sorted({j for _, j in merged})
    for j in wanted:
        i = run_ids[j]
        row = merged.get((new, j))
        if row is None:
            continue
        attempt, base = by_name[row["attempt"]], formal["docs"][str(j)]
        sample = attempt["samples"].get(row["subset_doc"])
        if sample is not None and (sample["input"] != control.samples[i]["input"]
                                   or sample["target"] != control.samples[i]["target"]):
            raise ValueError(f"Question/truth pairing differs for run document {j} (original {i})")
        text = row["raw_text"]
        native = audit.rescore(TASK, i, text)
        if sample is not None and native != sample["exact_match"]:
            raise ValueError(f"Native re-scoring differs for run document {j}")
        if row["inputs"]["pixels"] != base["expect"]["crop_pixels" if kind == "crop" else "pixels"]:
            problems.append(f"{j}: the tensor fed to the vision tower is not the verified {kind} tensor")
        if row.get("attention", "sdpa") != attention:
            problems.append(f"{j}: the run used attention {row.get('attention')}, not {attention}")
        for field, want in base["expect"].items():
            if field in ("crop_pixels", "pixels"):
                continue
            got = row["inputs"][field]
            if field == "size":
                got = list(got)
            if got != want or control.trace[i][field] != want:
                problems.append(f"{j}: {field} differs from the archived input")
        if control.trace[i]["pixels"] != base["expect"]["pixels"]:
            raise ValueError(f"The archived padding tensor of document {i} differs from the preparation record")
        if sample is not None and common.answer(sample) != text:
            problems.append(f"{j}: logged sample answer differs from the raw generation")
        problems += position_problems(row, f"{j}/{new}")
        if attempt["plan"]["docs"][str(row["subset_doc"])]["replay"] and kind == "crop":
            # The padding path of this round on the same question: the archived control, re-generated.
            replay = merged.get(("continuous", j))
            if replay is None:
                problems.append(f"{j}: the padding path was not replayed")
            else:
                problems += position_problems(replay, f"{j}/continuous")
                shared = {k: v for k, v in replay["inputs"].items() if k != "pixels"}
                if (shared != {k: v for k, v in row["inputs"].items() if k != "pixels"}
                        or replay["inputs"]["pixels"] != base["expect"]["pixels"]):
                    problems.append(f"{j}: replay differs from the crop pass in everything but the pixels")
                if replay["raw_text"] != common.answer(control.samples[i]) and not eager:
                    problems.append(f"{j}: replay of the padding path differs from the archive")
                if replay.get("attention", "sdpa") != attention:
                    problems.append(f"{j}: the replayed padding path used attention {replay.get('attention')}")
        if kind == "control" and text != common.answer(control.samples[i]) and attention == "sdpa":
            problems.append(f"{j}: the padding path run again differs from the archive")
        correct[i] = dict(pad=bool(control.samples[i]["exact_match"]), crop=bool(native),
                          pad_text=common.answer(control.samples[i]), crop_text=text, crop_raw=text,
                          same_as_archive=text == common.answer(control.samples[i]), attention=row.get("attention", "sdpa"),
                          crop_raw_archived="resps" in sample if sample is not None else None,
                          pad_generated=control.trace[i]["generated_tokens"], crop_generated=len(row["output_tokens"]),
                          shape=docs[i]["shape"], attempt=row["attempt"], run_document=j)
    gaps = [] if partial else [j for j in sorted(run_ids) if (new, j) not in merged]
    if gaps:
        problems.append(f"No {new} row for run documents {gaps[:12]}{'...' if len(gaps) > 12 else ''}")
    square = [i for i in range(N) if docs[i]["shape"] == "square"]
    for i in square:
        if i in correct:
            continue
        if not docs[i]["pad_equals_crop"]:
            problems.append(f"{i}: square image with different tensors was not run")
            continue
        reused.append(i)
        correct[i] = dict(pad=bool(control.samples[i]["exact_match"]), crop=bool(control.samples[i]["exact_match"]),
                          pad_text=common.answer(control.samples[i]), crop_text=common.answer(control.samples[i]),
                          crop_raw=None, crop_raw_archived=False, pad_generated=control.trace[i]["generated_tokens"],
                          crop_generated=None, shape="square", reused=True, attempt=None)
    if sum(bool(control.samples[i]["exact_match"]) for i in control.ids) != 1401:
        raise ValueError("The control arm is not the accepted 1,401/2,017 run")
    complete = len(correct) == N
    if not partial and not complete:
        problems.append(f"Only {len(correct)} of {N} questions have both arms")
    for a in attempts:  # the lmms-eval aggregate of every passed attempt against its own documents
        if a["results"] is None:
            continue
        own = [correct[run_ids[j]]["crop"] for j in run_ids if (new, j) in merged and merged[new, j]["attempt"] == a["path"].name]
        if abs(a["results"]["results"][a["plan"]["task"]]["exact_match,none"] - sum(own) / len(own)) > 1e-12:
            problems.append(f"{a['path'].name}: lmms-eval aggregate differs from the re-scored documents")

    all_ids = list(range(N)) if complete else sorted(correct)
    whitespace = [r["doc_id"] for r in record["whitespace"]["rows"] if r["doc_id"] in correct]
    nonsquare = [i for i in all_ids if i not in square]
    overall = summary(all_ids, correct)
    rerun = sorted(i for i in run_ids.values() if i in correct and not correct[i].get("reused"))
    identity = dict(
        kind=kind, attention=attention, rerun_documents=len(rerun),
        same_answer_as_archive=sum(correct[i]["same_as_archive"] for i in rerun),
        changed=[dict(doc_id=i, archived=correct[i]["pad_text"], rerun=correct[i]["crop_text"])
                 for i in rerun if not correct[i]["same_as_archive"]])
    report = dict(
        formal=not partial, path=str(attempts[0]["path"]), kind=kind, attention=attention,
        same_session_control=identity,
        attempts=[dict(path=str(a["path"]), state=a["done"]["state"], exit_code=a["done"]["exit_code"], cards=a["done"]["cards"],
                       uuids=a["done"]["uuids"], split=a["done"]["split"], gpu_seconds=a["done"]["gpu_seconds"],
                       wall_seconds=a["done"]["wall_seconds"], cotenancy=a["done"]["cotenancy"],
                       foreign_at_launch=a["done"]["foreign_at_launch"], plan=a["done"]["plan"],
                       plan_sha256=a["done"]["plan_sha256"], limit=a["done"]["limit"], code=a["done"]["code"],
                       planned_documents=len(a["plan"]["docs"]), trace_rows=len(a["trace"]),
                       truncated_lines=a["truncated_lines"], samples=len(a["samples"]),
                       generated_seconds=round(sum(r.get("generation_seconds", 0) for r in a["trace"]), 1))
                for a in attempts],
        plan_sha256=record["files"]["plan_sha256"], problems=problems, repeated_rows=repeated,
        coverage=dict(questions_with_both_arms=len(correct), complete_set=complete, run_documents=len(run_ids),
                      cropped_documents=len(run_ids) - len(gaps), missing_run_documents=len(gaps),
                      reused_square_documents=len(reused), empty_answers=sum(not r["crop_text"].strip() for r in correct.values()),
                      hit_16_token_limit=dict(pad=sum(r["pad_generated"] >= 16 for r in correct.values()),
                                              crop=sum(bool(r["crop_generated"]) and r["crop_generated"] >= 16
                                                       for r in correct.values()))),
        overall=overall, crop_minus_pad_pp=overall["crop_minus_pad"] if complete else None,
        pad_baseline_acc=100 * PAD_BASELINE, crop_acc=overall["crop_acc"] if complete else None,
        crop_minus_historical_66_8=overall["crop_acc"] - 100 * HISTORICAL if complete else None,
        # Share of the pad-to-historical distance removed by the crop (1 = lands on it, > 1 = overshoots).
        historical_gap_closed=((abs(100 * PAD_BASELINE - 100 * HISTORICAL)
                                - abs(overall["crop_acc"] - 100 * HISTORICAL))
                               / abs(100 * PAD_BASELINE - 100 * HISTORICAL)) if complete else None,
        by_shape={s: summary([i for i in all_ids if correct[i]["shape"] == s], correct) for s in common.STRATA},
        square_identity=dict(square_documents=len(square), reused=len(reused),
                             reused_correct=sum(correct[i]["crop"] for i in reused)),
        whitespace_questions=dict(count=len(whitespace), summary=summary(whitespace, correct)),
        positions=dict(rows=len(merged), prefill_contiguous=all(
            merged[new, j]["prefill_positions"] == list(range(merged[new, j]["length"]))
            for j in run_ids if (new, j) in merged)),
        raw_field=dict(
            crop_raw_logged=sum(r["crop_raw"] is not None for r in correct.values()),
            crop_raw_equals_filtered=all(r["crop_raw"] == r["crop_text"] for r in correct.values() if r["crop_raw"] is not None),
            pad_raw_archived=False,
            note="The pinned lmms-eval saver drops the raw response when it equals the filtered one "
                 "(lmms_eval/loggers/evaluation_tracker.py save_results_samples) and this version returns the raw "
                 "decode unfiltered; every archived sample lacks the key, so pad raw = filtered there by that code, "
                 "not by a stored field."))
    target = attempts[0]["path"] / ("check.json" if partial else "acceptance.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    if not partial:
        with (attempts[0]["path"] / "paired.jsonl").open("w", encoding="utf-8") as stream:
            for i in all_ids:
                stream.write(json.dumps(dict(correct[i], doc_id=i), ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("attempts", "problems")}, indent=1, ensure_ascii=False))
    print(f"problems: {len(problems)}")
    for line in problems[:25]:
        print("  ", line)
    return report


def verify(path):
    """Gate for the launcher: the same checks on any finished attempt, without coverage demands."""
    report = check([path], partial=True)
    replays = sum(("was not replayed" in p or "differs from the archive" in p or "everything but the pixels" in p)
                  for p in report["problems"])
    return dict(problems=report["problems"], documents=report["coverage"]["cropped_documents"],
                replay_problems=replays,
                wrong_to_right=report["overall"]["wrong_to_right"] if report["overall"] else 0,
                right_to_wrong=report["overall"]["right_to_wrong"] if report["overall"] else 0)


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    report = check([Path(a) for a in argv if a != "--partial"], partial="--partial" in argv)
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
