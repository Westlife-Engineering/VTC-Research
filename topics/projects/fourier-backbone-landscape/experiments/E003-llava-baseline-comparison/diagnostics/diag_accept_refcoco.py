"""Acceptance and paired scoring of the RefCOCO position interventions (CPU only).

Usage: diag_accept_refcoco.py <attempt> [<attempt> ...] [--partial]

Control = the archived 144-token predictions of the same arm on the same expressions;
intervention = the new run. Supplementary modes: ``control`` re-runs the original method (every
answer is compared with the archive), ``rpme`` on CDPruner and ``clip`` (the original positions of the
577-token CLIP sequence) on VisionZip cross the token set with the position scheme. Both are scored with the audit's padded-box restoration and IoU >= 0.5,
and every expression is checked for pairing, input identity, RoPE positions and KV write indices.

``anchors`` (VisionZip) keeps the positions of ``clip`` and replaces each of the 24 contextual tokens by its
anchor's own feature. It is scored against the archived original method like every other unit and, on its own,
against the accepted ``clip`` unit of the same arm (``REFERENCE``), expression by expression; every row must
show the inputs, the selection, the order and the positions of that unit's row, the same original features
(the projected tower output of this run equals the ``clip`` row's feature digest), the 120 dominant tokens
unchanged, and the embeddings the LLM received equal to the projected anchor-only features.

The expected positions are recomputed here from each scheme's written definition, in this file: nothing is
imported from the entry. Beyond equality with the plan, a row must show that the intervention actually
happened (a shuffled row differs from the tokens' own order; spread and uniform rows are distinct and ascending
and end right before the text). Recomputation cannot catch a definition that is itself wrong: entry and
acceptance share the seed strings and the formulas by design. ``diag_selftest_positions.py`` exercises these
checks on the recorded trace rows with deliberate mistakes.

Several attempts are accepted when a run was interrupted and continued from the missing
expressions: rows are merged by their id in the frozen subset. Without ``--partial`` the merged rows
must cover the whole frozen sample and ``acceptance.json`` / ``paired.jsonl`` are written; with
``--partial`` any plan (smoke, remaining-document plan) is checked on its own and the result goes to
``check.json``.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import diag_common as common

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the accepted audit helper lives next to the accepted scripts
from replay_refcoco_audit import metrics as audit_metrics  # noqa: E402

SAME = ("selected", "sequence_indices", "embeds_sha256", "visual_features_sha256", "inputs")
LAYERS = {"0", "16", "31"}
BOOTSTRAP = (10000, 20261206)
FORMAL_DIR = common.INPUTS / "refcoco"
TASK = "refcoco_val_diag_unc128"
MODES = ("sparse", "rpme", "clip", "gap", "tail", "shuffle", "spread", "uniform", "anchors", "control")
SELECTION = SAME[:2]
REFERENCE = "diag-refcoco-visionzip-clip"  # the accepted true-position unit that ``anchors`` is paired with
ANCHOR_FIELDS = ("selected", "sequence_indices", "contextual_targets", "prefill_positions", "length", "n_ids", "p", "k",
                 "cache_position_prefill", "kv_write_prefill", "inputs", "attention")


def new_pass(mode):
    """Name of the pass that carries the run's own predictions."""
    return "continuous" if mode == "control" else mode


def origin(row):
    return int(row.get("origin", row["subset_doc"]))


def own_positions(row, p):
    """The position every token has in the arm's uncompressed image (the arm's ``true`` scheme)."""
    return [p + int(i) for i in row["sequence_indices"]]


def text_start(p, mode, arm):
    """Where the text after the image begins: after 576 patches, or after VisionZip's 577-token CLIP sequence."""
    return p + 576 + int(arm == "visionzip" and mode in ("clip", "anchors", "shuffle", "spread", "uniform"))


def rpme_positions(indices, start, end):
    """Nüwa ICLR 2026, appendix B.4, Algorithm 3: new[0] = s; new[j] = ceil(I[j] * (e - s) / max(I)) + s."""
    top = max(indices)
    return [start] + [(i * (end - start) + top - 1) // top + start for i in indices[1:]]


def shuffle_positions(own, seed):
    """``shuffle``: the tokens' own positions as a set, in the order a seeded generator draws them."""
    return random.Random(f"diag-shuffle:{seed}").sample(own, len(own))


def spread_positions(k, seed, first, width):
    """``spread``: k distinct positions drawn without replacement from `width` positions counting from `first`."""
    return sorted(random.Random(f"diag-spread:{seed}").sample(range(first, first + width), k))


def uniform_positions(k, first, width):
    """``uniform``: k positions from `first` to `first + width - 1`, the nearest integers to equal spacing."""
    return [first + (j * (width - 1) + (k - 1) // 2) // (k - 1) for j in range(k)]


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
        arm=done["arm"], mode=done["mode"].split("+")[0],
        samples={int(r["doc_id"]): r for r in common.lines(sample_files[0])} if len(sample_files) == 1 else {},
        results=json.loads(result_files[0].read_text()) if len(result_files) == 1 else None)


def restored(scorer, text, gt, width, height):
    pred = scorer.parse_float_sequence_within(text)
    box = common.restore(pred, width, height)
    values = audit_metrics(gt, box)
    if (abs(values[0] - scorer.compute_iou(gt, box)) > 1e-12
            or values[3] != bool(scorer.compute_accuracy(gt, box, 0.5))):
        raise ValueError("The audit formula and the pinned lmms-eval scorer disagree")
    return dict(text=text, pred=pred, box=box, iou=values[0], hit=bool(values[3]))


def table(rows):
    if not rows:
        return None
    n = len(rows)
    right = [sum(r["control"]["hit"] for r in rows), sum(r["new"]["hit"] for r in rows)]
    iou = [sum(r["control"]["iou"] for r in rows), sum(r["new"]["iou"] for r in rows)]
    return dict(images=len({r["image_id"] for r in rows}), expressions=n,
                control_correct=right[0], intervention_correct=right[1],
                control_acc=100 * right[0] / n, intervention_acc=100 * right[1] / n,
                control_iou=100 * iou[0] / n, intervention_iou=100 * iou[1] / n,
                acc_delta=100 * (right[1] - right[0]) / n, iou_delta=100 * (iou[1] - iou[0]) / n,
                wrong_to_right=sum(not r["control"]["hit"] and r["new"]["hit"] for r in rows),
                right_to_wrong=sum(r["control"]["hit"] and not r["new"]["hit"] for r in rows),
                answers_changed=sum(r["control"]["text"] != r["new"]["text"] for r in rows),
                unparsable=[sum(r[a]["pred"] == [0, 0, 0, 0] for r in rows) for a in ("control", "new")])


def cluster_bootstrap(rows, draws=10000, seed=20261206, first="control", second="new"):
    """Percentile interval of the paired differences (second minus first), resampling whole images (an estimate)."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["image_id"]].append(r)
    images = sorted(groups)
    rng = random.Random(seed)
    acc, iou = [], []
    for _ in range(draws):
        members = [r for _ in images for r in groups[images[rng.randrange(len(images))]]]
        acc.append(100 * sum(r[second]["hit"] - r[first]["hit"] for r in members) / len(members))
        iou.append(100 * sum(r[second]["iou"] - r[first]["iou"] for r in members) / len(members))
    acc.sort()
    iou.sort()
    return dict(images=len(images), draws=draws, seed=seed,
                acc_delta_95=[acc[int(0.025 * draws)], acc[int(0.975 * draws) - 1]],
                iou_delta_95=[iou[int(0.025 * draws)], iou[int(0.975 * draws) - 1]])


def position_problems(row, mode, label):
    """RoPE numbering and KV write indices of one pass against its plan."""
    out = []
    p, k, length = row["p"], row["k"], row["length"]
    if row["n_ids"] - 1 + k != length or k != 144 or length - p - k < 1:
        return [f"{label}: unexpected lengths p={p} k={k} L={length}"]
    text = length - p - k
    if mode in ("gap", "tail"):  # contiguous visual positions, Vanilla numbering after the image
        first = p if mode == "gap" else p + 576 - k
        visual, start = list(range(first, first + k)), p + 576
        want = list(range(p)) + visual + list(range(start, start + text))
    elif mode == "shuffle":  # the tokens' own positions as a set, in a seeded random order
        own = own_positions(row, p)
        visual, start = shuffle_positions(own, origin(row)), text_start(p, mode, row["arm"])
        want = list(range(p)) + visual + list(range(start, start + text))
        if sorted(visual) != sorted(own):
            out.append(f"{label}: the shuffled positions are not the tokens' own positions as a set")
        if visual == own:
            out.append(f"{label}: the shuffled positions are the tokens' own order; no permutation was applied")
    elif mode in ("spread", "uniform"):  # positions over the original range, not assigned from the tokens' indices
        width = 576 + int(row["arm"] == "visionzip")
        visual = (spread_positions(k, origin(row), p, width) if mode == "spread" else uniform_positions(k, p, width))
        start = text_start(p, mode, row["arm"])
        want = list(range(p)) + visual + list(range(start, start + text))
        if max(visual) >= start:
            out.append(f"{label}: a visual position {max(visual)} reaches the text start {start}")
        if len(set(visual)) != k or visual != sorted(visual):
            out.append(f"{label}: the {mode} positions are not distinct and ascending")
        if mode == "uniform" and (visual[0] != p or visual[-1] != start - 1):
            out.append(f"{label}: the uniform positions do not span {p} to {start - 1}")
    elif mode in ("sparse", "rpme", "clip", "anchors"):
        visual = (rpme_positions(row["sequence_indices"], p, p + 575) if mode == "rpme"
                  else [p + i for i in row["sequence_indices"]])
        start = p + 576 + (mode in ("clip", "anchors"))  # the text follows the largest original position
        want = list(range(p)) + visual + list(range(start, start + text))
        if max(visual) >= start:
            out.append(f"{label}: a visual position {max(visual)} reaches the text start {start}")
    else:
        start = None
        want = list(range(length))
    if row["prefill_positions"] != want:
        out.append(f"{label}: prefill positions differ from the plan")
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
    if len(decode) != len(row["output_tokens"]) - 1 or not decode:
        return out + [f"{label}: {len(decode)} decode steps for {len(row['output_tokens'])} tokens"]
    for step in decode:
        s = step["step"]
        target = [start + text + s if start is not None else length + s]
        if step["position"] != target or step["rope_layers_equal"] != {layer: True for layer in LAYERS}:
            out.append(f"{label}: decode step {s} position {step['position']} expected {target}")
        if step["cache_position"] != [length + s]:
            out.append(f"{label}: decode step {s} cache position {step['cache_position']}")
        if set(step["kv_write"]) != LAYERS:
            out.append(f"{label}: decode step {s} KV write not recorded for every sampled layer")
        for layer, kv in step["kv_write"].items():
            if kv["write"] != [length + s, length + s + 1] or kv["cache_position"] != length + s:
                out.append(f"{label}: decode step {s} KV write {kv} at layer {layer}")
    return out


def position_summary(rows, mode):
    """What the checked passes actually fed to RoPE and where the KV cache was written."""
    visual = [r["prefill_positions"][r["p"]:r["p"] + r["k"]] for r in rows]
    text = [r["prefill_positions"][r["p"] + r["k"]:] for r in rows]
    first = rows[0]
    return dict(
        rows=len(rows), prefix_tokens_before_image=first["p"],
        visual_min=min(min(v) for v in visual), visual_max=max(max(v) for v in visual),
        visual_positions_monotone_in_every_row=all(v == sorted(v) for v in visual),
        visual_values_shared_by_rows=len({tuple(v) for v in visual}),
        text_after_image_starts_at=sorted({t[0] for t in text if t}),
        text_after_image_contiguous=all(t == list(range(t[0], t[0] + len(t))) for t in text if t),
        decode_position_rule=("prefill length + step" if mode not in MODES or mode == "control"
                              else f"{text_start(first['p'], mode, first.get('arm'))} + text tokens + step"
                                   + (" (577-token CLIP sequence)" if first.get("arm") == "visionzip" and mode in ("clip", "anchors", "shuffle", "spread", "uniform")
                                      else " (Vanilla numbering kept)" if mode in ("sparse", "rpme", "clip", "gap", "tail", "shuffle", "spread", "uniform") else "")),
        tokens=sum(len(v) for v in visual),
        tokens_at_own_position=sum(int(a == b) for r, rows_ in ((r, visual[n]) for n, r in enumerate(rows))
                                   for a, b in zip(r["prefill_positions"][r["p"]:r["p"] + r["k"]], own_positions(r, r["p"]))),
        mean_offset_from_own_position=round(sum(abs(a - b) for r in rows
                                                for a, b in zip(r["prefill_positions"][r["p"]:r["p"] + r["k"]], own_positions(r, r["p"])))
                                            / sum(r["k"] for r in rows), 2),
        kv_prefill_write=sorted({tuple(r["kv_write_prefill"][layer]["write"]) for r in rows for layer in r["kv_write_prefill"]}),
        kv_prefill_cache_position=sorted({r["kv_write_prefill"][layer]["cache_position"] for r in rows
                                          for layer in r["kv_write_prefill"]}),
        kv_decode_write_one_token_per_step_at_cache_position=all(
            len(s["cache_position"]) == 1
            and all(kv["write"] == [s["cache_position"][0], s["cache_position"][0] + 1]
                    and kv["cache_position"] == s["cache_position"][0] for kv in s["kv_write"].values())
            for r in rows for s in r["decode"]),
        example=dict(subset_doc=first.get("origin", first["subset_doc"]), pass_name=first["pass_name"],
                     length=first["length"], sequence_indices_first_12=first["sequence_indices"][:12],
                     visual_positions_first_12=visual[0][:12], visual_positions_last_6=visual[0][-6:],
                     text_positions=text[0][:12] + ["..."] + text[0][-3:],
                     first_decode_step=first["decode"][0], last_decode_step=first["decode"][-1]))


def reference_rows():
    """The ``clip`` rows of the accepted true-position unit of VisionZip, by expression: the run whose result
    the anchor-only control is paired with."""
    accepted = sorted(p for p in (common.RUNS / REFERENCE).glob("formal-*/")
                      if (p / "acceptance.json").exists() and "-pre-" not in p.name)
    if not accepted:
        raise ValueError(f"No accepted attempt of {REFERENCE}")
    record = json.loads((accepted[-1] / "acceptance.json").read_text())
    rows = {}
    for attempt in record["attempts"]:
        for row in common.lines(Path(attempt["path"]) / "diag-trace.jsonl"):
            if row["pass_name"] == "clip":
                rows.setdefault(origin(row), row)
    source = dict(unit=REFERENCE, path=str(accepted[-1]), mode=record["mode"], expressions=len(rows),
                  acceptance_sha256=common.digest(accepted[-1] / "acceptance.json"),
                  entry_sha256=sorted({a["code"]["diag_entry.py"] for a in record["attempts"]}),
                  correct=record["overall"]["intervention_correct"], acc=record["overall"]["intervention_acc"])
    return source, rows


def anchor_problems(new, reference, label):
    """Mode ``anchors`` against the true-position row of the same expression: the inputs, the selection, the
    order and the positions are those of that run; the original features seen in this run are those of that
    run; the LLM was fed the recorded anchor-only features and no dominant token moved; the intervention
    reached the features (at least one contextual token differs, and the visual features differ from the
    true-position run exactly when one does); the recorded size of the removed term is in range."""
    out, got = [], new["visionzip_replay"].get("anchors")
    if got is None:
        return [f"{label}: no record of the anchor-only features"]
    if reference is None:
        return [f"{label}: no true-position row for this expression"]
    for field in ANCHOR_FIELDS:
        if new[field] != reference[field]:
            out.append(f"{label}: {field} differs from the true-position run")
    for key in ("dominant_sorted", "contextual_targets"):
        if new["visionzip_replay"][key] != reference["visionzip_replay"][key]:
            out.append(f"{label}: {key} differs from the true-position run")
    if got["original_visual_sha256"] != reference["visual_features_sha256"]:
        out.append(f"{label}: the original features of this run are not those of the true-position run")
    if not (got["dominant_kept_bitwise_equal"] and got["contextual_tokens"] == 24
            and got["fed_dominant_sha256"] == got["original_dominant_sha256"] == new["dominant_embeds_sha256"]
            and got["fed_visual_sha256"] == new["visual_features_sha256"]):
        out.append(f"{label}: the LLM was not fed the recorded anchor-only features, or a dominant token moved")
    changed, removed = got["contextual_changed"], got["removed_term"]
    differs = new["visual_features_sha256"] != reference["visual_features_sha256"]
    if not 0 < changed <= 24:
        out.append(f"{label}: {changed} of 24 contextual tokens differ from the original; the intervention did not reach the features")
    if differs != (changed > 0):
        out.append(f"{label}: the visual features {'differ' if differs else 'do not differ'} from the true-position "
                   f"run, but {changed} contextual tokens changed")
    if ((removed["norm_ratio_to_original"] > 0) != (changed > 0)
            or not -1 <= removed["cosine_min"] <= removed["cosine_mean"] <= 1):
        out.append(f"{label}: the recorded size of the removed term is out of range or disagrees with the changed count")
    return out


def against_reference(rows):
    """Mode ``anchors`` against the accepted true-position result, expression by expression."""
    out = {}
    for name, sel in [("all", rows)] + [(s, [r for r in rows if r["stratum"] == s]) for s in common.STRATA]:
        if not sel:
            continue
        n = len(sel)
        ref, new = [r["reference"]["hit"] for r in sel], [r["new"]["hit"] for r in sel]
        iou = [sum(r["reference"]["iou"] for r in sel), sum(r["new"]["iou"] for r in sel)]
        out[name] = dict(images=len({r["image_id"] for r in sel}), expressions=n,
                         reference_correct=sum(ref), anchors_correct=sum(new),
                         reference_acc=100 * sum(ref) / n, anchors_acc=100 * sum(new) / n,
                         acc_delta=100 * (sum(new) - sum(ref)) / n,
                         reference_iou=100 * iou[0] / n, anchors_iou=100 * iou[1] / n, iou_delta=100 * (iou[1] - iou[0]) / n,
                         wrong_to_right=sum(not a and b for a, b in zip(ref, new)),
                         right_to_wrong=sum(a and not b for a, b in zip(ref, new)),
                         answers_changed=sum(r["reference"]["text"] != r["new"]["text"] for r in sel))
    return out


def attempt_rows(attempt, formal):
    """Rows of one attempt by (pass, id in the frozen subset), with the structural problems."""
    problems, rows, docs = [], {}, {}
    mode, new = attempt["mode"], new_pass(attempt["mode"])
    allowed = {new} | ({"continuous"} if mode != "control" else set())
    # A limited (smoke) attempt evaluates only the first documents of its plan.
    planned = [key for key in attempt["plan"]["docs"] if int(key) < attempt["done"]["limit"]] \
        if attempt["done"]["limit"] else list(attempt["plan"]["docs"])
    for key in planned:
        pd = attempt["plan"]["docs"][key]
        j = int(pd.get("origin", int(key)))
        base = formal["docs"].get(str(j))
        if base is None or any(pd[field] != base[field] for field in ("expect", "chunk", "source_doc")):
            problems.append(f"{attempt['path'].name}: document {key} does not match the frozen expression {j}")
        docs[int(key)] = (j, base if base else pd, pd)
    for row in attempt["trace"]:
        if row["subset_doc"] not in docs:
            problems.append(f"{attempt['path'].name}: trace row for unplanned document {row['subset_doc']}")
            continue
        j, base, _ = docs[row["subset_doc"]]
        if origin(row) != j or row["pass_name"] not in allowed:
            problems.append(f"{attempt['path'].name}: document {row['subset_doc']} has id {origin(row)} "
                            f"or pass {row['pass_name']}")
        if "source_doc" in row and (row["chunk"], str(row["source_doc"])) != (base["chunk"], str(base["source_doc"])):
            problems.append(f"{attempt['path'].name}: document {row['subset_doc']} names {row['chunk']}/"
                            f"{row['source_doc']}, planned {base['chunk']}/{base['source_doc']}")
        slot = (row["pass_name"], j)
        if slot in rows:
            problems.append(f"{attempt['path'].name}: duplicate {row['pass_name']} record for expression {j}")
        rows[slot] = dict(row, attempt=attempt["path"].name)
    passed = attempt["done"]["state"] == "passed"
    missing = [str(k) for k, (j, _, pd) in docs.items() if (new, j) not in rows
               or (mode != "control" and pd["replay"] and ("continuous", j) not in rows)]
    if passed and missing:
        problems.append(f"{attempt['path'].name}: passed without rows for documents {missing[:8]}")
    if passed and (sorted(attempt["samples"]) != sorted(docs) or attempt["results"] is None):
        problems.append(f"{attempt['path'].name}: samples or lmms results do not match the plan")
    elif passed:
        task = attempt["plan"]["task"]
        if attempt["results"]["n-samples"][task]["effective"] != len(docs):
            problems.append(f"{attempt['path'].name}: lmms-eval did not score every planned expression")
        scorer = common.pinned_scorer()
        native = attempt["results"]["results"][task]
        for metric, fn in (("IoU", scorer.compute_iou),
                           ("ACC@0.5", lambda a, b: scorer.compute_accuracy(a, b, 0.5))):
            value = sum(fn(r["refcoco_IoU"]["bbox"], r["refcoco_IoU"]["pred"])
                        for r in attempt["samples"].values()) / len(attempt["samples"])
            if abs(native[f"refcoco_{metric},none"] - value) > 1e-12:
                problems.append(f"{attempt['path'].name}: lmms-eval {metric} differs from the logged payloads")
    return rows, problems


def expression(e, new, replay, need_replay, base, old, sample, scorer, mode, arm, reference=None):
    """One frozen expression: archived control against the intervention, with every identity check."""
    j, problems = e["subset_id"], []
    width, height = e["width"], e["height"]
    x, y, w, h = e["bbox_raw"]
    gt = old["sample"]["refcoco_IoU"]["bbox"]
    # The pinned task normalizes with float32 scalars, so the archived truth carries float32 rounding.
    if any(abs(a - b) > 1e-6 for a, b in zip(gt, (x / width, y / height, (x + w) / width, (y + h) / height))):
        raise ValueError(f"Archived truth differs from the dataset for subset doc {j}")
    control = restored(scorer, common.answer(old["sample"]), gt, width, height)
    if control["pred"] != old["sample"]["refcoco_IoU"]["pred"]:
        raise ValueError(f"The archived answer does not re-parse for subset doc {j}")
    if sample is not None:
        if (sample["input"] != old["sample"]["input"] or sample["target"] != old["sample"]["target"]
                or any(sample["refcoco_IoU"][f] != old["sample"]["refcoco_IoU"][f] for f in ("bbox", "answer", "ann_id"))
                or sample["refcoco_IoU"]["answer"] != e["expression"] or str(sample["refcoco_IoU"]["ann_id"]) != str(e["ann_id"])):
            raise ValueError(f"Question/truth pairing differs for subset doc {j}")
        if common.answer(sample) != new["raw_text"]:
            problems.append(f"{j}: logged sample answer differs from the raw generation")
        if sample["refcoco_IoU"]["pred"] != restored(scorer, common.answer(sample), gt, width, height)["pred"]:
            problems.append(f"{j}: logged sample prediction differs from its answer")
    for field, want in base["expect"].items():
        got = new["inputs"][field]
        if field == "size":
            got, want = list(got), list(want)
        if got != want or old["trace"][field] != want:
            problems.append(f"{j}: {field} differs from the archived input")
    problems += position_problems(new, mode, f"{j}/{mode}")
    if arm == "visionzip" and not (new["visionzip_replay"]["output_bitwise_equal"]
                                   and new["visionzip_replay"]["indices_equal"]):
        problems.append(f"{j}: VisionZip index derivation disagrees with the pinned forward")
    if mode == "anchors":
        problems += anchor_problems(new, reference, f"{j}/anchors")
    if need_replay:
        if replay is None:
            problems.append(f"{j}: the original method was not replayed")
        else:
            problems += position_problems(replay, "continuous", f"{j}/continuous")
            # Padding is the only other intervention that changes features; ``anchors`` changes the 24 contextual
            # tokens, so the replay must agree in the selection and in the 120 dominant tokens.
            if not all(replay[field] == new[field] for field in (SELECTION if mode == "anchors" else SAME)):
                problems.append(f"{j}: replay and intervention differ in selection, features or inputs")
            if mode == "anchors" and "anchors" in new["visionzip_replay"]:
                if replay["visual_features_sha256"] != new["visionzip_replay"]["anchors"]["original_visual_sha256"]:
                    problems.append(f"{j}: the replayed original features differ from those seen by the intervention")
                if replay.get("dominant_embeds_sha256") != new.get("dominant_embeds_sha256"):
                    problems.append(f"{j}: replay and intervention differ in the dominant tokens")
            if replay["raw_text"] != control["text"]:
                problems.append(f"{j}: replay answer differs from the archive")
    elif replay is not None:
        problems.append(f"{j}: unexpected replay row")
    control.update(raw_archived="resps" in old["sample"])
    return control, restored(scorer, new["raw_text"], gt, width, height), problems


def check(paths, partial=False):
    attempts = [load(path) for path in paths]
    arm, mode, sample = attempts[0]["arm"], attempts[0]["mode"], None
    formal = json.loads((FORMAL_DIR / f"plan-{arm}.json").read_text())
    if arm != formal["arm"] or mode not in MODES or any((a["arm"], a["mode"]) != (arm, mode) for a in attempts):
        raise ValueError("Attempts mix arms or intervention modes, or the plan is for another arm")
    if not partial and any(a["done"]["limit"] for a in attempts):
        raise ValueError("A limited (smoke) attempt cannot contribute to the formal acceptance")
    scorer = common.pinned_scorer()
    source, reference = reference_rows() if mode == "anchors" else (None, None)
    if mode == "anchors" and (arm != "visionzip" or source["mode"].split("+")[0] != "clip"):
        raise ValueError("Mode anchors is paired with the VisionZip true-position unit")
    by_name = {a["path"].name: a for a in attempts}
    merged, problems, repeated = {}, [], []
    for a in attempts:
        rows, found = attempt_rows(a, formal)
        problems += found
        for slot, row in rows.items():
            if slot in merged:
                # A document generated again by a continuation must give the same selection and answer.
                if any(merged[slot][f] != row[f] for f in ("sequence_indices", "visual_features_sha256", "raw_text")):
                    problems.append(f"expression {slot[1]}: {slot[0]} differs between "
                                    f"{merged[slot]['attempt']} and {row['attempt']}")
                repeated.append(dict(expression=slot[1], pass_name=slot[0], attempts=[merged[slot]["attempt"], row["attempt"]]))
            merged[slot] = row

    sample_record = json.loads((common.RECORDS / "refcoco-sample.json").read_text())
    expressions = sample_record["expressions"]
    if (len({(e["chunk"], e["doc_id"]) for e in expressions}) != len(expressions)
            or len({e["image_id"] for e in sample_record["images"]}) != 128
            or [e["subset_id"] for e in expressions] != list(range(len(expressions)))):
        raise ValueError("The frozen sample has duplicates or gaps")
    new = new_pass(mode)
    wanted = list(range(len(expressions))) if not partial else sorted({j for name, j in merged if name == new})
    replayed = {j for name, j in merged if name == "continuous" and mode != "control"}
    if not partial and (sorted(j for name, j in merged if name == new) != wanted
                        or (mode != "control"
                            and replayed != {int(k) for k, d in formal["docs"].items() if d["replay"]})):
        problems.append("The merged attempts do not cover the frozen sample and its replay expressions exactly")
    archived = common.archive(arm, {e["chunk"] for e in expressions if e["subset_id"] in set(wanted)})
    rows = []
    for j in wanted:
        e = expressions[j]
        old = archived[e["chunk"], e["doc_id"]]
        fresh_row, replay = merged.get((new, j)), merged.get(("continuous", j))
        if fresh_row is None:
            continue
        attempt = by_name[fresh_row["attempt"]]
        if mode == "control":
            replay, need = None, False
        else:
            need = formal["docs"][str(j)]["replay"] if not partial else attempt["plan"]["docs"][str(fresh_row["subset_doc"])]["replay"]
        control, fresh, found = expression(e, fresh_row, replay, need, formal["docs"][str(j)], old,
                                           attempt["samples"].get(fresh_row["subset_doc"]), scorer,
                                           "continuous" if mode == "control" else mode, arm,
                                           reference.get(j) if mode == "anchors" else None)
        problems += found
        # the same expression under the true positions with the original contextual tokens (mode ``anchors``)
        same = (restored(scorer, reference[j]["raw_text"], old["sample"]["refcoco_IoU"]["bbox"], e["width"], e["height"])
                if mode == "anchors" and j in reference else None)
        rows.append(dict(subset_doc=j, image_id=e["image_id"], stratum=e["stratum"], chunk=e["chunk"],
                         source_doc=e["doc_id"], replay=formal["docs"][str(j)]["replay"],
                         attention=fresh_row.get("attention"),
                         attempts={new: fresh_row["attempt"], "continuous": replay["attempt"] if replay else None},
                         largest_index=max(fresh_row["sequence_indices"]), control=control, new=fresh,
                         **({} if same is None else dict(reference=same)),
                         new_tokens=len(fresh_row["output_tokens"]), control_tokens=old["trace"]["generated_tokens"]))
    gaps = [] if partial else [j for j in wanted if (new, j) not in merged]
    if gaps:
        problems.append(f"No {new} row for expressions {gaps[:12]}{'...' if len(gaps) > 12 else ''}")
    same_session = (dict(identical=sum(r["control"]["text"] == r["new"]["text"] for r in rows),
                         changed=[r["subset_doc"] for r in rows if r["control"]["text"] != r["new"]["text"]],
                         flips=[r["subset_doc"] for r in rows if r["control"]["hit"] != r["new"]["hit"]])
                    if mode == "control" else None)
    replay_problems = sum("continuous" in p for p in problems)
    report = dict(
        formal=not partial, arm=arm, mode=attempts[0]["done"]["mode"], task=TASK,
        attempts=[dict(path=str(a["path"]), state=a["done"]["state"], exit_code=a["done"]["exit_code"], cards=a["done"]["cards"],
                       uuids=a["done"]["uuids"], split=a["done"]["split"], gpu_seconds=a["done"]["gpu_seconds"],
                       wall_seconds=a["done"]["wall_seconds"], cotenancy=a["done"]["cotenancy"],
                       foreign_at_launch=a["done"]["foreign_at_launch"], plan=a["done"]["plan"],
                       plan_sha256=a["done"]["plan_sha256"], limit=a["done"]["limit"], code=a["done"]["code"],
                       planned_documents=len(a["plan"]["docs"]), trace_rows=len(a["trace"]),
                       truncated_lines=a["truncated_lines"], samples=len(a["samples"]),
                       generated_seconds=round(sum(r.get("generation_seconds", 0) for r in a["trace"]), 1))
                for a in attempts],
        plan_sha256=common.digest(FORMAL_DIR / f"plan-{arm}.json"),
        acceptance_script=dict(file=Path(__file__).name, sha256=common.digest(Path(__file__).resolve())),
        sample_sha256=common.digest(common.RECORDS / "refcoco-sample.json"),
        coverage=dict(expressions=len(rows), images=len({r["image_id"] for r in rows}),
                      expected_expressions=len(wanted), missing_expressions=len(gaps),
                      replay_expressions=sum(("continuous", r["subset_doc"]) in merged and mode != "control" for r in rows),
                      attention_implementations=sorted({r["attention"] for r in rows if r["attention"]}),
                      same_session_control=same_session,
                      replay_problems=replay_problems, repeated_rows=repeated,
                      empty_answers=sum(not r["new"]["text"].strip() for r in rows),
                      hit_generation_limit=sum(r["new_tokens"] >= 1024 for r in rows),
                      raw_field=dict(new_raw_logged=len(rows),
                                     control_raw_archived=any("resps" in v["sample"] for v in archived.values()),
                                     note="The pinned lmms-eval saver drops the raw response when it equals the filtered one "
                                          "(lmms_eval/loggers/evaluation_tracker.py save_results_samples); this version returns the "
                                          "raw decode unfiltered, so control raw = filtered by that code, not by a stored field.")),
        problems=problems,
        positions=dict(control=position_summary([merged["continuous", j] for j in wanted if ("continuous", j) in merged], "continuous")
                       if any(("continuous", j) in merged for j in wanted) else None,
                       intervention=position_summary([merged[new, j] for j in wanted if (new, j) in merged], new)),
        selection=dict(unchanged_on_replay=(None if mode == "control" else all(
            all(merged[new, j][f] == merged["continuous", j][f] for f in (SELECTION if mode == "anchors" else SAME))
            for j in wanted if ("continuous", j) in merged and (new, j) in merged))),
        overall=table(rows), strata={s: table([r for r in rows if r["stratum"] == s]) for s in common.STRATA},
        largest_index=dict(min=min(r["largest_index"] for r in rows),
                           median=sorted(r["largest_index"] for r in rows)[len(rows) // 2],
                           max=max(r["largest_index"] for r in rows)))
    if not partial:
        report["bootstrap"] = cluster_bootstrap(rows, *BOOTSTRAP)
    if mode == "anchors" and rows:
        # what the recorded rows say about the intervention itself, and what the replayed documents add
        seen = [(r, merged[new, r["subset_doc"]]["visionzip_replay"]["anchors"])
                for r in rows if "anchors" in merged[new, r["subset_doc"]]["visionzip_replay"]]
        changed = [a["contextual_changed"] for _, a in seen]
        both = [j for j in replayed if ("continuous", j) in merged and (new, j) in merged and j in reference]
        # the two statistics of the removed term restricted to the contextual tokens that changed (an unchanged
        # token has cosine 1 and ratio 0), recovered from the per-row means
        moved = [(a["contextual_tokens"], a["contextual_changed"], a["removed_term"]) for _, a in seen if a["contextual_changed"]]
        changed_only = None if not moved else dict(
            rows=len(moved),
            tokens=sum(n for _, n, _ in moved),
            cosine_mean=round(sum((k * t["cosine_mean"] - (k - n)) / n for k, n, t in moved) / len(moved), 6),
            norm_ratio_to_original=round(sum(k * t["norm_ratio_to_original"] / n for k, n, t in moved) / len(moved), 6),
            note="per row, over the contextual tokens that changed: the mean cosine between the original token and "
                 "its anchor's own feature; and the norm of the removed term summed over the changed tokens, divided "
                 "by their number times the average original norm of all 24 tokens. Recovered from the per-row "
                 "statistics over all 24 tokens (an unchanged token has cosine 1 and adds nothing to the removed "
                 "norm); an estimate.")
        report["anchors"] = dict(
            reference=source,
            features=dict(
                rows=len(rows), rows_with_anchor_record=len(seen),
                contextual_tokens=sum(a["contextual_tokens"] for _, a in seen), contextual_changed=sum(changed),
                rows_with_every_contextual_token_changed=sum(c == 24 for c in changed),
                rows_with_an_unchanged_contextual_token=sum(c < 24 for c in changed),
                fewest_changed_in_a_row=min(changed), most_changed_in_a_row=max(changed),
                rows_where_the_intervention_reached_the_features=sum(c > 0 for c in changed),
                rows_whose_visual_features_differ_from_the_reference=sum(
                    merged[new, r["subset_doc"]]["visual_features_sha256"] != reference[r["subset_doc"]]["visual_features_sha256"]
                    for r in rows),
                dominant_tokens_unchanged=sum(a["dominant_kept_bitwise_equal"] for _, a in seen),
                fed_equals_projected_anchor_only=sum(
                    a["fed_visual_sha256"] == merged[new, r["subset_doc"]]["visual_features_sha256"] for r, a in seen),
                original_equals_reference=sum(
                    a["original_visual_sha256"] == reference[r["subset_doc"]]["visual_features_sha256"] for r, a in seen),
                dominant_equals_original=sum(a["fed_dominant_sha256"] == a["original_dominant_sha256"] for _, a in seen),
                replay_expressions=len(both),
                replay_original_equals_reference=sum(
                    merged["continuous", j]["visual_features_sha256"] == reference[j]["visual_features_sha256"] for j in both),
                replay_dominant_equals_intervention=sum(
                    merged["continuous", j].get("dominant_embeds_sha256") == merged[new, j].get("dominant_embeds_sha256")
                    for j in both),
                removed_term=dict(
                    norm_ratio_to_original=round(sum(a["removed_term"]["norm_ratio_to_original"] for _, a in seen) / len(seen), 6),
                    cosine_mean=round(sum(a["removed_term"]["cosine_mean"] for _, a in seen) / len(seen), 6),
                    cosine_min=round(min(a["removed_term"]["cosine_min"] for _, a in seen), 6),
                    changed_tokens_only=changed_only,
                    note="per row, over all its 24 contextual tokens (also those that did not change), on the hidden states "
                         "before the projector: |original - anchor| / |original| summed over the tokens; "
                         "cosine between the original contextual token and its anchor's own feature (mean, and the lowest)")),
            paired=against_reference(rows),
            bootstrap=None if partial else dict(
                anchors_minus_reference=cluster_bootstrap(rows, *BOOTSTRAP, first="reference")))
    target = attempts[0]["path"] / ("check.json" if partial else "acceptance.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    if not partial:
        with (attempts[0]["path"] / "paired.jsonl").open("w", encoding="utf-8") as stream:
            for r in rows:
                stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("attempts", "problems", "positions")},
                     indent=1, ensure_ascii=False))
    print(f"problems: {len(problems)}")
    for line in problems[:25]:
        print("  ", line)
    return report


def verify(path):
    """Gate for the launcher: the same checks on any finished attempt, without coverage demands."""
    report = check([path], partial=True)
    return dict(problems=report["problems"], expressions=report["coverage"]["expressions"],
                replay_problems=report["coverage"]["replay_problems"],
                control_vs_replay=report["selection"]["unchanged_on_replay"])


def main(argv):
    if not argv:
        raise SystemExit(__doc__)
    report = check([Path(a) for a in argv if a != "--partial"], partial="--partial" in argv)
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
