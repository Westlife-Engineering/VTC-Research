"""Self-test of the anchor-only control of VisionZip (CPU only: synthetic tensors with torch, then the recorded
trace rows of the unit; no model, no GPU).

Usage: diag_selftest_anchors.py   -> writes records/anchors-selftest.json and prints a summary

Mode ``anchors`` keeps everything of the accepted true-position unit (``diag-refcoco-visionzip-clip``) except the
24 contextual tokens, which are reduced to their anchors' own features (VisionZip writes each as the anchor's hidden
state plus the mean of the patches assigned to it). This script

1. checks the entry's construction on synthetic intermediates against a transcription of VisionZip@8f86b55c
   visionzip/clip_encoder.py L49-L83 written out again here: the entry's replay must equal it bit for bit; the
   anchor-only tensor must keep the first 120 tokens and carry, in each of the other 24 rows, the anchor patch's
   own row of the hidden states; anchors that received no patch already equal their original token;
2. runs the entry method that acts inside the hook on synthetic intermediates (identity projector): its tensor,
   its count of changed contextual tokens and its recorded statistics must equal this file's computation, and
   the two numbers the acceptance recovers from per-row means must equal the values computed token by token;
3. runs the acceptance's ``anchor_problems`` on every recorded row, against the true-position row of the same
   expression, and expects no problem; then hands it deliberate mistakes, one row at a time, and expects a
   problem each time, also for an intervention that never reached the features;
4. states the single-factor claims a third time, in this file's own words, on the recorded rows.

It cannot show that the intervention is the right one, nor that the recorded digests are truthful (they come from
the entry): the 24 features are not stored, so no offline check can recompute them. It shows that entry,
acceptance and this file agree on every recorded row and that the acceptance reports each mistake listed.
"""

import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

import diag_common as common
import diag_accept_refcoco as acc
import diag_entry as entry

UNIT = "diag-refcoco-visionzip-anchors"
DOMINANT, CONTEXTUAL, LENGTH, WIDTH = 120, 24, 577, 64


def official(attention, hidden, metric):
    """VisionZip clip_encoder.py L49-L83 as written there (dominant_num = 119, contextual_num = 24)."""
    dominant, contextual = DOMINANT - 1, CONTEXTUAL
    cls_attention = attention[:, :, 0, 1:]
    topk = cls_attention.sum(dim=1).topk(dominant, dim=1).indices + 1
    all_indices = torch.cat([torch.zeros((hidden.shape[0], 1), dtype=topk.dtype), topk], dim=1)
    mask = torch.ones_like(hidden[:, :, 0], dtype=torch.bool).scatter_(1, all_indices, False)
    dominant_tokens = hidden.masked_select(~mask.unsqueeze(-1)).view(hidden.shape[0], dominant + 1, hidden.shape[2])
    metric_filtered = metric[mask].view(hidden.shape[0], hidden.shape[1] - (dominant + 1), metric.shape[2])
    hidden_filtered = hidden.masked_select(mask.unsqueeze(-1)).view(hidden.shape[0], hidden.shape[1] - (dominant + 1), hidden.shape[2])
    metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True)
    step = max(1, metric_normalized.shape[1] // contextual)
    target_indices = torch.arange(0, metric_normalized.shape[1], step)[:contextual]
    target_tokens = metric_normalized[:, target_indices, :]
    keep = ~torch.isin(torch.arange(metric_normalized.shape[1]), target_indices)
    tokens_to_merge = metric_normalized[:, keep, :]
    similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
    one_hot = torch.zeros(tokens_to_merge.shape[0], tokens_to_merge.shape[1], contextual, dtype=hidden_filtered.dtype)
    one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
    counts = one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)
    hidden_to_merge = hidden_filtered[:, keep, :]
    aggregated = torch.bmm(one_hot.transpose(1, 2), hidden_to_merge) / counts
    target_hidden = hidden_filtered[:, target_indices, :]
    return (torch.cat([dominant_tokens, target_hidden + aggregated], dim=1), mask, target_indices, target_hidden,
            one_hot.sum(dim=1))


def case(seed, dtype, everything_to_the_first_anchor=False):
    """Random intermediates; optionally every patch that is neither dominant nor an anchor is given the first
    anchor's metric, so that all of them are assigned to it and the other 23 anchors receive nothing."""
    g = torch.Generator().manual_seed(seed)
    attention = torch.rand(1, 20, LENGTH, LENGTH, generator=g).to(dtype)
    hidden = torch.randn(1, LENGTH, WIDTH, generator=g).to(dtype)
    metric = torch.randn(1, LENGTH, WIDTH, generator=g).to(dtype)
    if everything_to_the_first_anchor:
        _, mask, targets, _, _ = official(attention, hidden, metric)
        anchors = torch.where(mask[0])[0][targets]
        others = torch.ones(LENGTH, dtype=torch.bool)
        others[torch.where(~mask[0])[0]] = False
        others[anchors] = False
        metric = metric.clone()
        metric[0, others] = metric[0, anchors[0]].clone()
    return attention, hidden, metric


def statistics(old, anchor):
    """This file's computation of what the entry records about the removed term (over all contextual tokens)."""
    old, anchor = old.double(), anchor.double()
    cosine = (old * anchor).sum(dim=-1) / (old.norm(dim=-1) * anchor.norm(dim=-1))
    return dict(norm_ratio_to_original=float((old - anchor).norm(dim=-1).sum() / old.norm(dim=-1).sum()),
                cosine_mean=float(cosine.mean()), cosine_min=float(cosine.min()), cosine=cosine)


def construction():
    """Part 1."""
    out = dict(cases=0, replay_equal_to_transcription=0, dominant_unchanged=0, contextual_equal_to_anchors=0,
               changed_count_agrees=0, anchors_without_a_patch=dict(cases=0, changed=0, unchanged=0))
    for dtype in (torch.float32, torch.float16):
        for seed in range(12):
            attention, hidden, metric = case(seed, dtype, everything_to_the_first_anchor=(seed == 11))
            want, mask, targets, target_hidden, assigned = official(attention, hidden, metric)
            rebuilt, mask2, targets2 = entry.visionzip_replay(attention, hidden, metric, DOMINANT - 1, CONTEXTUAL, dtype)
            fed = entry.anchor_only(rebuilt, hidden, mask, targets, DOMINANT, dtype)
            changed = int((fed[:, DOMINANT:] != want[:, DOMINANT:]).any(dim=-1).sum())
            rows = hidden[0, torch.where(mask[0])[0][targets]][None]
            out["cases"] += 1
            out["replay_equal_to_transcription"] += bool(torch.equal(rebuilt, want) and torch.equal(mask, mask2) and torch.equal(targets, targets2))
            out["dominant_unchanged"] += bool(torch.equal(fed[:, :DOMINANT], want[:, :DOMINANT]))
            out["contextual_equal_to_anchors"] += bool(torch.equal(fed[:, DOMINANT:], target_hidden.to(dtype))
                                                       and torch.equal(fed[:, DOMINANT:], rows.to(dtype)))
            out["changed_count_agrees"] += changed == int((assigned > 0).sum())
            if seed == 11:
                out["anchors_without_a_patch"].update(cases=1, changed=changed, unchanged=CONTEXTUAL - changed)
    return out


def recorded():
    """Part 2: the entry method that runs inside the hook, with an identity projector."""
    out = dict(cases=0, tensor_and_statistics_equal=0, recovery_equals_token_by_token=0)
    for dtype in (torch.float32, torch.float16):
        for seed in (3, 5, 11):
            attention, hidden, metric = case(seed, dtype, everything_to_the_first_anchor=(seed == 11))
            features, mask, targets, target_hidden, _ = official(attention, hidden, metric)
            recorder = entry.Recorder.__new__(entry.Recorder)
            recorder.clip, recorder.plan = (attention, hidden, metric), dict(task="synthetic", doc_id=0)
            recorder.owner = SimpleNamespace(model=SimpleNamespace(get_model=lambda: SimpleNamespace(mm_projector=lambda x: x)))
            fed, rest = recorder.anchor_only((features, "indices"), DOMINANT, CONTEXTUAL)
            got, want = recorder.anchors, statistics(features[:, DOMINANT:], fed[:, DOMINANT:])
            full = got["removed_term"]
            same = (torch.equal(fed, entry.anchor_only(features, hidden, mask, targets, DOMINANT, dtype)) and rest == "indices"
                    and got["contextual_changed"] == int((fed[:, DOMINANT:] != features[:, DOMINANT:]).any(dim=-1).sum())
                    and got["original_visual_sha256"] == entry.digest(features[0]) and got["fed_visual_sha256"] == entry.digest(fed[0])
                    and got["original_dominant_sha256"] == got["fed_dominant_sha256"] == entry.digest(features[0][:DOMINANT])
                    and got["dominant_kept_bitwise_equal"]
                    and all(abs(full[k] - want[k]) < 1e-5 for k in ("norm_ratio_to_original", "cosine_mean", "cosine_min")))
            moved = [i for i in range(CONTEXTUAL) if not torch.equal(fed[0, DOMINANT + i], features[0, DOMINANT + i])]
            n = len(moved)
            recovered = ((CONTEXTUAL * full["cosine_mean"] - (CONTEXTUAL - n)) / n,
                         CONTEXTUAL * full["norm_ratio_to_original"] / n)
            # token by token: the mean cosine over the changed tokens, and the removed norm summed over them
            # divided by n times the average original norm of all 24 tokens
            removed_norm = sum(float((features[0, DOMINANT + i].double() - fed[0, DOMINANT + i].double()).norm()) for i in moved)
            token_by_token = (sum(float(want["cosine"][0, i]) for i in moved) / n,
                              removed_norm / (n * features[0, DOMINANT:].double().norm(dim=-1).sum() / CONTEXTUAL))
            out["cases"] += 1
            out["tensor_and_statistics_equal"] += bool(same)
            out["recovery_equals_token_by_token"] += all(abs(x - y) < 1e-4 for x, y in zip(recovered, token_by_token))
    return out


def claims(new, reference):
    """Part 4, in this file's own words: what must hold between an ``anchors`` row and the true-position row."""
    got = new["visionzip_replay"].get("anchors")
    if got is None:
        return dict(record=False)
    return dict(
        record=True,
        positions=new["prefill_positions"] == reference["prefill_positions"],
        selection_and_order=(new["sequence_indices"] == reference["sequence_indices"]
                             and new["selected"] == reference["selected"]),
        inputs=all(new["inputs"][k] == reference["inputs"][k] for k in reference["inputs"]),
        original_features=got["original_visual_sha256"] == reference["visual_features_sha256"],
        dominant_tokens=(got["fed_dominant_sha256"] == got["original_dominant_sha256"] == new["dominant_embeds_sha256"]),
        features_fed_to_the_llm=got["fed_visual_sha256"] == new["visual_features_sha256"],
        intervention_reached_the_features=(got["contextual_changed"] > 0
                                           and new["visual_features_sha256"] != reference["visual_features_sha256"]),
        changed_count=(new["visual_features_sha256"] != reference["visual_features_sha256"]) == bool(got["contextual_changed"]))


def wrong(row):
    """The same row with one mistake the acceptance must notice."""
    def changed(**values):
        copy_ = copy.deepcopy(row)
        copy_["visionzip_replay"]["anchors"].update(values)
        return copy_
    index = list(row["sequence_indices"])
    index[5] += 1
    intact = dict(row["visionzip_replay"]["anchors"]["removed_term"])
    yield "positions numbered contiguously", dict(row, prefill_positions=list(range(row["length"])))
    yield "a selected index changed", dict(row, sequence_indices=index)
    yield "original features differ from the true-position run", changed(original_visual_sha256="0" * 64)
    yield "the LLM was not fed the projected anchor-only features", changed(fed_visual_sha256="1" * 64)
    yield "a dominant token moved", changed(dominant_kept_bitwise_equal=False)
    yield "a dominant embedding changed", changed(fed_dominant_sha256="2" * 64)
    yield "the dominant part of the original changed", changed(original_dominant_sha256="3" * 64)
    yield "23 contextual tokens", changed(contextual_tokens=23)
    yield "another image", dict(row, inputs=dict(row["inputs"], pixels="4" * 64))
    without = copy.deepcopy(row)
    without["visionzip_replay"].pop("anchors")
    yield "no anchor record", without
    yield "another order of the contextual tokens", dict(row, contextual_targets=list(row["contextual_targets"])[::-1])
    yield "the hook returned the original features (nothing changed)", changed(
        contextual_changed=0, removed_term=dict(norm_ratio_to_original=0.0, cosine_mean=1.0, cosine_min=1.0))
    yield "a changed count that disagrees with the visual digest", changed(contextual_changed=0)
    yield "the cosine is out of range", changed(removed_term=dict(intact, cosine_mean=-1.0, cosine_min=5.0))
    yield "the size of the removed term is negative", changed(removed_term=dict(intact, norm_ratio_to_original=-0.5))


def main():
    out = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), torch=torch.__version__,
               acceptance_script=dict(file=Path(acc.__file__).name, sha256=common.digest(Path(acc.__file__).resolve())),
               entry=dict(file=Path(entry.__file__).name, sha256=common.digest(Path(entry.__file__).resolve())),
               synthetic=construction(), recorded_method=recorded(), units={}, problems=[])
    if not all(out["synthetic"][k] == out["synthetic"]["cases"] for k in (
            "replay_equal_to_transcription", "dominant_unchanged", "contextual_equal_to_anchors", "changed_count_agrees")):
        out["problems"].append(f"synthetic construction: {out['synthetic']}")
    if not all(v == out["recorded_method"]["cases"] for k, v in out["recorded_method"].items() if k != "cases"):
        out["problems"].append(f"recorded statistics: {out['recorded_method']}")
    if out["synthetic"]["anchors_without_a_patch"] != dict(cases=1, changed=1, unchanged=23):
        out["problems"].append(f"anchors without a patch: {out['synthetic']['anchors_without_a_patch']}")
    source, reference = acc.reference_rows()
    accepted = sorted(p for p in (common.RUNS / UNIT).glob("formal-*/")
                      if (p / "acceptance.json").exists() and "-pre-" not in p.name)
    if not accepted:
        out["problems"].append(f"{UNIT}: no accepted attempt")
    else:
        record = json.loads((accepted[-1] / "acceptance.json").read_text())
        stat, seen = dict(rows=0, mutations={}, claims={}, entry_versions=set()), set()
        for attempt in record["attempts"]:
            stat["entry_versions"].add(attempt["code"]["diag_entry.py"])
            for row in common.lines(Path(attempt["path"]) / "diag-trace.jsonl"):
                if row["pass_name"] != "anchors" or row["subset_doc"] in seen:
                    continue
                seen.add(row["subset_doc"])
                reference_row = reference[int(row.get("origin", row["subset_doc"]))]
                held = claims(row, reference_row)
                out["problems"] += [f"expression {row['subset_doc']}: {x}" for x in acc.anchor_problems(row, reference_row, "row")]
                out["problems"] += [f"expression {row['subset_doc']}: this file's claim {k} does not hold"
                                    for k, ok in held.items() if not ok]
                for key, ok in held.items():
                    stat["claims"][key] = stat["claims"].get(key, 0) + bool(ok)
                stat["rows"] += 1
                for name, mutated in wrong(row):
                    stat["mutations"][name] = stat["mutations"].get(name, 0) + bool(acc.anchor_problems(mutated, reference_row, "mutated"))
        if stat["rows"] != 955 or any(v != stat["rows"] for v in stat["claims"].values()) or any(
                v != stat["rows"] for v in stat["mutations"].values()):
            out["problems"].append(f"{UNIT}: self-test incomplete {stat}")
        stat["entry_versions"] = sorted(stat["entry_versions"])
        stat["mutations"] = dict(sorted(stat["mutations"].items()))
        out["units"][UNIT] = stat
        out["reference"] = source
    (common.RECORDS / "anchors-selftest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("synthetic:", out["synthetic"])
    print("recorded method:", out["recorded_method"])
    for unit, s in out["units"].items():
        print(f"{unit:34s} rows {s['rows']} claims held {min(s['claims'].values())}-{max(s['claims'].values())} in "
              f"{len(s['claims'])} kinds; mutations caught {sum(s['mutations'].values())}/{len(s['mutations']) * s['rows']} "
              f"in {len(s['mutations'])} kinds; entry {[v[:8] for v in s['entry_versions']]}")
    print("problems:", out["problems"] or "none")
    return 1 if out["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
