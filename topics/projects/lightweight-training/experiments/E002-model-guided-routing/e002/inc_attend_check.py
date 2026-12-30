"""CPU reconstruction of full attention routes, token positions, scoring and overlap."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

import torch

from . import inc_attend as att, inc_score
from .cohort import Sample
from .config import EOS, QWEN_DIR, digest, load_pilot
from .inc_attend import ARMS, BASES, read, require
from .inc_order_check import validate_answer
from .inc_parent import emit
from .inc_relay import selected
from .lm import LM
from .main_table import candidates
from .runlog import tensor_digest, write_json


def tokenizer():
    from transformers import AutoTokenizer
    lm = object.__new__(LM)
    lm.tok = AutoTokenizer.from_pretrained(QWEN_DIR, local_files_only=True)
    lm.prefix = load_pilot()["qa"]["prefix"]
    lm.im_end = lm.tok.convert_tokens_to_ids("<|im_end|>")
    return lm


def positions(n, cells, text):
    """Physical positions stay in the original two-slot 24x24 grids."""
    def image(start, indices):
        return start + torch.stack((torch.zeros_like(indices), indices//24, indices%24))

    def words(start, length):
        return torch.arange(start, start+length).repeat(3, 1)

    stride = {16:6, 64:3, 576:1}[n]
    anchors = torch.arange(576).reshape(24, 24)[::stride, ::stride].flatten()
    pos = torch.cat((words(0, 15), image(15, anchors), words(39, 2),
                     image(41, cells), words(65, text-17)), 1)
    return anchors, pos[:, None]


def rank(scores):
    values = scores.flatten().tolist()
    require(len(values) == 576 and torch.isfinite(scores).all(), "nonfinite or missing scores")
    return sorted(range(576), key=lambda i: (-values[i], i))


def rankings(raw, dev):
    # Average before slicing the grid, to preserve the original FP32 reduction order.
    pred, stem = [rank(raw[k][7:21].mean(dim=0)[593:1169]) for k in ("pred", "stem")]
    late = rank(dev)
    strengths = [{cell:576-i for i, cell in enumerate(order)} for order in (late, stem)]
    joint = sorted(range(576), key=lambda c: (-strengths[0][c]*strengths[1][c], c))
    return dict(zip(ARMS, (pred[:72], pred[:24], stem[:24], joint[:24])))


def validate_taps(raw, length, spans):
    slots = dict(ref_raw=torch.arange(15, 591), qry_raw=torch.arange(593, 1169))
    require(raw["slot_rows"] == dict(ref_raw=576, qry_raw=576) and raw["pred_row"] == length-1
            and torch.equal(raw["ref_rows"], slots["ref_raw"]) and torch.equal(raw["query_rows"], slots["qry_raw"])
            and torch.equal(raw["stem_rows"], spans.stem) and torch.equal(raw["option_rows"], spans.options)
            and spans.stem.numel() > 0, "reader or image rows")
    readers = dict(pred=length-1, stem=int(spans.stem[-1]))
    if spans.options.numel():
        readers["options"] = int(spans.options[-1])
    else:
        require(raw["options"] is None, "unexpected option rows")
    require(raw["mass"].keys() == readers.keys(), "reader groups")
    for k, last in readers.items():
        p = raw[k]
        require(p.shape == (28, length) and p.dtype == torch.float32 and bool((p >= 0).all())
                and torch.allclose(p.sum(1), torch.ones(28), atol=1e-6, rtol=1e-6)
                and not p[:, last+1:].count_nonzero(), "invalid attention")
        for tag, rows in slots.items():
            require(torch.allclose(raw["mass"][k][tag], p[:, rows].sum(1), atol=1e-7, rtol=1e-5),
                    "slot mass differs")


def validate_row(row, q, arm, lm, text, spans, order, n, x, info, template_hash, ref_hash, att_hash=None):
    qid = q["question_id"]
    require(row["key"] == [arm, "base", qid] and row["question_id"] == row["asked_id"] == qid
            and row["support"] == "R1" and row["variant"] == "base" and row["arm"] == arm
            and row["test"] == ("inc-native" if arm in BASES else "inc-attend")
            and all(row[k] == q[k] for k in ("small_batch", "defect_code")), "identity")
    cells = torch.tensor(sorted(order))
    require(cells.unique().numel() == cells.numel() and 0 <= cells[0] <= cells[-1] < 576, "invalid cells")
    anchors, pos = positions(n, cells, text)
    hashes = [ref_hash, tensor_digest(anchors), tensor_digest(x["z"][cells]), tensor_digest(cells)]
    expected = dict(info, row_hashes=hashes, template_sha256=template_hash, pos_sha256=tensor_digest(pos))
    sel = dict(expected, ref_anchors=anchors.tolist(), query_cells=cells.tolist())
    if arm in ARMS:
        require(row["selection"] == dict(sel, order=order, attention_sha256=att_hash), "route or fingerprint")
    else:
        require(all(row["selection"][k] == v for k,v in sel.items()), "parent route or fingerprint")
    inp = dict(rows_ref=n, rows_query=len(cells), text_tokens=text, length=pos.size(-1),
               stem_tokens=spans.stem.numel(), option_tokens=spans.options.numel(),
               query_index="all" if len(cells) == 576 else (593+cells).tolist())
    require(row["input"] == inp, "physical query positions")
    validate_answer(row, q)
    a = row["answer"]
    require(a["text"] == lm.tok.decode(a["ids"], skip_special_tokens=True)
            and a["decode_first"] == (int(pos.max())+1 if a["steps"] > 1 else None)
            and a["first_in_candidates"] == (a["first_token"] in candidates(q))
            and a["stop"] == ("eos" if a["ids"][-1] in EOS else "limit")
            and (a["stop"] == "eos" or a["steps"] == q["max_new_tokens"]), "decode evidence")
    z = inc_score.join(row, q)
    z.update(cells=sel["query_cells"], budget=(n, len(cells)))
    return z, expected


def verify_shard(shard, sample, files, pool, seen):
    top, stage = sample.run.parent, shard.parent.name
    cfg = top/f"config/{stage}.queue.json"
    snap = top/f"provenance/{stage}/source.json"
    queue, snapshot = read(cfg), read(snap)
    require(shard.parent.parent == top/"work" and queue["stage"] == stage
            and queue["run"] == str(top) and queue["source_hash"] == digest(snap), "queue mismatch")
    job, = [j for j in queue["jobs"] if j["run"] == str(shard)]
    split = shard/"pairs.json"
    ids = read(split)
    require(ids and len(set(ids)) == len(ids) and set(ids) <= pool.keys() and not seen.intersection(ids),
            "duplicate, absent or unknown pair")
    seen.update(ids)
    cmd = ["e002.inc_attend", "--source", str(sample.run), "--pairs", str(split)]
    require(job["cmd"] == cmd and job["n"] == len(ids) and job["name"] == shard.name
            and job["pairs_sha256"] == digest(split) and job["data_sha256"] == sample.manifest_sha256,
            "job mismatch")
    meta_file = shard/"provenance/attend.json"
    fp = digest(meta_file)
    subset = {name:entry for name,entry in files.items() if set(read(Path(name)/"pairs.json")).intersection(ids)}
    expected = att.metadata(sample, ids, digest(split), subset)
    expected["source_files"] = {f:snapshot["files"][f] for f in att.FILES}
    require(read(meta_file) == expected, "metadata mismatch")
    path = shard/"answers/attend.jsonl"
    notes = att.accepted(shard, cmd, fp, path)
    witness = shard/"acceptance/replay.json"
    require(notes["replay_sha"] == digest(witness) and read(witness)["fingerprint"] == fp, "replay metadata")
    records = {}
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            key = (r["arm"], r["question_id"])
            require(r["fingerprint"] == fp and r["status"] == "passed" and key not in records, "stale or duplicate")
            records[key] = r
    require(notes["expected"] == len(records) == len(ARMS)*sum(len(sample.by_pair[pid]) for pid in ids),
            "record count")
    evidence = dict(answers_sha=notes["answers_sha"], replay_sha=notes["replay_sha"], rows=len(records),
                    metadata_sha=fp, queue=digest(cfg), source=digest(snap), pairs_sha=digest(split))
    return ids, records, read(witness), evidence


def verify_question(q, lm, x, info, shard, fp, parent, records, refs, preds):
    qid = q["question_id"]
    full = lm.ids_for(lm.template(q["body"]), [576, 576])
    spans = lm.text_spans(full, q["body"])
    require(lm.layout(full) == [(15,591), (593,1169)], "template layout")
    path = att.raw_path(shard, qid)
    sha = digest(path)
    raw = torch.load(path, weights_only=True, map_location="cpu")
    require(raw["question_id"] == qid and raw["fingerprint"] == fp, "foreign attention")
    validate_taps(raw, full.numel(), spans)
    late = x["dev"][att.TAPS.index(24)]
    orders = dict(zip(BASES, (rank(x["dev"][att.TAPS.index(16)])[:72], rank(late)[:24],
                              x["div"].tolist(), list(range(576)))))
    orders.update(rankings(raw, late))
    done = {}
    for arm, order in orders.items():
        n = 576 if arm == "full.full" else 16 if arm.endswith(".pool") else 64
        r = parent[arm,qid] if arm in BASES else records.pop((arm,qid))
        ref = x["ref_z"] if n == 576 else parent[BASES[int(n == 64)],qid]["selection"]["row_hashes"][0]
        require(refs.setdefault((info["support_view_id"], n), ref) == ref, "inconsistent R1 digest")
        z, source = validate_row(r, q, arm, lm, full.numel()-1152, spans, order, n, x, info,
                                 tensor_digest(full), ref, sha)
        if arm == "full.full":
            require(raw["origin"] == source, "changed full input")
        if arm in ARMS:
            key = tuple(source["row_hashes"])
            if key in done:
                first = done[key]
                require(r["reused_from"] == first["arm"] and r["seconds"] == 0.
                        and all(r[k] == first[k] for k in ("answer", "scores", "margin")), "reuse mismatch")
            else:
                require("reused_from" not in r and r["seconds"] >= 0., "unexpected reuse")
                done[key] = r
        require(qid not in preds[arm], "duplicate question")
        preds[arm][qid] = z
    return len(done)


def report(folder, preds, pairs, items, evidence):
    results, reports, products, flips = {}, [], [], []
    for arm, values in preds.items():
        require(values.keys() == preds["full.full"].keys(), "unpaired questions")
        geo = {z["view"]:z["cells"] for z in values.values() if z["kind"] == "binary"}
        row, cases, by_product = inc_score.metrics(arm, values, pairs, items, geo)
        row.update(extra_full_prefill=int(arm in ARMS), extra_visual_rows=1152 if arm in ARMS else 0)
        for qid, z in values.items():
            case = cases[z["pair"]]
            tag = ("N" if z["role"] == "normal" else "V")+"_"+z["kind"]
            cells = set(z["cells"])
            for ref in (BASES[0], BASES[1], ARMS[1], ARMS[2]):
                old = preds[ref][qid]
                case[tag+"_intersection_"+ref] = len(cells.intersection(old["cells"]))
                case[tag+"_first_changed_"+ref] = int(z["first"] != old["first"])
            if z["role"] == "visible":
                cov = torch.as_tensor(items[z["view"]]["coverage"], dtype=torch.float64).flatten()
                case[tag+"_coverage"] = float(cov[z["cells"]].sum()/cov.sum())
            if z["kind"] != "binary":
                previous = values[z["view"]+"::binary"]["cells"]
                case[tag+"_replaced_from_binary"] = len(cells.difference(previous))
        reports.append(row)
        results[arm] = cases
        products.extend(by_product)
    for ref, base in results.items():
        for arm, cases in results.items():
            if arm != ref:
                for r in inc_score.compare(base, cases):
                    flips.append(dict(reference=ref, arm=arm, **r))
    folder.mkdir(parents=True, exist_ok=False)
    for name, rows in (("main", reports), ("product", products), ("flips", flips),
                       ("cases", [v for by_pair in results.values() for v in by_pair.values()])):
        emit(folder/(name+".csv"), rows)
    evidence.update(arms=list(results), n=len(pairs), questions=len(preds["full.full"]),
                    sha={f.name:digest(f) for f in folder.glob("*.csv")})
    write_json(folder/"audit.json", evidence)


def run(args):
    sample = Sample(args.source.resolve(strict=True))
    pairs = {p["pair_id"]:p for p in selected(sample, args.pairs)}
    top = sample.run.parent
    require(not args.output.exists() and not any(args.output.resolve().is_relative_to(p)
            for p in (sample.run, top/"cache", top/"work")), "unsafe or existing output")
    parent, files = att.parents(sample, set(pairs))
    lm = tokenizer()
    seen, refs, shards, preds = set(), {}, {}, defaultdict(dict)
    for path in args.runs:
        shard = path.resolve(strict=True)
        ids, records, witness, evidence = verify_shard(shard, sample, files, pairs, seen)
        qid = pairs[ids[0]]["normal"]["view_id"]+"::binary"
        original = parent["full.full", qid]
        require(witness["parent"] == original["key"] and att.native.same(witness["answer"], original)
                and witness["answer"]["answer"] == original["answer"], "full replay mismatch")
        generations = 0
        for pid in ids:
            for _, item in sample.sides(pairs[pid]):
                x, info = att.cache(sample, pairs[pid], item, "cpu")
                for q in sample.questions_of(item["view_id"]):
                    generations += verify_question(q, lm, x, info, shard, evidence["metadata_sha"],
                                                   parent, records, refs, preds)
        require(not records, "unexpected answers")
        evidence.update(generations=generations, reused=evidence["rows"]-generations,
                        full_prefills=evidence["rows"]//len(ARMS), full_replay=qid)
        shards[str(shard)] = evidence
    require(seen == pairs.keys(), "incomplete cohort")
    evidence = dict(shards=shards, parents=files, source=str(sample.run), manifest=sample.manifest_sha256,
                    pairs_sha=digest(args.pairs), scorer=digest(inc_score.__file__), checker=digest(__file__),
                    notes=["All four arms share a 576+576 full prefill per question. Extra costs exclude replay.",
                           "Cells are ranked on layers 8–21 inclusive. The joint arm uses geometric mean of descending rank strengths.",
                           "Coverage in main is binary only. Per-question coverage and raw intersections are in cases.",
                           "No CPU inference. Reference values verified against accepted full and pool SHA256 digests."])
    report(args.output, preds, pairs, sample.items, evidence)
    print(len(pairs), "pairs", len(preds), "arms", len(preds["full.full"]), "questions")


if __name__ == "__main__":
    run(att.arguments(check=True))
