"""CPU verification of F1 inputs, conservation, controls and paired choice scores.

--pairs supplies the exact union. --runs supplies independent E002_RUN shards.
No checkpoint is loaded. FP32 probabilities are reconstructed from the
recorded stock distribution and specificity vectors with NumPy in FP64.
"""
from __future__ import annotations

import base64
from collections import defaultdict
import json
import math
from statistics import mean, median

import numpy as np
import torch

from . import inc_focus as f
from .cohort import Sample, view_key
from .config import QWEN_DIR, digest, load_pilot
from .inc_focus import ARMS, BASE, KINDS, LAYERS, require
from .inc_order_check import validate_answer
from .inc_relay import selected
from .inc_score import join
from .questions import reordered
from .runlog import tensor_digest, write_json


def tokenizer_only():
    from transformers import AutoTokenizer
    lm = object.__new__(f.engine.LM)
    lm.tok = AutoTokenizer.from_pretrained(QWEN_DIR, local_files_only=True)
    lm.prefix = load_pilot()["qa"]["prefix"]
    lm.im_end = lm.tok.convert_tokens_to_ids("<|im_end|>")
    return lm


def positions(cells, length):
    def text(offset, count):
        return torch.arange(offset, offset+count).repeat(3, 1)

    def slot(offset, ids):
        return torch.stack((torch.zeros_like(ids), ids//24, ids%24))+offset

    anchors = torch.arange(576).reshape(24,24)[::3,::3].flatten()
    return torch.cat([text(0,15),slot(15,anchors),text(39,2),slot(41,cells),text(65,length-105)], 1)[:,None]


def check_cells(sample, sel, q, support):
    path = sample.run/"features/qwen"/(view_key(q["view_id"])+".pt")
    require(sel["source"] == str(path) and sel["source_hash"] == digest(path), "feature provenance")
    cached = torch.load(path, map_location="cpu", weights_only=True)
    require(cached["view_id"] == q["view_id"] and cached["support_view_id"] == support == sel["support_view_id"]
            and cached["support"] == sel["support"] == "R1" and tuple(cached["taps"]) == f.inc_native.TAPS,
            "cache identity")
    values = cached["dev"][cached["taps"].index(24)].float().tolist()
    cells = torch.tensor(sorted(sorted(range(576), key=lambda i: (-values[i],i))[:24]))
    anchors = torch.arange(576).reshape(24,24)[::3,::3].flatten()
    require(sel["query_mode"] == "late24" and sel["ref_mode"] == "avg64" and sel["expression"] is None
            and sel["reference"] == {"source":"pool", "grid":[8,8]} and sel["ref_anchors"] == anchors.tolist()
            and sel["query_cells"] == cells.tolist() and sel["row_hashes"][1:] ==
            [tensor_digest(t) for t in (anchors, cached["z"][cells], cells)], "selected cells or hashes")
    return cells


def template(lm, q, cells):
    ids = lm.ids_for(lm.template(q["body"]), [576,576])
    require(lm.layout(ids) == [(15,591),(593,1169)], "image boundaries")
    spans = lm.text_spans(ids, q["body"])
    length = ids.numel()-f.REMOVED
    contents = f.content_rows(lm.tok,ids,spans.options-f.REMOVED,q["menu"],q["options"])
    for letter, rows in contents.items():
        require(lm.tok.decode(ids[0,[r+f.REMOVED for r in rows]].tolist()) == " "+q["options"][letter],
                "content decode")
    inp = dict(length=length, rows_ref=64, rows_query=24, query_index=(cells+593).tolist(),
               text_tokens=length-88, stem_tokens=spans.stem.numel(), option_tokens=spans.options.numel())
    return inp, contents, dict(pos_sha256=tensor_digest(positions(cells,length)), template_sha256=tensor_digest(ids))


def weights(trace, arm):
    require([r["layer"] for r in trace] == list(LAYERS), "layer coverage")
    scores = np.array([r["scores"] for r in trace], dtype=np.float64)
    require(scores.shape == (7,2,24) and np.isfinite(scores).all() and scores.min() >= 0, "specificity shape")

    def read(key):
        a = np.stack([np.frombuffer(base64.b64decode(r[key],validate=True), dtype="<f4") for r in trace])
        require(a.shape == (7,28*24) and np.isfinite(a).all() and a.min() >= 0, "invalid weights")
        return a.astype(np.float64).reshape(7,28,24)

    stock, target = read("stock"), read("target")
    mass = stock.sum(-1)
    err = abs(mass-target.sum(-1))
    require(mass.max() <= 1+1e-6 and err.max() < 1e-6, "not mass matched")
    x = scores[:,int(arm=="no-ref")]
    diff = x[:,:,None]-x[:,None,:]
    ranks = (diff > 0).sum(-1) + .5*((diff == 0).sum(-1)-1)
    proposal = stock*(1+ranks[:,None,:]/23)
    proposal *= (mass / np.maximum(proposal.sum(-1),1e-30))[:,:,None]
    wanted = proposal.copy()
    if arm == "shuffle":
        order = np.argsort(stock,axis=-1,kind="stable")
        donor = np.roll(order.reshape(7,28,6,4),1,axis=3).reshape(7,28,24)
        np.put_along_axis(wanted,order,np.take_along_axis(proposal,donor,-1),-1)
    elif arm == "identity":
        require(np.array_equal(stock,target), "identity weights")
        wanted = stock
    require(np.allclose(wanted,target,atol=1e-30,rtol=2e-6), "target differs from proposed rule")
    for row in trace:
        require(row["multiset_error"] == 0 and 0 <= row["mass_error"] < 1e-6 and math.isfinite(row["gap"])
                and 0 <= row["changed"] <= 3584 and (row["changed"] == 0) == (row["gap"] == 0)
                and row["gap"] >= 0 and (arm != "identity" or row["changed"] == 0), "invalid BF16 trace")
    tv = .5*abs(stock-target).sum(-1)
    return scores, stock, dict(max_error=float(err.max()), mean_mass=float(mass.mean()), mean_tv=float(tv.mean()),
                               max_gap=max(t["gap"] for t in trace), changed_layers=sum(t["gap"]>0 for t in trace))


def check_group(rows, prior, question, variant, witness, cells, lm, costs):
    q = reordered(question) if variant == "shift" else question
    qid = question["question_id"]
    inp, contents, hashes = template(lm,q,cells)
    sel = dict(prior["selection"], **hashes)
    require(set(rows) == set(ARMS), "missing arm")
    joined, traces = {}, {}
    for arm in ARMS:
        row = rows[arm]
        replay = arm == "identity" and variant == "base" and witness
        reused = arm == "identity" and variant == "base" and not witness
        require(row["arm"] == arm and row["variant"] == variant and row["question_id"] == qid
                and row["asked_id"] == q["question_id"] and row["key"] == [arm,variant,qid]
                and row["test"] == "inc-focus" and row["support"] == "R1" and row["input"] == inp
                and row["selection"] == sel and row["content"] == contents and row["replay"] == replay
                and all(row[k] == q[k] for k in ("small_batch","defect_code")), "identity/template/content mismatch")
        validate_answer(row,q)
        z = join(row,question)
        answer = row["answer"]
        require(answer["text"] == lm.tok.decode(answer["ids"],skip_special_tokens=True)
                and answer["decode_first"] == (65+inp["length"]-105 if answer["steps"]>1 else None),
                "decode text or position")
        z.update(token_correct=answer["first_token"] == ord(q["truth_letter"])-33,
                 semantic=q["menu"].get(z["pred"]), non_none=z["state"] in ("correct","other"))
        if arm == "identity" and variant == "base":
            require(f.inc_native.same(row,prior) and row["answer"] == prior["answer"], "identity replay")
        if reused:
            require(row["reused_from"] == BASE and row["seconds"] == 0 and not row["trace"]
                    and row["extra_macs"] == 0, "reuse")
        else:
            require("reused_from" not in row and row["seconds"] >= 0 and row["extra_macs"] ==
                    f.extra_macs(inp["length"],sum(map(len,contents.values()))), "extra cost")
            traces[arm] = weights(row["trace"],arm)
        costs[(variant,arm)].append(dict(extra_macs=row["extra_macs"], seconds=row["seconds"],
                                         reused=int(reused),replay=int(replay),steps=0 if reused else answer["steps"]))
        joined[arm] = z
    reference, stock0, _ = traces["focus"]
    for arm, (scores,stock,diag) in traces.items():
        require(np.array_equal(scores,reference) and np.array_equal(stock[0],stock0[0]),
                "arm differed before prediction intervention")
        diag["post15_mass_drift_vs_focus"] = float(abs(stock[1:].sum(2)-stock0[1:].sum(2)).mean())
        joined[arm]["diag"] = diag
    return joined


def margin(z, letter):
    scores = z["scores"]
    other = [x for name,x in scores.items() if name not in (letter,z["none"])]
    return scores[letter]-max(other), 1+sum(x>scores[letter] for x in other)


def describe(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), mean=mean(values), median=median(values),
                positive=sum(v>0 for v in values), zero=sum(v==0 for v in values))


def effects(groups):
    """Keep all questions for outcomes. Use only complete same-menu pairs for difference-in-differences."""
    output = {}
    for arm in ARMS:
        cases = [g[arm] for g in groups]
        by_pair = defaultdict(dict)
        for z in cases:
            require(z["role"] not in by_pair[z["pair"]], "duplicate paired role")
            by_pair[z["pair"]][z["role"]] = z
        require(all(len(pair) < 2 or pair["visible"]["menu"] == pair["normal"]["menu"]
                    for pair in by_pair.values()), "different pair menus")
        require(all(g[arm]["menu"] == g["identity"]["menu"] for g in groups), "different arm menus")
        out = {}
        for role in ("visible","normal"):
            items = [z for z in cases if z["role"] == role]
            out[role] = dict(n=len(items), correct=sum(z["correct"] for z in items),
                             first_token_correct=sum(z["token_correct"] for z in items),
                             non_none=sum(z["non_none"] for z in items), invalid=sum(z["invalid"] for z in items),
                             ties=sum(z["tie"] for z in items), gate=describe([z["gate"] for z in items]))
            if role == "visible":
                stats = [margin(z,z["letter"]) for z in items]
                out[role].update(true_margin=describe([s for s,_ in stats]), rank=describe([r for _,r in stats]))
        diag = [z["diag"] for z in cases if "diag" in z]
        if diag:
            out["trace"] = {k:describe([x[k] for x in diag]) for k in diag[0]}
            out["trace"]["worst_error"] = max(x["max_error"] for x in diag)
        out["vs"] = {}
        for control in (ARMS if arm=="focus" else ["identity"]):
            if arm == control:
                continue
            ref = {g[control]["rid"]: g[control] for g in groups}
            delta = {}
            for role in ("visible","normal"):
                pairs = [(z,ref[z["rid"]]) for z in cases if z["role"] == role]
                delta[role] = dict(rescued=sum(a["correct"] and not b["correct"] for a,b in pairs),
                                   lost=sum(b["correct"] and not a["correct"] for a,b in pairs),
                                   gate=describe([a["gate"]-b["gate"] for a,b in pairs]))
            changes, products = [], defaultdict(list)
            for p in by_pair.values():
                if len(p) < 2:
                    continue
                v,n = p["visible"],p["normal"]
                letter = v["letter"]
                def gap(z):
                    return margin(z,letter)[0]-margin(ref[z["rid"]],letter)[0]
                dv, dn = gap(v),gap(n)
                changes.append((dv,dn,dv-dn))
                products[v["product"]].append(dv-dn)
            delta.update(visible_true=describe([a for a,_,_ in changes]),
                         normal_same_letter=describe([b for _,b,_ in changes]),
                         paired_difference=describe([d for _,_,d in changes]),
                         by_product={k:describe(v) for k,v in products.items()},
                         macro=describe([mean(v) for v in products.values()]))
            out["vs"][control] = delta
        output[arm] = out
    return output


def run(args):
    require(not args.output.exists() and not args.output.resolve().is_relative_to(args.source.resolve())
            and not args.output.resolve().is_relative_to(args.baseline.resolve()), "unsafe output")
    sample = Sample(args.source.resolve(strict=True))
    pairs = selected(sample,args.pairs)
    all_ids = {p["pair_id"]:p for p in pairs}
    keys = f.expected(sample,pairs,args.variants)
    parent, files = f.baseline(sample,args.baseline,{k[-1] for k in keys})
    seen, aggregated, costs, shards = set(), defaultdict(dict), defaultdict(list), []
    lm = tokenizer_only()
    for shard in args.runs:
        shard = shard.resolve(strict=True)
        path = shard/"provenance/focus.json"
        fp = digest(path)
        meta = json.loads(path.read_text())
        ids = meta["pairs"]
        require(ids and set(ids) <= all_ids.keys() and not seen.intersection(ids)
                and len(set(ids)) == len(ids), "shard IDs overlap or out of scope")
        seen.update(ids)
        split = shard/"pairs.json"
        if split.exists():
            require(ids == json.loads(split.read_text()) and digest(split) == meta["pairs_sha"], "shard list")
        else:
            require(ids == json.loads(args.pairs.read_text()) and digest(args.pairs) == meta["pairs_sha"],
                    "supply per-shard pairs.json")
        m = f.metadata(args,sample,ids,files)
        m["pairs_sha"] = meta["pairs_sha"]
        require(meta == m, "shard metadata")
        wanted = f.expected(sample,[all_ids[x] for x in ids],args.variants)
        groups = defaultdict(dict)
        actual = set()
        answers = shard/"answers/focus.jsonl"
        end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
        require(end["status"] == "passed" and end["event"] == "end" and end["fingerprint"] == fp
                and end["notes"]["answers_sha"] == digest(answers) and end["notes"]["expected"] == len(wanted),
                "stage checksum")
        with answers.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row["key"])
                require(key in wanted and key not in actual and row["fingerprint"] == fp, "duplicate or stale row")
                actual.add(key)
                groups[key[1:]][key[0]] = row
        require(actual == wanted, "incomplete shard")
        first = set()
        for pid in ids:
            pair = all_ids[pid]
            reference_hash = None
            for _, item in sample.sides(pair):
                cells, selection = None, None
                for q in sample.questions_of(item["view_id"]):
                    if q["kind"] not in KINDS:
                        continue
                    qid = q["question_id"]
                    prior = parent[qid]
                    join(prior,q)
                    if cells is None:
                        selection = prior["selection"]
                        cells = check_cells(sample,selection,q,pair["support"]["R1"])
                        reference_hash = reference_hash or selection["row_hashes"][0]
                        require(reference_hash == selection["row_hashes"][0], "different supports within pair")
                    require(all(prior["selection"][k] == selection[k] for k in selection
                                if k not in ("pos_sha256","template_sha256")), "different inputs between questions")
                    for variant in args.variants:
                        witness = variant == "base" and q["kind"] not in first
                        if witness:
                            first.add(q["kind"])
                        z = check_group(groups[variant,qid],prior,q,variant,witness,cells,lm,costs)
                        aggregated[variant,q["kind"]][qid] = z
        shards.append(dict(path=str(shard), answers=end["notes"]["answers_sha"],fingerprint=fp, n=len(actual)))
    require(seen == set(all_ids), "missing pairs")
    stats = {v+"."+k:effects(list(g.values())) for (v,k),g in aggregated.items()}
    accounting = {v+"."+arm:dict(n=len(rows),**{k:sum(x[k] for x in rows) for k in rows[0]})
                  for (v,arm),rows in costs.items()}
    stability = {}
    if set(args.variants) == {"base","shift"}:
        for k in KINDS:
            for arm in ARMS:
                for role in ("normal","visible"):
                    cases = [(g[arm],aggregated["shift",k][qid][arm])
                             for qid,g in aggregated["base",k].items() if g[arm]["role"] == role]
                    stability[k+"."+arm+"."+role] = dict(n=len(cases),
                        same_valid_semantic=sum(a["semantic"] is not None and a["semantic"] == b["semantic"]
                                                for a,b in cases),
                        both_correct=sum(a["correct"] and b["correct"] for a,b in cases))
            for control in ("identity","no-ref","shuffle"):
                directions = []
                for qid,g in aggregated["base",k].items():
                    if g["focus"]["role"] != "visible":
                        continue
                    pair = g["focus"]["pair"]
                    n = sample.items[all_ids[pair]["normal"]["view_id"]]
                    normal_id = next(t["question_id"] for t in sample.questions_of(n["view_id"]) if t["kind"] == k)
                    if normal_id not in aggregated["base",k]:
                        continue
                    def contrast(v):
                        a,b = aggregated[v,k][qid], aggregated[v,k][normal_id]
                        letter = a["focus"]["letter"]
                        def change(z):
                            return margin(z["focus"],letter)[0]-margin(z[control],letter)[0]
                        return change(a)-change(b)
                    directions.append((contrast("base"),contrast("shift")))
                stability[k+".paired_vs_"+control] = dict(n=len(directions),
                    both_up=sum(a>0 and b>0 for a,b in directions), both_down=sum(a<0 and b<0 for a,b in directions),
                    reversed=sum(a*b<0 for a,b in directions), neutral=sum(a*b==0 for a,b in directions),
                    average=describe([.5*(a+b) for a,b in directions]))
    write_json(args.output,dict(shards=shards, pairs=len(seen), records=len(keys), stats=stats, costs=accounting,
               stability=stability, module=digest(__file__), baseline=files, pairs_sha=digest(args.pairs),
               pairing="visible true-vs-best-other non-none margin change minus normal same-letter change",
               scope="Each arm conserves its own current query mass, independently at each layer and head.",
               cost="Extra FP32 dot-product MACs only, excluding reductions, ordinary prefill/decode and vision.",
               reference="R1 row values checked against parent hashes. Only query rows reconstructed from cache."))


if __name__ == "__main__":
    run(f.arguments(check=True))
