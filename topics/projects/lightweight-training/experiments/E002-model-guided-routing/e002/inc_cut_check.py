"""Independent CPU checks of D6-2 source rows, attention-dose matching and same-pair effects."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import torch

from . import inc_cut as cut, inc_relay, scoring
from .cohort import Sample, view_key
from .config import YES, NO, digest, hkey
from .inc_cut import require
from .runlog import tensor_digest, write_json


def expected_inputs(model):
    """Frozen binary template. AD comparison positions are diagonal but do not denote image cells."""
    ad = model == "ad"
    width = 676 if ad else 576
    prefix = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 151652]
    suffix = [151653, 785, 1156, 2168, 4933, 264, 4622, 5785, 13, 21806, 279, 3405, 911, 279, 2086,
              2168, 1172, 624, *cut.STEM, 151645, 198, 151644, 77091, 198]
    ids = torch.tensor([prefix + [151655]*width + [151653, 151652] + [151655]*width + suffix])
    pieces = [torch.arange(15).repeat(3, 1)]
    for length in (2, 39):
        start = int(pieces[-1].max()) + 1
        ij = torch.arange(576)
        pieces.append(torch.stack([torch.zeros_like(ij), ij//24, ij%24])+start)
        if ad:
            diag = torch.arange(100)
            pieces.append(torch.stack([torch.zeros_like(diag), diag, diag])+start)
        pieces.append(torch.arange(length).repeat(3, 1) + int(pieces[-1].max()) + 1)
    return ids, torch.cat(pieces, 1)[:, None, :]


def verify_profile(profile, model, old, qid):
    ids, pos = expected_inputs(model)
    length = ids.shape[-1]
    stem = list(range(length-21, length-5))
    width = (length-56)//2
    require(torch.equal(profile["ids"], ids) and torch.equal(profile["pos"], pos)
            and profile["stem_rows"].tolist() == stem, "template, position or stem mismatch")
    require(old["question_id"] == qid and old["pred_row"] == length-1 and old["kind"] == "binary"
            and old["ref_rows"].tolist() == list(range(15, 15+width))
            and old["query_rows"].tolist() == list(range(17+width, 17+width*2)), "parent slots")
    for name in cut.READERS:
        x = profile[name]
        require(x.shape == (7, length) and x.dtype == torch.float32 and bool(torch.isfinite(x).all())
                and float(x.min()) >= 0 and float((x.sum(1)-1).abs().max()) < 2e-5, "invalid attention")
        if name != "last":
            require(torch.allclose(x, old[name][14:21], atol=2e-7, rtol=1e-5), "parent attention mismatch")
        if name in ("last", "stem"):
            require(not bool(x[:, stem[-1]+1:].any()), "future attention")
    require(bool((profile["last"] <= 16*profile["stem"]+1e-7).all()), "final stem not contained in mean")
    return {"last": stem[-1:], "stem": stem, "pred": [length-1]}


def control_sets(target, seed, model):
    def hashed(size, name):
        return sorted(range(size), key=lambda i: hkey(42, "e002-control", [seed, name, str(i)]))

    random = [i for i in hashed(576, "inc-cut-raw") if i not in target][:72]
    groups = dict(target=target, random=sorted(random), empty=[])
    if model == "ad":
        halves = hashed(100, "inc-cut-cmp")
        groups.update(half_a=sorted(halves[:50]), half_b=sorted(halves[50:]))
    return groups


def validate_mass(sel, profile, cols, start, target, groups):
    kind = sel["control"]
    selected = sel["cells"]
    require(len(selected) == 72 and selected == sorted(set(selected)) and min(selected) >= 0 and max(selected) < 576,
            "invalid physical cell IDs")
    if kind != "target":
        require(not set(selected) & set(target), "target leaks into negative control")
    slot = profile[:, start:start+576].double()
    if kind == "mass":
        require(selected == cut.match(slot.numpy(), target, groups["random"]), "mass set not reproducible")
    goal = slot[:, target].sum(1)
    actual = profile[:, cols].double().sum(1)
    delta = actual - goal
    total, l1 = float(delta.sum().abs()/goal.sum()), float(delta.abs().sum()/goal.sum())
    quality = sel["match"]
    remaining = slot[:, sorted(set(range(576))-set(target))].sum(0).sort().values
    low, high = float(remaining[:72].sum()), float(remaining[-72:].sum())
    require(abs(total-quality["total_rel"]) < 1e-10 and abs(l1-quality["layer_l1_rel"]) < 1e-10
            and quality["matched"] == (total <= .05 and l1 <= .10)
            and abs(low-quality["attainable_total"][0]) < 1e-9 and abs(high-quality["attainable_total"][1]) < 1e-9
            and quality["overlap_random"] == len(set(selected) & set(groups["random"])), "mass residual mismatch")


def verify_geometry(row, model, setting, read, profile, target, groups):
    reader, slot, kind = setting
    sel = row["selection"]
    width = 676 if model == "ad" else 576
    require([sel["reader"], sel["slot"], sel["control"]] == list(setting)
            and sel["layers"] == list(range(15,22)) and sel["reader_rows"] == read[reader], "wrong reader or layer")
    cmp = slot.endswith("_cmp")
    indices = sel["cmp_indices"] if cmp else sel["cells"]
    require(not (sel["cells"] if cmp else sel["cmp_indices"]), "spatial/comparison index conflation")
    if kind != "mass":
        require(groups[kind] == indices, "target or random selection mismatch")
    start = (15 if slot.startswith("ref_") else 17+width) + (576 if cmp else 0)
    cols = [start+i for i in indices]
    require(sel["source_rows"] == cols and sel["edges"] == len(cols)*len(read[reader])*7, "wrong edge set")
    if slot.endswith("_raw"):
        validate_mass(sel, profile[reader], cols, start, target, groups)
    else:
        require(sel["match"] is None, "unexpected matching on empty/comparison rows")
    measured = profile[reader][:, cols].double().sum(1).tolist()
    require(sel["pre_mass"] == measured, "pre-cut mass differs")
    actual = row["in_forward"]
    require(set(actual) == ({str(i) for i in range(15,22)} if cols else set()), "incorrect active layer set")
    for mass, gap in actual.values():
        require(0 <= mass < 1 and math.isfinite(gap) and gap >= 0, "invalid actual blocked mass or change")
    if cols:
        require(actual["15"][0]+2e-6 >= measured[0], "first blocked layer incompatible with pre-cut read")


def validate_group(rows, model, q, item, support, parent, selected, profile, old, hashes):
    qid = q["question_id"]
    require(rows.keys() == set(cut.settings(model)), "incomplete cut matrix")
    read = verify_profile(profile, model, old, qid)
    target = selected["selection"]["query_cells"]
    require(len(set(target)) == len(target) == 72 and sorted(selected["selection"]["order"]) == target
            and selected["selection"]["signal"] == "q16-global", "q16 selector")
    groups = control_sets(target, item["resized_sha256"], model)
    root = rows["pred", "none", "empty"]["selection"]
    for setting, row in rows.items():
        sel, answer = row["selection"], row["answer"]
        name = ".".join([model, *setting])
        require(row["test"] == "inc-cut" and row["status"] == "passed" and row["model"] == model
                and row["variant"] == "base" and row["support"] == "R1" and row["arm"] == name
                and row["key"] == [name, "base", qid] and row["input"] == parent["input"]
                and row["body_sha256"] == parent["body_sha256"] == hashlib.sha256(q["body"].encode()).hexdigest()
                and all(row[key] == q[key] for key in ("view_id","pair_id","question_id","product","camera",
                    "role","kind","truth_letter","truth_semantic","area_bin","defect_code","small_batch")),
                "question identity or budget mismatch")
        require(sel["base_key"] == parent["key"] and sel["selector_key"] == selected["key"]
                and sel["embeddings_sha"] == root["embeddings_sha"] and sel["support_view_id"] == support
                and all(sel[k] == v for k, v in hashes.items()), "changed inputs across settings")
        yes, no = row["scores"]["Yes"], row["scores"]["No"]
        require(abs(math.exp(yes)+math.exp(no)-1) < 1e-5 and row["margin"] == yes-no
                and row["baseline_margin"] == parent["margin"] and row["loss"] == parent["margin"]-row["margin"]
                and 0 < len(answer["ids"]) == answer["steps"] <= 32 and answer["ids"][0] == answer["first_token"]
                and answer["decode_ok"] and answer["first_in_candidates"] == (answer["first_token"] in (YES, NO))
                and (answer["first_token"] == answer["library_token"] or answer["bf16_tie"]), "score or decode")
        if setting[2] == "empty":
            require(inc_relay.same(row, parent), "empty replay changed")
        verify_geometry(row, model, setting, read, profile, target, groups)


def effects(normal, visible):
    """Positive loss indicates reduced same-pair separation or reduced common alarm."""
    n, v = normal["loss"], visible["loss"]
    return dict(loss_D=v-n, loss_C=(v+n)/2, loss_N=n, loss_V=v)


def describe(values):
    return dict(n=len(values), mean=mean(values), median=median(values), positive=sum(x>0 for x in values),
                negative=sum(x<0 for x in values), zero=values.count(0)) if values else dict(n=0)


def paired_effects(pairs, groups, model, cohorts):
    details, summary = [], {}
    for reader in cut.READERS:
        for slot in (*cut.RAW, *(cut.CMP if model == "ad" else ())):
            cases = []
            raw = slot in cut.RAW
            kinds = ("target","random","mass") if raw else ("half_a","half_b")
            for p in pairs:
                pid = p["pair_id"]
                cases_by_side = [groups[p[s]["view_id"]+"::binary"] for s in ("normal","visible")]
                metrics, contrasts, pre_mass = {}, {}, {}
                for k in kinds:
                    both = [side[reader, slot, k] for side in cases_by_side]
                    metrics[k] = effects(*both)
                    pre_mass[k] = [sum(r["selection"]["pre_mass"]) for r in both]
                extra = {}
                if raw:
                    quality = [s[reader,slot,"mass"]["selection"]["match"] for s in cases_by_side]
                    extra = dict(both_matched=all(q["matched"] for q in quality),
                                 max_total_rel=max(q["total_rel"] for q in quality),
                                 max_layer_l1_rel=max(q["layer_l1_rel"] for q in quality))
                    for k in ("mass","random"):
                        contrasts["target_minus_"+k] = {name: x-metrics[k][name] for name,x in metrics["target"].items()}
                case = dict(pair_id=pid, product=p["product"], camera=p["camera"], area=p["visible"]["area_bin"],
                            reader=reader, slot=slot, effects=metrics | contrasts, pre_mass=pre_mass, **extra)
                cases.append(case)
            details.extend(cases)
            parts = defaultdict(list)
            for case in cases:
                labels = ["all", case["area"], "product/"+case["product"]]
                labels.extend(k for k, ids in cohorts.items() if case["pair_id"] in ids)
                for label in labels:
                    parts[label].append(case)
                    if case.get("both_matched"):
                        parts[label+"/matched"].append(case)
            summary[reader+"."+slot] = {group: {
                kind: {key: describe([case["effects"][kind][key] for case in part]) for key in values}
                for kind, values in part[0]["effects"].items()} for group,part in parts.items()}
    return dict(groups=summary, cases=details)


def check(args):
    source, model = args.source.resolve(strict=True), args.model
    path = args.output.resolve()
    require(not path.is_relative_to(source), "output in parent")
    sample = Sample(source)
    pairs = inc_relay.selected(sample, args.pairs)
    ids = {p["pair_id"] for p in pairs}
    bases, selected = cut.parent_rows(source, ids, model)
    files, seen, groups, roots = {}, set(), defaultdict(dict), {}
    for root in args.runs:
        info = root / "provenance/cut.json"
        meta = json.loads(info.read_bytes())
        shard = Path(meta["pairs"])
        subids = set(inc_relay.pair_list(shard))
        require(subids <= ids and not seen & subids and meta == cut.provenance(source,sample,shard,model),
                "foreign or duplicate shard")
        seen.update(subids)
        fp = digest(info)
        output = root / "answers/cut.jsonl"
        files[str(output)] = dict(answers_sha=digest(output), provenance_sha=fp, pairs_sha=meta["pairs_sha"])
        with output.open() as stream:
            for row in map(json.loads, stream):
                qid = row["question_id"]
                s = row["selection"]
                setting = s["reader"], s["slot"], s["control"]
                require(row["pair_id"] in subids and row["fingerprint"] == fp and setting not in groups[qid],
                        "stale/duplicate answer")
                groups[qid][setting] = row
                roots[qid] = root
    require(seen == ids and groups.keys() == bases.keys(), "missing samples")
    records, support = [], {p["pair_id"]: p["support"]["R1"] for p in pairs}
    for qid, rows in groups.items():
        profile_path = roots[qid] / "profiles" / (view_key(qid)+".pt")
        attn_path = source / "answers/attention" / f"{model}-base-{view_key(qid)}.pt"
        profile = torch.load(profile_path, map_location="cpu", weights_only=True)
        old = torch.load(attn_path, map_location="cpu", weights_only=True)
        hashes = dict(profile_sha=digest(profile_path), parent_attention_sha=digest(attn_path),
                      pos_sha=tensor_digest(profile["pos"]), template_sha=tensor_digest(profile["ids"]))
        q = sample.by_question[qid]
        validate_group(rows, model, q, sample.items[q["view_id"]], support[q["pair_id"]], bases[qid],
                       selected[qid], profile, old, hashes)
        records.extend(rows.values())
    questions = {k: dict(sample.by_question[k], tiny=sample.by_question[k]["area_bin"]=="tiny") for k in groups}
    arms = [".".join((model,*setting)) for setting in cut.settings(model)]
    flat = scoring.flatten(records, questions, "first-token")
    flips = {reader: [item for arm in arms if arm.split(".")[1] == reader
                      for item in scoring.flips(flat, arm, model+"."+reader+".none.empty")]
             for reader in cut.READERS}
    for reader, items in flips.items():
        require(len(items)==2*sum(arm.split(".")[1]==reader for arm in arms)
                and all(item["n"]==len(pairs) and not item["unpaired"] for item in items),
                "same-question change table is incomplete")
    library = [dict(r, answer=dict(r["answer"], first_token=r["answer"]["library_token"])) for r in records]
    tables = {reading: scoring.table(scoring.flatten(library if reading=="library" else records, questions,
              "first-token" if reading=="library" else reading), arms) for reading in (*scoring.READINGS,"library")}
    dose = {}
    for a in arms:
        subset = [r for r in records if r["arm"] == a]
        dose[a] = dict(pre_mass=describe([sum(r["selection"]["pre_mass"]) for r in subset]),
                       peak_forward=describe([max((v[0] for v in r["in_forward"].values()), default=0) for r in subset]),
                       no_change=sum(not any(v[1] for v in r["in_forward"].values()) for r in subset),
                       ties=sum(r["answer"]["bf16_tie"] for r in subset),
                       library_changes=sum(r["answer"]["library_token"] != r["answer"]["first_token"] for r in subset))
    report = dict(status="passed", source=str(source), manifest_sha=sample.manifest_sha256,
                  checker_sha=digest(__file__), files=files, pairs=len(pairs), pairs_sha=digest(args.pairs),
                  rows=len(records), model=model, flips=flips, tables=tables, dose=dose,
                  definition="loss_D = D_empty - D_cut. target_minus_mass = D_mass - D_target. "
                             "pre_mass sums reader/head means across seven layers. in_forward is a maximum.",
                  **paired_effects(pairs, groups, model, sample.manifest["cohorts"]))
    write_json(path, report)
    print(json.dumps(dict(status="passed", model=model, pairs=len(pairs), rows=len(records))))


if __name__ == "__main__":
    check(cut.arguments(cpu=True))
