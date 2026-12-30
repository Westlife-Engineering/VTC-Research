"""Offline within-model, full-layout transplants of post-merger rows.

The two letters give the donor for selected rows and for the rest (N normal,
V visible). NN and VV are shared across the three regions. All references
are R1. AD's query comparison rows are clamped to one donor per table.
Mixed inputs have no ground truth. Question and role identify the receiver.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .cohort import Sample, view_key
from .config import digest, run_dir
from .images import load
from .main_table import RAW, CMP, answer_record, grid, support_rows
from .records import Store
from .runlog import Ledger, stage, tensor_digest
from .signals import random_control

REGIONS = ("mask", "random", "matched")
CLAMPS = {"qwen": ("none",), "ad": ("N", "V")}
SIDES = {"N": "normal", "V": "visible"}
BASE = {"qwen": "qwen", "ad": "ad-paired"}
METRICS = ("cosine_distance", "dev_N", "dev_V", "dx", "dy", "edge", "row", "col")


def design(model, pid):
    for clamp in CLAMPS[model]:
        for region in ("end", *REGIONS):
            for state in (("NN", "VV") if region == "end" else ("VN", "NV")):
                yield ("graft", model, pid, clamp, region, state)


def transplant(receiver, donor, cells):
    """Apply only the requested rows and verify the actual change, including BF16 coincidences."""
    if (receiver.shape != donor.shape or receiver.ndim != 2 or receiver.dtype != donor.dtype
            or cells != sorted(set(cells)) or cells and (cells[0] < 0 or cells[-1] >= len(receiver))):
        raise ValueError("invalid transplant")
    mixed = receiver.clone()
    mixed[cells] = donor[cells]
    changed = (mixed != receiver).any(-1)
    expected = torch.zeros_like(changed)
    expected[cells] = (donor[cells] != receiver[cells]).any(-1)
    if not torch.equal(changed, expected) or not torch.equal(mixed[cells], donor[cells]):
        raise ValueError("transplant leaked or failed")
    return mixed, changed.nonzero().flatten().tolist()


def distances(z):
    return 1 - F.cosine_similarity(z["N"].float(), z["V"].float(), dim=-1)


def controls(pid, coverage, feats):
    """One shared placebo across both models, based on native Qwen features.

    Greedy matching without replacement, hardest mask cell first. Distance
    uses within-pair SD units. dx/dy compare the two cells' H16 R1 matches,
    not an estimate of the actual registration between N and V.
    """
    mask = [i for i, fraction in enumerate(coverage) if fraction > 0]
    if len(coverage) != RAW or not 0 < len(mask) <= RAW // 2:
        raise ValueError("empty or unmatchable mask")
    random = random_control(pid, "graft", RAW, mask, len(mask))
    row, col = divmod_grid(torch.arange(RAW))
    edge = torch.stack([row, col, 23-row, 23-col]).amin(0)
    taps = {s: list(f["taps"]).index(16) for s, f in feats.items()}
    dev = {s: f["dev"][taps[s]] for s, f in feats.items()}
    match = {s: divmod_grid(f["match_cell"][taps[s]]) for s, f in feats.items()}
    dy, dx = (a - b for a, b in zip(match["V"], match["N"]))
    dist = distances({s: f["z"] for s, f in feats.items()})
    values = torch.stack([dist, dev["N"], dev["V"], dx, dy, edge, row, col], 1).double()
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite matching descriptors")
    scale = values.std(dim=0, unbiased=False).clamp_min(1e-6)
    weights = torch.tensor([1., .5, .5, .25, .25, .5, .125, .125])
    cost = (((values[mask, None] - values[None]) / scale).abs() * weights).sum(2)
    cost[:, mask] = torch.inf
    order = sorted(range(len(mask)), key=lambda i: (-float(cost[i].min()), mask[i]))
    assignment = [None] * len(mask)
    for i in order:
        j = int(cost[i].argmin())
        assignment[i] = j
        cost[:, j] = torch.inf
    groups = dict(mask=mask, random=random, matched=sorted(assignment))
    diff = values[assignment] - values[mask]
    match_info = dict(
        assignment=assignment, scale=dict(zip(METRICS, scale.tolist())),
        signed_errors=dict(zip(METRICS, diff.T.tolist())),
        mae=dict(zip(METRICS, diff.abs().mean(0).tolist())),
        group_means={k: dict(zip(METRICS, values[idx].mean(0).tolist())) for k, idx in groups.items()},
        overlap_random_matched=len(set(random) & set(assignment)))
    return groups, match_info


def divmod_grid(index):
    return index // 24, index % 24


class Inputs:
    """Strictly read-only source loader. No Store or Attention constructor on the parent."""
    def __init__(self, source, pairs, model):
        self.source, self.model = source, model
        self.sample = Sample(source)
        ids = json.loads(pairs.read_text())
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError("need a nonempty list of unique pair IDs")
        lookup = {p["pair_id"]: p for p in self.sample.pairs}
        self.pairs = [lookup[pid] for pid in ids]
        qc = json.loads((source / "data/qc.json").read_text())
        self.offsets = {(q["a"], q["b"]): q for q in qc["comparisons"] if q["relation"] == "pair-visible-vs-normal"}
        self.base = {}
        main = source / "answers/main.jsonl"
        with main.open() as stream:
            for line in stream:
                row = json.loads(line)
                if (row.get("status") == "passed" and row["variant"] == "base" and row["arm"] == BASE[model]
                        and row["kind"] == "binary" and row["pair_id"] in ids):
                    qid = row["question_id"]
                    if qid in self.base or row["support"] != "R1":
                        raise ValueError("duplicate or non-R1 parent")
                    self.base[qid] = row
        if len(self.base) != 2 * len(ids):
            raise ValueError("incomplete parent")
        self.provenance = dict(source=str(source), manifest=self.sample.manifest_sha256,
                               main=digest(main), implementation=digest(__file__))

    def plan(self, pair):
        pid, ref = pair["pair_id"], pair["support"]["R1"]
        views = {s: pair[side]["view_id"] for s, side in SIDES.items()}
        items = {s: self.sample.items[v] for s, v in views.items()}
        questions = {s: next(q for q in self.sample.questions_of(v) if q["kind"] == "binary")
                     for s, v in views.items()}
        if len({(q["body"], q["max_new_tokens"]) for q in questions.values()}) != 1:
            raise ValueError("different binary prompts")
        paths = {s: self.source / "features/qwen" / (view_key(v) + ".pt") for s, v in views.items()}
        feats = {s: torch.load(path, map_location="cpu", weights_only=True) for s, path in paths.items()}
        for s, f in feats.items():
            if (f["view_id"], f["support_view_id"], f["support"]) != (views[s], ref, "R1"):
                raise ValueError("feature identity mismatch")
        groups, match = controls(pid, sum(items["V"]["coverage"], []), feats)
        offset = self.offsets[views["V"], views["N"]]
        info = dict(views=views, R1=ref, native_features={s: digest(path) for s, path in paths.items()},
                    qids={s: q["question_id"] for s, q in questions.items()},
                    direct_N_to_V={k: offset[k] for k in ("shift_cells", "ncc", "ncc_aligned", "peak")},
                    from_R1={s: item["alignment"] for s, item in items.items()},
                    mask_size=len(groups["mask"]), matching=match, area=items["V"]["area_bin"],
                    defect=items["V"]["defect_code"])
        return questions, groups, info, {s: f["z"] for s, f in feats.items()}

    def verify_identity(self, row):
        parent = self.base[row["question_id"]]
        if (any(row[k] != parent[k] for k in ("body_sha256", "pair_id", "view_id", "input", "scores"))
                or any(row["answer"][k] != parent["answer"][k] for k in
                       ("ids", "first_token", "library_token", "bf16_tie", "text"))):
            raise ValueError(f"identity differs from parent for {row['key'] if 'key' in row else row['question_id']}")


def load_rows(host, ctx, info, native, ledger):
    ref_id, sample = info["R1"], ctx.sample
    if ctx.model == "qwen":
        ledger.add(vision_passes=1)
        ref = support_rows(host, sample, ref_id)
        return ref, {s: z.to(host.device) for s, z in native.items()}, {"none": ref[:0]}
    ref_px = load(sample.support_image(ref_id), host.device)[0]
    out = {s: host.pair(ref_px, load(sample.data / sample.items[v]["image"], host.device)[0], taps=())
           for s, v in info["views"].items()}
    ledger.add(vision_passes=4)
    refs = {s: torch.cat((f["ref"]["z"], f["cmp_ref"])) for s, f in out.items()}
    if not torch.equal(refs["N"], refs["V"]):
        raise ValueError("the AD reference depends on the query")
    return refs["N"], {s: f["qry"]["z"] for s, f in out.items()}, {s: f["cmp_qry"] for s, f in out.items()}


@torch.no_grad()
def run_pair(host, ctx, pair, store, ledger, previous):
    pid, model = pair["pair_id"], ctx.model
    keys = list(design(model, pid))
    if all(store.has(*key) for key in keys):
        return
    questions, groups, info, native = ctx.plan(pair)
    ref, z, cmp = load_rows(host, ctx, info, native, ledger)
    length = RAW + (CMP if model == "ad" else 0)
    if len(ref) != length or any(len(x) != RAW for x in z.values()) or any(len(x) != length - RAW for x in cmp.values()):
        raise ValueError("unexpected image layout")
    dist = distances(z).cpu()
    raw_differences = (z["V"] != z["N"]).any(-1).nonzero().flatten().tolist()
    changed_cmp = int((cmp["N"] != cmp["V"]).any(-1).sum()) if model == "ad" else 0
    info.update(host_distance={k: dist[cells].tolist() for k, cells in groups.items()},
                differing_raw=raw_differences, differing_cmp=changed_cmp)
    body = questions["N"]["body"]
    lm = host.lm
    ids = lm.ids_for(lm.template(body), [length, length])
    positions = lm.positions(ids, grid(host.device))
    hashes = dict(ref=tensor_digest(ref), positions=tensor_digest(positions), ids=tensor_digest(ids),
                  raw={s: tensor_digest(rows) for s, rows in z.items()},
                  cmp={s: tensor_digest(rows) for s, rows in cmp.items()})
    cache = {}
    for key in keys:
        _, _, _, clamp, region, state = key
        donor, receiver = state
        cells = groups.get(region, [])
        mixed, changed = transplant(z[receiver], z[donor], cells)
        identity = region == "end" and clamp in (receiver, "none")
        if region == "end":
            other = "V" if receiver == "N" else "N"
            full, moves = transplant(z[other], z[receiver], list(range(RAW)))
            if changed or not torch.equal(full, mixed) or moves != raw_differences:
                raise ValueError("zero/full-dose check failed")
        query = torch.cat([mixed, cmp[clamp]])
        packed = lm.assemble(ids, positions, [ref, query], prompt=body)
        if (not torch.equal(packed.embeds[0, packed.ref_rows], ref)
                or not torch.equal(packed.embeds[0, packed.query_rows], query)
                or not torch.equal(packed.pos, positions.to(host.device))):
            raise ValueError("packed rows or positions changed")
        selection = dict(clamp=clamp, region=region, state=state, cells=cells, changed=changed,
                         identity=identity, zero_and_full_exact=region == "end",
                         mixed=tensor_digest(mixed), hashes=hashes)
        if key in previous:
            row = previous[key]
            if row["selection"] != selection or row["pair_info"] != info:
                raise ValueError("resumed input differs")
        else:
            signature = (selection["mixed"], hashes["cmp"][clamp])
            if signature in cache:
                old, old_key = cache[signature]
                if old["question_id"] != questions[receiver]["question_id"]:
                    raise ValueError("unexpected coincident cross-receiver input")
                row = dict(old, selection=selection, reused_from=list(old_key), seconds=0.)
            else:
                row = answer_record(lm, packed, questions[receiver], selection, "base", "R1")
                row.pop("truth_letter")
                row.pop("truth_semantic")
                row.update(test="graft", model=model, provenance=ctx.provenance, pair_info=info)
                ledger.add(generations=1, generated_tokens=len(row["answer"]["ids"]))
                cache[signature] = row, key
            if identity:
                ctx.verify_identity(row)
            store.put(key, row)
            ledger.add(rows=1)
    ledger.add(pairs=1)


def execute(ctx, output):
    ledger = Ledger("inc-graft:" + ctx.model, run=output)
    with stage(ledger):
        store = Store(output / "answers/graft.jsonl")
        valid = {k for p in ctx.pairs for k in design(ctx.model, p["pair_id"])}
        previous = {tuple(r["key"]): r for r in store.all() if r["status"] == "passed"}
        if not previous.keys() <= valid or any(r["provenance"] != ctx.provenance for r in previous.values()):
            raise ValueError("unexpected shard or modified source")
        if previous.keys() != valid:
            if ctx.model == "ad":
                from .adcopilot import ADHost
                host = ADHost()
            else:
                from .qwen import QwenHost
                host = QwenHost()
            for pair in ctx.pairs:
                run_pair(host, ctx, pair, store, ledger, previous)
        ledger.notes(pairs=len(ctx.pairs), prior=len(previous), provenance=ctx.provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(CLAMPS), required=True)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--shards", type=Path, nargs="+", help="audit: E002_RUN roots for this model")
    args = parser.parse_args()
    source, output = args.source.resolve(), run_dir()
    for path in (output, output / "answers", output / "logs", output / "summary"):
        if path.resolve().is_relative_to(source):
            parser.error("never write into parent")
    ctx = Inputs(source, args.pairs, args.model)
    if args.audit:
        from .inc_graft_audit import audit
        audit(ctx, args.shards or [output], output)
    elif args.shards:
        parser.error("--shards requires --audit")
    else:
        execute(ctx, output)


if __name__ == "__main__":
    main()
