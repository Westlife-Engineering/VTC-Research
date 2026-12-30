"""Trace changes from the processor output to inside/outside post-merger rows.

X is the original recipient. P differs from X only at the four processor
rows per selected 28-pixel cell. PX reads P inside and X outside; XP does
the reverse. XX is shared across region tables. AD uses the normal query
comparison rows even for X=V. No mixed input receives a truth label.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .cohort import view_key
from .config import digest, run_dir
from .images import load
from .inc_graft import Inputs, transplant, RAW, CMP
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, stage, tensor_digest

REGIONS = ("mask", "matched", "translated")
OTHER = {"N": "V", "V": "N"}


def design(model, pid):
    for side in OTHER:
        yield ("pixel", model, pid, side, "end", "XX")
        for region in REGIONS:
            for state in ("PX", "XP", "PP"):
                yield ("pixel", model, pid, side, region, state)


def pixel_rows(cells):
    return [4 * c + j for c in cells for j in range(4)]


def translated(mask, differences):
    """Translate the exact mask footprint without wrapping or touching it.

    Match the per-cell RMS difference of the donor/recipient processor
    tensors, with edge-distance as a secondary spatial constraint.
    """
    if not mask or mask != sorted(set(mask)) or mask[0] < 0 or mask[-1] >= RAW:
        raise ValueError("invalid mask")
    ix = torch.arange(RAW)
    y, x = ix // 24, ix % 24
    offsets = torch.arange(-23, 24)
    dy, dx = torch.cartesian_prod(offsets, offsets).unbind(1)
    ty, tx = y[mask] + dy[:, None], x[mask] + dx[:, None]
    valid = ((ty >= 0) & (ty < 24) & (tx >= 0) & (tx < 24)).all(1)
    candidates = (24 * ty + tx)[valid]
    used = torch.zeros(RAW, dtype=torch.bool)
    used[mask] = True
    candidates = candidates[~used[candidates].any(1)]
    if not len(candidates):
        raise ValueError("no disjoint same-shape translation")
    edge = torch.stack([y, x, 23-y, 23-x]).amin(0).double()
    traits = torch.stack([differences.double(), edge], dim=-1)
    gap = (traits[candidates] - traits[mask]).abs().mean(1)
    cost = (gap / traits.std(0, unbiased=False).clamp_min(1e-8) * torch.tensor([1., .25])).sum(1)
    best = int(cost.argmin())
    cells = candidates[best].tolist()
    delta = [int(axis[cells[0]] - axis[mask[0]]) for axis in (x, y)]
    return cells, dict(candidates=len(candidates), dx_dy=delta, rms_mae=float(gap[best, 0]),
                       edge_mae=float(gap[best, 1]))


class PixelInputs(Inputs):
    def __init__(self, source, pairs, model):
        super().__init__(source, pairs, model)
        index = source / "features/qwen/index.json"
        self.provenance.update(pixel_code=digest(__file__), processor_index=digest(index))
        self.index = json.loads(index.read_text())

    def prepare(self, pair):
        questions, groups, info, native = self.plan(pair)
        px = {}
        for side, view in info["views"].items():
            candidate, _ = load(self.sample.data / self.sample.items[view]["image"])
            if (candidate.shape[0] != 4*RAW or candidate.ndim != 2 or candidate.dtype != torch.bfloat16
                    or tensor_digest(candidate) != self.index[view_key(view)]["pixel_sha256"]):
                raise ValueError("processor mismatch")
            px[side] = candidate
        diff = (px["V"].float() - px["N"].float()).reshape(RAW, -1).square().mean(1).sqrt()
        groups.pop("random")
        groups["translated"], match = translated(groups["mask"], diff)
        info.update(translation=match, rms={k: diff[c].tolist() for k, c in groups.items()},
                    original_px={s: tensor_digest(v) for s, v in px.items()})
        return questions, groups, info, native, px


def calc_pixel(px, side, cells):
    mixed, changed = transplant(px[side], px[OTHER[side]], pixel_rows(cells))
    return mixed, dict(cells=cells, subpatch_changes=changed, pixel_sha256=tensor_digest(mixed))


def merge_states(x, p, cells):
    """Verify both complementary grafts, including unchanged BF16 rows."""
    px, inside = transplant(x, p, cells)
    xp, _ = transplant(p, x, cells)
    full = (p != x).any(-1).nonzero().flatten().tolist()
    outside = (xp != x).any(-1).nonzero().flatten().tolist()
    if set(inside) & set(outside) or sorted(inside + outside) != full:
        raise ValueError("inside/outside responses are not complementary")
    if not torch.equal(transplant(xp, px, cells)[0], p) or not torch.equal(transplant(px, xp, cells)[0], x):
        raise ValueError("merger recombination failed")
    return {"PX": px, "XP": xp, "PP": p}, dict(inside=inside, outside=outside)


def endpoints(ctx, host, info, px, native, ledger):
    """Zero/all-row pixel endpoints. A mixed AD forward never supplies its own comparison rows."""
    ref_px, thw = load(ctx.sample.support_image(info["R1"]), host.device)
    ref = cmp = None
    z = {}

    def encode(pixels):
        nonlocal ref, cmp
        if ctx.model == "ad":
            out = host.pair(ref_px, pixels.to(host.device), taps=())
            ledger.add(vision_passes=2)
            r = torch.cat((out["ref"]["z"], out["cmp_ref"]))
            if ref is None:  # First call is always the unmodified normal.
                ref, cmp = r, out["cmp_qry"]
            elif not torch.equal(r, ref):
                raise ValueError("AD reference changed")
            return out["qry"]["z"]
        ledger.add(vision_passes=1)
        return host.features(pixels.to(host.device), thw, taps=())["z"]

    if ctx.model == "qwen":
        ref = encode(ref_px)
        cmp = ref[:0]
    for side in ("N", "V"):
        zero = transplant(px[side], px[OTHER[side]], [])[0]
        full = transplant(px[OTHER[side]], px[side], list(range(4 * RAW)))[0]
        if not torch.equal(px[side], zero) or not torch.equal(zero, full):
            raise ValueError("zero/full pixel endpoint changed")
        z[side] = encode(zero)
        if ctx.model == "qwen" and not torch.equal(z[side].cpu(), native[side]):
            raise ValueError("native merger differs from parent")
    return ref, cmp, z, encode


@torch.no_grad()
def run_pair(ctx, host, pair, store, previous, ledger):
    model, pid = ctx.model, pair["pair_id"]
    if all(store.has(*key) for key in design(model, pid)):
        return
    questions, groups, info, native, px = ctx.prepare(pair)
    ref, cmp, z, encode = endpoints(ctx, host, info, px, native, ledger)
    n = RAW + (CMP if model == "ad" else 0)
    if len(ref) != n or len(cmp) != n - RAW or any(len(x) != RAW for x in z.values()):
        raise ValueError("unexpected vision layout")
    body = questions["N"]["body"]
    lm = host.lm
    ids = lm.ids_for(lm.template(body), [n, n])
    positions = lm.positions(ids, grid(host.device))
    hashes = dict(ref=tensor_digest(ref), cmp=tensor_digest(cmp), positions=tensor_digest(positions),
                  ids=tensor_digest(ids), raw={s: tensor_digest(v) for s, v in z.items()})
    answers, merged = {}, {}
    for key in design(model, pid):
        _, _, _, side, region, state = key
        cells = groups.get(region, [])
        if state in ("XX", "PX"):
            mixed, plan = calc_pixel(px, side, cells)
            if state == "XX":
                variants, shifts = {"XX": z[side]}, dict(inside=[], outside=[])
            else:
                if plan["pixel_sha256"] not in merged:
                    merged[plan["pixel_sha256"]] = encode(mixed)
                variants, shifts = merge_states(z[side], merged[plan["pixel_sha256"]], cells)
        raw = variants[state]
        query = torch.cat([raw, cmp])
        packed = lm.assemble(ids, positions, [ref, query], prompt=body)
        if (not torch.equal(packed.embeds[0, packed.ref_rows], ref)
                or not torch.equal(packed.embeds[0, packed.query_rows], query)
                or not torch.equal(packed.pos, positions.to(host.device))):
            raise ValueError("packed rows or positions changed")
        identity = state == "XX" and (side == "N" or model == "qwen")
        sel = dict(plan, hashes=hashes, side=side, region=region, state=state, merger_changes=shifts,
                   raw_sha256=tensor_digest(raw), clamp="N" if model == "ad" else "none",
                   zero_full_pixels=True, parent_identity=identity)
        signature = (side, sel["raw_sha256"])
        if key in previous:
            row = previous[key]
            if row["selection"] != sel or row["pair_info"] != info:
                raise ValueError("resumed transplant differs")
        else:
            if signature in answers:
                old_key, old = answers[signature]
                row = dict(old, selection=sel, reused_from=list(old_key), seconds=0.)
            else:
                row = answer_record(lm, packed, questions[side], sel, "base", "R1")
                row.pop("truth_letter")
                row.pop("truth_semantic")
                row.update(test="pixel", model=model, provenance=ctx.provenance, pair_info=info)
                ledger.add(generations=1, generated_tokens=len(row["answer"]["ids"]))
            if identity:
                ctx.verify_identity(row)
            store.put(key, row)
            ledger.add(rows=1)
        answers.setdefault(signature, (key, row))
    ledger.add(pairs=1)


def execute(ctx, output):
    ledger = Ledger("inc-pixel:" + ctx.model, run=output)
    with stage(ledger):
        store = Store(output / "answers/pixel.jsonl")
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
                run_pair(ctx, host, pair, store, previous, ledger)
        ledger.notes(pairs=len(ctx.pairs), prior=len(previous), provenance=ctx.provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--model", choices=("ad", "qwen"), required=True)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--shards", type=Path, nargs="+")
    parser.add_argument("--graft", type=Path, help="audit: graft-MODEL-pairs.json for endpoint comparison")
    args = parser.parse_args()
    source, output = args.source.resolve(), run_dir()
    for path in (output, output / "answers", output / "logs", output / "summary"):
        if path.resolve().is_relative_to(source):
            parser.error("never write into parent")
    ctx = PixelInputs(source, args.pairs, args.model)
    if args.audit:
        from .inc_pixel_audit import audit
        audit(ctx, args.shards or [output], output, args.graft)
    elif args.shards or args.graft:
        parser.error("--shards and --graft require --audit")
    else:
        execute(ctx, output)


if __name__ == "__main__":
    main()
