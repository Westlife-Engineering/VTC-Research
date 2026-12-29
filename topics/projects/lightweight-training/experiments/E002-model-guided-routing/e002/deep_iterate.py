"""Two bounded discovery tests with fixed native Qwen query coordinates."""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from .cohort import Sample
from .config import hkey, load_pilot
from .deep_ref_followup import BASELINE, HW, expression_variants, load_controls
from .features import Features
from .main_table import RAW, Runner, grid, support_rows
from .records import Store
from .runlog import Ledger, stage
from .signals import near_mask, pool_reference


def angle_cos(base, rows):
    return F.cosine_similarity(base.float(), rows.float(), dim=-1).clamp(-1, 1)


def align_angle(base, matched, shuffled):
    """Match the final matched arm's angle at each row while replacing its tangent direction."""
    raw = base.float()
    norm = raw.norm(dim=-1, keepdim=True)
    radial = F.normalize(raw, dim=-1)
    cos = angle_cos(base, matched).unsqueeze(-1)
    shuffled = shuffled.float()
    tangent = shuffled - (shuffled * radial).sum(dim=-1, keepdim=True) * radial
    weak = tangent.norm(dim=-1) <= 1e-6
    nonzero_angle = cos[:, 0] < 1 - 1e-7
    # For a degenerate shuffle choose a deterministic axis least aligned with the original row.
    index = radial.abs().argmin(dim=-1, keepdim=True)
    fallback = torch.zeros_like(radial).scatter_(1, index, 1)
    fallback -= (fallback * radial).sum(dim=-1, keepdim=True) * radial
    tangent = torch.where(weak[:, None], fallback, tangent)
    unit = F.normalize(tangent, dim=-1)
    out = (norm * (cos * radial + (1 - cos.square()).clamp_min(0).sqrt() * unit)).to(base.dtype)
    out = torch.where(nonzero_angle[:, None], out, base)
    actual = angle_cos(base, out)
    target = cos[:, 0]
    norm_error = (out.float().norm(dim=-1) - matched.float().norm(dim=-1)).abs()
    angle_error = (actual.acos() - target.acos()).abs()
    details = dict(max_angle_error_rad=float(angle_error.max()), mean_angle_error_rad=float(angle_error.mean()),
                   max_control_matched_norm_error=float(norm_error.max()), fallback_tangent_rows=int(weak.sum()),
                   zero_rotation_rows=int((~nonzero_angle).sum()))
    return out, details


def broadcast(pool):
    """Repeat each of the sixteen BF16 means within its original 6×6 raster region."""
    if len(pool) != 16:
        raise ValueError("need the original sixteen reference means")
    return pool.view(4, 4, -1).repeat_interleave(6, dim=0).repeat_interleave(6, dim=1).reshape(RAW, -1)


def block_permutation(support, seed):
    """Rotate a hash ordering within each original pool block, retaining the rows and their multiplicity."""
    permutation = list(range(RAW))
    for y in range(0, 24, 6):
        for x in range(0, 24, 6):
            block = [24 * row + col for row in range(y, y + 6) for col in range(x, x + 6)]
            order = sorted(block, key=lambda cell: hkey(seed, "e002-reference-block-permutation", [support, cell]))
            for dest, source in zip(order, order[1:] + order[:1]):
                permutation[dest] = source
    return permutation


def transforms(ref, raw, idx, pooled, anchors, neighborhood, view, seed):
    return {label: (query, meta) for label, _, _, query, meta in
            expression_variants(ref, raw, idx, (pooled, anchors), neighborhood, view, seed)
            if label in ("b4-enhanced", "b4-shuffled")}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", choices=("angle", "broadcast", "angle-r2", "block-shuffle"), required=True)
    args = parser.parse_args()
    from .qwen import QwenHost

    sample = Sample()
    host = QwenHost()
    features = Features(sample.run)
    controls = load_controls(sample.run, sample, (BASELINE,))
    angle_controls = {}
    if "angle" in args.modes:
        store = Store(sample.run / "answers" / "evidence_expression.jsonl")
        angle_controls = {row["question_id"]: row for row in store.all()
                          if row["status"] == "passed" and row["arm"] == "b4-enhanced"}
    ref_controls = {}
    if set(args.modes) & {"broadcast", "block-shuffle"}:
        store = Store(sample.run / "answers" / "reference.jsonl")
        ref_controls = {row["question_id"]: row for row in store.all()
                        if row["status"] == "passed" and row["arm"] == BASELINE}
    ledger = Ledger("deep:brainstorm-fixed-query", run=sample.run)
    runner = Runner(host, sample, "qwen", "base", ledger)
    runner.store = Store(sample.run / "answers" / "brainstorm-fixed-query.jsonl")
    neighborhood = near_mask(HW).to(host.device)
    seed = load_pilot()["seed"]
    with stage(ledger, pairs=len(sample.pairs), answers=0):
        for pair in sample.pairs:
            support = pair["support"]["R1"]
            z_ref = support_rows(host, sample, support)
            pooled, anchors = pool_reference(z_ref, HW)
            runner.forwards += 1
            donor_r2 = None
            if "angle-r2" in args.modes:
                donor_r2 = support_rows(host, sample, pair["support"]["R2"])
                runner.forwards += 1
            for _, item in sample.sides(pair):
                view = item["view_id"]
                question = next(q for q in sample.questions_of(view) if q["kind"] == "binary")
                qid = question["question_id"]
                ids = host.lm.ids_for(host.lm.template(question["body"]), [RAW, RAW])
                positions = host.lm.positions(ids, grid(host.device))
                original = controls[BASELINE, qid]
                cells = original["selection"]["query_cells"]
                idx = torch.tensor(cells, device=host.device)
                start = host.lm.layout(ids)[1][0]
                if [start + cell for cell in cells] != original["input"]["query_index"]:
                    raise ValueError(f"Frozen query source positions differ for {qid}")
                z_all = features.get("qwen", view)["z"].to(host.device)
                query = z_all.index_select(0, idx)
                common = dict(ref_mode="pool16", query_mode="cells", query_cells=cells, support_view_id=support)
                if "angle" in args.modes and not runner.has("b4-angle-shuffle", question):
                    variants = transforms(z_ref, z_all, idx, pooled, anchors, neighborhood, view, seed)
                    matched, match_info = variants["b4-enhanced"]
                    shuffled, shuffle_info = variants["b4-shuffled"]
                    prior = angle_controls[qid]
                    if (prior["selection"]["source_cells"] != match_info["source_cells"]
                            or prior["input"]["query_index"] != original["input"]["query_index"]):
                        raise ValueError(f"Enhanced control differs for {qid}")
                    values, details = align_angle(query, matched, shuffled)
                    details.update(matched_donors=match_info["source_cells"], shuffled_donors=shuffle_info["source_cells"],
                                   identical_donors=sum(a == b for a, b in zip(match_info["source_cells"],
                                                                             shuffle_info["source_cells"])))
                    runner.answer("b4-angle-shuffle", question, ids, positions, [pooled, values],
                                  [anchors, idx], common | details)
                if "broadcast" in args.modes and not runner.has("ref-broadcast576", question):
                    if ref_controls[qid]["input"]["query_index"] != original["input"]["query_index"]:
                        raise ValueError(f"Full-reference coordinates differ for {qid}")
                    runner.answer("ref-broadcast576", question, ids, positions, [broadcast(pooled), query],
                                  [None, idx], common | dict(ref_mode="broadcast576", distinct_means=16,
                                                            original_pool_anchors=anchors.tolist()))
                if "block-shuffle" in args.modes and not runner.has("ref-block-shuffle576", question):
                    if ref_controls[qid]["input"]["query_index"] != original["input"]["query_index"]:
                        raise ValueError(f"Full-reference coordinates differ for {qid}")
                    permutation = block_permutation(support, seed)
                    perm = torch.tensor(permutation, device=host.device)
                    runner.answer("ref-block-shuffle576", question, ids, positions, [z_ref.index_select(0, perm), query],
                                  [None, idx], common | dict(ref_mode="block-shuffle576", row_sources=permutation))
                if donor_r2 is not None:
                    variants = transforms(donor_r2, z_all, idx, pooled, anchors, neighborhood, view, seed)
                    matched, match_meta = variants["b4-enhanced"]
                    shuffled, shuffled_meta = variants["b4-shuffled"]
                    adjusted, geometry = align_angle(query, matched, shuffled)
                    donor = dict(donor_support_view_id=pair["support"]["R2"], matched_donors=match_meta["source_cells"])
                    runner.answer("b4-enhanced-r2-donor", question, ids, positions, [pooled, matched],
                                  [anchors, idx], common | donor)
                    runner.answer("b4-angle-shuffle-r2-donor", question, ids, positions, [pooled, adjusted],
                                  [anchors, idx], common | donor | geometry | dict(shuffled_donors=shuffled_meta["source_cells"]))
        ledger.notes(forwards=runner.forwards, experiments=args.modes)


if __name__ == "__main__":
    main()
