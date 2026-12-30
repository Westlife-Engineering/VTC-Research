"""Four donor combinations under fixed outer boundaries. Offline diagnostics only.

N is the carrier; V is the anomalous workpiece; H is a distinct normal of
the same product and camera. VH uses the V core and H ring. PP reads every
merger row from the composite. XP restores every row touching the insert
from N and reads only its exterior from the composite. AD always uses the
comparison rows from unaltered N, with the original R1 support.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .cohort import view_key
from .config import digest, run_dir
from .images import load, rgb
from .inc_graft import Inputs, transplant, RAW, CMP
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, stage, tensor_digest

REGIONS = ("target", "translated")
STATES = ("HH", "VH", "HV", "VV")
READS = ("PP", "XP")
SIZE = 48
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def design(model, pid):
    yield ("seam", model, pid, "base", "NN", "XX")
    for region in REGIONS:
        for state in STATES:
            for read in READS:
                yield ("seam", model, pid, region, state, read)


def cell(i):
    y, x = divmod(i, SIZE)
    return 24 * (y // 2) + x // 2


def processor_rows(indices):
    return sorted(4*cell(i) + 2*((i//SIZE) % 2) + i % 2 for i in indices)


def footprint(mask):
    """Exact positive-area intersection. Threefold replication makes 1024 divisible by 48."""
    if mask.shape != (1024, 1024) or not mask.any():
        raise ValueError("empty mask or wrong dimensions")
    y, x = np.nonzero(mask)
    core = set()
    for dy in (0, 2):
        for dx in (0, 2):
            core.update((((3*y + dy)//64)*SIZE + (3*x + dx)//64).tolist())
    s = {cell(i) for i in core}
    collar = set()
    for k in s:
        y, x = divmod(k, 24)
        collar.update(r*SIZE+c for r in range(max(0, 2*y-1), min(SIZE, 2*y+3))
                      for c in range(max(0, 2*x-1), min(SIZE, 2*x+3)))
    if not core < collar:
        raise ValueError("no ring around core")
    return zone(core, collar)


def zone(core, footprint):
    return dict(core=sorted(core), ring=sorted(set(footprint)-set(core)), B=sorted(footprint),
                merger=sorted({cell(i) for i in footprint}))


def edges(indices):
    """Directed edges from the named subpatches outwards, omitting the image frame."""
    selected = set(indices)
    edge, clipped = [], 0
    for i in sorted(selected):
        y, x = divmod(i, SIZE)
        for d, (dy, dx) in enumerate(DIRS):
            if not (0 <= y+dy < SIZE and 0 <= x+dx < SIZE):
                clipped += 1
            elif i + SIZE*dy + dx not in selected:
                edge.append(4*i+d)
    return edge, clipped


def jumps(inside, outside):
    """Absolute grayscale differences in [0,255] across all oriented 14-pixel edges."""
    a = inside.reshape(SIZE, 14, SIZE, 14).transpose(1, 2)
    b = outside.reshape(SIZE, 14, SIZE, 14).transpose(1, 2)
    lhs = (a[:, :, 0], a[:, :, -1], a[:, :, :, 0], a[:, :, :, -1])
    rhs = (b[:, :, -1], b[:, :, 0], b[:, :, :, -1], b[:, :, :, 0])
    costs = []
    for l, r, (dy, dx) in zip(lhs, rhs, DIRS):
        costs.append((l - r.roll((-dy, -dx), (0, 1))).abs().mean(-1))
    return torch.stack(costs, -1).reshape(-1)


def measure(reg, costs, rms):
    inn, ci = edges(reg["core"])
    out, co = edges(reg["B"])
    if not inn or not out:
        raise ValueError("unmeasurable perimeter")
    return dict(inner={k: float(v[inn].mean()) for k, v in costs.items() if k in (*STATES, "NN")},
                outer={k: float(costs[k][out].mean()) for k in ("VN", "HN", "NN")},
                clipped_core_edges=ci, clipped_outer_edges=co,
                inner_edges=len(inn), outer_edges=len(out),
                rms={k: {g: float(v[reg[g]].mean()) for g in ("core", "ring")} for k, v in rms.items()})


def match_shape(target, costs, rms):
    """Whole 28px shifts preserve merger phase. Never use the defect core's appearance to fit a control."""
    b = torch.tensor(target["B"])
    y, x = b // SIZE, b % SIZE
    offsets = torch.arange(-46, 47, 2)
    dy, dx = torch.cartesian_prod(offsets, offsets).unbind(1)
    ty, tx = y + dy[:, None], x + dx[:, None]
    keep = ((ty >= 0) & (ty < SIZE) & (tx >= 0) & (tx < SIZE)).all(1)
    candidates = (ty*SIZE + tx)[keep]
    occupied = torch.zeros(SIZE*SIZE, dtype=torch.bool)
    occupied[b] = True
    shifts = (candidates[~occupied[candidates].any(1), 0] - b[0]).tolist()
    if not shifts:
        raise ValueError("no disjoint phase-preserving translation")
    # A flat shift is unique for non-wrapping translations of a given footprint.
    def moved(delta):
        return zone([i+delta for i in target["core"]], [i+delta for i in target["B"]])
    candidates = [target] + [moved(d) for d in shifts]
    edge_sets = [edges(c["B"]) for c in candidates]
    features = []
    for reg, (outer, clipped) in zip(candidates, edge_sets):
        features.append([float(costs[k][outer].mean()) for k in ("VN", "HN", "NN")] +
                        [float(rms["HN"][reg["B"]].mean()), float(clipped)/(clipped + len(outer))])
    values = torch.tensor(features, dtype=torch.float64)
    sd = values.std(0, unbiased=False).clamp_min(1e-6)
    scaled = (values - values[0]).abs() / sd
    score = (scaled * torch.tensor([1., 1., .5, .5, .25])).sum(1)
    idx = int(score[1:].argmin()) + 1
    other = candidates[idx]
    if len(other["merger"]) != len(target["merger"]):
        raise ValueError("merger phase changed")
    a, b = target["B"][0], other["B"][0]
    return other, dict(dx_dy_subpatch=[b % SIZE - a % SIZE, b // SIZE - a // SIZE],
                       candidates=len(shifts), cost=float(score[idx]),
                       residual=dict(zip(("outer_VN", "outer_HN", "outer_NN", "HN_rms", "clipped_fraction"),
                                         (values[idx] - values[0]).tolist())))


def compose(px, reg, state):
    core, ring = processor_rows(reg["core"]), processor_rows(reg["ring"])
    mixed, dc = transplant(px["N"], px[state[0]], core)
    mixed, dr = transplant(mixed, px[state[1]], ring)
    if not torch.equal(mixed[core], px[state[0]][core]) or set(core) & set(ring):
        raise ValueError("core and ring overlap")
    return mixed, dict(pixel_sha256=tensor_digest(mixed), changed_core=dc, changed_ring=dr)


def healthy_donor(sample, pair):
    same = [p for p in sample.pairs if p["product"] == pair["product"] and p["camera"] == pair["camera"]
            and p["pair_id"] != pair["pair_id"]]
    if len(same) != 1:
        raise ValueError("expected exactly one other same-camera pair")
    second = same[0]
    h = second["normal"]["view_id"]
    if (sample.items[h]["role"] != "normal" or h in pair["support"].values()
            or second["normal"]["group_id"] in (pair["normal"]["group_id"], pair["visible"]["group_id"])):
        raise ValueError("invalid alternate normal")
    return h, second["pair_id"]


class SeamInputs(Inputs):
    def __init__(self, source, pairs, model):
        super().__init__(source, pairs, model)
        index = source / "features/qwen/index.json"
        self.provenance.update(seam_code=digest(__file__), processor_index=digest(index))
        self.index = json.loads(index.read_text())
        qc = json.loads((source / "data/qc.json").read_text())
        self.direct = {(a["a"], a["b"]): a for a in qc["comparisons"]
                       if a["relation"] in ("pair-visible-vs-normal", "query-vs-query") and a["same_camera"]}

    def prepare(self, pair):
        q, groups, orig, native = self.plan(pair)
        h, donor_id = healthy_donor(self.sample, pair)
        views = dict(orig["views"], H=h)
        pixels, gray, shifts = {}, {}, {}
        for s, v in views.items():
            path = self.sample.data / self.sample.items[v]["image"]
            pixels[s] = load(path)[0]
            if tensor_digest(pixels[s]) != self.index[view_key(v)]["pixel_sha256"]:
                raise ValueError("processor input changed")
            gray[s] = torch.from_numpy(np.array(rgb(path).convert("L"), dtype=np.float32))
        for s, t in ("VN", "HN", "VH"):
            qc = self.direct.get((views[s], views[t])) or self.direct[views[t], views[s]]
            shifts[s+t] = {k: qc[k] for k in ("a", "b", "shift_cells", "ncc", "ncc_aligned")}
        costs = {a+b: jumps(gray[a], gray[b]) for a, b in (*STATES, "VN", "HN", "NN")}
        rms = {}
        for a, b in ("VN", "HN", "VH"):
            per_row = (pixels[a].float() - pixels[b].float()).square().mean(-1).sqrt()
            rms[a+b] = per_row.reshape(24, 24, 2, 2).transpose(1, 2).reshape(-1)
        with Image.open(self.sample.data / self.sample.items[views["V"]]["mask"]) as raster:
            target = footprint(np.asarray(raster) > 0)
        if sorted({cell(i) for i in target["core"]}) != groups["mask"]:
            raise ValueError("subpatch mapping differs from frozen mask")
        translated, match = match_shape(target, costs, rms)
        regions = dict(target=target, translated=translated)
        info = dict(views=views, R1=orig["R1"], donor_pair=donor_id, shifts=shifts, area=orig["area"],
                    defect=orig["defect"], regions=regions, match=match,
                    measurements={k: measure(r, costs, rms) for k, r in regions.items()},
                    original_px={s: tensor_digest(v) for s, v in pixels.items()})
        return q["N"], info, pixels, native["N"]


@torch.no_grad()
def run_pair(ctx, host, pair, store, previous, ledger):
    model, pid = ctx.model, pair["pair_id"]
    if all(store.has(*key) for key in design(model, pid)):
        return
    question, info, px, native = ctx.prepare(pair)
    ref_px, thw = load(ctx.sample.support_image(info["R1"]), host.device)
    ref = cmp = None

    def encode(pixels):
        nonlocal ref, cmp
        if model == "ad":
            result = host.pair(ref_px, pixels.to(host.device), taps=())
            ledger.add(vision_passes=2)
            r = torch.cat((result["ref"]["z"], result["cmp_ref"]))
            if ref is None:
                ref, cmp = r, result["cmp_qry"]
            elif not torch.equal(ref, r):
                raise ValueError("AD reference changed")
            return result["qry"]["z"]
        ledger.add(vision_passes=1)
        return host.features(pixels.to(host.device), thw, taps=())["z"]

    base = encode(px["N"])
    if model == "qwen":
        ref, cmp = encode(ref_px), base[:0]
        if not torch.equal(base.cpu(), native):
            raise ValueError("native merger differs from parent")
    n = RAW + (CMP if model == "ad" else 0)
    if len(base) != RAW or len(ref) != n or len(cmp) != n-RAW:
        raise ValueError("bad layout")
    lm, body = host.lm, question["body"]
    ids = lm.ids_for(lm.template(body), [n, n])
    pos = lm.positions(ids, grid(host.device))
    hashes = dict(base=tensor_digest(base), ref=tensor_digest(ref), cmp=tensor_digest(cmp),
                  ids=tensor_digest(ids), pos=tensor_digest(pos))
    cache, answers = {info["original_px"]["N"]: base}, {}
    for key in design(model, pid):
        _, _, _, region, state, read = key
        if read == "XX":
            plan = dict(pixel_sha256=info["original_px"]["N"], changed_core=[], changed_ring=[])
            raw = base
        elif read == "PP":
            reg = info["regions"][region]
            mixed, plan = compose(px, reg, state)
            if plan["pixel_sha256"] not in cache:
                cache[plan["pixel_sha256"]] = encode(mixed)
            whole = raw = cache[plan["pixel_sha256"]]
        else:
            raw = transplant(whole, base, reg["merger"])[0]
            if not torch.equal(transplant(raw, whole, reg["merger"])[0], whole):
                raise ValueError("failed whole-merger reconstruction")
        changed = (base != raw).any(-1).nonzero().flatten().tolist()
        query = torch.cat([raw, cmp])
        packed = lm.assemble(ids, pos, [ref, query], prompt=body)
        if (not torch.equal(packed.embeds[0, packed.ref_rows], ref)
                or not torch.equal(packed.embeds[0, packed.query_rows], query)
                or not torch.equal(packed.pos, pos.to(host.device))):
            raise ValueError("packed rows or positions changed")
        sel = dict(plan, hashes=hashes, region=region, state=state, read=read, changed=changed,
                   raw_sha256=tensor_digest(raw), clamp="N" if model == "ad" else "none")
        signature = sel["raw_sha256"]
        if key in previous:
            row = previous[key]
            if row["selection"] != sel or row["pair_info"] != info:
                raise ValueError("resumed transplant differs")
        else:
            if signature in answers:
                old_key, old = answers[signature]
                row = dict(old, selection=sel, reused_from=list(old_key), seconds=0.)
            else:
                row = answer_record(lm, packed, question, sel, "base", "R1")
                row.pop("truth_letter")
                row.pop("truth_semantic")
                row.update(test="seam", model=model, provenance=ctx.provenance, pair_info=info)
                ledger.add(generations=1, generated_tokens=len(row["answer"]["ids"]))
            if read == "XX":
                ctx.verify_identity(row)
            store.put(key, row)
            ledger.add(rows=1)
        answers.setdefault(signature, (key, row))
    ledger.add(pairs=1)


def execute(ctx, output):
    ledger = Ledger("inc-seam:" + ctx.model, run=output)
    with stage(ledger):
        store = Store(output / "answers/seam.jsonl")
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
    args = parser.parse_args()
    source, output = args.source.resolve(), run_dir()
    for path in (output, output / "answers", output / "logs", output / "summary"):
        if path.resolve().is_relative_to(source):
            parser.error("never write into parent")
    ctx = SeamInputs(source, args.pairs, args.model)
    if args.audit:
        from .inc_seam_audit import audit
        audit(ctx, args.shards or [output], output)
    elif args.shards:
        parser.error("--shards requires --audit")
    else:
        execute(ctx, output)


if __name__ == "__main__":
    main()
