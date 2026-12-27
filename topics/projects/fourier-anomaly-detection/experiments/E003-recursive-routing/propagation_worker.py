"""R114. Mask-conditioned input swaps after freezing all original decisions."""
from __future__ import annotations

import base64
from contextlib import contextmanager
from hashlib import sha256
from typing import NamedTuple

import numpy as np
from PIL import Image
import torch

from bank.assets import MODEL_REVISION, legacy_indexes
from carrier_worker import Reader, switch
from carrier_verify import donor_inputs, load_layouts
from control import R, append, digest, get
from frontend import Host, prepare, audit_preparation, prompt_signature
import propagation_input as pi
from runio import Shard, grouped, product, rgb, rows, sha_tensor
from worker import balanced


ARM = "offline_114"
GRID = [[1, 48, 48]]


class Source(NamedTuple):
    pixels: torch.Tensor
    grid: torch.Tensor
    view: np.ndarray | None
    tower: dict


def same(x, y):
    """Strict active-row identity, including signed zero."""
    assert x.shape == y.shape and x.device == y.device and x.dtype == y.dtype
    assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


@contextmanager
def capture(vi):
    """Observe exactly one unmodified, batch-one vision invocation."""
    modules = (vi.patch_embed, *vi.blocks, vi.merger)
    assert len(modules) == 34 and list(vi.fullatt_block_indexes) == [7, 15, 23, 31]
    handles, physical = [], []
    seen = dict(physical=physical)

    def start(module, args):
        assert len(args) == 2 and "grid" not in seen and args[1].tolist() == GRID
        seen["grid"] = args[1].detach().clone()

    def before(module, args):
        assert module is modules[len(physical)] and len(args[0]) == 2304
        if not physical:
            px = args[0]
            assert px.shape == pi.PATCH and px.dtype == torch.bfloat16
            seen["pixels"] = px.detach().contiguous().clone()
        physical.append(len(args[0]))

    def merged(module, args, output):
        assert output.shape == pi.MERGER and output.dtype == torch.bfloat16
        seen["merged"] = output.detach().clone()
        physical.append(len(output))

    try:
        handles.append(vi.register_forward_pre_hook(start))
        for block in modules:
            handles.append(block.register_forward_pre_hook(before))
        handles.append(vi.merger.register_forward_hook(merged))
        yield seen
        assert physical == [2304]*34+[576] and seen["grid"].tolist() == GRID
    finally:
        for handle in handles:
            handle.remove()


def tower_record(host, seen, z):
    """The HF output is already in raster order. Invert only the hook witness."""
    assert z.shape == pi.MERGER and z.dtype == torch.bfloat16 and z.is_contiguous()
    assert torch.isfinite(z).all() and torch.isfinite(seen["pixels"]).all()
    same(seen["merged"].index_select(0, host.inverse((24, 24))), z)
    return dict(pixels_sha=sha_tensor(seen["pixels"]), visual_sha=sha_tensor(z),
                physical=seen["physical"])


def audit_pixels(host, view, pixels):
    """Independent packing from a 672-square image, before any window permutation."""
    with Image.fromarray(view) as im:
        buf = host.processor.image_processor(images=[im], videos=None, return_tensors="pt")
    raw = buf["pixel_values"]
    assert raw.device.type == "cpu" and raw.dtype == torch.float32 and raw.shape == pi.PATCH
    assert buf["image_grid_thw"].tolist() == GRID
    same(raw.to(device=pixels.device, dtype=torch.bfloat16), pixels)


def original(host, sample, audit):
    """No cached prompts. Interventions never enter this path."""
    view = None
    with rgb(sample) as image:
        with capture(host.vi) as seen:
            p = prepare(host, image, edge=672, check=True)
        tower = tower_record(host, seen, p.query)
        assert p.grid == GRID and p.shape == (24, 24) and p.ref_n == 0
        assert p.inputs.shape == p.mask.shape == (1, 613) and p.pos.shape == (3, 1, 613)
        same(p.hidden[0, p.qpos], p.query)
        if audit:
            audit_preparation(host, p, image)
            with image.resize((672, 672), Image.Resampling.BICUBIC) as resized:
                view = np.array(resized, copy=True)
            audit_pixels(host, view, seen["pixels"])
    return p, Source(seen["pixels"], seen["grid"], view, tower)


def donors(host, name, support, audit):
    """One fixed pair per product and shard. Use the pixels, never the bank embeddings."""
    receipt = get(R/"bank"/name/"verified.json")
    spec = legacy_indexes()[0]["banks"][name]
    assert receipt["revision"] == MODEL_REVISION and receipt["keyset"] == spec["keyset"]
    assert receipt["fields"]["merger"] == spec["fields"]["merger"] and len(support) == spec["n"]
    sources, proof, queries = [], [], []
    for i in (0, len(support)-1):
        s, ref = support[i], receipt["refs"][i]
        assert s["id"] == ref["id"] and product(s) == name and s["sha256"] == ref["image"]
        assert s["role"] == "support" and not s["label"]
        p, src = original(host, s, audit)
        assert sha_tensor(p.pos) == ref["position_hash"] and sha_tensor(p.inputs) == ref["input_ids_hash"]
        assert src.tower["visual_sha"] == ref["visual_hash"]
        proof.append(dict(index=i, uid_hash=digest(s["id"]), templates={}, tower=src.tower,
                          source_sha=receipt["files"]["bank.safetensors"]["sha"],
                          visual_sha=ref["visual_hash"]))
        sources.append(src)
        queries.append(p.query.cpu())
    # Reuse the R111 non-template checks, including distinct physical groups.
    expected = donor_inputs(name, proof, support, "R111", [], [])
    for q, frozen in zip(queries, expected, strict=True):
        same(q, frozen)
    return sources, dict(product=name, donors=proof)


def rerun(host, src, donor, cells, q):
    """Execute one whole native tower from the actual BF16 processor outputs."""
    same(src.grid, donor.grid)
    pixels = pi.replace_pixels(src.pixels, donor.pixels, cells)
    if src.view is not None:
        audit_pixels(host, pi.replace_rgb(src.view, donor.view, cells), pixels)
    with capture(host.vi) as seen:
        z = host.vi(pixels, src.grid).view(*pi.MERGER)
    same(seen["grid"], src.grid)
    same(seen["pixels"], pixels)
    tower = tower_record(host, seen, z)
    changed = (z.view(torch.uint8) != q.view(torch.uint8)).any(dim=1)
    raw = pi.local_bytes(z, cells)
    tower.update(changed=changed.nonzero().flatten().tolist(),
                 local_sha=sha256(raw).hexdigest(), local_b64=base64.b64encode(raw).decode("ascii"))
    return z, tower


def _same_score(a, b):
    assert all(a[k] == b[k] for k in ("yes", "no", "score", "position_hash", "active_sha"))


def read_changed(reader, p, grid, base, cells, partner, z, j, side):
    """Share this one tower across all layouts. Each read starts from the original prompt."""
    rows_by_mode = pi.split_merger(p.query, z, cells, partner)
    prompts = {mode: switch(p, rows_by_mode[mode]) for mode in pi.MODES}
    scores = {}
    for arm, ids in grid.items():
        group = scores[arm] = {}
        for mode in pi.MODES:
            r = reader.read(prompts[mode], ids, f"{j}/{side}/{arm}/{mode}")
            assert r["position_hash"] == base[arm]["position_hash"]
            group[mode] = r
        if ids and set(ids).isdisjoint(cells):
            _same_score(group["local"], base[arm])
            _same_score(group["far"], group["both"])
        if ids and set(ids).isdisjoint(partner):
            _same_score(group["common"], group["far"])
    return scores, prompts["common"]


def attest_drop(prompt, grid, pair, readouts, side):
    """Independently extract the retained rows from the actual common LM input."""
    visual = prompt.hidden[0, prompt.qpos]
    allowed = torch.ones(576, dtype=torch.bool, device=visual.device)
    allowed[pair["control"]] = False
    allowed[pair["treated"]] = False
    for arm, layout in grid.items():
        mask = torch.full_like(allowed, not layout)
        if layout:
            mask[layout] = True
        witness = visual[mask & allowed]
        entry = readouts[arm]
        assert len(witness) == entry["k"]
        if not len(witness):
            assert entry[side] is None
        else:
            assert sha_tensor(witness) == entry[side]["active_sha"]


def drop_read(reader, p, grid, pair, j, side, row=None, common=None):
    """D133. Remove the union on the same original, treated and control layouts."""
    union = set(pair["treated"]) | set(pair["control"])
    assert len(union) == 2*len(pair["treated"]) and side in ("base", "treated", "control")
    if side == "base":
        assert row is None and common is None
        row = {}
    for a, ids in grid.items():
        original = ids or list(range(576))
        keep = [i for i in original if i not in union]
        assert len(keep) == len(original)-2*len(set(original) & set(pair["treated"]))
        if side == "base":
            row[a] = dict(k=len(keep))
        assert row[a]["k"] == len(keep)
        # Reader uses the empty-list sentinel for Full. Never pass an empty complement.
        r = reader.read(p, keep, f"{j}/drop/{a}/{side}") if keep else None
        row[a][side] = r
        if side != "base" and r is not None:
            assert r["position_hash"] == row[a]["base"]["position_hash"]
            if len(keep) == len(original):
                _same_score(r, common[a]["common"])
    return row


def measure(host, p, src, carriers, layouts, target, audit):
    grid = {"R": layouts["R"], "M": layouts["M"], "F": []}
    reader = Reader(host, audit)
    base = {a: reader.read(p, ids, a) for a, ids in grid.items()}
    assert base["F"]["active_sha"] == src.tower["visual_sha"]
    swaps = []
    if target is not None:
        assert len(carriers) == 2
        for j, donor in enumerate(carriers):
            cost = pi.cost(src.pixels, donor.pixels)
            pair = pi.choose_cost(cost, grid["R"], grid["M"], target)
            rec = dict(donor=j, cost_sq=cost.tolist(), **pair)
            rec["drop"] = drop_read(reader, p, grid, pair, j, "base") if pair["status"] == "ok" else None
            for side in ("treated", "control"):
                scores = tower = None
                if pair["status"] == "ok":
                    cells = pair[side]
                    z, tower = rerun(host, src, donor, cells, p.query)
                    partner = pair["control" if side == "treated" else "treated"]
                    scores, witness = read_changed(reader, p, grid, base, cells, partner, z, j, side)
                    assert scores["F"]["both"]["active_sha"] == tower["visual_sha"]
                    drop_read(reader, switch(p, z), grid, pair, j, side, rec["drop"], scores)
                    attest_drop(witness, grid, pair, rec["drop"], side)
                    del witness
                rec[side+"_tower"], rec[side+"_scores"] = tower, scores
            swaps.append(rec)
        assert swaps[0]["strata"] == swaps[1]["strata"] and swaps[0]["status"] == swaps[1]["status"]
        assert sha_tensor(src.pixels) == src.tower["pixels_sha"]
        assert all(sha_tensor(d.pixels) == d.tower["pixels_sha"] for d in carriers)
    same(p.hidden[0, p.qpos], p.query)
    assert src.tower["visual_sha"] == sha_tensor(p.query)
    return dict(base=base, swaps=swaps, primary=reader.calls)


def intervention_target(sample, audit):
    assert sample["role"] == "A" and (not sample["tiny"] or sample["label"])
    if sample["label"] and (audit or sample["tiny"]):
        assert sample["target"][0]
        return sample["target"][0]
    return None


@torch.inference_mode()
def main():
    from propagation_verify import validate
    ex = Shard()
    cfg = ex.cfg
    validate(cfg)
    audit = cfg["audit"]
    assert cfg["arms"] == [ARM] and cfg["samples"] in (["smoke"], ["regression"], ["A"])
    assert audit == (cfg["samples"] != ["A"])
    assert not cfg.get("write_cache") and not cfg.get("cache_run") and not cfg.get("reuse_index")
    data = balanced(rows(cfg["samples"]), ex.i, ex.n)
    layouts = load_layouts(cfg, [s["id"] for s in data])
    support = grouped(rows(["support"]))
    host = Host()
    log, meta = ex.w/"predictions.jsonl", ex.w/"donors.jsonl"
    name = None
    primary = interventions = 0
    for i, s in enumerate(data):
        sid, key = s["id"], product(s)
        if key != name:
            carriers, record = donors(host, key, support[key], audit)
            append(meta, record)
            name = key
        g = layouts.pop(sid)
        assert g["role"] == s["role"] == "A" and g["sha256"] == s["sha256"]
        p, src = original(host, s, audit)
        result = measure(host, p, src, carriers, g, intervention_target(s, audit), audit)
        append(log, dict(id=sid, role=s["role"], sha256=s["sha256"], arm=ARM,
                         branch=g["branch"], tower=src.tower, **prompt_signature(p), **result))
        primary += result["primary"]
        interventions += 2*sum(r["status"] == "ok" for r in result["swaps"])
        if i == 0 or (i+1)%10 == 0 or i+1 == len(data):
            ex.progress(rows=i+1, total=len(data), id=sid, primary_forwards=primary,
                        interventions=interventions, peak=torch.cuda.max_memory_allocated())
        del p, src, result
    assert not layouts
    ex.finish([log, meta], study="R114", audit=audit, images=len(data), rows=len(data),
              id_hash=digest([s["id"] for s in data]), primary_forwards=primary, interventions=interventions)


if __name__ == "__main__":
    main()
