"""R97. Early mixed-resolution quality. Every action executes a real tower and LM call."""
from __future__ import annotations

from contextlib import contextmanager
from PIL import Image
import numpy as np
import torch

from control import append, digest
from frontend import Host, prepare, prompt_signature, score
import mosaic_cues as cues
import mosaic_tower as mt
from mosaic_verify import ARMS, DENSE, GLOBAL, KEYS, MIXED, validate
from runio import Shard, rgb, rows, sha_tensor


@contextmanager
def capture(vi, enabled):
    """Count real patch/hidden/merger rows. Never used inside a timer."""
    handles, counts = [], []
    try:
        if enabled:
            def before(module, args):
                counts.append(len(args[0]))
            def after(module, args, result):
                counts.append(len(result))
            for block in (vi.patch_embed, *vi.blocks, vi.merger):
                handles.append(block.register_forward_pre_hook(before))
            handles.append(vi.merger.register_forward_hook(after))
        yield counts
    finally:
        for handle in handles:
            handle.remove()


def choices(pair, method, n=16):
    if method == "none":
        return np.zeros((12,12), dtype=bool)
    scores = cues.cues(pair, methods=[method])
    return cues.choose(scores, method, k=n)


def prepare_mixed(host, pair, arm, audit, fine=None):
    method, corner, blurred = MIXED[arm]
    if fine is None:
        fine = choices(pair, method)
    # Keep the original cue and all its coordinates when replacing only detail pixels.
    if blurred:
        low = pair[1]
        pair = (low.resize((672,672), Image.Resampling.BICUBIC), low)
    p, keep, info = mt.prepare(host, pair, fine, corner=corner, check=audit)
    return p, keep, info, fine


def inference(host, image, arm):
    """Online interface. Rebuild the requested views, cues and all model inputs."""
    if arm in DENSE:
        p = prepare(host, image, edge=DENSE[arm])
        return p, None
    p, keep, _, _ = prepare_mixed(host, mt.views(image), arm, False)
    return p, keep


def answer(host, p, keep, audit):
    if audit:
        assert host.options(p, ["Yes","No"]) == [9454,2753]
    diff, yes, no, pos = score(host, p, keep, audit=audit)
    k = len(p.query) if keep is None else len(keep)
    assert pos.shape == (3, 1, 37+k)
    return dict(**prompt_signature(p), k=k, score=diff, yes=yes, no=no, position_hash=sha_tensor(pos))


def pixel_sources(host, image):
    """An independent CPU-only packing witness for audit images, never part of the timer."""
    low = image.resize((336,336), Image.Resampling.BICUBIC)
    large = image.resize((672,672), Image.Resampling.BICUBIC)
    blurred = low.resize((672,672), Image.Resampling.BICUBIC)
    def get_pixels(view, n):
        b = host.processor.image_processor(images=[view], videos=None, return_tensors="pt")
        pixels = b["pixel_values"]
        assert pixels.device.type=="cpu" and pixels.dtype==torch.float32 and len(pixels)==4*n
        return pixels.reshape(n,4,1176)
    return get_pixels(low,144), get_pixels(large,576), get_pixels(blurred,576)


def verify_pixels(pred, sources, hashes):
    if pred["arm"] in DENSE:
        return
    low, large, blurred = sources
    fine = set(pred["fine"])
    ref = []
    for cell in pred["keep_actual"]:
        y,x = divmod(cell,24)
        macro = (y//2)*12+x//2
        if macro in fine:
            ref.append((blurred if pred["blurred"] else large)[cell])
        else:
            ref.append(low[macro])
    assert sha_tensor(torch.stack(ref))==hashes["packed_sha"]


def reference(host, image, pair):
    base = prepare(host, image, check=True)
    with capture(host.vi, True) as counts:
        p, keep, info = mt.prepare(host, pair, np.ones((12,12), dtype=bool), check=True)
    assert keep.tolist() == list(range(576))
    mt.assert_full(p, base)
    regular = answer(host, base, None, True)
    assert regular == answer(host, p, keep, True)
    assert set(regular) == set(KEYS)
    assert counts == [2304]*34+[576]
    return dict(ordinary=regular, physical=counts, full_sha=info["audit"]["active_sha"], arms={})


def one(host, image, pair, arm, audit):
    meta = {}
    with capture(host.vi, audit) as counts:
        if arm in DENSE:
            edge = DENSE[arm]
            p, keep = prepare(host, image, edge=edge, check=audit), None
            n = (edge//28)**2
            tower = dict(patch_rows=4*n, merger_rows=n, block_rows=[4*n]*32, global_blocks=GLOBAL)
            meta.update(fine=[], keep_actual=[], views=[edge])
        else:
            p, keep, tower, fine = prepare_mixed(host, pair, arm, audit)
            n = len(keep)
            method, _, blurred = MIXED[arm]
            meta.update(cue=method, blurred=blurred, fine=np.flatnonzero(fine).tolist(),
                        keep_actual=keep.tolist(), views=[672,336])
    hashes = tower.pop("audit", {})
    if audit:
        assert counts == [4*n]*34+[n] and list(host.vi.fullatt_block_indexes) == GLOBAL
    reading = answer(host, p, keep, audit)
    active = reading["visual_hash"] if keep is None else sha_tensor(p.query.index_select(0,keep))
    if hashes:
        assert hashes["active_sha"] == active
    evidence = dict(arm=arm, action=arm, readout_arm=arm, x=None, branch="single", steps=0,
                    selected=[], order=[], hit=None, defect=None, coverage=None,
                    lm_rows=n+37, calls=1, refs=0, active_sha=active, tower=tower, **reading, **meta)
    return evidence, dict(physical=counts, hashes=hashes)


@torch.inference_mode()
def main():
    ex = Shard()
    cfg = ex.cfg
    validate(cfg)
    audit = cfg["audit"]
    host = Host()
    assert list(host.vi.fullatt_block_indexes) == GLOBAL
    data = rows(cfg["samples"])[ex.i::ex.n]
    log = ex.w/"predictions.jsonl"
    files = [log]
    if audit:
        files.append(ex.w/"controls.jsonl")
    for i,s in enumerate(data):
        with rgb(s) as image:
            # Sharing two immutable PIL resizes is confined to quality collection.
            pair = mt.views(image)
            if audit:
                witness = reference(host, image, pair)
                sources = pixel_sources(host, image)
            for arm in ARMS:
                pred, control = one(host, image, pair, arm, audit)
                append(log, dict(id=s["id"], role=s["role"], sha256=s["sha256"], **pred))
                if audit:
                    verify_pixels(pred,sources,control["hashes"])
                    witness["arms"][arm] = control
            if audit:
                append(files[-1], dict(id=s["id"], **witness))
        if i == 0 or (i+1)%5 == 0 or i+1 == len(data):
            ex.progress(rows=i+1, total=len(data), id=s["id"], peak=torch.cuda.max_memory_allocated())
    ex.finish(files, arms=ARMS, images=len(data), rows=len(data)*len(ARMS),
              id_hash=digest([s["id"] for s in data]), audit=audit)


if __name__ == "__main__":
    main()
