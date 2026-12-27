"""Q62. Search four disjoint phases of a normal reference library with unchanged query rows."""
from __future__ import annotations

import torch

from audit_gpu import verify_cache
from control import append, digest
from corner_verify import ALL, FILES, FIELDS, SHAPE, queries
from frontend import Host, Product, TAP, _patches, _upload, normalize, patch_scores, prepare, prompt_signature
from map_store import part, save_block
from runio import Shard, product, rgb, sha_tensor
from worker import get_cache


SIDE, WIDTH = 24, 1280
CELLS = SIDE*SIDE
PATCHES = CELLS*4


def indices(n, side=SIDE):
    """Absolute original row IDs, indexed by phase, original image number, then cell."""
    if type(n) is not int or n < 2 or type(side) is not int or side < 1:
        raise ValueError("expected at least two complete square reference images")
    cell = torch.arange(side*side, dtype=torch.long)
    image = torch.arange(n, dtype=torch.long)[:, None]
    offsets = 4*(image*side*side + cell)
    local = image + cell//side + cell%side
    return torch.stack([offsets + (local+j) % 4 for j in range(4)])


def leave_out(ids, omit):
    if ids.ndim != 3 or ids.size(0) != 4 or ids.dtype != torch.long:
        raise ValueError("expected four phase index matrices")
    if omit is None:
        return ids.flatten(1)
    if type(omit) is not int or not 0 <= omit < ids.size(1):
        raise ValueError("invalid whole-image omission")
    return torch.cat((ids[:, :omit], ids[:, omit+1:]), dim=1).flatten(1)


def masked(query, raw, omit, side=SIDE):
    """Independent reverse mapping on the original full-width GEMM columns."""
    q = normalize(query)
    cells = side*side
    assert len(q) == 4*cells and len(raw) % (4*cells) == 0
    best = q.new_full((4, len(q)), -torch.inf)
    for start in range(0, len(raw), 4608):
        chunk = raw[start:start+4608]
        score = q @ normalize(chunk).T
        pos = torch.arange(start, start+len(chunk), device=raw.device)
        image = pos//(4*cells)
        phase = (pos%4 - pos//4%side - pos//(4*side)%side - image) % 4
        if omit is not None:
            phase[image == omit] = -1
        for j in range(4):
            nearest = score.masked_fill(phase[None, :] != j, -torch.inf).amax(1)
            best[j] = torch.maximum(best[j], nearest)
        del score
    assert torch.isfinite(best).all()
    # Restore the full field by combining similarities BEFORE the hardest-corner reduction.
    all_rows = torch.cat((best, best.amax(0, keepdim=True)))
    distances = (1.-all_rows.clamp(-1., 1.)).view(5, cells, 4).amax(2)
    return distances[:4], distances[4]


def measure(query, raw, legal, omit, *, expected=None, side=SIDE):
    """One layer. Each phase scans all original query patches against actual BF16 rows."""
    cells = side*side
    assert raw.ndim == 2 and raw.dtype == query.dtype == torch.bfloat16
    assert query.shape == (4*cells, raw.size(1)) and raw.device == query.device == legal.device
    assert len(raw) % (4*cells) == 0 and legal.shape == (4, len(raw)//4-cells*int(omit is not None))
    scores = []
    for rows in legal:
        refs = raw.index_select(0, rows)
        scores.append(patch_scores(query, refs, cells)[0])
        del refs
    actual = torch.stack(scores)
    audit = dict(masks=0, masked_gap=0., masked_changes=0)
    if expected is not None:
        alternate, full = masked(query, raw, omit, side)
        diff = (actual-alternate).abs()
        gap = (full.cpu()-expected).abs()
        assert expected.shape == (cells,) and expected.dtype == torch.float32
        assert float(diff.max()) <= 1.e-5 and float(gap.max()) <= 1.e-5
        assert omit is not None or float(gap.max()) == 0.
        audit.update(masks=4, masked_changes=int(diff.count_nonzero()), masked_gap=float(diff.max()),
                     full_changes=int(gap.count_nonzero()), full_gap=float(gap.max()))
    return actual, audit


class Bank:
    def __init__(self, key, host, audit):
        self.b = Product(key, FIELDS)
        self.audit = audit
        n = self.b.n
        assert n in (12, 32)
        positions = indices(n)
        self.ids = positions.to(host.device)
        self.raw = [_upload(self.b.raw[field], host.device) for field in FIELDS]
        assert all(x.shape == (n*PATCHES, WIDTH) and x.dtype == torch.bfloat16 for x in self.raw)
        # The Product constructor authenticates the complete raw tensors before indexing.
        stamps = dict(n=n, ids=digest(self.b.ids), source=self.b.source_sha,
                      layers=[self.b.receipt["fields"][k]["sha"] for k in FIELDS],
                      positions=[sha_tensor(x) for x in positions])
        self.bank = digest(stamps)
        self.meta = dict(key=key, bank=self.bank, **stamps)


def extract(r, host, bank, index):
    b = bank.b
    sig = None
    if r["role"] == "support":
        omit = b.ids.index(r["id"])
        ref = b.receipt["refs"][omit]
        assert r["id"] == ref["id"] and r["sha256"] == ref["image"]
        patch = [x.view(b.n, PATCHES, WIDTH)[omit] for x in bank.raw]
        original = [torch.from_numpy(x) for x in b.normal[omit]]
        visual = ref["visual_hash"]
    else:
        assert r["role"] in ("A", "calibration")
        omit = None
        with rgb(r) as image:
            prompt = prepare(host, image, TAP, check=bank.audit)
        sig = prompt_signature(prompt)
        saved = verify_cache(r, index[r["id"]], b, sig, prompt)
        patch = [_patches(prompt.blocks[t], CELLS, host.device, prompt.inverse) for t in TAP]
        original = [saved[k] for k in ("a", *FIELDS)]
        visual = sig["visual_hash"]
    legal = leave_out(bank.ids, omit)
    layers, checks = [], []
    for t, (q, raw) in enumerate(zip(patch, bank.raw, strict=True)):
        values, check = measure(q, raw, legal, omit, expected=original[t+1] if bank.audit else None)
        layers.append(values)
        checks.append(check)
    mid = torch.stack(layers, dim=1).cpu().reshape(-1, CELLS)
    distances = torch.cat([original[0][None], mid])
    assert distances.shape == SHAPE and distances.dtype == torch.float32
    assert torch.isfinite(distances).all() and 0 <= distances.min() and distances.max() <= 2
    row = dict(id=r["id"], role=r["role"], key=b.name, image=r["sha256"], n=b.n, support_index=omit,
               query=[sha_tensor(x) for x in patch], visual=visual, signature=digest(sig) if sig else None,
               merger=sha_tensor(original[0]), bank=bank.bank, row_count=legal.size(1), checks=checks)
    return row, distances.numpy()


@torch.inference_mode()
def main():
    ex = Shard()
    cfg = ex.cfg
    items = part(queries(cfg), ex.i, ex.n)
    assert items and cfg["audit"] == (cfg["map_pool"] != "full")
    assert cfg["arms"] == list(ALL) and tuple(TAP) == (8, 16, 24)
    index = get_cache(cfg["prompt_source"])
    host = Host()
    paths = [ex.w / f for f in FILES]
    bank = None
    with paths[0].open("xb") as out:
        for i, r in enumerate(items, 1):
            key = product(r)
            if bank is None or key != bank.b.name:
                bank = None
                bank = Bank(key, host, cfg["audit"])
                append(paths[2], bank.meta)
            row, d = extract(r, host, bank, index)
            row.update(shard=ex.i, distances=save_block(out, d))
            append(paths[1], row)
            if i == 1 or i % 20 == 0 or i == len(items):
                ex.progress(id=r["id"], rows=i, total=len(items), bytes=out.tell(),
                            peak=torch.cuda.max_memory_allocated())
    ex.finish(paths, images=len(items), rows=len(items), id_hash=digest([r["id"] for r in items]),
              map_pool=cfg["map_pool"], arms=cfg["arms"])


if __name__ == "__main__":
    main()
