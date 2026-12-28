"""X3. Reorder packed wide query embeddings together with their native M-RoPE."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256

import torch

from .spatial_intervention import _digest


POLICIES = ("identity", "column", "column_rev", "quad", "quad_rev", "random", "half", "half_rev")
RANDOM_DOMAIN = "X3/scan/v1/20261228"


@lru_cache(maxsize=2)
def _shuffle(k):
    # Hash original ranks only. Neither anchors nor item IDs enter the random control.
    return tuple(sorted(range(k), key=lambda j: sha256(f"{RANDOM_DOMAIN}/{k}/{j}".encode()).digest()))


def permutation(idx, policy):
    """Map output ranks to original ranks in a sorted wide selection of dense anchors."""
    k = len(idx)
    if (k not in (16, 64) or list(idx) != sorted(set(idx)) or idx[0] < 0 or idx[-1] >= 256):
        raise ValueError("expected 16 or 64 strictly increasing anchors on a 16x16 grid")
    if policy not in POLICIES:
        raise ValueError(f"unknown scan order {policy!r}")
    if policy == "random":
        return list(_shuffle(k))
    if policy == "identity":
        return list(range(k))

    # Ties preserve the original raster order within the entire block.
    family = policy.removesuffix("_rev")
    reverse = policy.endswith("_rev")

    def block(rank):
        y, x = divmod(idx[rank], 16)
        if family == "column":
            return 15 - x if reverse else x
        side = (x // 8) ^ int(reverse)
        return 2 * (y // 8) + side if family == "quad" else side

    return sorted(range(k), key=block)


def transform(packed, slots, policy, *, return_meta=False):
    """Intervene after Host.pack. Keep slots in source order for the layout audit.

    Each dense source index encodes y*16+x. There is no relabeling or new projection.
    """
    x, pos, opts, spans = packed
    if (len(slots) != 2 or len(spans) != 2 or x.ndim != 2 or pos.shape != (3, len(x))
            or pos.dtype != torch.long or x.device != pos.device):
        raise ValueError("expected one reference and one query in a Host.pack result")
    (r0, r1), (a, b) = spans
    ref, q = slots
    k = b - a
    if not (0 <= r0 < r1 <= a < b < len(x) and r1-r0 == 16 and k in (16, 64)
            and ref["idx"].shape == (16,) and ref["idx"].dtype == torch.long):
        raise ValueError("expected reference budget 16 and query budget 16 or 64")
    if (q["meta"]["name"] != "wide" or tuple(q["meta"]["hw"]) != (16, 16)
            or q["meta"].get("k", k) != k or q["idx"].shape != (k,)
            or q["idx"].dtype != torch.long or q["z"].shape != x[a:b].shape):
        raise ValueError("expected 448-square wide selection")
    idx = q["idx"].tolist()
    perm = permutation(idx, policy)
    if q["sources"] != [[i] for i in idx]:
        raise ValueError("expected singleton sources in the original wide order")
    native = pos.detach().cpu()
    origin = int(native[0, a])
    grid = torch.tensor([[0]*k, [i//16 for i in idx], [i%16 for i in idx]]) + origin
    if not torch.equal(native[:, a:b], grid):
        raise ValueError("query positions must be in the original dense M-RoPE chart")

    take = torch.tensor(perm, device=x.device, dtype=torch.long)
    new_x = torch.cat((x[:a], x[a:b].index_select(0, take), x[b:]))
    new_pos = pos.clone()
    new_pos[:, a:b] = pos[:, a:b].index_select(1, take)
    result = new_x, new_pos, opts, spans
    if not return_meta:
        return result

    # Verify the tensors actually sent on to logits, including BF16 byte identity.
    inv = torch.tensor(perm).argsort()
    after = new_x[a:b].detach().cpu()
    before_hash = _digest(x[a:b])
    restored = _digest(after.index_select(0, inv))
    observed = new_pos.detach().cpu()
    reassembled = observed.clone()
    reassembled[:, a:b] = observed[:, a:b].index_select(1, inv)
    if before_hash != restored or not torch.equal(reassembled, native):
        raise RuntimeError("inverting scan order did not restore original content and positions")

    source = [idx[j] for j in perm]
    meta = dict(policy=policy, axis="none" if policy in ("identity", "random") else "h",
                permutation=perm, inverse=inv.tolist(), input_idx=idx, source_idx=source,
                source_yx=[list(divmod(i, 16)) for i in source], rope_idx=source.copy(),
                origin=origin, query_span=[a, b], reference_span=[r0, r1],
                reference_idx=ref["idx"].tolist(), before_sha256=before_hash,
                after_sha256=_digest(after), restored_sha256=restored,
                reference_sha256=_digest(new_x[r0:r1]), positions_before_sha256=_digest(native),
                positions_after_sha256=_digest(observed))
    if policy == "random":
        meta["random_domain"] = RANDOM_DOMAIN
    return result, meta
