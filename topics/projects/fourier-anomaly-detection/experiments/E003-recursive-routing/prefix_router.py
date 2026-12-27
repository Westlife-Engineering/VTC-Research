"""U09 physical prefix and complement, with the original full-bank binary gate."""

from __future__ import annotations

import numpy as np
import torch

import binary_gate as bg
from control import digest
from frontend import FULL_GRID, TAP, Product, _patches, native, normalize
from e007.features import LAYER_IMAGE_CHUNK
import reduced
from route_arms import row_signature


ARMS = ["u09_full", "u09_staged", "u09_early"]
PARENT = "b6_p_bin"
CAP = 8
GAP = 1.e-10
THRESHOLD = bg.old.RISK_THRESHOLD
_PATCHES = 2304
_BLOCK = max(_PATCHES * LAYER_IMAGE_CHUNK, 4608)
_WHOLE = tuple(f"layer{n}" for n in TAP)
_PRE = tuple(f"pre{n}" for n in TAP)
_POST = tuple(f"post{n}" for n in TAP)


def config():
    """D01 support-only order and the verified R00 bank receipts."""
    return reduced.config()


def needs(arm):
    if arm not in ARMS:
        raise KeyError(arm)
    return bg.needs(PARENT)


def _partition(product, entry):
    n = product.n
    order = entry["methods"]["random"]["order"]
    assert entry["ordered_id_hash"] == digest(product.ids)
    assert entry["n"] == len(set(product.ids)) == len(product.ids) == n
    assert sorted(order) == list(range(n)) and n > CAP
    # Every current product has an even count. Forbid a changed GEMM width.
    assert _BLOCK == 4608 and n % 2 == CAP % 2 == 0
    return sorted(order[:CAP]), sorted(order[CAP:])


def _split(product, before, after):
    """Physically copy both disjoint subsets on the host before any request."""
    assert sorted(before + after) == list(range(product.n))
    pieces = {}
    for layer, key1, key2 in zip(_WHOLE, _PRE, _POST, strict=True):
        source = product.raw[layer]
        assert source.device.type == "cpu" and source.dtype == torch.bfloat16
        assert source.shape == (product.n * _PATCHES, 1280) and source.is_contiguous()
        for ids, key in ((before, key1), (after, key2)):
            part = torch.empty((len(ids) * _PATCHES, 1280), dtype=source.dtype,
                               device="cpu", pin_memory=source.is_pinned())
            torch.index_select(source.view(product.n, -1), 0, torch.tensor(ids, dtype=torch.long),
                               out=part.view(len(ids), -1))
            pieces[key] = part
        assert pieces[key1].nbytes + pieces[key2].nbytes == source.nbytes
    return pieces


def _maxima(query, raw):
    """Normalized query vs raw BF16 support. Return one raw maximum per patch."""
    assert len(raw) % _BLOCK == 0 and raw.dtype == torch.bfloat16
    # Same order as Fields.layer: normalize the entire uploaded stage, then
    # multiply against exactly two reference images per FP32 GEMM.
    references = normalize(raw)
    best = query.new_full((len(query),), -torch.inf)
    for block in references.split(_BLOCK):
        scores = query @ block.T
        best = torch.maximum(best, scores.amax(1))
        del scores
    return best


def _maps(a, best):
    # Different subpatches of a cell can match on opposite sides of the split.
    layers = [(1. - x.clamp(-1, 1)).reshape(576, 4).amax(1) for x in best]
    return torch.stack([a, *layers]).cpu().numpy()


def _eligible(bound):
    if not np.isfinite(bound):
        raise ValueError("nonfinite prefix risk")
    return bool(bound < THRESHOLD - GAP)


def _stages(f, fit, arm, k, inspect):
    a = f.a
    queries = [normalize(_patches(f.p.blocks[n], 576, f.device, f.p.inverse)) for n in TAP]
    best = [_maxima(q, f.upload(key)) for q, key in zip(queries, _PRE, strict=True)]
    partial = _maps(a, best)
    gate = bg.classify(PARENT, partial, fit, k)
    bound = gate[2]["PKB0131"]
    eligible = _eligible(bound)
    exit_now = arm == "u09_early" and eligible
    if exit_now:
        maps = partial
    else:
        for i, (query, key) in enumerate(zip(queries, _POST, strict=True)):
            best[i] = torch.maximum(best[i], _maxima(query, f.upload(key)))
        maps = _maps(a, best)
        gate = bg.classify(PARENT, maps, fit, k)
        assert bound + GAP >= gate[2]["PKB0131"]
        if inspect:
            assert np.array_equal(partial[0], maps[0]) and np.all(partial[1:] >= maps[1:])
    if eligible:
        assert gate[:2] == ("L", bg.old.LOW_FIXED)
    # Same deferred merger path and action call as binary_gate._pick. Do not
    # recompute a gate or synchronize extra diagnostic tensors in timing.
    action = gate[1]
    if action == bg.old.UP_BASE:
        f._sim_parts = None
        residual = None
    else:
        assert action == bg.old.LOW_FIXED
        residual = f.residual
    order, info = native.select(action, FULL_GRID, k, f.gram, maps[0], residual, trace=False)
    info = bg._annotate(info, PARENT, gate, maps, inspect)
    return order, info, bound, exit_now, row_signature(partial) if inspect else None


class _Host:
    def __init__(self, product, arm, *, entry=None):
        needs(arm)
        self.arm = arm
        self.n = product.n
        self.fields = bg._online_fields()
        self.fit = bg._fit(product, "p", False)
        self.new_statistic_bytes = 0
        self.raw = {"merger": product.raw["merger"]}
        if arm == "u09_full":
            before, after = [], []
            self.raw.update({key: product.raw[key] for key in _WHOLE})
        else:
            if entry is None:
                entry = reduced._sources()[1][product.name]
            before, after = _partition(product, entry)
            if not hasattr(product, "_u09_parts"):
                parts = _split(product, before, after)
                product._u09_parts = (before, after, parts)
                # Online counts the original Product separately. Its incremental
                # allocation hook is named new_statistic_bytes, even for tensors.
                self.new_statistic_bytes = sum(x.nbytes for x in parts.values())
            left, right, parts = product._u09_parts
            assert (left, right) == (before, after)
            self.raw.update(parts)
        self.prefix_n, self.suffix_n = len(before), len(after)
        sizes = {key: t.nbytes for key, t in self.raw.items()}
        aux = sum(x.nbytes for pair in self.fit.values() for x in pair)
        self.resident_bytes = sum(sizes.values()) + aux
        self.signature = digest(dict(source=product.source_sha, normal=product.normal_sha,
                                     ids=digest(product.ids), prefix=before, suffix=after))
        self.metadata = dict(base=PARENT, references=self.n, source=product.source_sha,
                             normal=product.normal_sha, prefix_indices=before, suffix_indices=after,
                             bank_signature=self.signature, tensors=sizes, tensor_bytes=sum(sizes.values()),
                             statistic_bytes=aux, resident_bytes=self.resident_bytes,
                             extra_split_bytes=self.new_statistic_bytes,
                             pinned=all(t.is_pinned() for t in self.raw.values()))

    def pick(self, p, k=192, *, inspect=False):
        if p.shape != FULL_GRID or k not in (72, 192):
            raise ValueError("bad U09 grid or budget")
        f = self.fields(p, self)
        if self.arm == "u09_full":
            order, info = bg._pick(f, PARENT, self.fit, k, inspect=inspect)
            f._sim_parts = None
            bound = partial_sha = None
            early = False
            expected = {"merger", *_WHOLE}
        else:
            order, info, bound, early, partial_sha = _stages(f, self.fit, self.arm, k, inspect)
            expected = {"merger", *_PRE}
            if not early:
                expected.update(_POST)
        assert f.loaded == expected and f._sim_parts is None
        assert info["residual_used"] == ("nn" in f.saved) == (f._residual is not None)
        sizes = self.metadata["tensors"]
        whole, pre, post = (sum(sizes[t] for t in group if t in f.loaded)
                            for group in (_WHOLE, _PRE, _POST))
        assert f.transferred == sizes["merger"] + whole + pre + post
        saved = self.metadata["tensor_bytes"] - f.transferred
        assert saved == (sum(sizes[key] for key in _POST) if early else 0)
        info.update(bank_signature=self.signature, bank_bytes=f.transferred, merger_bytes=sizes["merger"],
                    whole_bytes=whole, prefix_bytes=pre, suffix_bytes=post, saved_bytes=saved,
                    prefix_n=self.prefix_n, suffix_n=self.suffix_n, loaded_n=self.prefix_n if early else self.n,
                    bound=bound, margin=THRESHOLD - bound if bound is not None else None,
                    eligible=bound is not None and _eligible(bound), early_exit=early,
                    near_cutoff=bound is not None and abs(THRESHOLD - bound) <= GAP,
                    signal_scope="prefix" if early else "full")
        if inspect:
            info.update(prefix_maps_sha=partial_sha, merger_sha=row_signature(f.a.cpu().numpy()))
        return order, info


def bind(shared, arm):
    """Bind once per product/arm and account shared split storage only on first use."""
    host = _Host(shared, arm)
    assert host.metadata["pinned"]
    return host


def preload(name, arm, *, pin=True):
    product = Product(name, needs(arm)[1], pin=pin)
    host = _Host(product, arm)
    assert not pin or host.metadata["pinned"]
    return host


def pick(f, arm, k=192):
    """Ignore the parent's saved maps and neighbors. Share only CPU bank preparation."""
    needs(arm)
    if not hasattr(f.bank, "_u09_hosts"):
        f.bank._u09_hosts = {}
    hosts = f.bank._u09_hosts
    if arm not in hosts:
        hosts[arm] = _Host(f.bank, arm)
    return hosts[arm].pick(f.p, k, inspect=True)

def audit(root, frozen):
    from prefix_verify import audit as verify
    return verify(root, frozen)
