"""672px Real-IAD bank controls. No query or external images in preparation."""
from functools import cache
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

import numpy as np
import torch

from .routes_r69 import E001, TAPS, _digest, _upstream

P61, R69 = "P61-160510", "R69-MAD"
GRID, N, REFS = (24, 24), 576, 32
LAYERS = tuple(f"layer{t}" for t in TAPS)
BANK = Path(os.environ.get("LT_REAL_BANK_ROOT",
                           Path.home() / "vtc-runs/efficient-industrial-vtc/E001/realbank/v1")).expanduser()
MANIFESTS = "88251e52e2e28240ba4c6dc11f75cf4e80eed6658ab8bee084796bb88cca5007"
VERSION = "real672-r69-typical-loo-v1"
SOURCES = {
    "__init__": "82ce67c0685f65b840a4f608fb438f8ff2af4ea9c514e78cfb334d3d0e88b236",
    "asset": "c7ccb9393a41d80249b48682ac0a9b03f2e195af8dde399af6cc26b0794e4be4",
    "sources": "228bfb1ed73c4e834c8af92af2e2b62d1fdefedbcc8b3be631e2866c6d2672b2",
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@cache
def _dependencies():
    native, router, subset = _upstream()
    for name, sha in SOURCES.items():
        if _sha((E001 / "realbank" / (name + ".py")).read_bytes()) != sha:
            raise RuntimeError(f"realbank dependency changed: {name}")
    sys.path.insert(0, str(E001))
    try:
        from realbank import asset
        from bank import policy
    finally:
        sys.path.pop(0)
    for name in SOURCES:
        key = "realbank" if name == "__init__" else "realbank." + name
        if Path(sys.modules[key].__file__).resolve() != E001 / "realbank" / (name + ".py"):
            raise RuntimeError("unexpected realbank import")
    return asset, native, router, subset, policy


def _inventory(categories):
    manifests = {p.parent.name: _sha(p.read_bytes()) for p in BANK.glob("*/bank.json")}
    names = sorted(set(categories))
    if not names or _digest(manifests) != MANIFESTS or not set(names) <= manifests.keys():
        raise ValueError("unlocked product or bank manifest")
    return {c: manifests[c] for c in names}


def _load(category, manifest_sha, pin):
    asset, _, _, _, policy = _dependencies()
    # P61 always uses all five cameras. C1 is required by the common AP192 loader.
    p61, scope = asset.load_product(P61, BANK, category, "C1", pin_memory=pin)
    raw = (BANK / category / "bank-p61-maps.npy").read_bytes()
    if (scope["bank_manifest_sha256"] != manifest_sha or scope["bank_reference_camera"] is not None
            or p61.bank.references != REFS or _sha(raw) != p61.bank.normal_maps_hash):
        raise ValueError("wrong P61 support or LOO maps")
    maps = np.load(BytesIO(raw), allow_pickle=False)
    if maps.dtype != np.float32 or maps.shape != (REFS, 4, N) or maps.min() < 0 or maps.max() > 2:
        raise ValueError("bad bank distances")
    for key, pair in policy.fit(maps).items():
        if not np.array_equal(pair, p61.bank.stats[key]):
            raise ValueError("P61 calibration mismatch")
    return p61, maps[:, 0]


def _pool(maps):
    """R69 F = G66 uen / 8, in merger, 8, 16, 24 order, including tied peaks."""
    if (maps.shape[-2:] != (4, N) or maps.dtype != np.float32 or not np.isfinite(maps).all()
            or maps.min() < 0 or maps.max() > 2):
        raise ValueError("invalid R69 distance maps")
    total = maps[..., 0, :].astype(np.float64)
    for j in (1, 2, 3):
        total += maps[..., j, :]
    total.partition(-2)
    return total[..., -1] + total[..., -2]


def _fit(maps):
    policy = _dependencies()[-1]
    if maps.shape != (REFS, 4, N):
        raise ValueError("incomplete R69 normal bank")
    scores = _pool(maps)
    # G66 refuses banks where a per-layer MAD would have hit the G60 floor.
    layers = maps.astype(np.float64)
    center = np.median(layers, axis=(0, 2), keepdims=True)
    if (np.median(abs(layers - center), axis=(0, 2)) < policy.MAD_FLOOR).any():
        raise ValueError("degenerate R69 layer scale")
    median = float(np.median(scores))
    mad = float(np.median(abs(scores - median)))
    if mad <= 0:
        raise ValueError("degenerate R69 gate")
    cut = median + policy.RISK_THRESHOLD * policy.MAD_TO_SD * mad
    return dict(median=median, mad=mad, cut=cut, high=int((scores >= cut).sum()))


def _loo(full, compact, router):
    """Q22 typical. Each complete query image searches every other compact image."""
    values = []
    for i, query in enumerate(full):
        others = torch.cat([compact[:i], compact[i+1:]]).flatten(0, 1)
        values.append(router.patch_scores(query, others, compact.size(1))[0])
    return torch.stack(values).cpu().numpy()


def _derive(raw, merger, device):
    _, _, router, subset, _ = _dependencies()
    indices, maps = [], [merger]
    for field in LAYERS:
        full = raw[field].view(REFS, N*4, 1280)
        compact, local = subset.compact(full, "typical")
        indices.append(local.byte().numpy())
        maps.append(_loo(full.to(device), compact.to(device), router))
    return np.stack(indices), np.stack(maps, axis=1)


def _pack(indices, maps, manifest):
    gate = _fit(maps)
    meta = dict(version=VERSION, manifest=manifest, gate=gate,
                indices_sha256=_sha(indices.tobytes()), loo_sha256=_sha(maps.tobytes()))
    buf = BytesIO()
    np.savez(buf, indices=indices, maps=maps, meta=json.dumps(meta, sort_keys=True))
    return buf.getvalue()


def _unpack(data, manifest, merger):
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        indices, maps = archive["indices"], archive["maps"]
        meta = json.loads(str(archive["meta"]))
    if (indices.shape != (3, REFS, N) or indices.dtype != np.uint8 or indices.max() > 3
            or meta["version"] != VERSION or meta["manifest"] != manifest
            or meta["indices_sha256"] != _sha(indices.tobytes()) or meta["loo_sha256"] != _sha(maps.tobytes())
            or meta["gate"] != _fit(maps) or not np.array_equal(merger, maps[:, 0])):
        raise ValueError("R69 cache identity, index, LOO or gate mismatch")
    return indices, meta


def _gather(raw, indices):
    result = {"merger": raw["merger"]}
    offsets = torch.arange(REFS*N) * 4
    for field, local in zip(LAYERS, indices, strict=True):
        ids = offsets + torch.from_numpy(local).flatten()
        target = torch.empty(len(ids), 1280, dtype=torch.bfloat16, pin_memory=True)
        torch.index_select(raw[field], 0, ids, out=target)
        result[field] = target
    return result


def _cache_path(cache_dir):
    path = Path(cache_dir).resolve()
    if Path(os.environ["LT_ROOT"]).resolve() not in path.parents:
        raise ValueError("bank cache must be under LT_ROOT")
    return path


def _publish(path, data):
    with NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(data)
        temp.flush()
        os.link(temp.name, path)


def _device(device):
    device = torch.device(device)
    if device.type != "cuda" or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("bank retrieval requires CUDA, FP32, TF32 off")
    return torch.device("cuda", torch.cuda.current_device()) if device.index is None else device


@torch.inference_mode()
def _prepare(categories, device, cache_dir, expected, build_only, stop):
    started = perf_counter_ns()
    device = _device(device)
    manifests = _inventory(categories)
    cache_path = _cache_path(cache_dir) if cache_dir is not None else None
    if build_only:
        if cache_path is None:
            raise ValueError("build requires a bank cache directory")
        cache_path.mkdir(parents=True, exist_ok=True)
    elif (cache_path is None) != (expected is None):
        raise ValueError("read-only bank load requires the preparation digest")
    products, records, hashes = {}, {}, {}
    for name, sha in manifests.items():
        stop()
        start = perf_counter_ns()
        path = cache_path / (name + ".npz") if cache_path else None
        p61, merger = _load(name, sha, pin=not build_only)
        loaded = perf_counter_ns()
        create = not path or (build_only and not path.exists())
        if create:
            with torch.autocast(device_type="cuda", enabled=False):
                data = _pack(*_derive(p61.bank.raw, merger, device), sha)
        else:
            data = path.read_bytes()
        indices, meta = _unpack(data, sha, merger)
        if path and create:
            _publish(path, data)
        hashes[name] = _sha(data)
        sizes = {k: x.nbytes for k, x in p61.bank.raw.items()}
        extra = sum(sizes[k] for k in LAYERS)//4
        if not build_only:
            short = _gather(p61.bank.raw, indices)
            if not all(t.is_pinned() for t in [*short.values(), *p61.bank.raw.values()]):
                raise ValueError("bank tensors must be pinned")
            products[name] = p61, short, meta["gate"]["cut"]
        records[name] = dict(**meta, created=create, cache_sha256=hashes[name], cache_bytes=len(data),
                             p61_sha256=p61.bank.source_hash, p61_loo_sha256=p61.bank.normal_maps_hash,
                             p61_tensor_bytes=p61.bank.nbytes, r69_tensor_bytes=sizes["merger"] + extra,
                             shared_tensor_bytes=sizes["merger"], unique_tensor_bytes=p61.bank.nbytes + extra,
                             load_ns=loaded-start, elapsed_ns=perf_counter_ns()-start)
        del p61
    digest = _digest(hashes)
    if expected is not None and expected != digest:
        raise ValueError("R69 preparation digest mismatch")
    receipt = dict(version=VERSION, bank_root=str(BANK.resolve()), manifests_sha256=MANIFESTS, products=records,
                   cache_sha256=digest, cache_bytes=sum(x["cache_bytes"] for x in records.values()),
                   unique_tensor_bytes=sum(x["unique_tensor_bytes"] for x in records.values()),
                   elapsed_ns=perf_counter_ns()-started)
    return receipt if build_only else TimingBank(device, products, receipt)


def build(categories, device, cache_dir, *, stop=lambda: None):
    """Prepare or resume per-product fits. The caller saves this receipt with the run."""
    return _prepare(categories, device, cache_dir, None, True, stop)


def prepare(categories, device, cache_dir=None, *, expected_sha256=None):
    """Load pinned host banks before warm-up. A supplied cache is strictly read-only."""
    return _prepare(categories, device, cache_dir, expected_sha256, False, lambda: None)


def _r69(z, blocks, short, cut, k):
    """Adapt E003 simple_medoid._Host.pick without importing its VisA/MVTec study."""
    _, native, router, _, _ = _dependencies()
    uploaded = {}

    def upload(key):
        t = router._upload(short[key], z.device)
        uploaded[key] = t.nbytes
        return t

    query = router.normalize(z)
    normal = router.unit_rows(upload("merger"))
    # E003 binary_gate._online_fields defers conversion to distances until LF.
    best = query.new_full((N,), -torch.inf)
    parts = []
    for ref in normal.split(router.MERGER_BLOCK):
        sim = query @ ref.T
        best = torch.maximum(best, sim.amax(1))
        parts.append(sim)
    maps = [1. - best.clamp(-1, 1)]
    for tap, key in zip(TAPS, LAYERS, strict=True):
        maps.append(router.patch_scores(blocks[tap], upload(key), N)[0])
    maps = torch.stack(maps).cpu().numpy()
    score = float(_pool(maps))
    low = score < cut
    residual = None
    if low:
        for j, part in enumerate(parts):
            parts[j] = 1. - part.clamp_(-1, 1)
        nn = router._nearest(parts).contiguous()
        residual = router._residual_gram(query, normal, nn).cpu().numpy()
    del parts, normal
    action = native.LOW_FIXED if low else native.UP_BASE
    gram = (query @ query.T).cpu().numpy()
    order, info = native.select(action, GRID, k, gram, maps[0], residual)
    if uploaded.keys() != short.keys():
        raise ValueError("incomplete R69 transfer")
    info.update(method=R69, branch="L" if low else "H", signals=dict(pool=8*score, cut=8*cut),
                residual_used=low, bank_bytes=sum(uploaded.values()), bank_references=REFS)
    return sorted(order.tolist()), info


class TimingBank:
    def __init__(self, device, products, receipt):
        self.device, self.products, self.receipt = device, products, receipt

    @torch.inference_mode()
    def select(self, q, category, route, k):
        if (route not in (P61, R69) or category not in self.products or q.get("hw") != GRID
                or type(k) is not int or k not in (72, 192)):
            raise ValueError("invalid Real-IAD bank route, product, grid or budget")
        for key, shape in (("z", (N, 3584)), *((f"h{t}", (N, 4, 1280)) for t in TAPS)):
            x = q.get(key)
            if x is None or x.shape != shape or x.dtype != torch.bfloat16 or x.device != self.device:
                raise ValueError(f"invalid bank query {key}")
        p61, short, cut = self.products[category]
        record = self.receipt["products"][category]
        # Host.visual has already inverted window order, exactly once.
        blocks = {t: q[f"h{t}"].flatten(0, 1) for t in TAPS}
        with torch.autocast(device_type=self.device.type, enabled=False):
            if route == P61:
                picked, info = p61.route(q["z"], shape=GRID, k=k, blocks=blocks)
                ids = picked.tolist()
                expected = record["p61_tensor_bytes"]
                if info["branch"] != "B":
                    expected -= p61.bank.raw["window3"].nbytes
            else:
                ids, info = _r69(q["z"], blocks, short, cut, k)
                info["cache_sha256"] = record["cache_sha256"]
                expected = record["r69_tensor_bytes"]
        if (len(ids) != k or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= N
                or info["bank_bytes"] != expected or info["bank_references"] != REFS
                or info["method"] != route or not all(np.isfinite(v) for v in info["signals"].values())):
            raise ValueError("invalid bank output or H2D payload")
        return ids, info
