"""Z5. Read native image features and prepare block-specific ViT RoPE mirrors."""
from __future__ import annotations

from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
import os
import uuid

import torch

from .host import tensor_hash
from .locks import ROOT, digest, disk
from .pixel_mirror import _checked_data, _ident, _read as _read_native
from .resolution import LOW, window_order
from .routes import Routes


VERSION = "vision-position-v1"
MODELING = "076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7"
GLOBAL = (7, 15, 23, 31)
ALL = tuple(range(32))
WINDOW = tuple(i for i in ALL if i not in GLOBAL)
PLANS = {"identity": ("identity", ()), "zero": ("identity", ())}
PLANS.update({scope+"_"+axis: (axis, blocks) for scope, blocks in
              (("global", GLOBAL), ("window", WINDOW), ("all", ALL)) for axis in ("h", "v")})


def validate(c):
    plan, action = c.get("vision_position"), c.get("action")
    if not (plan in PLANS and action in ("prepare", "eval") and c.get("side") == 448
            and c.get("taps") == [16] and c.get("slots") == [0] and c.get("ref_k") == [16]
            and c.get("require_cache") is (action == "eval") and c.get("deterministic") is True
            and c.get("feature") in (None, "map") and c.get("control", "aligned") == "aligned"
            and c.get("panels") in (["dev1"], ["dev1", "dev2"])
            and c.get("start", 0) == 0 and c.get("stride", 1) == 1
            and not any(c.get(k) for k in (
                "resolution", "tile_views", "pixel_mirror", "rank_transport", "map_factor",
                "reference_factor", "pool", "route_k", "mass_base", "scan_order", "spatial", "w2",
                "exchange_labels", "distractors", "context_source", "context_control", "math_lm",
                "fit_gate", "prefix_distance", "bridge", "content_control", "quadrant_flip", "type_control"))):
        raise ValueError("Z5 requires frozen native 448, taps=[16], one original reference")
    if action == "prepare":
        if (plan == "identity" or c.get("init") or c.get("feature") or
                (c["panels"], c.get("stop")) not in ((["dev1"], 8), (["dev1", "dev2"], None))
                or (plan == "zero" and c["panels"] != ["dev1"])):
            raise ValueError("Z5 preparation expects the 8-view smoke or the full development panels")
    elif (plan == "zero" or c["panels"] != ["dev1", "dev2"] or c.get("stop") is not None
          or c.get("k") not in (16, 64) or c.get("fields") != ["vis", "type", "loc", "binding"]
          or c.get("micro_eval", 4) != 4 or not c.get("routes")):
        raise ValueError("Z5 evaluation needs frozen four-question inputs and existing caches")


@lru_cache(maxsize=3)
def permutation(axis):
    """Source of a RoPE vector in window order, reflecting the *patch* coordinate."""
    if axis not in ("identity", "h", "v"):
        raise ValueError("invalid Z5 axis")
    coords = [(2*(i//16)+dy, 2*(i%16)+dx)
              for i in window_order(448) for dy in (0, 1) for dx in (0, 1)]
    pos = {point: i for i, point in enumerate(coords)}
    return tuple(pos[31-y if axis == "v" else y, 31-x if axis == "h" else x] for y, x in coords)


@lru_cache(maxsize=3)
def _perm_hash(axis):
    return tensor_hash(torch.tensor(permutation(axis), dtype=torch.long))


def cache_key(vid, source_sha, plan, taps=(16,)):
    if plan not in PLANS or tuple(taps) != (16,):
        raise ValueError("invalid Z5 cache specification")
    key = LOW.key(vid, source_sha, taps)
    if plan != "identity":
        axis, blocks = PLANS[plan]
        key.update(vision_position=VERSION, plan=plan, axis=axis, blocks=list(blocks),
                   grid_thw=[1, 32, 32], fullatt_block_indexes=list(GLOBAL), window_size=112,
                   perm_sha256=_perm_hash(axis), modeling_sha256=MODELING)
    return key


def _direct(vi, axis, device):
    """Independent reconstruction: reflect ids before spatial merge and window reordering."""
    freq = vi.rotary_pos_emb(32)
    y, x = torch.meshgrid(torch.arange(32, device=device), torch.arange(32, device=device), indexing="ij")
    ids = torch.stack([31-y if axis == "v" else y, 31-x if axis == "h" else x], -1)
    groups = ids.view(16, 2, 16, 2, 2).permute(0, 2, 1, 3, 4).reshape(256, 4, 2)
    table = freq[groups[window_order(448)]].reshape(1024, 40)
    angles = torch.cat([table, table], dim=-1)
    return angles.cos(), angles.sin()


class _Patch:
    """One frozen image forward. Do not replace any class, method, attention or hidden states."""
    def __init__(self, host, plan):
        if plan not in PLANS or plan == "identity":
            raise ValueError("ordinary controls use the native cache")
        self.vi = vi = host.vi
        if (vi.training or len(vi.blocks) != 32 or host.grid.tolist() != [[1, 32, 32]]
                or (vi.patch_size, vi.window_size, vi.spatial_merge_size, vi.spatial_merge_unit) != (14, 112, 2, 4)
                or tuple(vi.fullatt_block_indexes) != GLOBAL):
            raise ValueError("unexpected vision tower geometry or training mode")
        index, _ = vi.get_window_index(host.grid)
        if index.tolist() != window_order(448) or host.inverse.tolist() != index.argsort().tolist():
            raise ValueError("unexpected vision window order")
        self.axis, self.blocks = PLANS[plan]
        self.zero = plan == "zero"
        self.perm = torch.tensor(permutation(self.axis), dtype=torch.long, device=host.device)
        self.seq = {}
        self.calls = []
        self.px = self.native = self.altered = None

    def _tower(self, module, args):
        px, grid = args
        if (self.px is not None or tuple(px.shape) != (1024, 1176)
                or px.dtype != torch.bfloat16 or grid.tolist() != [[1, 32, 32]]):
            raise ValueError("unexpected native vision payload")
        self.px = px

    def _before(self, i):
        def hook(module, args, kwargs):
            if (i != len(self.calls) or len(args) != 1 or args[0].shape != (1024, 1280)
                    or set(kwargs) != {"cu_seqlens", "position_embeddings"}):
                raise ValueError("unexpected block order or input format")
            self.calls.append(i)
            group = "global" if i in GLOBAL else "window"
            seq = kwargs["cu_seqlens"]
            if self.seq.setdefault(group, seq) is not seq:
                raise ValueError("vision attention boundaries changed")
            pair = kwargs["position_embeddings"]
            if self.native is None:
                if len(pair) != 2 or any(v.shape != (1024, 80) for v in pair):
                    raise ValueError("unexpected rotary positions")
                self.native = pair
                self.altered = tuple(v.index_select(0, self.perm) for v in pair)
            if self.native is not pair:
                raise ValueError("blocks must receive the same unmodified RoPE pair")
            if self.zero or i in self.blocks:
                # No in-place change. The outer forward retains its original pair for every block.
                return args, dict(kwargs, position_embeddings=self.altered)
        return hook

    @torch.no_grad()
    def run(self, host, rgb):
        if host.vi is not self.vi or self.calls:
            raise ValueError("vision hooks are scoped to one forward on one instance")
        with ExitStack() as stack:
            stack.callback(self.vi.register_forward_pre_hook(self._tower).remove)
            for i, block in enumerate(self.vi.blocks):
                handle = block.register_forward_pre_hook(self._before(i), with_kwargs=True)
                stack.callback(handle.remove)
            data = host.visual(rgb)
        if (tuple(self.calls) != ALL or self.px is None or self.seq["global"].tolist() != [0, 1024]
                or self.seq["window"].tolist() != list(range(0, 1025, 64))):
            raise ValueError("incomplete vision call or modified attention boundaries")
        for axis, observed in (("identity", self.native), (self.axis, self.altered)):
            direct = _direct(self.vi, axis, self.perm.device)
            if any(v.dtype != w.dtype or not torch.equal(v, w) for v, w in zip(observed, direct, strict=True)):
                raise ValueError("rotary positions differ from pre-merge coordinate reconstruction")
        return data, dict(pixels_sha256=tensor_hash(self.px), rgb_sha256=sha256(rgb.tobytes()).hexdigest(),
                          native_rope=[tensor_hash(v) for v in self.native],
                          applied_rope=[tensor_hash(v) for v in self.altered],
                          rope_dtype=str(self.native[0].dtype), seen=self.calls, changed=list(self.blocks),
                          cu_seqlens={name: seq.tolist() for name, seq in self.seq.items()},
                          perm_sha256=_perm_hash(self.axis), direct_match=True)


def _hashes(data):
    return {name: tensor_hash(data[name]) for name in ("z", "h16")}


def _cpu(data):
    return _checked_data({k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in data.items()})


def _device(data, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}


def _validate_item(item, key, ident):
    if item["key"] != key or item["id"] != ident or _ident(key) != ident or key["plan"] in ("identity", "zero"):
        raise ValueError("wrong vision position cache")
    trace = item["trace"]
    if (trace["perm_sha256"] != key["perm_sha256"] or trace["changed"] != key["blocks"]
            or trace["seen"] != list(ALL) or trace["direct_match"] is not True
            or trace["cu_seqlens"] != {"global": [0, 1024], "window": list(range(0, 1025, 64))}
            or trace["native_rope"] == trace["applied_rope"]
            or trace["features"] != _hashes(_checked_data(item["data"]))):
        raise ValueError("inconsistent vision position receipt")
    for name in ("native_rope", "applied_rope"):
        if len(trace[name]) != 2:
            raise ValueError("missing rotary pair")
    for h in (trace["rgb_sha256"], trace["pixels_sha256"], *trace["native_rope"], *trace["applied_rope"]):
        if len(bytes.fromhex(h)) != 32:
            raise ValueError("invalid vision digest")
    return item


def _read(path, key, ident):
    if "vision_position" not in key:
        return _read_native(path, key, ident)
    return _validate_item(torch.load(path, map_location="cpu", weights_only=True), key, ident)


def _publish(path, item):
    """Only the transformed namespace accepts new entries. Never replace an existing cache."""
    if path.parent.name != VERSION or path.name != item["id"]+".pt":
        raise ValueError("invalid Z5 cache destination")
    _validate_item(item, item["key"], item["id"])
    disk(4 << 30)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("."+uuid.uuid4().hex+".tmp")
    try:
        torch.save(item, tmp)
        try:
            os.link(tmp, path)
        except FileExistsError:
            other = _read(path, item["key"], item["id"])
            if other["trace"] != item["trace"]:
                raise ValueError("Z5 concurrent encodes disagree")
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


class VisionPositionHost:
    """No evaluation hooks. .images returns Routes with .native providing the original pair."""

    def __init__(self, host, plan, *, prepare=False):
        from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl
        if (plan not in PLANS or host.side != 448 or host.n != 256 or tuple(host.taps) != (16,)
                or type(prepare) is not bool or (prepare and plan == "identity")
                or (not prepare and plan == "zero")):
            raise ValueError("wrong Z5 host, policy or phase")
        if digest(modeling_qwen2_5_vl.__file__) != MODELING:
            raise ValueError("unexpected Qwen2.5-VL implementation")
        self.host, self.plan, self.prepare = host, plan, prepare
        self.position_trace = []
        self.position_calls = 0

    def __getattr__(self, key):
        return getattr(self.host, key)

    @staticmethod
    def _sources(row):
        if row["role"] != "design" or row["support_role"] != "bank":
            raise ValueError("Z5 requires development views and bank support")
        q = row["image"], row["view_id"], row["image_sha256"]
        ref = row["supports"][0], row["support_view_ids"][0], row["support_sha256s"][0]
        for uri, _, sha in (q, ref):
            if len(sha) != 64 or not uri.endswith("#"+sha):
                raise ValueError("source digest mismatch")
        return q, ref

    def trace(self, row):
        q, ref = self._sources(row)
        def info(source, plan):
            _, vid, sha = source
            key = cache_key(vid, sha, plan)
            return dict(view_id=vid, sha256=sha, key=_ident(key), native_key=LOW.ident(vid, sha, (16,)),
                        plan=plan, resize=LOW.chain, stored=plan != "zero")
        axis, blocks = PLANS[self.plan]
        return dict(plan=self.plan, version=VERSION, side=448, axis=axis, blocks=list(blocks),
                    perm_sha256=_perm_hash(axis), modeling_sha256=MODELING,
                    query=info(q, self.plan), native=info(q, "identity"), reference=info(ref, "identity"),
                    language_grid=[16, 16], grid_thw=[1, 32, 32], fullatt_block_indexes=list(GLOBAL))

    def _native(self, source):
        _, vid, sha = source
        key = cache_key(vid, sha, "identity")
        ident = _ident(key)
        data = _read(self.host.cache_dir/(ident+".pt"), key, ident)["data"]
        self.host.hits += 1
        return data

    @torch.no_grad()
    def _query(self, source, native):
        uri, vid, sha = source
        if self.plan == "identity":
            return native, "native", None
        key = cache_key(vid, sha, self.plan)
        ident = _ident(key)
        path = self.host.cache_dir/VERSION/(ident+".pt")
        if self.plan != "zero" and path.is_file():
            item = _read(path, key, ident)
            self.host.hits += 1
            return item["data"], "hit", item["trace"]
        if not self.prepare:
            raise FileNotFoundError(path)
        if (self.host.cache_dir.resolve() == (ROOT/"cache/vision-448").resolve()
                and torch.device(self.host.device).type != "cuda"):
            raise ValueError("only a native GPU prepare worker may populate Z5")
        rgb = self.host.rgb(uri)
        self.position_calls += 1
        got, trace = _Patch(self.host, self.plan).run(self.host, rgb)
        cpu = _cpu(got)
        trace["features"] = _hashes(cpu)
        if self.plan == "zero":
            if trace["features"] != _hashes(native) or trace["native_rope"] != trace["applied_rope"]:
                raise ValueError("empty position intervention differs from native")
            return cpu, "zero_exact", trace
        new = _publish(path, dict(key=key, id=ident, data=cpu, trace=trace))
        self.host.writes += int(new)
        return cpu, "write" if new else "race_match", trace

    @torch.no_grad()
    def images(self, row, slots=(0,), *, cache=True, must_hit=None):
        if (tuple(slots) != (0,) or cache is not True
                or (must_hit is not None and must_hit is not (not self.prepare))):
            raise ValueError("Z5 needs support 0 and read-only evaluation")
        q, ref = self._sources(row)
        native, reference = self._native(q), self._native(ref)
        output, status, info = self._query(q, native)
        base = Routes(_device(native, self.host.device), [_device(reference, self.host.device)])
        data = base.q if output is native else _device(output, self.host.device)
        pair = Routes(data, base.refs)
        pair.native = base
        pair.vision_position = self.plan
        self.position_trace.append(dict(view_id=q[1], plan=self.plan, status=status,
                                        native=_hashes(native), reference=_hashes(reference),
                                        query=_hashes(output), tower=info))
        return pair

    def features(self, *args, **kwargs):
        raise ValueError("Z5 uses role-specific inputs via images(row)")
