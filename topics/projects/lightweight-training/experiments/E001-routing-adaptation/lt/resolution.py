"""Side-effect-free Real-IAD resize plans, cache identifiers and native-grid audits."""
from dataclasses import dataclass
from hashlib import sha256
import json

from PIL import Image
import torch


@dataclass(frozen=True)
class Resize:
    side: int
    via: int | None = None

    def __post_init__(self):
        if type(self.side) is not int or not 112 <= self.side <= 1120 or self.side % 28:
            raise ValueError("side must be supported by the frozen host")
        if self.via is not None and (type(self.via) is not int or not 0 < self.via < self.side):
            raise ValueError("intermediate resize must be smaller than the target")

    @property
    def cells(self):
        return self.side // 28

    @property
    def grid_thw(self):
        return (1, self.side // 14, self.side // 14)

    def rgb(self, original):
        if original.size != (1024, 1024):
            raise ValueError("start each branch from the original 1024 square")
        im = original.convert("RGB")
        for size in self.chain:
            im = im.resize((size, size), Image.Resampling.BICUBIC)
        return im

    @property
    def chain(self):
        return [self.side] if self.via is None else [self.via, self.side]

    def key(self, vid, source_sha, taps):
        """Preserve the native key exactly. Never alias a resampled image with the native one."""
        from .host import freeze_key
        value = freeze_key(self.side, vid, source_sha, taps)
        if self.via is not None:
            value.update(image_processor="RGB+PIL-bicubic-square-chain-v1", resize_chain=self.chain)
        return value

    def ident(self, vid, source_sha, taps):
        raw = json.dumps(self.key(vid, source_sha, taps), sort_keys=True).encode()
        return sha256(raw).hexdigest()


LOW, HIGH, UP = Resize(448), Resize(672), Resize(672, via=448)
# First letter is query, second is reference. L/H indicate 448-bottleneck/direct 672.
PLANS = {"base": (LOW, LOW), "LL": (UP, UP), "HL": (HIGH, UP),
         "LH": (UP, HIGH), "HH": (HIGH, HIGH)}


def window_order(side):
    """Independently reconstruct Qwen2.5-VL's 112 px windows in merged-cell units."""
    n = Resize(side).cells
    return [i*n+j for y in range(0, n, 4) for x in range(0, n, 4)
            for i in range(y, min(y+4, n)) for j in range(x, min(x+4, n))]


def pool_groups(side, k):
    """Match the 4x4/8x8 pool grids used in E001, including remainder cells."""
    from math import isqrt
    n = Resize(side).cells
    h, w = (2, 4) if k == 8 else (isqrt(k), isqrt(k))
    if not 0 < k <= n*n or h*w != k or max(h, w) > n:
        raise ValueError("unsupported pool budget")
    return [[i*n+j for i in range(a*n//h, (a+1)*n//h) for j in range(b*n//w, (b+1)*n//w)]
            for a in range(h) for b in range(w)]


def packed_positions(bare, sides, indices):
    """Rebuild M-RoPE independently using the full original square before each selection."""
    offsets = [i for i, token in enumerate(bare) if token == 151655]
    if not offsets or len(offsets) != len(sides) or len(offsets) != len(indices):
        raise ValueError("image placeholder count")
    positions = []
    cursor = advance = 0
    for end, side, idx in zip(offsets, sides, indices, strict=True):
        n = Resize(side).cells
        idx = list(idx)
        if (not idx or idx != sorted(set(idx)) or any(type(i) is not int or not 0 <= i < n*n for i in idx)
                or end == 0 or end+1 >= len(bare) or bare[end-1] != 151652 or bare[end+1] != 151653):
            raise ValueError("invalid image span or selected positions")
        positions.extend((i+advance,)*3 for i in range(cursor, end))
        start = end + advance
        positions.extend((start, start+i//n, start+i%n) for i in idx)
        advance += n-1
        cursor = end+1
    positions.extend((i+advance,)*3 for i in range(cursor, len(bare)))
    return torch.tensor(positions, dtype=torch.long).T.contiguous()


class ResolutionHost:
    """Evaluation-only proxy. Delegate unchanged packing, model and logits to a same-side Host.

    Every images() call re-encodes both original files. Never create or reuse a vision cache.
    """

    def __init__(self, host, name):
        if name not in PLANS:
            raise ValueError("unknown resolution plan")
        query, reference = PLANS[name]
        if host.side != query.side or reference.side != query.side or host.n != query.cells**2:
            raise ValueError("host and both processed image grids must match")
        self.host, self.name = host, name
        self.query, self.reference = query, reference

    def __getattr__(self, key):
        return getattr(self.host, key)

    def trace(self, row):
        def info(spec, vid, sha):
            return dict(view_id=vid, sha256=sha, resize=spec.chain,
                        key=spec.ident(vid, sha, self.host.taps))
        return dict(plan=self.name, side=self.host.side, cache=False,
                    query=info(self.query, row["view_id"], row["image_sha256"]),
                    reference=info(self.reference, row["support_view_ids"][0], row["support_sha256s"][0]))

    def rgb_pair(self, row):
        """Return images in prompt order, reference first, from verified original RGB."""
        from .data import load_image
        result = []
        for uri, sha, resize in ((row["supports"][0], row["support_sha256s"][0], self.reference),
                                 (row["image"], row["image_sha256"], self.query)):
            if not uri.endswith("#"+sha):
                raise ValueError("URI and manifest disagree")
            result.append(resize.rgb(load_image(uri)))
        return result

    def images(self, row, slots=(0,), *, must_hit=False, cache=False):
        from .routes import Routes
        if tuple(slots) != (0,) or cache or must_hit:
            raise ValueError("resolution evaluation requires uncached first reference only")
        ref, query = self.rgb_pair(row)
        return Routes(self.host.visual(query), [self.host.visual(ref)])

    def rgb(self, uri):
        raise ValueError("resolution depends on image role, use rgb_pair(row) for native replay")

    def features(self, *args, **kwargs):
        raise ValueError("standalone cache access is not supported")
