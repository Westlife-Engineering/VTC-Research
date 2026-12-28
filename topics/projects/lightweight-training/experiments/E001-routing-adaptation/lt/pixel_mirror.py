"""X2. Mirror the actual resized RGB before the frozen processor, without changing prompts."""
from __future__ import annotations

from hashlib import sha256
import json
import os
import uuid

from PIL import Image
import torch

from .resolution import LOW
from .routes import Routes


VERSION = "pixel-mirror-v1"
# (query, reference). Axis is the direction of displacement, not the reflection line.
PLANS = {
    "identity": ("identity","identity"),
    "query_h": ("h","identity"), "ref_h": ("identity","h"), "both_h": ("h","h"),
    "query_v": ("v","identity"), "ref_v": ("identity","v"), "both_v": ("v","v"),
}
AXES = {"identity":None, "h":Image.Transpose.FLIP_LEFT_RIGHT, "v":Image.Transpose.FLIP_TOP_BOTTOM}
QUADS = ("upper-left","upper-right","lower-left","lower-right")
NONE = "no-visible-defect"


def mirror_rgb(image, axis):
    if image.mode!="RGB" or image.size!=(448,448) or axis not in AXES:
        raise ValueError("expected 448 RGB after native resize and axis identity, h or v")
    return image if axis=="identity" else image.transpose(AXES[axis])


def mirror_flat(pixels, axis):
    """Independent CPU audit of Qwen's pre-window [merged y,x, child y,x, C,T, patch y,x]."""
    if pixels.shape!=(1024,1176) or axis not in AXES:
        raise ValueError("expected one flattened Qwen 448 image")
    if axis=="identity":
        return pixels
    x = pixels.reshape(16,16,2,2,3,2,14,14)
    dims = (1,3,7) if axis=="h" else (0,2,6)
    return x.flip(dims).reshape_as(pixels)


def cache_key(vid, source_sha, axis, taps=(16,)):
    if axis not in AXES:
        raise ValueError("unsupported pixel transform")
    key = LOW.key(vid, source_sha, taps)
    if axis!="identity":
        key.update(pixel_transform=VERSION, mirror_axis=axis, mirror_stage="after-448-rgb-before-processor")
    return key


def _ident(key):
    return sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()


def _checked_data(data):
    if set(data)!={"hw","z","h16"} or data["hw"]!=(16,16):
        raise ValueError("wrong feature grid or taps")
    for k,shape in (("z",(256,3584)),("h16",(256,4,1280))):
        t = data[k]
        if not isinstance(t,torch.Tensor) or t.shape!=shape or t.dtype!=torch.bfloat16 or not torch.isfinite(t).all():
            raise ValueError(f"invalid cached {k}")
    return data


def _read(path, key, ident):
    item = torch.load(path,map_location="cpu",weights_only=True)
    if item["key"]!=key or item["id"]!=ident:
        raise ValueError("vision cache key mismatch")
    _checked_data(item["data"])
    if "pixel_transform" in key:
        for name in ("native_rgb_sha256","rgb_sha256"):
            if len(bytes.fromhex(item.get(name,"")))!=32:
                raise ValueError("missing mirror provenance")
    return item


def _publish(path, item):
    """Never replace an existing entry, even if multiple workers encode a shared support."""
    from .locks import disk
    disk(4 << 30)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix("."+uuid.uuid4().hex+".tmp")
    try:
        torch.save(item,tmp)
        try:
            os.link(tmp,path)
        except FileExistsError:
            other = _read(path,item["key"],item["id"])
            if (any(item[k]!=other[k] for k in ("native_rgb_sha256","rgb_sha256")) or
                    any(not torch.equal(item["data"][k],other["data"][k]) for k in ("z","h16"))):
                raise ValueError("concurrent pixel cache entries disagree")
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


class PixelMirrorHost:
    """Evaluation/prepare wrapper. The original namespace is strictly read-only."""
    def __init__(self, host, name):
        if name not in PLANS or host.side!=448 or host.n!=256 or tuple(host.taps)!=(16,):
            raise ValueError("X2 requires a 448 host with taps=[16] and an explicit plan")
        self.host,self.name = host,name
        self.query,self.reference = PLANS[name]

    def __getattr__(self, key):
        return getattr(self.host,key)

    def _images(self, row):
        # In prompt order. Do not use any question, labels or grouping attributes.
        ref = (row["supports"][0],row["support_view_ids"][0],row["support_sha256s"][0],self.reference)
        query = (row["image"],row["view_id"],row["image_sha256"],self.query)
        for uri,vid,sha,axis in (ref,query):
            if not uri.endswith("#"+sha):
                raise ValueError("URI and source digest disagree")
        return ref,query

    def trace(self, row):
        def info(uri,vid,sha,axis):
            key = cache_key(vid,sha,axis,self.host.taps)
            return dict(view_id=vid,sha256=sha,axis=axis,key=_ident(key),
                        native_key=LOW.ident(vid,sha,self.host.taps),resize=LOW.chain)
        ref,query = self._images(row)
        return dict(plan=self.name,side=448,version=VERSION,reference=info(*ref),query=info(*query))

    def rgb_pair(self, row):
        return [mirror_rgb(self.host.rgb(uri),axis) for uri,_,_,axis in self._images(row)]

    @torch.no_grad()
    def _features(self, uri, vid, sha, axis, cache, must_hit):
        key = cache_key(vid,sha,axis,self.host.taps)
        ident = _ident(key)
        base = self.host.cache_dir
        path = (base if axis=="identity" else base/VERSION)/(ident+".pt")
        if cache and path.exists():
            data = _read(path,key,ident)["data"]
            self.host.hits += 1
            return {k:t.to(self.host.device) if torch.is_tensor(t) else t for k,t in data.items()}
        if must_hit or (cache and axis=="identity"):
            raise FileNotFoundError(path)
        native = self.host.rgb(uri)
        image = mirror_rgb(native,axis)
        data = self.host.visual(image)
        if cache:
            cpu = {k:t.cpu() if torch.is_tensor(t) else t for k,t in data.items()}
            item = dict(key=key,id=ident,data=_checked_data(cpu),
                        native_rgb_sha256=sha256(native.tobytes()).hexdigest(),
                        rgb_sha256=sha256(image.tobytes()).hexdigest())
            self.host.writes += int(_publish(path,item))
        return data

    def images(self, row, slots=(0,), *, cache=True, must_hit=False):
        if tuple(slots)!=(0,) or (must_hit and not cache):
            raise ValueError("expected first normal support and a consistent cache request")
        ref,query = self._images(row)
        return Routes(self._features(*query,cache,must_hit),[self._features(*ref,cache,must_hit)])

    def rgb(self, uri):
        raise ValueError("image transforms are role-specific, use rgb_pair(row)")

    def features(self, *args, **kwargs):
        raise ValueError("image transforms are role-specific, use images(row)")


def mirror_semantic(value, field, plan):
    """Scoring only. No change to question menus or the original annotation."""
    if plan not in PLANS or field not in ("vis","type","loc","binding"):
        raise ValueError("unknown field or plan")
    axis = PLANS[plan][0]
    if field in ("vis","type") or value==NONE or axis=="identity":
        return value
    code,loc = value.split("@") if field=="binding" else (None,value)
    target = QUADS[QUADS.index(loc) ^ (1 if axis=="h" else 2)]
    return code+"@"+target if code is not None else target


def mirrored_target(question, field, plan):
    """Zero-based scoring index, or None iff a reflected binding truth is absent."""
    menu = [question["option_ids"][a] for a in question["letters"]]
    truth = question["semantic_answer"]
    if menu[question["target"]]!=truth or len(menu)!=len(set(menu)):
        raise ValueError("invalid original answer key")
    value = mirror_semantic(truth,field,plan)
    if field=="binding" and value not in menu:
        return None
    return menu.index(value)
