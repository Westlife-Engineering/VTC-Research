"""J3. Fixed four-site writeback and training-only exchange of two image summaries."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .evidence import Comparison, add_evidence
from .host import WIDTH, tensor_hash
from .routes import Routes, route
from .score_io import check


LAYOUTS = ("peak", "spread", "off", "native")
COMPONENTS = ("repeat", "appearance", "position", "both")
VERSION = "binding-v1"
GAIN = 32.
# extra[:, :8] is exactly Comparison's map. Store one 1280-vector, not K copies.
T = (slice(0, 16), slice(8, 88))
P = (0, slice(88, 92))
Q = (slice(None), slice(92, 96))


class BindingAdapter(Comparison):
    def __init__(self, base, layout):
        check(layout in LAYOUTS, "J3 layout")
        super().__init__(base, "map")
        self.layout = layout
        self.name += "-j3-"+layout
        self.content_down = nn.Linear(1284, 32, bias=False)
        self.content_up = nn.Linear(32, WIDTH, bias=False)
        nn.init.zeros_(self.content_up.weight)
        if layout in ("native", "off"):
            self.content_down.requires_grad_(False)
            self.content_up.requires_grad_(False)
        self.register_buffer("quadrants", torch.eye(4), persistent=False)

    def residual(self, extra):
        """Rows are in receiver order. Evaluate the two small projections only four times."""
        t = extra[T].reshape(1, 1280)
        x = torch.cat((t.expand(4, -1), self.quadrants), 1)
        values = self.content_up(F.gelu(self.content_down(x))) * extra[P][:, None]
        if self.layout == "spread":
            values = values.mean(0, keepdim=True).expand(4, -1)
        return extra[Q] @ values.contiguous()

    def forward(self, z, extra):
        check(z.ndim == 2 and z.shape[1] == WIDTH and len(z) in (16, 64)
              and extra.shape == (len(z), 96) and extra.device == z.device
              and extra.dtype == torch.float32 and not self.postmean, "J3 expects packed FP32 summaries")
        with torch.no_grad():
            base = self.base(z)
        update = self.up(F.gelu(self.down(extra[:, :8].contiguous())))
        if self.layout in ("peak", "spread"):
            update = update + self.residual(extra)
        return (base.float() + update).to(z.dtype)


def _indices(scores, k, layout):
    order = sorted(range(256), key=scores.__getitem__, reverse=True)
    best = [None]*4
    for i in order:
        j = 2*(i//128)+(i%16)//8
        if best[j] is None:
            best[j] = i
    selected = order[:k]
    if layout != "native":
        selected = best + [i for i in order if i not in best][:k-4]
    ids = sorted(selected)
    return ids, best, [ids.index(i) if i in ids else -1 for i in best]


def _receipt(extra):
    # One transfer, then hash the actual FP32 values, including the assignment matrix.
    x = extra.detach().cpu()
    check(torch.isfinite(x).all().item(), "nonfinite J3 summary")
    return dict(t_sha256=tensor_hash(x[T].reshape(-1)), p_sha256=tensor_hash(x[P]),
                p=x[P].tolist(), map_sha256=tensor_hash(x[:, :8]), sites_sha256=tensor_hash(x[Q]))


@torch.no_grad()
def slots(routes, k, layout):
    """Pure 1-shot visual input. Preserve the caller's Routes caches and the original merger z."""
    check(layout in LAYOUTS and type(k) is int and k in (16, 64) and len(routes.refs) == 1
          and routes.hw == (16, 16) and routes.z.shape == (256, WIDTH), "J3 needs one aligned 448 pair")
    q, ref = routes.q, routes.refs[0]
    check(q["h16"].shape == ref["h16"].shape == (256, 4, 1280)
          and q["h16"].device == ref["h16"].device == routes.z.device, "J3 block 16 inputs")
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        # As routes_map._maps('wide'), with the maximizing child retained for appearance.
        u, v = [F.normalize(x["h16"].float().flatten(0, 1), dim=-1) for x in (q, ref)]
        wide, child = (1-(u @ v.T).amax(1)).view(256, 4).max(1)
        scores = wide.tolist()
        check(all(map(math.isfinite, scores)), "nonfinite wide")
        ids, peaks, offsets = _indices(scores, k, layout)
        idx = torch.tensor(ids, device=wide.device)
        query = dict(idx=idx, z=routes.z[idx], sources=[[i] for i in ids],
                     meta=dict(name="wide", k=k, hw=[16, 16]))
        view = Routes(q, [ref])
        view.wide = scores
        add_evidence(view, query, "map")
        # The four dense peaks are defined even for native, where a quadrant can be absent.
        p = F.softmax(GAIN*wide[peaks], dim=0)
        weights = F.softmax(GAIN*wide[idx], dim=0)
        appearance = u[4*idx+child[idx]]
        t = F.normalize((appearance*weights[:, None]).sum(0), dim=0, eps=1e-6)
        extra = wide.new_zeros(k, 96)
        extra[:, :8] = query["extra"]
        extra[T] = t.reshape(16, 80)
        extra[P] = p
        assignment = [[int(i == peak) for peak in peaks] for i in ids]
        extra[Q] = extra.new_tensor(assignment)
        query["extra"] = extra
        query["meta"]["binding"] = dict(version=VERSION, layout=layout, component="original",
            peaks=peaks, peak_slots=offsets, **_receipt(extra))
    return [route("pool", ref, [], 16), query]


def _original(pair):
    check(len(pair) == 2 and len(pair[0]["idx"]) == 16, "J3 expects one reference")
    q = pair[1]
    receipt = q["meta"]["binding"]
    check(receipt["version"] == VERSION and receipt["layout"] in LAYOUTS
          and receipt["component"] == "original", "J3 exchange requires original inputs")
    check(all(receipt[k] == v for k,v in _receipt(q["extra"]).items()), "altered J3 inputs")
    return receipt


@torch.no_grad()
def exchange(recipient_slots, donor_slots, component):
    """Exchange only an appearance and/or four probabilities. Never copy donor sites or map."""
    check(component in COMPONENTS, "unknown J3 exchange")
    a, b = _original(recipient_slots), _original(donor_slots)
    x, y = recipient_slots[1]["extra"], donor_slots[1]["extra"]
    check(a["layout"] == b["layout"] and x.shape == y.shape and x.device == y.device
          and torch.equal(recipient_slots[0]["z"], donor_slots[0]["z"]), "mismatched layout, K or support")
    # host.pack may have annotated the original query. Project the new input afresh.
    result = [{key: val.clone() if torch.is_tensor(val) else deepcopy(val)
               for key, val in item.items() if key != "adapted"} for item in recipient_slots]
    out = result[1]["extra"]
    if component in ("appearance", "both"):
        out[T] = y[T]
    if component in ("position", "both"):
        out[P] = y[P]
    info = result[1]["meta"]["binding"]
    info.update(component=component, original_t_sha256=a["t_sha256"], original_p_sha256=a["p_sha256"],
                original_p=a["p"].copy(), **_receipt(out))
    return result
