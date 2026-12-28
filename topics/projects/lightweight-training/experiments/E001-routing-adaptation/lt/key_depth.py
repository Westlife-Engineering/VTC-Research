"""K4. Keep the 64-token image and its suffix access fixed within each gain.

Only the attention mask handed to SDPA is switched. Temporary hooks bind each
successful invocation to its actual decoder layer, even in repeated schedules.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import inspect

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from .host import tensor_hash
from .key_access import restriction
from .key_share import SOURCE, modeling_hash
from .mass import mask
from .score_io import check
from .worker import dump

VERSION = "depth-v1"
ARMS = ("core1", "open1", "core4", "open4", "early4", "late4")
LAYERS = 28


def validate(c):
    base = c["key_depth"]
    smoke = c["stop"] == 8
    names = c["routes"]
    check(base in ("wide", "div") and c["action"] == "eval"
          and c["panels"] == (["dev1"] if smoke else ["dev1", "dev2"])
          and c["stop"] in (8, None) and c["start"] == 0 and c["stride"] == 1
          and c["side"] == 448 and c["slots"] == [0] and c["ref_k"] == [16]
          and c["taps"] == [16] and c["k"] == 64 and c["arch"] == "m512"
          and c["adapter"] in ("k4_wide", "k4_full") and c["require_cache"] and c["init"]
          and c["fields"] == ["vis", "type", "loc", "binding"] and c["micro_eval"] == 4
          and c["deterministic"] and c["depth_version"] == VERSION
          and names and len(names) == len(set(names))
          and set(names) <= {base+"__"+a for a in ARMS}, "K4 scope")
    check(not any(c.get(k) for k in ("feature", "control", "pool", "mass_base", "spatial",
        "route_k", "resolution", "pixel_mirror", "prefix_distance", "bridge", "math_lm",
        "tile_views", "scan_order", "distractors", "exchange_labels", "reference_factor", "key_access",
        "selector", "vision_position", "coordinate_edit", "map_factor", "tile_factor", "rank_transport",
        "swap", "auxiliary", "pair_mode", "w2", "key_share")), "K4 secondary intervention")


def schedule(arm):
    check(arm in ARMS, "unknown K4 arm")
    return tuple("open" if arm.startswith("open") or (arm == "early4" and i < 14)
                 or (arm == "late4" and i >= 14) else "core" for i in range(LAYERS))


def masks(packed, idx, core, gain):
    check(gain in (1, 4), "invalid suffix gain")
    spec, _ = restriction(idx, core, "dense")
    tail, _ = restriction(idx, core, "tail" if gain == 1 else "compensate")
    both, _ = restriction(idx, core, "both")
    dense, opened, restricted = (mask(packed, s) for s in (spec, tail, both))
    # Keep K1's causal triangle, including self and future keys. The suffix
    # starts at the first token *after* the inspection image (vision_end).
    end = packed[0][3][-1][1]
    check(all(p[3] == packed[0][3] for p in packed), "varying image spans")
    restricted[:, :, end:] = opened[:, :, end:]
    return spec, dict(dense=dense, core=restricted, open=opened)


class DepthMode(TorchFunctionMode):
    def __init__(self, arm, bank, *, heads=28, width=128):
        super().__init__()
        self.policy = schedule(arm)
        self.bank = bank
        b, one, n, m = bank["dense"].shape
        check(one == 1 and n == m and all(x.shape == (b, 1, n, n)
              and x.device == bank["dense"].device and x.dtype == torch.bfloat16
              and x.is_contiguous() for x in bank.values()), "K4 mask bank")
        self.shape = (b, heads, n, width)
        self.current = None
        self.applied, self.layers, self.dense_ok = [], [], []

    def _enter(self, module, args):
        i = module.layer_idx
        check(self.current is None and i == len(self.layers) < LAYERS, "K4 layer order")
        self.current = i

    def _leave(self, module, args, result):
        check(module.layer_idx == self.current and len(self.applied) == self.current + 1,
              "K4 missing or extra SDPA")
        self.layers.append(self.current)
        self.current = None

    @contextmanager
    def track(self, modules):
        check(len(modules) == LAYERS and all(m.layer_idx == i and not m.training
              for i, m in enumerate(modules)), "K4 decoder stack")
        with ExitStack() as stack:
            for m in modules:
                stack.callback(m.register_forward_pre_hook(self._enter).remove)
                stack.callback(m.register_forward_hook(self._leave).remove)
            with self:
                yield
        check(self.layers == list(range(LAYERS)) and tuple(self.applied) == self.policy
              and bool(torch.stack(self.dense_ok).all()), "K4 incomplete trace or incoming mask changed")

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.scaled_dot_product_attention:
            return func(*args, **kwargs)
        dense = self.bank["dense"]
        check(self.current == len(self.applied) and len(args) == 3
              and set(kwargs) == {"attn_mask", "dropout_p", "is_causal"}
              and not kwargs["is_causal"] and kwargs["dropout_p"] == 0
              and not torch.is_grad_enabled() and all(x.shape == self.shape
              and x.dtype == dense.dtype and x.device == dense.device for x in args), "unexpected K4 SDPA")
        given = kwargs["attn_mask"]
        check(given is not None and given.shape == dense.shape and given.dtype == dense.dtype
              and given.device == dense.device, "K4 incoming mask")
        self.dense_ok.append((given == dense).all())
        used = self.policy[self.current]
        result = func(*args, **dict(kwargs, attn_mask=self.bank[used]))
        self.applied.append(used)
        return result


class Row:
    def __init__(self, c, host, routes, row):
        validate(c)
        self.modules = [layer.self_attn for layer in host.lm.layers]
        cls = type(self.modules[0])
        check(len(self.modules) == LAYERS and all(type(m) is cls for m in self.modules)
              and cls.__name__ == "Qwen2_5_VLSdpaAttention" and modeling_hash(inspect.getfile(cls)) == SOURCE,
              "K4 model source drift")
        self.c, self.host, self.name = c, host, c["key_depth"]
        self.core = routes.route(self.name, 16)
        self.view = row["view_id"]
        self.questions = [row["questions"][f]["question_id"] for f in c["fields"]]
        self.signature = None
        self.records = []

    def run(self, name, slots, packed):
        check(len(self.records) < len(self.c["routes"]) and name == self.c["routes"][len(self.records)]
              and len(packed) == 4 and len(slots) == 2 and len(slots[0]["idx"]) == 16,
              "K4 arm order or batch")
        arm = name.split("__")[1]
        gain = int(arm[-1])
        core, query = self.core["idx"], slots[-1]
        idx = query["idx"]
        spans = packed[0][3]
        start, end = spans[-1]
        check(len(spans) == 2 and spans[0][1]-spans[0][0] == 16 and end-start == 64
              and all(p[3] == spans and p[0].dtype == torch.bfloat16 for p in packed)
              and query["meta"]["name"] == self.name, "K4 positions")
        spec, bank = masks(packed, idx, core, gain)
        check(torch.equal(query["z"][torch.searchsorted(idx, core)], self.core["z"]),
              "K4 subset embeddings")
        if self.signature is None:
            self.signature = packed
        else:
            check(all(torch.equal(x, p[0]) and torch.equal(pos, p[1]) and bounds == p[3]
                      for (x, pos, _, bounds), p in zip(self.signature, packed, strict=True)),
                  "K4 prompt drift")
        mode = DepthMode(arm, bank)
        with mode.track(self.modules):
            result = self.host.logits(packed, mass=spec)
        indices = core.tolist()
        query["meta"]["key_depth"] = dict(arm=arm, core=indices, active=indices, gain=gain, inner_gain=1,
            open_layers=[i for i, choice in enumerate(mode.applied) if choice == "open"])
        self.records.append(dict(arm=arm, lengths=[len(p[0]) for p in packed], start=start, end=end,
            logits=tensor_hash(result), masks={k:tensor_hash(v) for k,v in bank.items()},
            layers=mode.layers, applied=mode.applied))
        return result

    def save(self, out):
        check([r["arm"] for r in self.records] == [n.split("__")[1] for n in self.c["routes"]],
              "incomplete K4 interventions")
        with (out/"depth.jsonl").open("a") as f:
            dump(f, dict(view_id=self.view, questions=self.questions, records=self.records))
