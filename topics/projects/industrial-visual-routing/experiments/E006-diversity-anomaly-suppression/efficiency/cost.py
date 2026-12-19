"""Post-timing only. Count actual first-forward shapes; never feed this PID to latency analysis."""
from collections import Counter
from contextlib import contextmanager, nullcontext
import gzip
import math
import os
import re
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.profiler import profile, ProfilerActivity
from common_eff import *
from common6 import check_image
from gatecheck import exact, read_oracle
from online import forward, public_input
import measure


class Shapes(TorchDispatchMode):
    """Record contracted matrix dimensions, convolution and underlying fused SDPA dispatch."""
    def __init__(self):
        super().__init__()
        self.scope = "other"
        self.costs = Counter()
        self.calls = Counter()
        self.ignored = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name
        out = func(*args, **(kwargs or {}))
        phase = self.scope
        if name == "aten::linear":
            a,w = args[:2]
            assert a.shape[-1] == w.shape[1] and out.shape[-1] == w.shape[0]
            self.calls[f"{phase} {name} {list(a.shape)} {list(w.shape)} {a.dtype}"] += 1
            self.costs[phase] += 2*out.numel()*w.shape[1]
        elif name in ("aten::mm", "aten::addmm") or (name=="aten::matmul" and args[0].ndim==args[1].ndim==2):
            a,b = args[:2] if name != "aten::addmm" else args[1:3]
            key = f"{phase} {name} {list(a.shape)} {list(b.shape)} {a.dtype}"
            self.calls[key] += 1
            self.costs[phase] += 2*a.shape[0]*a.shape[1]*b.shape[1]
        elif name in ("aten::conv3d","aten::convolution"):
            a,w = args[:2]
            self.calls[f"{phase} conv {list(a.shape)} {list(w.shape)} {a.dtype}"] += 1
            self.costs[phase] += 2*out.numel()*math.prod(w.shape[1:])
        elif "scaled_dot_product" in name:
            q,k,v = args[:3]
            assert q.shape == k.shape == v.shape and q.dtype == torch.bfloat16
            self.calls[f"{phase} {name} {list(q.shape)} {q.dtype}"] += 1
            self.costs[phase+"_attn"] += 4*q.numel()*k.shape[-2]
        else:
            self.ignored[name] += 1
        return out


class Scope(measure.Clock):
    def __init__(self, inspector):
        super().__init__(False)
        self.inspect = inspector

    @contextmanager
    def segment(self, key):
        prior = self.inspect.scope
        self.inspect.scope = key
        try:
            yield
        finally:
            self.inspect.scope = prior


def estimate(L, n, extra):
    """Independent closed form. SDPA uses full padded Q x K, irrespective of mask sparsity."""
    vision = 2*(2304*1176*1280 + 32*2304*(4*1280**2 + 3*1280*3420)
                + 576*(5120**2 + 5120*3584))
    lm = 2*28*L*(2*3584**2 + 2*3584*512 + 3*3584*18944)
    out = dict(prepare=vision, prepare_attn=4*32*2304**2*1280,
               prefill=lm, prefill_attn=4*28*L**2*3584, projection=2*L*3584*152064)
    if n:
        out.update(features=2*576**2*3584, merger_search=2*576**2*n*3584,
                   patch_search=2*3*2304**2*n*1280)
        if extra:
            out["residual"] = 2*576**2*3584
    return out


def trace_events(trace, folder, key):
    trace_path = folder/(key+".trace.json.gz")
    trace.export_chrome_trace(str(trace_path))
    with gzip.open(trace_path, "rb") as f:
        events = json.load(f)["traceEvents"]
    operators = Counter(i["name"] for i in events if "scaled_dot_product" in i.get("name",""))
    devices = Counter(i["name"] for i in events if i.get("cat")=="kernel" and
                      re.search("attention|fmha|flash|cutlassf",i.get("name",""),re.I))
    return dict(path=ref(trace_path), operators=dict(operators), kernels=dict(devices))


@torch.inference_mode()
def count(router, request, folder, samples, watch):
    assert request["stage"] == "flops"
    gold = read_oracle()
    items = load(TIMER)["real"]["defect"]["timed"]
    start = time()
    traces = {}
    dest = folder/"first_forward.jsonl.gz"
    with gzip.open(dest, "xb", compresslevel=1) as out:
        for j,item in enumerate(items):
            sid = item["id"]
            s = samples[sid]
            product = s["source"]+"/"+s["category"]
            with check_image(s) as im:
                for a in ARM:
                    capture = j == 0 and a in ("D", PRIMARY)
                    probe = (profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA], record_shapes=False,
                                     with_stack=False, profile_memory=False) if capture else nullcontext())
                    audit = Shapes()
                    clock = Scope(audit)
                    before = watch.read()
                    with probe as trace, audit:
                        clock.mark("start")
                        r = forward(router,public_input(s),im,a,1,clock,False)
                    after = watch.read()
                    if capture:
                        traces[a] = trace_events(trace,folder,a)
                    exact(r, gold[sid], a, 1, router.host.cuts[product,a], router.engine.end, False)
                    L = r["prompt_kv"]["shape"][2]
                    n = router.host.banks[product]["merger"].shape[0]//576 if a != "D" else 0
                    has_residual = (a != "D" and r["route"]["action"] != "A5_side_3")
                    expect = estimate(L,n,has_residual)
                    row = dict(id=sid, source=s["source"], product=product, method=a, rows=L, nref=n,
                        action=r["route"]["action"], steps=r["route"]["steps"], branch=r["route"]["branch"],
                        before=before, after=after, first_id=r["first_id"], cost=dict(audit.costs),
                        calls=dict(audit.calls), excluded_ops=dict(audit.ignored), predicted=expect)
                    out.write(encode(row)+b"\n")
                    require(audit.costs == expect, f"{sid} {a} {audit.costs} vs {expect} {audit.calls}")
                    if j == 0:
                        print(a, audit.costs, flush=True)
            if j%5 == 0 or j==99:
                print("cost", j+1, len(items), time(), flush=True)
                out.flush()
    return dict(start=start, end=time(), n=len(items)*len(ARM), raw=ref(dest), traces=traces,
                profiler=True, latency_eligible=False)
