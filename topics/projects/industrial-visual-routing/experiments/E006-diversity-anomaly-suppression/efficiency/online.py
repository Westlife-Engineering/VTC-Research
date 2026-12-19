"""RGB -> frozen SDPA engine -> one prefill. No prediction, cohort or query-feature reader."""
from contextlib import nullcontext
from time import perf_counter

import numpy as np
from safetensors import safe_open
import torch

from shared import engine as base, specs
import features6 as feat
import routes
import prefix
import signals as sg
from common_eff import ARM, U, load, hashfile, p, require

TAPS = (8, 16, 24)
M, B = feat.BANK_BLOCK, feat.PATCH_BLOCK
assert (M, B) == (2048, 4608)
DENSE = specs.spec("D")
ARMS = {a: specs.Arm(label=a, mode="E6", k=192) for a in ARM[1:]}
ARMS["D"] = DENSE


class Host:
    """Materialize independent, NUMA-local pinned copies. No page faults or disk IO in trial."""
    def __init__(self, methods, stock, constants):
        self.stats, self.cuts, self.banks = {}, {}, {}
        self.bytes = {}
        need = set(methods)
        assert need <= set(ARM) and need - {"D"}
        fields = ["merger", "layer8", "layer16", "layer24"]
        if need - {"D", sg.P24}:
            fields.append("window3")
        started = perf_counter()
        for product, rec in sorted(stock.items()):
            current = {}
            for a in need:
                self.cuts[product, a] = constants[product]["cuts"][a]
                if a != "D":
                    self.stats[product, a] = sg.coefficients(constants[product]["stats"], a)
            with safe_open(rec["file"], framework="pt", device="cpu") as archive:
                for k in fields:
                    meta = rec["fields"][k]
                    rows = archive.get_tensor(k)
                    # Verify the loaded CPU bytes, not just the metadata.
                    assert list(rows.shape) == meta["shape"] and str(rows.dtype) == meta["dtype"]
                    assert rows.is_contiguous() and rows.nbytes == meta["bytes"]
                    data = torch.empty_like(rows, device="cpu", pin_memory=True)
                    data.copy_(rows)
                    assert data.is_pinned() and feat.tensor_hash(data) == meta["sha"]
                    current[k] = data
                    del rows
            self.banks[product] = current
            self.bytes[product] = {k: v.nbytes for k, v in current.items()}
        self.meta = dict(pinned_bytes=sum(sum(t.values()) for t in self.bytes.values()),
                         scalar_bytes=sum(x.nbytes for t in self.stats.values() for pair in t.values()
                                          for x in pair) + 8*len(self.cuts),
                         by_product=self.bytes, products=len(self.banks), seconds=perf_counter()-started)


class Router:
    def __init__(self, engine, host):
        self.engine = engine
        self.host = host
        self.vi = engine.model.visual
        assert len(self.vi.blocks) == 32
        # A constant permutation of the 24x24 *groups*, verified once by E006.
        self.inv = feat.inverse_window(self.vi, torch.tensor([[1,48,48]])).to(engine.device)
        self.inv_bytes = self.inv.nbytes
        self.inv_hash = feat.tensor_hash(self.inv)
        prefix.native()

    def prepare(self, sample, image, method, trace, meter):
        if method == "D":
            return self.engine.prepare(sample, image, DENSE, trace=trace, meter=meter)
        saved, hooks = {}, []
        with meter.segment("tap_on"):
            for n in TAPS:
                def remember(m, args, output, n=n):
                    saved[n] = output
                hooks.append(self.vi.blocks[n-1].register_forward_hook(remember))
        try:
            inp, mapping, _ = self.engine.prepare(sample, image, DENSE, trace=trace, meter=meter)
        finally:
            with meter.segment("tap_off"):
                for h in hooks:
                    h.remove()
        return inp, mapping, saved

    @staticmethod
    def upload(data, chunk, device):
        # Preserve the historical BF16 storage format. Single stream, in-order copies.
        out = torch.empty_like(data, device=device)
        for i in range(0, len(data), chunk):
            out[i:i+chunk].copy_(data[i:i+chunk], non_blocking=True)
        return out

    def route(self, inp, blocks, product, method, clk, trace=False):
        x = inp.visual_tokens
        d = x.device
        with clk.segment("features"):
            refs = self.host.banks[product]
            adjusted = {n: blocks[n].view(576,4,-1).index_select(0,self.inv).reshape(2304,-1) for n in TAPS}
            query = feat.normalize(x)
            sim = query @ query.T
        with clk.segment("bank_transfer"):
            # The complete set of *current product* inputs is released on return.
            raw = self.upload(refs["merger"], M, d)
            patches = {n: self.upload(refs[f"layer{n}"], B, d) for n in TAPS}
            sent = raw.nbytes + sum(v.nbytes for v in patches.values())
        with clk.segment("merger_search"):
            bank = torch.cat([feat.normalize(a) for a in raw.split(M)])
            del raw
            a0, parts = similarities(query, bank)
        with clk.segment("patch_search"):
            maps = [a0]
            for n in TAPS:
                library = feat.normalize(patches.pop(n))
                score, _ = feat.patch_scores(adjusted[n], library, need_template=False, block=B)
                maps.append(score)
                del library
            matrix = torch.stack(maps).cpu().numpy()
        with clk.segment("risk"):
            values = {k: float(v[0]) for k,v in
                      sg.fields(matrix[None], self.host.stats[product,method], method).items()}
            branch, action = sg.gate(method, values)
        # Residual directions are relevant only to RO or R, including either P61 U comparison.
        need_res = action is None or action not in (sg.FO, sg.SIDE)
        if need_res:
            with clk.segment("neighbors"):
                indices = nearest(parts)
            with clk.segment("residual"):
                residue = residual_gram(query, bank, indices)
        else:
            residue = None
        del bank, parts
        if action == sg.SIDE:
            with clk.segment("window_transfer"):
                window = self.upload(refs["window3"], 2, d)
                sent += window.nbytes
            with clk.segment("window"):
                local = ((a0-window[0])/window[1].clamp_min(1.e-6)).cpu().numpy()
        with clk.segment("select_setup"):
            gram = sim.cpu().numpy()
            anomaly = matrix[0]
            if action == sg.SIDE:
                anomaly = routes._rank_scale(local, np.sort(anomaly, kind="stable"), anomaly)[0]
            residual = residue.cpu().numpy() if residue is not None else None
            rd = np.float32(1) - residual if action is not None and action.startswith("X_RO_") else None
            args = gram, np.float32(1) - gram, anomaly, rd, residual
        order, result = prefix.select(method, action, args, meter=clk, trace=trace)
        result.update(branch=branch, signals=values, bank_bytes=sent)
        if trace:
            assert tuple(blocks) == TAPS and all(v.shape == (2304,1280) and v.dtype == torch.bfloat16
                                                for v in blocks.values())
            assert np.isfinite(matrix).all() and np.isfinite(gram).all()
            assert residual is None or np.isfinite(residual).all()
            assert all(np.isfinite(v) for v in values.values())
            if need_res:
                assert torch.equal(feat.stable_neighbors(query, self._trace_merger(refs,d), k=20)[2][:,:10],
                                   indices)
            from common_eff import sha
            result["maps_sha"] = sha(matrix.tobytes())
        return order, result

    def _trace_merger(self, refs, device):
        # Verification only. Re-read the original merger for an independent E006 top-ten check.
        return torch.cat([feat.normalize(a) for a in refs["merger"].to(device).split(M)])


def similarities(query, normal):
    """Same per-chunk products and clamped maxima as features6.stable_neighbors."""
    best = query.new_full((len(query),), -torch.inf)
    parts = []
    for b in normal.split(M):
        product = query @ b.T
        best = torch.maximum(best, product.amax(1))
        parts.append(1. - product.clamp_(-1, 1))
    return 1. - best.clamp(-1, 1), parts


def nearest(parts):
    """Apply E006's stable order only for branches needing residuals."""
    indices = values = None
    for j, distances in enumerate(parts):
        pos = torch.argsort(distances, dim=1, stable=True)[:, :20].contiguous()
        vals = distances.gather(1, pos)
        pos.add_(j*M)
        if indices is None:
            indices, values = pos, vals
        else:
            joined = torch.cat((values, vals), dim=1)
            idx = torch.argsort(joined, dim=1, stable=True)[:, :20]
            indices = torch.cat((indices, pos), dim=1).gather(1, idx)
            values = joined.gather(1, idx)
    return indices[:, :10]


def residual_gram(query, normal, indices):
    """Exact FP32 residual profile, without reference implementation diagnostics."""
    total = torch.zeros_like(query)
    for j in range(10):
        total.add_(normal.index_select(0, indices[:, j]))
    residual = query - total/10
    norms = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
    direction = torch.where(norms < routes.EPS, query, residual / norms.clamp_min(routes.EPS))
    return direction @ direction.T


class Engine(base.Engine):
    """Only extend the local entry for E6. Dense goes through Engine.prefill unchanged."""
    pending = None

    def entry(self, inp, s, arm, trace, live_blocks):
        if arm.mode != "E6":
            return super().entry(inp, s, arm, trace, live_blocks)
        assert self.pending is not None
        order = torch.as_tensor(self.pending, dtype=torch.long, device=self.device)
        self.pending = None
        return order.sort().values, None, dict(selection_order=order) if trace else {}


def cache_snapshot(f):
    # CPU metadata only. Validation and byte accounting are outside the measured interval.
    return tuple((k.shape, v.shape, k.dtype, v.dtype, k.device, v.device)
                 for k,v in zip(f.cache.key_cache, f.cache.value_cache, strict=True))


def verify_kv(kv, length):
    assert len(kv) == 28
    target, device = (1,4,length,128), torch.device("cuda:0")
    assert all(k == v == target and dt == vt == torch.bfloat16 and kd == vd == device
               for k,v,dt,vt,kd,vd in kv)
    return dict(layers=len(kv), shape=list(target), dtype="bfloat16", device=str(device),
                bytes=sum((k.numel()+v.numel())*2 for k,v,*_ in kv))


@torch.inference_mode()
def forward(router, sample, image, method, fixed, clk, trace=False):
    """Same mark order as E004 trial. Any per-image validation runs after the end marker."""
    model = router.engine
    arm = ARMS[method]
    with clk.segment("prepare"):
        inp, mapping, blocks = router.prepare(sample, image, method, trace, clk)
    order, info = None, None
    if method != "D":
        with clk.segment("online"):
            product = sample["source"] + "/" + sample["category"]
            order, info = router.route(inp, blocks, product, method, clk, trace)
            model.pending = order
            del blocks
    with clk.segment("prefill"):
        f, trace_data = model.prefill(sample, inp, arm, trace=trace, meter=clk, live_blocks=True)
    kv0 = cache_snapshot(f)
    result = model.decode(f, sample, fixed=fixed, meter=clk, trace=trace)
    # The clock stopped inside Engine.decode, after host text decoding.
    total = 37 + arm.k
    assert inp.input_ids.shape == (1,613) and inp.visual_tokens.shape == (576,3584)
    assert inp.visual_tokens.dtype == torch.bfloat16 and inp.visual_tokens.device == model.device
    assert f.pruned_sequence_length == total and model.pending is None
    result.update(prompt_kv=verify_kv(kv0, total), final_kv=verify_kv(cache_snapshot(f), total+result["nt"]-1))
    if info is None:
        info = dict(branch="D", action="D", steps=0, x=None, tracks={}, bank_bytes=0, signals={})
    result["route"] = info
    if order is not None:
        result["order"] = order
    if trace:
        mapping["canvas"] = list(mapping["canvas"])
        result["mapping"] = mapping
        result["trace"] = base.cpu(trace_data)
        if method != "D":
            selected = np.sort(order)
            vis = torch.nonzero(inp.input_ids[0] == 151655).flatten()
            assert len(vis) == 576
            keep = torch.ones(613, dtype=torch.bool, device=vis.device)
            keep[vis] = False
            keep[vis[torch.as_tensor(selected, device=vis.device)]] = True
            assert torch.equal(f.position_ids, inp.position_ids[:, :, keep])
            assert torch.equal(f.attention_mask, inp.attention_mask[:, keep])
            assert torch.equal(inp.input_embeds[0,vis], inp.visual_tokens)
            # A cloned counterexample for the verifier. Never feeds the actual model.
            bad = f.position_ids.clone()
            bad[:, :, [0,1]] = f.position_ids[:, :, [1,0]]
            result["swapped_position_hash"] = base.tensor_hash(bad)
            assert result["swapped_position_hash"] != result["trace"]["position_hash"]
    return result


def public_input(s):
    """No labels, masks, endpoint scores, dispatch IDs or paths in the model input."""
    return {k:s[k] for k in ("id", "source", "category", "sha256", "group_id", "prompt")}
