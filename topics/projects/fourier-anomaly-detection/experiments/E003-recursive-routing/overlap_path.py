"""R94. One RGB request, four transfer/lookup schedules for the R69 MAD path."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache

import torch

from bank.router import EPS, NEIGHBORS
from frontend import FULL_GRID, TAP, _patches, native, patch_scores, prepare
from route_arms import row_signature
from runio import sha_tensor
import simple_medoid as r69


PARENT = "r69_mad"
ARMS = ["r94_00", "r94_10", "r94_01", "r94_11"]
RULE = dict(zip(ARMS, ((False,False),(True,False),(False,True),(True,True)), strict=True))
TRACE = (*r69.TRACE, "parent", "early_upload", "early_search")
MIDDLE = tuple(f"layer{t}" for t in TAP)
UPLOAD = (*MIDDLE, "merger")


def needs(arm):
    if arm not in RULE:
        raise KeyError(arm)
    return r69.needs(PARENT)


@lru_cache(maxsize=None)
def _streams(device):
    """Only stream handles may outlive a request. The worker is serial, B1."""
    return torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)


def _record(tensor, stream):
    tensor.record_stream(stream)


class _Request:
    def __init__(self, source, device, main, copy, search, inspect):
        self.raw = source.raw
        self.early_upload, self.early_search = RULE[source.arm]
        self.device, self.main, self.copy, self.search = device, main, copy, search
        self.pending, self.maps, self.blocks = {}, {}, {}
        self.timeline = [] if inspect else None
        self.uploaded, self.consumed, self.searched, self.hooked = [], [], [], []
        self.transferred = self.waits = self.handles = 0
        self.joined = False

    def note(self, event):
        if self.timeline is not None:
            self.timeline.append(event)

    def _send(self, key):
        assert key not in self.uploaded
        source = self.raw[key]
        tensor = source.to(device=self.device, non_blocking=True)
        assert tensor.nbytes == source.nbytes and tensor.device == self.device
        self.transferred += source.nbytes
        self.uploaded.append(key)
        self.note("send_"+key)
        return tensor

    def prefetch(self):
        if self.early_upload:
            with torch.cuda.stream(self.copy):
                for key in UPLOAD:
                    tensor = self._send(key)
                    self.pending[key] = (tensor, self.copy.record_event())

    def take(self, key):
        assert key not in self.consumed
        if not self.early_upload:
            tensor = self._send(key)
        else:
            tensor, ready = self.pending.pop(key)
            consumer = torch.cuda.current_stream(self.device)
            consumer.wait_event(ready)
            _record(tensor, consumer)
            self.waits += 1
        self.consumed.append(key)
        self.note("take_"+key)
        return tensor

    def lookup(self, layer, block, inverse):
        assert layer == TAP[len(self.searched)]
        q = _patches(block, 576, self.device, inverse)
        values, _ = patch_scores(q, self.take(f"layer{layer}"), 576)
        assert values.shape == (576,) and values.dtype == torch.float32
        self.maps[layer] = values
        self.searched.append(layer)
        self.note(f"search_{layer}")

    def capture(self, layer, block, inverse):
        assert self.early_search and layer == TAP[len(self.hooked)]
        assert torch.cuda.current_stream(self.device) == self.main
        self.hooked.append(layer)
        self.note(f"hook_{layer}")
        self.blocks[layer] = block
        # The dependency is only on the producer work already enqueued at this hook.
        self.search.wait_stream(self.main)
        with torch.cuda.stream(self.search):
            _record(block, self.search)
            _record(inverse, self.search)
            self.lookup(layer, block, inverse)

    @contextmanager
    def hooks(self, host):
        handles = []
        try:
            if self.early_search:
                inverse = host.inverse(FULL_GRID)
                assert inverse.shape == (576,) and inverse.device == self.device and inverse.dtype == torch.long
                for t in TAP:
                    def collect(module, args, output, layer=t):
                        self.capture(layer, output, inverse)
                    handles.append(host.vi.blocks[t-1].register_forward_hook(collect))
                    self.handles += 1
            yield
        finally:
            for handle in handles:
                handle.remove()
                self.handles -= 1

    def merge(self, f):
        p = f.p
        assert p.shape == FULL_GRID and set(p.blocks) == set(TAP) and p.inverse is not None
        if self.early_search:
            assert all(self.blocks[t] is p.blocks[t] for t in TAP)
        self.blocks.clear()
        a = f.a
        assert f.loaded == {"merger"} and f.transferred == self.raw["merger"].nbytes
        self.note("merger")
        if self.early_search:
            # Queue the merger first, then join the three distance maps on the main stream.
            self.main.wait_stream(self.search)
            self.joined = True
            self.note("join")
            for value in self.maps.values():
                _record(value, self.main)
        else:
            for t in TAP:
                self.lookup(t, p.blocks[t], p.inverse)
        assert tuple(self.searched) == TAP and len(self.maps) == len(TAP)
        values = torch.stack([a, *(self.maps.pop(t) for t in TAP)]).cpu().numpy()
        p.blocks.clear()
        self.note("maps_host")
        return values

    def ledger(self):
        expected = UPLOAD if self.early_search else ("merger", *MIDDLE)
        assert tuple(self.uploaded) == (UPLOAD if self.early_upload else expected)
        assert tuple(self.consumed) == expected
        assert tuple(self.hooked) == (TAP if self.early_search else ())
        assert self.waits == 4*int(self.early_upload) and self.joined == self.early_search
        assert not (self.handles or self.pending or self.maps or self.blocks)
        return dict(upload_order=self.uploaded, consume_order=self.consumed,
                    search_order=self.searched, hook_layers=self.hooked,
                    copy_waits=self.waits, search_joined=self.joined,
                    merger_queries=self.consumed.count("merger"), upload_count=len(self.uploaded),
                    bank_bytes=self.transferred)

    def abort(self):
        # If any submission failed, no asynchronous consumer may outlive the failed attempt.
        try:
            if self.early_upload:
                self.copy.synchronize()
            if self.early_search:
                self.search.synchronize()
            self.main.synchronize()
        finally:
            self.blocks.clear()
            self.maps.clear()
            self.pending.clear()


class _Fields(r69.base.bg._online_fields()):
    """Only merger is requested via Deferred. The same ledger supplies the three patch banks."""
    def __init__(self, p, source, request):
        super().__init__(p, source)
        self.request = request

    def upload(self, key):
        assert key == "merger" and not self.loaded
        result = self.request.take(key)
        self.loaded.add(key)
        self.transferred += result.nbytes
        return result


def _inspect(f, maps, gram, residual, request):
    result = dict(maps_sha=row_signature(maps), merger_sha=row_signature(maps[0]),
                  gram_sha=row_signature(gram), nn_sha=None, residual_sha=None,
                  direction_sha=None, fallback=None)
    if residual is not None:
        # Audit the live LF direction without a second neighbor search.
        assert NEIGHBORS == 10 and "nn" in f.saved
        ids = f.saved["nn"]
        total = torch.zeros_like(f.query)
        for j in range(NEIGHBORS):
            total.add_(f.normal.index_select(0, ids[:,j]))
        delta = f.query-total/NEIGHBORS
        norm = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
        direction = torch.where(norm < EPS, f.query, delta/norm.clamp_min(EPS))
        signature = row_signature(residual)
        assert sha_tensor(direction @ direction.T) == signature
        result.update(nn_sha=sha_tensor(ids), residual_sha=signature, direction_sha=sha_tensor(direction),
                      fallback=int((norm < EPS).sum().item()))
    result["overlap_audit"] = dict(timeline=request.timeline,
                                   remaining_uploads=len(request.pending), remaining_maps=len(request.maps),
                                   remaining_blocks=len(request.blocks)+len(f.p.blocks),
                                   remaining_hooks=request.handles, remaining_similarity=f._sim_parts is not None)
    return result


class _Host:
    def __init__(self, shared, arm):
        needs(arm)
        base = r69.bind(shared, PARENT)
        self.arm = arm
        self.raw = base.raw
        self.cut = base.cut
        self.new_statistic_bytes = base.new_statistic_bytes
        self.resident_bytes = base.resident_bytes
        upload, search = RULE[arm]
        self.metadata = dict(base.metadata, parent=PARENT, early_upload=upload, early_search=search)
        assert set(self.raw) == set(UPLOAD)
        for key, x in self.raw.items():
            width = 3584 if key == "merger" else 1280
            assert x.shape == (shared.n*576, width) and x.dtype == torch.bfloat16
            assert x.device.type == "cpu" and x.is_pinned() and x.is_contiguous()
            assert x.nbytes == self.metadata["tensors"][key]

    @torch.inference_mode()
    def route(self, host, rgb, k=192, *, inspect=False):
        assert k == 192 and host.device.type == "cuda" and not torch.backends.cuda.matmul.allow_tf32
        device = host.device
        main = torch.cuda.current_stream(device)
        copy, search = _streams(device)
        assert main != copy and main != search and copy != search
        request = _Request(self,device,main,copy,search,inspect)
        return self._run(host,rgb,k,request)

    def _run(self, host, rgb, k, request):
        p = None
        try:
            request.prefetch()
            with request.hooks(host):
                request.note("prepare")
                p = prepare(host,rgb,TAP,edge=672)
                request.note("prepared")
            assert torch.cuda.current_stream(request.device) == request.main
            f = _Fields(p, self, request)
            maps = request.merge(f)
            branch, action, signals = r69.classify(maps,self.cut)
            low = branch == "L"
            if low:
                residual = f.residual
            else:
                f._sim_parts = None
                residual = None
            gram = f.gram
            order, info = native.select(action,FULL_GRID,k,gram,maps[0],residual,trace=False)
            assert info["action"] == action and info["steps"] == k and info["tracks"] == {action:k}
            assert low == ("nn" in f.saved) == (f._residual is not None)
            assert f._sim_parts is None and f._local is None
            assert request.transferred == self.metadata["tensor_bytes"]
            request.note("selected")
            info.update(branch=branch, signals=signals, dual=False, residual_used=low,
                        local_used=False, **request.ledger())
            info.update({key:self.metadata[key] for key in TRACE})
            if request.timeline is not None:
                info.update(_inspect(f,maps,gram,residual,request))
            return p,order,info
        except BaseException:
            if p is not None:
                p.blocks.clear()
            request.abort()
            raise


def bind(shared, arm):
    return _Host(shared, arm)
