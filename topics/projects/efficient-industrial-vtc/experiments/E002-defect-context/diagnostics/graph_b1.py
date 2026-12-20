"""Optional E002 B1 CUDA graph, with a full design-pilot comparison CLI."""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import os
from pathlib import Path
import time

import torch

from ivt.model import masked_forward
from ivt.spec import digest, put, read, sha, stable


PILOT = "20261220T162628Z-gpu41-ae9af2d4bc4e415ab88632dee24d2929"
PILOT_EXIT = "3a2f00f4a5cd3e4ae9d8c2d2b48238367bbec3e15f699edde57b816077483e2a"
PILOT_SUMMARY = "55d943f1f2afc84d90039ff161227ee0540c2d14873ea3fc8c1667c1715ae911"
CALIBRATION_SHA = "3ab65ab2c575d1b63607988017c2f3abe38bbd43bd711b6010fcbcd054097146"
COUNTS = {"initial": 2805, "repeat": 2256, "uncached": 24}
MAX_DEVICE_BYTES = 22_000_000_000
ALLOCATOR_HEADROOM = 512 << 20
MAX_GRAPHS = 6
GRAPH_TOKENS = 3


def _prefix(ids, limit, eos):
    """Return the completed eager-equivalent answer, or request eager fallback."""
    for i, token in enumerate(ids[:limit], 1):
        if token in eos or i == limit:
            return ids[:i]
    return None


def _layout(*tensors):
    return tuple((x.shape, x.stride(), x.dtype, x.device) for x in tensors)


def _device_bytes(device):
    free, total = torch.cuda.mem_get_info(device)
    return total - free


def _limit_allocator(device):
    free, total = torch.cuda.mem_get_info(device)
    non_allocator = max(0, total - free - torch.cuda.memory_reserved(device))
    ceiling = min(total, MAX_DEVICE_BYTES - non_allocator - ALLOCATOR_HEADROOM)
    if torch.cuda.memory_reserved(device) >= ceiling:
        raise RuntimeError("Insufficient headroom for the E002 diagnostic allocator cap")
    torch.cuda.set_per_process_memory_fraction(ceiling / total, device)
    return ceiling


def _forward(host, hidden, mask, pos):
    """Capture the original prefill and two decode steps with exact B1 layouts."""
    cache = host.q._new_dynamic_cache(host.lm.config)
    states = masked_forward(host.q, host.lm, hidden, pos, mask, cache, 0, 28)
    first = host.model.lm_head(host.lm.norm(states[:, -1:, :]))[0, -1].clone()
    tokens = [first.argmax()]
    for offset in range(GRAPH_TOKENS - 1):
        emb = host.model.get_input_embeddings()(tokens[-1].view(1, 1))
        end = pos[0, 0, -1] + offset + 1
        dec_pos = end.expand(3, 1, 1).contiguous()
        cache_pos = torch.full((1,), hidden.shape[1] + offset, dtype=torch.long, device=hidden.device)
        # HF 4.49 _ignore_causal_mask_sdpa returns None for q_len=1 and
        # an all-one 2D mask below the sliding-window bound. Prove those
        # conditions before capture so the model reaches the same SDPA call.
        out = host.model(inputs_embeds=emb, attention_mask=None, position_ids=dec_pos,
                         past_key_values=cache, use_cache=True, cache_position=cache_pos)
        tokens.append(out.logits[0, -1].argmax())
    assert len(cache.key_cache) == len(cache.value_cache) == 28
    assert all(k.shape == v.shape == (1, 4, hidden.shape[1] + GRAPH_TOKENS - 1, 128)
               for k, v in zip(cache.key_cache, cache.value_cache, strict=True))
    return torch.stack(tokens), first


class _Replay:
    def __init__(self, host, stream, inputs):
        self.inputs = tuple(torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)
                            for x in inputs)
        self._bind(inputs)
        stream.wait_stream(torch.cuda.current_stream(host.device))
        with torch.cuda.stream(stream):
            _forward(host, *self.inputs)
        torch.cuda.synchronize(host.device)

        # A private pool per graph allows arbitrary replay order and eviction.
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self.graph.capture_begin()
            try:
                self.tokens, self.first = _forward(host, *self.inputs)
            finally:
                self.graph.capture_end()

    def _bind(self, inputs):
        for static, actual in zip(self.inputs, inputs, strict=True):
            static.copy_(actual)

    def run(self, inputs):
        self._bind(inputs)
        self.graph.replay()
        # Own the returned tensor before another replay overwrites its storage.
        return self.tokens.tolist(), self.first.clone()


class GraphB1:
    """Serial, single-card generator for a verified E001 host in a dedicated job."""

    def __init__(self, host):
        self.host = host
        self.graphs = OrderedDict()
        self.seen = Counter()
        self.routes = Counter()
        self.capture_seconds = 0.0
        self.captures = 0
        self.peak_device_bytes = 0
        self.sliding_window = host.lm.config.sliding_window
        self.stream = None
        self.allocator_ceiling = None
        if (host.device.type == "cuda" and host.model.config._attn_implementation == "sdpa"
                and not host.model.training and not host.lm.config.output_attentions
                and "dynamic" not in host.lm.rotary_emb.rope_type):
            self.stream = torch.cuda.Stream(device=host.device)
            self.allocator_ceiling = _limit_allocator(host.device)

    def _eager(self, reason, prompt, keep, projection, limit, check):
        self.routes[reason] += 1
        return self.host.answer(prompt, keep, projection, limit=limit, check=check)

    def sample_memory(self):
        used = _device_bytes(self.host.device)
        self.peak_device_bytes = max(self.peak_device_bytes, used)
        if used >= MAX_DEVICE_BYTES:
            raise RuntimeError(f"E002 device allocation crossed the {MAX_DEVICE_BYTES}-byte limit")
        return used

    @torch.inference_mode()
    def answer(self, prompt, keep, projection, *, limit=32, check=False):
        host = self.host
        if self.stream is None or prompt.ref_n or projection != "last" or limit < GRAPH_TOKENS:
            return self._eager("unsupported", prompt, keep, projection, limit, check)
        inputs = host.compact(prompt, keep, check)
        hidden, mask, pos = inputs
        length = hidden.shape[1]
        if (hidden.shape != (1, length, 3584) or hidden.dtype != torch.bfloat16
                or mask.shape != (1, length) or pos.shape != (3, 1, length)
                or pos.dtype != torch.long or not all(x.is_contiguous() for x in inputs)
                or (self.sliding_window is not None and length + GRAPH_TOKENS - 1 >= self.sliding_window)
                or not bool(torch.all(mask == 1))):
            return self._eager("unsupported", prompt, keep, projection, limit, check)

        key = _layout(*inputs)
        self.seen[key] += 1
        graph = self.graphs.get(key)
        if graph is None:
            if self.seen[key] < 3:
                return self._eager("priming", prompt, keep, projection, limit, check)
            if len(self.graphs) >= MAX_GRAPHS:
                self.graphs.popitem(last=False)
                torch.cuda.empty_cache()
            if self.sample_memory() + ALLOCATOR_HEADROOM >= MAX_DEVICE_BYTES:
                torch.cuda.empty_cache()
                if self.sample_memory() + ALLOCATOR_HEADROOM >= MAX_DEVICE_BYTES:
                    return self._eager("headroom", prompt, keep, projection, limit, check)
            start = time.perf_counter()
            graph = _Replay(host, self.stream, inputs)
            self.capture_seconds += time.perf_counter() - start
            self.captures += 1
            self.sample_memory()
            self.graphs[key] = graph
        self.graphs.move_to_end(key)

        ids, first = graph.run(inputs)
        stopped = _prefix(ids, limit, host.eos)
        if stopped is None:
            return self._eager("long", prompt, keep, projection, limit, check)
        if check:
            assert torch.isfinite(first).all()
        self.routes["graph"] += 1
        return stopped, first, pos


def _checked_pilot(args):
    from real_eval.stimuli import DESIGN, DESIGN_SHA

    from . import receipts
    from .runner import reviewed_panel

    if args.pilot_run != PILOT or args.calibration_sha256 != CALIBRATION_SHA:
        raise ValueError("The comparison requires the pinned Uniform quick pilot and calibration")
    job = receipts.BASE / args.pilot_run
    if sha(job / "exit.json") != PILOT_EXIT:
        raise ValueError("Pilot exit digest changed")
    files = read(job / "exit.json")["files"]
    if files["output/summary.json"][1] != PILOT_SUMMARY:
        raise ValueError("Pilot summary digest changed")
    req = read(receipts.checked_artifact(job, "request.json", files))
    snapshot = read(receipts.checked_artifact(job, "snapshot.json", files))
    if req["source"] != digest(snapshot):
        raise ValueError("Pilot source snapshot digest changed")

    panel, threshold, band = reviewed_panel(DESIGN, DESIGN_SHA, ("uniform",), None, CALIBRATION_SHA)
    evidence = []
    names = panel.selected("quick", 0, 1)
    views = list(receipts.collect([PILOT], panel, ("uniform",), threshold, band, CALIBRATION_SHA,
                                  None, None, {}, evidence, names))
    counts = evidence[0]["counts"]
    assert len(views) == len(names) == 8 and counts["questions"] == 24
    assert (counts["initial"], counts["repeats"], counts["uncached"]) == tuple(COUNTS.values())
    return panel, names, views, threshold, band, evidence[0]


def _compare(got, expected, sample, folder):
    if stable(got) != stable(expected):
        changed = sorted(k for k in got.keys() | expected.keys()
                         if k not in got or k not in expected or stable(got[k]) != stable(expected[k]))
        put(folder / "mismatch.json", dict(sample=sample, fields=changed,
                                          expected_sha256=digest(expected), actual_sha256=digest(got)))
        raise ValueError(f"Exact eager-host mismatch for {sample}: {changed}")


@torch.inference_mode()
def _compare_views(host, engine, panel, names, views, threshold, band, folder):
    from ivt.route import Selector

    from .editplan import build, GRID
    from .host_records import freeze_request, prepare_query
    from .operators import host_keep
    from .panel import replay_plan
    from .runner import select

    methods = ("uniform",)
    selector = Selector(set(methods), host.device)
    counts = Counter()
    readout_seconds, result_seconds = 0.0, 0.0

    def trial(prompt, keep, expected, stage, request, path, repeat=None):
        nonlocal readout_seconds, result_seconds
        opt_ids = host.options(prompt, stim.labels)
        if stim.kind == "binary":
            assert opt_ids == [9454, 2753]
        start = time.perf_counter()
        generated = engine.answer(prompt, keep, "last", limit=stim.limit, check=True)
        readout_end = time.perf_counter()
        result = host.result(prompt, keep, generated, opt_ids, detail=True)
        result["projection"] = "last"
        _compare(result, expected, dict(view_id=request.image_id, question_id=request.question_id,
                                        stage=stage, path=path, repeat=repeat), folder)
        readout_seconds += readout_end - start
        result_seconds += time.perf_counter() - readout_end
        counts[stage] += 1
        return result

    for name, view in zip(names, views, strict=True):
        plan = view["plan"]
        assert name == plan["view_id"]
        with panel.load(name) as rgb:
            for j, (stim, question) in enumerate(zip(panel.by_view[name], view["questions"], strict=True)):
                assert stim.question_id == question["question_id"]
                request = freeze_request(name, stim.question_id, rgb, stim.prompt)
                prepared = prepare_query(host, request, rgb, stim.prompt)
                prompt = prepared.prompt
                assert prepared.grid == GRID
                selected, trace = select(prompt, selector, None, methods)
                if j == 0:
                    original_selection = selected, trace
                    rebuilt = build(panel.root, panel.images[name], panel.mate(name),
                                    prompt.query.float().cpu().numpy(), selected)
                    assert stable(rebuilt) == stable(plan)
                else:
                    assert (selected, trace) == original_selection

                keeps = {path: host_keep(prompt, GRID, tuple(rows) if rows is not None else tuple(range(GRID.n)))
                         for path, rows in rebuilt["unique"].items()}
                expected = question["answers"]
                actual = {path: trial(prompt, keep, expected[path], "initial", request, path)
                          for path, keep in keeps.items()}
                replays = replay_plan(plan, actual, stim.labels, threshold, band)["paths"]
                assert set(replays) == question["replays"].keys()
                for path in replays:
                    assert len(question["replays"][path]) == 3
                    for r, answer in enumerate(question["replays"][path], 1):
                        trial(prompt, keeps[path], answer, "repeat", request, path, r)

                if j == 0:
                    paths = dict.fromkeys(["full", *(x["path_id"] for x in plan["starts"])])
                    for path in paths:
                        fresh = prepare_query(host, request, rgb, stim.prompt).prompt
                        assert select(fresh, selector, None, methods) == original_selection
                        trial(fresh, keeps[path], expected[path], "uncached", request, path)
                        del fresh
        if isinstance(engine, GraphB1):
            engine.sample_memory()
        print("verified", name, dict(counts), flush=True)
    assert counts == COUNTS
    return dict(counts=dict(counts), readout_seconds=readout_seconds, result_seconds=result_seconds)


def run(args, folder):
    from s0.e001 import host_components

    from .runner import HOST_SHA

    receipt_at = time.perf_counter()
    panel, names, views, threshold, band, receipt = _checked_pilot(args)
    checked_at = time.perf_counter()
    Host, host_sha = host_components()
    assert host_sha == HOST_SHA
    host = Host()
    engine = GraphB1(host) if args.mode == "graph" else host
    start = time.perf_counter()
    result = _compare_views(host, engine, panel, names, views, threshold, band, folder)
    graph = None
    if isinstance(engine, GraphB1):
        graph = dict(routes=dict(engine.routes), captures=engine.captures, capture_seconds=engine.capture_seconds,
                     allocator_ceiling=engine.allocator_ceiling, peak_device_bytes=engine.peak_device_bytes)
        if engine.routes["graph"] == 0 or sum(engine.routes.values()) != sum(COUNTS.values()):
            raise RuntimeError(f"Graph comparison did not exercise graph replay: {graph}")
    put(folder / "summary.json", dict(mode=args.mode, pilot=receipt, calibration_sha256=CALIBRATION_SHA,
        host_sha256=host_sha, code_sha256=sha(Path(__file__)), exact_rows=sum(COUNTS.values()), graph=graph,
        receipt_seconds=checked_at-receipt_at, comparison_seconds=time.perf_counter()-start,
        peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(), **result))


def main():
    if not __debug__:
        raise RuntimeError("Run the pinned E002 checks with assertions enabled")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-run", required=True)
    p.add_argument("--calibration-sha256", required=True)
    p.add_argument("--mode", choices=("graph", "eager"), default="graph")
    args = p.parse_args()
    run(args, Path(os.environ["REAL_OUTPUT"]))


if __name__ == "__main__":
    main()
