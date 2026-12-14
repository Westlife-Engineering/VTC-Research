"""Single-process dispatch diagnostics after formal timing. Profiled durations are inadmissible."""

from __future__ import annotations
import gzip, json, os, sys, time
from pathlib import Path
from contextlib import nullcontext
import torch
from torch.profiler import profile, record_function, ProfilerActivity
from bench.measure import Clock, Watch
from shared.engine import Engine, pixels
from shared.specs import load, digest, atomic, spec, R, IND, manifest


class TraceClock(Clock):
    """Match the no-hook clock. CPU labels are used only to attribute operator dispatch."""

    def __init__(self):
        super().__init__(False)
        self.tail = None

    def mark(self, key):
        super().mark(key)
        if key == "first":
            self.tail = record_function("ivr.decode")
            self.tail.__enter__()
        if key == "last":
            self.tail.__exit__(None, None, None)
            self.tail = None

    def segment(self, name):
        return record_function("ivr." + name)


@torch.inference_mode()
def request(engine, s, x, label, trace):
    mark = record_function if trace else lambda *_: nullcontext()
    clk = TraceClock() if trace else Clock(False)
    a = spec(label)
    torch.cuda.synchronize()
    clk.mark("start")
    with mark("ivr.image"):
        p, _, _ = engine.prepare(s, x, a, trace=False, meter=clk)
    with mark("ivr.prefill"):
        f, _ = engine.prefill(s, p, a, trace=False, meter=clk, live_blocks=True)
    res = engine.decode(f, s, fixed=4, meter=clk, trace=False)
    assert res["nt"] == 4 and res["stop"] == "fixed"
    assert f.pruned_sequence_length == p.input_ids.shape[1] - a.n + a.k
    return res


def main():
    run, attempt = map(Path, sys.argv[1:3])
    cfg = load(run / "config.json")
    sig = digest(run / "config.json")
    assert sig == os.environ["CONFIG_LOCK"]
    assert cfg["kind"] == "profile" and cfg["worker"] == "bench.kernel_worker"
    for rel, h in cfg["code"].items():
        assert digest(run / "snapshot" / rel) == h
    for rel, h in cfg["files"].items():
        assert digest(R / rel) == h
    assert torch.cuda.device_count() == 1 and torch.__version__ == "2.4.1+cu121"
    pid = os.getpid()
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    watch = Watch(uuid)
    engine = Engine(cfg["scale"])
    assert engine.model.config._attn_implementation == cfg["backend"]
    assert not torch.distributed.is_initialized()
    (task,) = cfg["jobs"]
    source = {s["id"]: s for d in IND for s in load(manifest(d))}
    dest = run / "outputs" / (task["name"] + ".jsonl.gz")
    marker = dest.with_suffix("").with_suffix(".done")
    partial = attempt / "request.partial"
    assert not dest.exists() and not marker.exists()
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    with gzip.open(partial, "wt", compresslevel=1) as fp:
        for j, case in enumerate(task["cases"]):
            s = source[case["id"]]
            l = case["arm"]
            x = pixels(s)
            assert case["sha"] == s["sha256"] and case["source"] == s["source"]
            before = watch.read()
            warm = request(engine, s, x, l, False)
            assert warm["generated_ids"] == case["prefix"]
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            ) as trace:
                captured = request(engine, s, x, l, True)
            assert captured == warm
            after = watch.read()
            file = attempt / f"{j}-{case['task']}-{l}.trace.json.gz"
            trace.export_chrome_trace(str(file))
            assert file.is_file() and file.read_bytes()[:2] == bytes([31, 139])
            rec = dict(
                **case,
                captured=captured,
                gpu=uuid,
                pid=pid,
                before=before,
                after=after,
                trace=str(file.relative_to(run)),
                trace_bytes=file.stat().st_size,
                trace_sha=digest(file),
                visible_devices=torch.cuda.device_count(),
                distributed=torch.distributed.is_initialized(),
                n_visual=len(engine.model.visual.blocks),
                n_language=engine.layers,
                backend=cfg["backend"],
                vision_type=type(engine.model.visual.blocks[0].attn).__name__,
                text_type=type(engine.lm.layers[0].self_attn).__name__,
            )
            fp.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
            print(
                "progress",
                time.time(),
                task["name"],
                j + 1,
                j + 1,
                case["id"],
                rec["trace_bytes"],
                flush=True,
            )
            del trace
    assert j + 1 == task["predictions"]
    partial.replace(dest)
    atomic(
        marker,
        dict(
            key=task["name"],
            sha=digest(dest),
            bytes=dest.stat().st_size,
            config=sig,
            count=j + 1,
            start=t0,
            end=time.time(),
            uuid=uuid,
            pid=pid,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            attempt=attempt.name,
            affinity=list(os.sched_getaffinity(0)),
        ),
    )


if __name__ == "__main__":
    main()
