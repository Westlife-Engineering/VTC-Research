"""CPU reproduction of a decoder revisiting the first layers after native C prefill."""

import contextlib, importlib.util, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import measure as original
from segment_scope import patched, patch_info, R


class Event:
    def __init__(self, **kw):
        pass

    def record(self):
        self.at = time.perf_counter_ns()

    def elapsed_time(self, other):
        return (other.at - self.at) * 1e-6


class Fake:
    scale = "7B"
    layers = 2

    def __init__(self, length):
        self.lm = NS(layers=[torch.nn.Identity(), torch.nn.Identity()])
        self.length = length

    def prepare(self, s, im, a, **kw):
        return NS(input_ids=torch.zeros(1, a.n + 23)), None, None

    def invoke(self):
        for layer in self.lm.layers:
            layer(torch.tensor(0))

    def prefill(self, s, p, a, trace, meter, live_blocks):
        self.invoke()
        meter.note_original = True
        self.clock = meter
        return NS(cache=None, pruned_sequence_length=23 + a.k), {}

    def decode(self, f, s, fixed, meter, trace):
        assert meter is self.clock
        self.during = (len(self.lm.layers[0]._forward_hooks), len(self.lm.layers[1]._forward_pre_hooks))
        with meter.segment("projection"):
            pass
        meter.mark("first")
        for i in range(self.length - 1):
            self.invoke()
        meter.mark("last")
        meter.mark("end")
        return dict(nt=self.length, raw="ok")


def exercise(module, length, segments, label):
    def cache(c, l, t):
        return [[1, 4, t, 128]] * l, l * 4 * 4 * t * 128

    engine = Fake(length)
    with contextlib.ExitStack() as stack:
        for name, fn in dict(
            Event=Event,
            synchronize=lambda: None,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 1,
            max_memory_reserved=lambda: 1,
        ).items():
            stack.enter_context(patch.object(torch.cuda, name, fn))
        stack.enter_context(patch.object(module, "cache_evidence", cache))
        row = module.trial(
            engine,
            dict(id="fixture", source="TRODO", sha256="fixture"),
            None,
            label,
            0,
            segments,
            NS(uuid="cpu", read=lambda: {"memory": 1}),
        )
    for layer in engine.lm.layers:
        assert len(layer._forward_hooks) == len(layer._forward_pre_hooks) == 0
    w = engine.clock.wall
    if not segments:
        assert engine.during == (0, 0) and "routing_a" not in w and "wall_parts" not in row
        return
    if label == "D":
        assert engine.during == (0, 0) and "routing_a" not in w and row["wall_parts"]["routing"] == 0
        return
    if module is original:
        assert engine.during == (1, 1)
        assert (w["routing_b"] > w["first"]) == (length > 1)
    else:
        assert engine.during == (0, 0)
        assert w["prefill_a"] <= w["routing_a"] < w["routing_b"] <= w["prefill_b"] < w["first"]
        for field in ("wall_parts", "event_parts"):
            stats = row[field]
            assert stats["routing"] > 0 and stats["lm"] >= 0
            assert abs(stats["ttft"] + stats["decode"] - stats["end"]) < 0.0001


if __name__ == "__main__":
    actual = Path(original.__file__)
    print(patch_info(actual)["diff"], flush=True)
    with tempfile.TemporaryDirectory(dir=R / "tmp") as tmp:
        new = Path(tmp) / "measure_segments.py"
        new.write_text(patched(actual))
        spec = importlib.util.spec_from_file_location("scope_test", new)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for candidate in (original, module):
            for length in (1, 2, 9, 32):
                for segment in (True, False):
                    for arm in ("D", "C"):
                        exercise(candidate, length, segment, arm)
    print(
        "PASS 32 CPU trials. The original C hook overwrites routing on multi-ID decode; patched capture always ends inside prefill."
    )
