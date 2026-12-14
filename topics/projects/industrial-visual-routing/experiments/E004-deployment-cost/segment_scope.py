"""Restrict the native C timing hooks to prefill. The sealed module is retained intact.

The additional worker differs by a hook lifetime fix and two guards only.
It is generated and hashed before any GPU worker starts. There is no change to
the primary no-hook benchmark, prompt, model, task, threshold or requested order.
"""

from __future__ import annotations
from pathlib import Path
from shared.specs import R, digest, load
import difflib, hashlib, os

SEALED = "fdfcbc2fb7454e22f8be757f4190f0cfe17921c4fd9102b678f42c70d15f13f3"
BEFORE = """        if segments:
            shape0, pre_bytes = cache_evidence(f.cache, engine.layers, f.pruned_sequence_length)
        res = engine.decode(f, s, fixed=fixed, meter=clk, trace=False)
"""
AFTER = """        if segments:
            for handle in handles:
                handle.remove()
            handles.clear()
            if a.mode == "C":
                assert clk.note_original and clk.wall["prefill_a"] <= clk.wall["routing_a"] < clk.wall["routing_b"] <= clk.wall["prefill_b"]
            shape0, pre_bytes = cache_evidence(f.cache, engine.layers, f.pruned_sequence_length)
        res = engine.decode(f, s, fixed=fixed, meter=clk, trace=False)
        if segments and a.mode == "C":
            assert clk.wall["routing_b"] <= clk.wall["prefill_b"] < clk.wall["first"]
"""
PATCHED_FILE = "bench/measure_segments.py"
ADDENDUM = R / "inputs/segment-scope.json"


def patched(src):
    assert digest(src) == SEALED
    before = src.read_text()
    assert before.count(BEFORE) == 1
    after = before.replace(BEFORE, AFTER)
    assert after.replace(AFTER, BEFORE) == before
    return after


def patch_info(src):
    a = patched(src)
    diff = "".join(
        difflib.unified_diff(
            src.read_text().splitlines(True),
            a.splitlines(True),
            fromfile="bench/measure.py",
            tofile=PATCHED_FILE,
        )
    )
    return dict(
        original=SEALED,
        generated=hashlib.sha256(a.encode()).hexdigest(),
        diff=diff,
        generator=digest(Path(__file__)),
        worker="bench.measure_segments",
        suite="segments",
    )


def verify_patch(run, cfg):
    original = run / "snapshot/bench/measure.py"
    assert digest(original) == cfg["code"]["bench/measure.py"] == SEALED
    if cfg["suite"] == "segments":
        info = patch_info(original)
        assert digest(ADDENDUM) == cfg["files"]["inputs/segment-scope.json"]
        assert load(ADDENDUM)["amendment"] == cfg["amendment"] == info
        assert digest(run / "snapshot" / PATCHED_FILE) == cfg["code"][PATCHED_FILE] == info["generated"]
        assert cfg["worker"] == info["worker"]
    else:
        assert cfg["worker"] == "bench.measure" and PATCHED_FILE not in cfg["code"]
        assert "amendment" not in cfg and "inputs/segment-scope.json" not in cfg["files"]
