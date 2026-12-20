"""Opt-in graph replay for offline E002 diagnosis, gated by exact pilot evidence."""
from __future__ import annotations

from pathlib import Path

from ivt.spec import RUNS, read, sha, stable
from real_eval.quality import generate

from . import graph_b1 as g


CHECK_JOB = "20261220T172646Z-gpu41-575e92c3334c4b40a9529807f5ad2984"
EXIT_LOCK = "c5e7ad60b7397a876314961ba3472f8007f834185ffafeb85cc65101f3cab0f7"
SUMMARY_LOCK = "775da4d85d0d9c24362418f783a825f25d8f027c1ab5980e86b8e89bac0a90da"
ENGINE_LOCK = "451725091a33a6b9b453323cc3cd1a81968d4304a6a35f3116c86717ef7beff5"


def proof(host_sha, calibration_sha):
    root = RUNS / "E002/real-jobs" / CHECK_JOB
    receipt, result = root/"exit.json", root/"output/summary.json"
    if sha(receipt) != EXIT_LOCK or sha(result) != SUMMARY_LOCK or sha(Path(g.__file__)) != ENGINE_LOCK:
        raise ValueError("The graph implementation or its pinned validation receipt changed")
    status, validation = read(receipt), read(result)
    if (status["rc"] or status["conflict"] or status["peak"] >= g.MAX_DEVICE_BYTES
            or status["files"]["output/summary.json"] != [result.stat().st_size, SUMMARY_LOCK]
            or validation["mode"] != "graph" or validation["code_sha256"] != ENGINE_LOCK
            or validation["host_sha256"] != host_sha or validation["calibration_sha256"] != calibration_sha
            or validation["pilot"]["run_id"] != g.PILOT or validation["pilot"]["launcher_sha256"] != g.PILOT_EXIT
            or validation["counts"] != g.COUNTS or validation["exact_rows"] != sum(g.COUNTS.values())
            or validation["graph"]["routes"].get("graph", 0) <= 0):
        raise ValueError("Require verified exact B1 replay and a clean device allocation")
    return dict(job=CHECK_JOB, exit_sha256=EXIT_LOCK, validation_sha256=SUMMARY_LOCK,
                engine_sha256=ENGINE_LOCK, adapter_sha256=sha(Path(__file__)))


class CheckedReplay:
    """Keep preparation and Host.result on the unmodified model. Recheck new lengths eagerly."""

    def __init__(self, host):
        self.host = host
        self.engine = g.GraphB1(host)
        self.options = host.options
        self.result = host.result
        self.answer = self.engine.answer
        self.checked = set()

    def generate(self, prompt, stim, keep):
        before = self.engine.routes["graph"]
        answer = generate(self, prompt, stim, keep, "last")
        key = (stim.kind, answer["text_n"], answer["k"])
        if self.engine.routes["graph"] > before and key not in self.checked:
            comparison = generate(self.host, prompt, stim, keep, "last")
            if stable(answer) != stable(comparison):
                raise ValueError(f"Graph changed the eager-host result for layout {key}")
            self.checked.add(key)
            self.engine.sample_memory()
        return answer

    def stats(self):
        self.engine.sample_memory()
        return dict(routes=dict(self.engine.routes), captures=self.engine.captures,
                    eager_layouts=sorted(self.checked), peak_device_bytes=self.engine.peak_device_bytes,
                    allocator_ceiling=self.engine.allocator_ceiling,
                    capture_seconds=self.engine.capture_seconds)


def verify(stats, images, peak):
    counts = stats["routes"]
    expected = sum(row["initial"]+row["repeats"] for row in images)
    if (sum(counts.values()) != expected or counts.get("graph", 0) <= 0 or not stats["eager_layouts"]
            or max(peak, stats["peak_device_bytes"]) >= g.MAX_DEVICE_BYTES):
        raise ValueError("Incomplete or over-budget graph run")
