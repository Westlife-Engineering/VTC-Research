"""Synchronized B1 timings and a separate, instrumented cost decomposition."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import gc
import gzip
import os
from pathlib import Path
import subprocess
import time

import pynvml as nv
import torch

from .model import Host
from .quality import ARMS, COLUMNS, manifest, public_timing
from .route import Arm, Selector
from .spec import BANKS, PROMPT, RUNS, SIZES, digest, put, read, sha, stable, verified_image

THERMAL = ("sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")
REJECT = 8 | 32 | 64 | 128
FREE_COMPARE = tuple(a for a in ARMS if a.method != "full")
HIST_COMPARE = (*FREE_COMPARE, *(Arm(m, d) for m in ("prefix", "vs_fast", "vs_mean", *BANKS) for d in (3, 8)),
                *(Arm("resize", scale=r) for r in SIZES))
ALL = {a.name: a for a in HIST_COMPARE}
assert len(ALL) == len(HIST_COMPARE)


class Meter:
    """Synchronous, mutually exclusive wall intervals. Never used in the primary timing process."""
    def __init__(self):
        self.spans = defaultdict(float)
        self.open = False

    @contextmanager
    def segment(self, key):
        assert not self.open
        self.open = True
        torch.cuda.synchronize()
        begin = time.perf_counter()
        yield
        torch.cuda.synchronize()
        self.spans[key] += (time.perf_counter() - begin) * 1000
        self.open = False


class Watch:
    def __init__(self):
        nv.nvmlInit()
        self.uid = os.environ["IVT_GPU"]
        self.h = nv.nvmlDeviceGetHandleByUUID(self.uid)
        assert nv.nvmlDeviceGetUUID(self.h) == self.uid

    def counters(self):
        names = (*THERMAL, "sw_power_cap")
        query = ",".join("clocks_event_reasons_counters." + n for n in names)
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", self.uid, "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            text=True, timeout=30)
        return dict(zip(names, map(int, raw.strip().split(",")), strict=True))

    def read(self):
        h = self.h
        pids = {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)}
        pids.update(p.pid for p in nv.nvmlDeviceGetGraphicsRunningProcesses(h))
        if pids != {os.getpid()}:
            raise RuntimeError(f"Exclusive occupancy lost on {self.uid} {pids}")
        return dict(pid=os.getpid(), temp=nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                    sm=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                    memclock=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
                    power=nv.nvmlDeviceGetPowerUsage(h), limit=nv.nvmlDeviceGetEnforcedPowerLimit(h),
                    reasons=int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)),
                    gpu_mem=nv.nvmlDeviceGetMemoryInfo(h, nv.nvmlMemory_v2).used, utc=time.time())


def groups(dataset):
    if dataset.startswith("public"):
        rows, warm = public_timing(manifest())
        lock = read(RUNS / "mmad/lock.json")
        assert [r["id"] for r in rows] == lock["timing"]["images"]
        assert [r["id"] for r in warm] == lock["timing"]["warm_images"]
        if dataset != "public":
            rows = rows[int(dataset.split("-")[1])::4]
        return rows, warm
    rec = read(RUNS / "provenance/historical.json")
    if dataset == "legacy":
        return rec["timed"], rec["warm"]
    if dataset == "high":
        return rec["smoke"], rec["calwarm"]
    assert dataset == "cal"
    return rec["cal"], rec["calwarm"]


def prompts(data, warm):
    for r in data:
        if "questions" in r:
            for q in (r["questions"][:1] if warm else r["questions"]):
                yield r, q["id"], q["prompt"], "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(q["options"])]
        else:
            yield r, r["id"], PROMPT, ["Yes", "No"]


def pairs(job, fixed, phase, groups_in):
    """Both arms see each image consecutively. Reverse the complete order in phase one."""
    for is_warm, batch in ((True, groups_in[1]), (False, groups_in[0])):
        items = list(prompts(batch, is_warm))
        for j in range(len(items)):
            index = j if phase == 0 else len(items) - j - 1
            item = items[index]
            for slot in range(2):
                arm = (Arm("full"), job)[(index + phase + slot) % 2]
                yield dict(fixed=fixed, phase=phase, warm=is_warm, ordinal=j, slot=slot), arm, item


def pixels(rows):
    result = {}
    for r in rows:
        im = verified_image(r.get("image", r.get("image_path")), r["sha256"])
        ref = verified_image(r["reference"], r["reference_sha256"]) if "reference" in r else None
        result[r["id"]] = im, ref
    return result


@torch.inference_mode()
def trial(h, router, watch, im, ref, item, arm, projection, fixed, edge, segmented):
    r, qid, prompt, labels = item
    product = (r["source"], r["category"]) if arm.method in BANKS else None
    meter = Meter() if segmented else None
    stamp = {}
    before = watch.read()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    stamp["begin"] = time.perf_counter()
    p = h.prepare(im, prompt, arm, reference=ref, edge=edge, meter=meter)
    if meter is not None and arm.method not in BANKS and arm.divisor > 1:
        scope = meter.segment("select")
    else:
        scope = nullcontext()
    with scope:
        keep, info = router.pick(arm, p, product, meter=meter)
    generated = h.answer(p, keep, projection, fixed=fixed, limit=8 if ref else 32,
                         meter=meter, stamp=stamp)
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    after = watch.read()
    # Diagnostics run only after the synchronized last ID and the peak read.
    e2e = (stamp["end"] - stamp["begin"]) * 1e3
    ttft = (stamp["first"] - stamp["begin"]) * 1e3
    result = h.result(p, keep, generated, h.options(p, labels), fixed=fixed, detail=True)
    assert result["k"] == arm.count(result["n"])
    assert 0 < ttft <= e2e and (not fixed or result["nt"] == fixed)
    assert result["reference_n"] == (576 if ref else 0)
    if keep is not None:
        assert (keep.diff() > 0).all() and 0 <= keep[0] <= keep[-1] < len(p.query)
    if meter:
        assert not meter.open
        residual = e2e - sum(meter.spans.values())
        assert residual >= -1e-5
        result["parts"] = dict(**meter.spans, residual=residual)
    result.update(id=qid, image_id=r["id"], arm=arm.name, projection=projection, route=info,
                  before=before, after=after, start_alloc=baseline, peak=allocated, reserved=reserved,
                  transient=allocated - baseline, e2e=e2e, ttft=ttft, stamp=stamp)
    return result


def main(folder, dataset, candidate, projection, suite, lengths):
    assert not torch.autograd._profiler_enabled() and not torch.distributed.is_initialized()
    groups_in = groups(dataset)
    rows, warm = groups_in
    arm = ALL[candidate]
    edge = 1024 if dataset == "high" else 672
    if dataset.startswith("public"):
        assert arm in FREE_COMPARE and lengths == [0]
    if dataset == "high":
        assert arm.method == "prefix"
    if suite == "segments":
        assert lengths == [0] or arm.method == "prefix"
    contents = dict(dataset=dataset, candidate=candidate, projection=projection, lengths=lengths,
                    suite=suite, edge=edge, timed=[item[1] for item in prompts(rows, False)],
                    warm=[item[1] for item in prompts(warm, True)], groups_hash=digest(groups_in))
    assert len(contents["warm"]) == 10 and len(set(contents["timed"])) == len(contents["timed"])
    put(folder / "protocol.json", contents)
    gc.collect()
    h = Host()
    watch = Watch()
    t0 = time.monotonic()
    router = Selector([arm.method], h.device, [(r["source"], r["category"]) for r in rows + warm])
    preload = time.monotonic() - t0
    images = pixels(rows + warm)
    torch.cuda.empty_cache()
    gc.collect()
    gc.disable()
    t0 = time.time()
    rounds = 1 if suite == "segments" else 2
    status = {}
    count = 0
    with gzip.open(folder / "timing.jsonl.gz", "xt", compresslevel=1) as log:
        for fixed in lengths:
            start_counters = watch.counters()
            warnings = []
            start = time.time()
            for phase in range(rounds):
                for record, choice, item in pairs(arm, fixed, phase, groups_in):
                    im, ref = images[item[0]["id"]]
                    rec = trial(h, router, watch, im, ref, item, choice, projection, fixed,
                                edge, suite == "segments")
                    rec.update(record)
                    log.write(stable(rec) + "\n")
                    flags = (rec["before"]["reasons"] | rec["after"]["reasons"]) & REJECT
                    if flags:
                        warnings.append([count, flags])
                    count += 1
                    if count % 40 == 0 or count in (1, 20):
                        print("progress", fixed, phase, count, time.time() - t0, "s", flush=True)
                        log.flush()
            end_counters = watch.counters()
            delta = {k: end_counters[k] - start_counters[k] for k in end_counters}
            assert min(delta.values()) >= 0
            ok = not warnings and not any(delta[n] for n in THERMAL)
            status[str(fixed)] = dict(begin=start_counters, end=end_counters, delta=delta,
                                      warnings=warnings, clean=ok, wall=time.time()-start)
            put(folder / f"health-{fixed}.json", status[str(fixed)])
    put(folder / "summary.json", dict(rows=count, pid=os.getpid(), gpu=watch.uid,
                                      duration=time.time()-t0, status=status, router_load=preload))
    print("complete", count, "clean", [k for k, v in status.items() if v["clean"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("dataset", choices=("cal", "legacy", "high", "public", *(f"public-{j}" for j in range(4))))
    parser.add_argument("candidate", choices=list(ALL))
    parser.add_argument("projection", choices=COLUMNS)
    parser.add_argument("suite", choices=("wall", "segments"))
    parser.add_argument("lengths", type=int, choices=(0, 1, 8), nargs="+")
    a = parser.parse_args()
    try:
        main(**vars(a))
    except torch.cuda.OutOfMemoryError:
        put(a.folder / "oom.json", dict(peak=torch.cuda.max_memory_allocated(),
                                      reserved=torch.cuda.max_memory_reserved()))
        raise
