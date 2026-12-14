"""Wall time with synchronization. Primary runs never install hooks or enable a profiler."""

from __future__ import annotations
import os, sys, random, time, fcntl, json, gzip, gc, shutil, platform
from contextlib import contextmanager
import pynvml as nv
import subprocess
from shared.engine import *
from shared.jobs import prepared
from shared.evidence import raw_rows


class Watch:
    def __init__(self, uuid):
        nv.nvmlInit()
        self.h = nv.nvmlDeviceGetHandleByUUID(uuid)
        self.uuid = uuid
        assert nv.nvmlDeviceGetUUID(self.h) == uuid

    def counters(self):
        names = [
            "sw_thermal_slowdown",
            "hw_thermal_slowdown",
            "hw_power_brake_slowdown",
            "sw_power_cap",
        ]
        query = ",".join("clocks_event_reasons_counters." + k for k in names)
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", self.uuid, "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            text=True,
            timeout=30,
        )
        return dict(zip(names, map(int, raw.strip().split(",")), strict=True))

    def read(self):
        h = self.h
        procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
        try:
            procs += nv.nvmlDeviceGetGraphicsRunningProcesses(h)
        except nv.NVMLError_NotSupported:
            pass
        pids = sorted({int(p.pid) for p in procs})
        first_read = pids
        if pids != [os.getpid()]:
            time.sleep(0.4)
            pids2 = {int(p.pid) for p in nv.nvmlDeviceGetComputeRunningProcesses(h)}
            try:
                pids2.update(int(p.pid) for p in nv.nvmlDeviceGetGraphicsRunningProcesses(h))
            except nv.NVMLError_NotSupported:
                pass
            if pids2 != {os.getpid()} or any(
                Path(f"/proc/{p}").exists() for p in pids if p != os.getpid()
            ):
                raise RuntimeError(f"Occupancy changed {self.uuid} {pids} {pids2} {os.getpid()}")
            pids = sorted(pids2)
        return dict(
            pids=pids,
            initial_pids=first_read,
            memory=nv.nvmlDeviceGetMemoryInfo(h).used,
            temperature=nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            sm=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
            memclock=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
            power_mw=nv.nvmlDeviceGetPowerUsage(h),
            limit_mw=nv.nvmlDeviceGetEnforcedPowerLimit(h),
            reasons=int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)),
            utilization=nv.nvmlDeviceGetUtilizationRates(h).gpu,
            load1=os.getloadavg()[0],
            utc=time.time(),
        )


class Clock:
    def __init__(self, segments):
        self.segments = segments
        self.wall = {}
        self.events = {}
        self.note_original = False

    def mark(self, key):
        if self.segments:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            self.events[key] = e
        torch.cuda.synchronize()
        self.wall[key] = time.perf_counter_ns()

    def begin(self, name):
        self.mark(name + "_a")

    def finish(self, name):
        self.mark(name + "_b")

    @contextmanager
    def section(self, name):
        self.begin(name)
        try:
            yield
        finally:
            self.finish(name)

    def segment(self, name):
        return self.section(name) if self.segments else nullcontext()

    def duration(self, left, right, event=False):
        if event:
            return self.events[left].elapsed_time(self.events[right])
        return (self.wall[right] - self.wall[left]) * 1.0e-6

    def summarize(self, event=False):
        def elapsed(k):
            return self.duration(k + "_a", k + "_b", event) if k + "_a" in self.wall else 0.0

        router = elapsed("routing")
        vision = elapsed("vision")
        return dict(
            process=elapsed("prepare") - vision,
            vision=vision,
            routing=router,
            lm=elapsed("prefill") - router,
            projection=elapsed("projection"),
            decode=self.duration("first", "end", event),
            ttft=self.duration("start", "first", event),
            end=self.duration("start", "end", event),
        )


@torch.inference_mode()
def trial(engine, s, im, l, fixed, segments, watch):
    a = spec(l)
    clk = Clock(segments)
    before = watch.read()
    handles = []
    if segments and a.mode == "C":
        # The release contains its own selector. Split out extraction, CPU
        # allocation, gathering, and the corresponding post-gather mask setup.
        handles.append(engine.lm.layers[0].register_forward_hook(lambda m, x, y: clk.begin("routing")))
        handles.append(
            engine.lm.layers[1].register_forward_pre_hook(lambda m, x: clk.finish("routing"))
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    try:
        clk.mark("start")
        with clk.segment("prepare"):
            p, _, _ = engine.prepare(s, im, a, trace=False, meter=clk)
        with clk.segment("prefill"):
            f, _ = engine.prefill(s, p, a, trace=False, meter=clk, live_blocks=True)
        if segments:
            shape0, pre_bytes = cache_evidence(f.cache, engine.layers, f.pruned_sequence_length)
        res = engine.decode(f, s, fixed=fixed, meter=clk, trace=False)
    finally:
        for h in handles:
            h.remove()
    end = watch.read()
    nt = res["nt"]
    assert nt >= 1 and (not fixed or nt == fixed)
    total = f.pruned_sequence_length
    assert total == p.input_ids.shape[1] - a.n + a.k
    shapes, nbytes = cache_evidence(f.cache, engine.layers, total + nt - 1)
    width = shapes[0][0] * shapes[0][1] * shapes[0][3] * 4
    assert all(x == shapes[0] for x in shapes)
    elapsed = dict(
        ttft=clk.duration("start", "first"),
        e2e=clk.duration("start", "end"),
        tpot=clk.duration("first", "last") / (nt - 1) if nt > 1 else None,
    )
    if "candidates" in clk.wall:
        elapsed["decision"] = clk.duration("start", "candidates")
    if segments:
        assert pre_bytes == total * width * engine.layers
        elapsed.update(
            wall_parts=clk.summarize(), event_parts=clk.summarize(True), prefill_shapes=shape0
        )
    peak = torch.cuda.max_memory_allocated()
    reserve = torch.cuda.max_memory_reserved()
    return dict(
        **res,
        **elapsed,
        before=before,
        after=end,
        source=s["source"],
        id=s["id"],
        sha=s["sha256"],
        arm=l,
        index=a.k,
        visual=a.n,
        text=p.input_ids.shape[1] - a.n,
        rows=total,
        cache_final=nbytes,
        kv_shape=shapes[0],
        cache_prompt=total * width * engine.layers,
        peak=peak,
        reserved=reserve,
        nvml=max(before["memory"], end["memory"]),
        gpu=watch.uuid,
        pid=os.getpid(),
        scale=engine.scale,
        empty=not bool(res["raw"].strip()),
    )


def schedule(t, table):
    labels = t["labels"]
    if t["cohort"] == "iso":
        g = t["group"]
        warm = []
        timed = []
        for typ in ("reading", "defect"):
            rows = table["iso"][typ]
            warm.extend((typ, s) for s in rows["warm"][:5])
            timed.extend((typ, s) for s in rows["timed"][g::8])
        assert len(timed) == 12 and len(warm) == 10
        for phase, rows in [(-1, warm), (0, timed), (1, list(reversed(timed)))]:
            for j, (typ, s) in enumerate(rows):
                off = ((len(timed) - j - 1 if phase == 1 else j) + g) % len(labels)
                ls = labels[off:] + labels[:off]
                if phase == 1:
                    ls = ls[::-1]
                for k, l in enumerate(ls):
                    yield typ, s, phase, j, k, phase < 0, 0, l
    else:
        typ = t["task"]
        rows = table["real"][typ]
        for p in t["protocols"]:
            phase = p["phase"]
            fixed = p["fixed"]
            for warm, count in [(True, p["warm"]), (False, p["count"])]:
                batch = rows["fixed"] * count if fixed else rows["warm" if warm else "timed"]
                assert len(batch) == count
                for j, s in enumerate(batch[::-1] if phase else batch):
                    # Reverse the order of both images and arms on the repeat.
                    # A fixed-image block has no image order to reverse.
                    # Reverse its initial method at the same iteration instead.
                    original = count - j - 1 if phase and not fixed else j
                    labels_ = labels if (phase + original) % 2 == 0 else labels[::-1]
                    for k, l in enumerate(labels_):
                        yield typ, s, phase, j, k, warm, fixed, l


def evaluate(engine, t, table, index, watch, suite, output):
    # Decode and verify all images outside the measured interval.
    seq = list(schedule(t, table))
    assert len(seq) == t["predictions"]
    images = {}
    prefix = {}
    for _, item, *_ in seq:
        sid = item["id"]
        s = index[sid]
        assert (
            s["sha256"] == item["sha"] and s["gold"] == item["truth"] and s["group_id"] == item["group"]
        )
        assert (s["split"] == "dev" and s["pilot"]) if suite == "iso" else s["split"] == "test"
        if sid not in images:
            images[sid] = pixels(s)
    torch.cuda.empty_cache()
    gc.collect()
    start = time.time()
    with gzip.open(output, "wt", compresslevel=1) as log:
        for n, (typ, item, phase, j, k, warm, fixed, l) in enumerate(seq):
            sid = item["id"]
            s = index[sid]
            row = trial(engine, s, images[sid], l, fixed, suite == "segments", watch)
            row.update(
                task=typ, phase=phase, iteration=j, order=k, warm=warm, fixed=fixed, job=t["name"]
            )
            # Same greedy prefix on every visit, including artificially extended runs.
            ids = row["generated_ids"]
            past = prefix.get((l, sid), [])
            count = min(len(ids), len(past))
            assert past[:count] == ids[:count], (l, sid, ids, past)
            if len(ids) > len(past):
                prefix[l, sid] = ids
            log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if n % 20 == 0 or n + 1 == len(seq):
                log.flush()
                print(
                    "progress",
                    time.time(),
                    t["name"],
                    n + 1,
                    len(seq),
                    sid,
                    l,
                    fixed,
                    round(row["ttft"], 3),
                    row["after"]["temperature"],
                    flush=True,
                )
    return start


def main():
    run, attempt = map(Path, sys.argv[1:3])
    cfg = load(run / "config.json")
    sig = digest(run / "config.json")
    assert sig == os.environ["CONFIG_LOCK"]
    for f, h in cfg["files"].items():
        assert digest(R / f) == h
    for f, h in cfg["code"].items():
        assert digest(run / "snapshot" / f) == h
    assert torch.cuda.device_count() == 1 and Path(__file__).resolve().parent == run / "snapshot/bench"
    suite = cfg["suite"]
    engine = Engine(cfg["scale"])
    uuid = os.environ["CUDA_VISIBLE_DEVICES"]
    watch = Watch(uuid)
    print("system", watch.read(), list(os.sched_getaffinity(0)), platform.platform(), flush=True)
    table = load(R / "inputs/timing.json")
    index = {s["id"]: s for d in IND for s in load(manifest(d))}
    for t in cfg["jobs"]:
        if (run / "cancel").exists() or time.time() > cfg["deadline"] - 2400:
            break
        key = t["name"]
        path = run / "outputs"
        done = path / (key + ".done")
        if done.is_file():
            continue
        with (path / (key + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if done.is_file():
                continue
            dest = path / (key + ".jsonl.gz")
            assert not dest.exists()
            partial = attempt / (key + "." + str(os.getpid()) + ".partial")
            print("start", key, time.time(), flush=True)
            counters_before = watch.counters()
            start = evaluate(engine, t, table, index, watch, suite, partial)
            counters_after = watch.counters()
            count = 0
            for a, b in zip(raw_rows(partial), schedule(t, table), strict=True):
                typ, item, phase, j, k, warm, fixed, l = b
                assert (
                    a["id"],
                    a["arm"],
                    a["phase"],
                    a["iteration"],
                    a["order"],
                    a["fixed"],
                    a["warm"],
                ) == (item["id"], l, phase, j, k, fixed, warm)
                count += 1
            assert count == t["predictions"]
            partial.replace(dest)
            atomic(
                done,
                dict(
                    key=key,
                    counters_before=counters_before,
                    counters_after=counters_after,
                    sha=digest(dest),
                    bytes=dest.stat().st_size,
                    config=sig,
                    count=count,
                    start=start,
                    end=time.time(),
                    uuid=uuid,
                    pid=os.getpid(),
                    attempt=attempt.name,
                    affinity=list(os.sched_getaffinity(0)),
                ),
            )
            print("done", key, time.time(), flush=True)


if __name__ == "__main__":
    main()
