"""E003 single-card timing health. Import and offline verification do not load NVML."""
from collections import Counter
import math
import os
import time

REJECT = 8 | 32 | 64 | 128
THERMAL = ("sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown")
COUNTERS = (*THERMAL, "sw_power_cap")
OPTIONAL = ("graphics_pids", "limit_mw", "memclock", "utilization", "load1")


class HealthError(ValueError):
    """Attach the reason and available evidence for the failed-attempt record."""
    def __init__(self, reason, **details):
        self.summary = dict(status="rejected", reason=reason, **details)
        super().__init__(reason, details)


def identity(uuid, pid):
    if not isinstance(uuid, str) or not uuid.startswith("GPU-") or type(pid) is not int or pid <= 0:
        raise HealthError("invalid assignment")


def _counters(probe):
    # This E001 method only needs .uid. Import once at the first job boundary,
    # outside warm-up and measured requests. Its four fields match E004 Watch.
    from ivt.timing import Watch, THERMAL as previous, REJECT as mask
    if previous != THERMAL or mask != REJECT:
        raise HealthError("historical counter specification changed")
    return Watch.counters(probe)


class Health:
    """Construct after CUDA context creation. Use one instance per timing job."""

    def __init__(self, assigned_uuid, pid, *, nv=None, counter_reader=_counters):
        identity(assigned_uuid, pid)
        if pid != os.getpid():
            raise HealthError("timing PID mismatch")
        if nv is None:
            import pynvml as nv
        self.uid = assigned_uuid
        self.pid = pid
        self.nv = nv
        self.reader = counter_reader
        self.seq = 0
        self.h = None
        nv.nvmlInit()
        try:
            self.h = nv.nvmlDeviceGetHandleByUUID(self.uid)
        except Exception:
            nv.nvmlShutdown()
            raise

    def close(self):
        if self.h is not None:
            self.h = None
            self.nv.nvmlShutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _optional(self, method, *args):
        try:
            return method(self.h, *args)
        except (self.nv.NVMLError_NotSupported, self.nv.NVMLError_FunctionNotFound):
            return None

    def sample(self, counters=False):
        """Snapshot outside the timed interval. Only the two bookends request counters."""
        nv, h = self.nv, self.h
        if h is None or self.pid != os.getpid():
            raise HealthError("closed or inherited sampler")
        try:
            uid = nv.nvmlDeviceGetUUID(h)
            if isinstance(uid, bytes):
                uid = uid.decode("ascii")
            compute = sorted({int(p.pid) for p in nv.nvmlDeviceGetComputeRunningProcesses(h)})
            peers = self._optional(nv.nvmlDeviceGetGraphicsRunningProcesses)
            graphics = None if peers is None else sorted({int(p.pid) for p in peers})
            occupied = sorted(set(compute).union(graphics or ()))
            if uid != self.uid or compute != [self.pid] or occupied != compute:
                raise HealthError("exclusive device lost", seq=self.seq, uuid=uid, pid=self.pid,
                                  compute_pids=compute, graphics_pids=graphics, utc=time.time())
            util = self._optional(nv.nvmlDeviceGetUtilizationRates)
            row = dict(seq=self.seq, uuid=uid, index=nv.nvmlDeviceGetIndex(h), pid=self.pid,
                       compute_pids=compute, graphics_pids=graphics, pids=occupied,
                       memory=nv.nvmlDeviceGetMemoryInfo(h).used,
                       temperature=nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
                       sm=nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                       memclock=self._optional(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_MEM),
                       power_mw=nv.nvmlDeviceGetPowerUsage(h),
                       limit_mw=self._optional(nv.nvmlDeviceGetEnforcedPowerLimit),
                       utilization=None if util is None else util.gpu,
                       reasons=int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)),
                       load1=os.getloadavg()[0], utc=time.time(), mono_ns=time.monotonic_ns(),
                       counters=self.reader(self) if counters else None)
        except HealthError:
            raise
        except Exception as exc:
            raise HealthError("sample unavailable", seq=self.seq, error=repr(exc)) from exc
        self.seq += 1
        return row


def _integer(x, minimum=0):
    return type(x) is int and minimum <= x < 2**63


def verify(samples, assigned_uuid, pid, *, expected_requests=None, policy=None):
    """Check an entire job in acquisition order, including all warm-up requests."""
    identity(assigned_uuid, pid)
    rows = list(samples)
    count = len(rows)
    if count < 4 or count % 2 or (expected_requests is not None and
                                 (not _integer(expected_requests, 1) or count != 2*expected_requests + 2)):
        raise HealthError("missing request boundaries", readings=count, expected_requests=expected_requests)
    last = -1
    missing = Counter()
    reasons = Counter()
    flags = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not _integer(r.get("seq")) or r["seq"] != i:
            raise HealthError("missing or reordered sample", seq=i)
        if (r.get("uuid") != assigned_uuid or r.get("pid") != pid or not _integer(r.get("index"))
                or r["index"] != rows[0]["index"]):
            raise HealthError("device or process changed", seq=i)
        if (r.get("pids") != [pid] or r.get("compute_pids") != [pid]
                or r.get("graphics_pids") not in (None, [], [pid])):
            raise HealthError("occupancy changed", seq=i, pids=r.get("pids"))
        for k in ("mono_ns", "temperature", "power_mw", "memory", "sm", "reasons"):
            if not _integer(r.get(k), 0 if k == "reasons" else 1):
                raise HealthError("invalid mandatory reading", seq=i, field=k)
        if (r["mono_ns"] <= last or type(r.get("utc")) not in (float, int)
                or not math.isfinite(r["utc"]) or r["utc"] <= 0):
            raise HealthError("invalid sample time", seq=i)
        last = r["mono_ns"]
        missing.update(k for k in OPTIONAL if r.get(k) is None)
        reasons[str(r["reasons"])] += 1
        if r["reasons"] & REJECT:
            flags.append(i)
        if i in (0, count-1):
            c = r.get("counters")
            if not isinstance(c, dict) or not all(_integer(c.get(k)) for k in COUNTERS):
                raise HealthError("missing or invalid counters", seq=i)
        elif r.get("counters") is not None:
            raise HealthError("unexpected counter sample inside request sequence", seq=i)

    delta = {k: rows[-1]["counters"][k] - rows[0]["counters"][k] for k in COUNTERS}
    if min(delta.values()) < 0:
        raise HealthError("counter reset", delta_us=delta)
    stats = dict(uuid=assigned_uuid, index=rows[0]["index"], pid=pid, samples=count,
                 requests=count//2-1, optional_missing=dict(missing), reasons=dict(reasons),
                 flags=len(flags), first_flag=flags[0] if flags else None,
                 sw_cap_samples=sum(bool(r["reasons"] & 4) for r in rows), delta_us=delta,
                 max_temp=max(r["temperature"] for r in rows), min_sm=min(r["sm"] for r in rows),
                 max_sm=max(r["sm"] for r in rows), max_power_mw=max(r["power_mw"] for r in rows),
                 max_memory_sampled=max(r["memory"] for r in rows))
    if policy == "paired-events-v1":
        # All complete, exclusive pairs are primary. Event sensitivity uses whole pairs.
        return dict(status="accepted", policy=policy, thermal_delta=bool(any(delta[k] for k in THERMAL)), **stats)
    if policy is not None:
        raise HealthError("unknown timing policy", policy=policy)
    if flags or any(delta[k] for k in THERMAL):
        raise HealthError("hardware slowdown, thermal or power brake", **stats)
    return dict(status="accepted", **stats)
