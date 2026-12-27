"""Offline E003 audit of rejected timing attempts. Never starts a sampler or accepts a run."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

import health
from timing_abort import fail_on_flag


E = Path(__file__).resolve().parent
SHARD = "attempt-001/shard-00/"
POOLS = {"scale": 52, "latency_A": 200}
MASK = 232
IDLE = 500_000_000
EARLY = "instantaneous hardware, thermal or power-brake flag"
FULL = "hardware slowdown, thermal or power brake"


class _Mismatch(ValueError):
    """Safe, local error code without private row contents."""


def _require(ok, message):
    if not ok:
        raise _Mismatch(message)


def _digest(x):
    return sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def _slot(cfg, j):
    """Reconstruct zero-based pass, image slot and arm without reading a manifest."""
    arms = cfg["arms"]
    i, a = divmod(j, len(arms))
    n = POOLS[cfg["pool"]]
    if i < 10:
        phase, index = -1, i
    elif i < 10+n:
        phase, index = 0, i-10
    else:
        phase, index, a = 1, 2*n+9-i, len(arms)-1-a
    return phase, index, arms[(a+index) % len(arms)]


def _trigger(cfg, seq, expected):
    if seq in (0, 2*expected+1):
        return dict(boundary="opening" if seq == 0 else "closing")
    j = (seq-1)//2
    phase, _, arm = _slot(cfg, j)
    return dict(boundary="before" if seq % 2 else "after", request=j, pass_id=phase,
                load="warm" if phase == -1 else cfg["pool"], planned_arm=arm)


def _health(out, cfg, rows, failure):
    uid, pid, index = out["uuid"], out["pid"], out["index"]
    n = len(cfg["arms"])*(10+2*POOLS[cfg["pool"]])
    last = len(rows)-1
    _require(0 <= last <= 2*n+1 and health.REJECT == MASK, "health length or mask")
    flags, gaps, no_graphics = [], [], 0
    for i, v in enumerate(rows):
        _require(type(v["seq"]) is int and v["seq"] == i, "health sequence")
        _require((v["uuid"], v["pid"], v["index"]) == (uid, pid, index), "health identity")
        _require(v["compute_pids"] == v["pids"] == [pid] and v["graphics_pids"] in (None, [], [pid]),
                 "worker occupancy")
        no_graphics += v["graphics_pids"] is None
        for k in ("mono_ns", "temperature", "memory", "power_mw", "sm", "reasons"):
            _require(type(v[k]) is int and v[k] >= (0 if k == "reasons" else 1), "invalid health "+k)
        _require(math.isfinite(v["utc"]) and v["utc"] > 0, "invalid UTC")
        if i:
            _require(v["utc"] > rows[i-1]["utc"], "non-increasing UTC clock")
            gap = v["mono_ns"] - rows[i-1]["mono_ns"]
            _require(gap > 0, "non-increasing monotonic clock")
            if i % 2 and i < 2*n+1:
                gaps.append(gap)
        if i in (0, 2*n+1):
            _require(all(type(v["counters"][k]) is int and v["counters"][k] >= 0
                         for k in health.COUNTERS), "invalid counter boundary")
        else:
            _require(v["counters"] is None, "unexpected counters")
        if v["reasons"] & MASK:
            flags.append(i)
    out["checked"].append("health_sequence_identity_compute_pid")
    if no_graphics:
        out["unknown"].append("graphics_pids_missing")
    else:
        out["checked"].append("graphics_pids")
    out["health"] = dict(samples=len(rows), flags=len(flags), first_flag=flags[0] if flags else None,
                         histogram=dict(Counter(str(v["reasons"]) for v in rows)),
                         sw_cap_samples=sum(bool(v["reasons"] & 4) for v in rows),
                         graphics_missing=no_graphics, max_temp=max(v["temperature"] for v in rows))
    idle = cfg.get("idle_before_ns", 0)
    short = sum(g < idle for g in gaps)
    out["gaps"] = dict(required_ns=idle, observed=len(gaps), min_ns=min(gaps, default=None),
                       max_ns=max(gaps, default=None), short=short)
    if short:
        out["issues"].append("short_cadence_gap")
    elif not gaps:
        out["unknown"].append("no_opening_gap")
    else:
        out["checked"].append("observed_boundary_gaps")
    end = last == 2*n+1
    counters = rows[0]["counters"]
    delta = {k: rows[-1]["counters"][k]-counters[k] for k in health.COUNTERS} if end else None
    out["counter"] = dict(initial_us=counters, final_us=rows[-1]["counters"] if end else None, delta_us=delta)
    out["rejection_basis"] = dict(mask=MASK, instantaneous=bool(flags),
                                  cumulative=[k for k in health.THERMAL if delta[k] > 0] if end else None)
    if not end:
        out["unknown"].append("no_closing_counter")
    elif min(delta.values()) < 0:
        out["issues"].append("counter_reset")
    else:
        out["checked"].append("bookend_counter_delta")
    if flags:
        v = rows[flags[0]]
        out["trigger"] = dict(_trigger(cfg, v["seq"], n), seq=v["seq"], reasons=v["reasons"],
                              masked=v["reasons"] & MASK, temperature=v["temperature"],
                              sm=v["sm"], power_mw=v["power_mw"], utilization=v.get("utilization"))
    else:
        out["trigger"] = dict(boundary="counter_only", seq=None)
    early = failure["reason"] == EARLY
    out["mode"] = "fail_fast" if early else "full_sequence"
    _require(failure["status"] == "rejected" and failure["reason"] in (EARLY, FULL), "failure type")
    if early:
        _require(flags == [last], "did not stop at first flag")
    else:
        _require(end and (flags or any(delta[k] > 0 for k in health.THERMAL)), "no full rejection evidence")
    try:
        if early:
            fail_on_flag(rows[-1])
        else:
            health.verify(rows, uid, pid, expected_requests=n)
    except health.HealthError as exc:
        _require(exc.summary == failure, "failure summary differs")
    else:
        raise _Mismatch("rejection not reproducible")
    completed = min(last//2, n)
    unwritten = int(early and last > 0 and last % 2 == 0)
    out["requests"] = dict(planned=n, completed_inferred=completed, completed_warm=min(completed, 10*len(cfg["arms"])),
                           completed_test=max(0, completed-10*len(cfg["arms"])), post_flag_unwritten=unwritten)
    out["checked"].append("rejection_reproduced")
    return completed-unwritten


def _requests(out, cfg, rows, warm, test, logged, plan):
    boundary = 10*len(cfg["arms"])
    out["requests"].update(warm=len(warm), test=len(test))
    _require(len(warm) == min(boundary, logged) and len(test) == max(0, logged-boundary),
             "request file counts")
    ids, order = {}, []
    for j, v in enumerate(warm+test):
        phase, index, arm = _slot(cfg, j)
        role = "latency_warm" if phase == -1 else "A" if cfg["pool"] == "latency_A" else "scale"
        _require((v["request"], v["pass_id"], v["arm"], v["role"], v["uuid"], v["pid"])
                 == (j, phase, arm, role, out["uuid"], out["pid"]), "request order or identity")
        before, after = 2*j+1, 2*j+2
        _require((v["before"], v["after"]) == (before, after)
                 and rows[before]["mono_ns"] <= v["start_ns"] < v["end_ns"] <= rows[after]["mono_ns"],
                 "request does not match boundaries")
        sample = (v["id"], v["sha256"])
        _require(ids.setdefault((role, index), sample) == sample, "inconsistent within-slot identity")
        order.append((phase, v["id"], arm))
    _require(len({s[0] for s in ids.values()}) == len(ids), "duplicate image slot")
    if logged:
        out["checked"].append("request_prefix_order_boundaries")
    else:
        out["unknown"].append("no_persisted_requests")
    if logged == out["requests"]["planned"]:
        _require(_digest(order) == plan, "complete plan digest")
        out["checked"].append("complete_plan_digest")
    else:
        out["unknown"].append("complete_plan_not_observed")


def _telemetry(out, log, rows):
    if not log:
        out["unknown"].append("missing_external_telemetry")
        return
    inside, active, other, interference = 0, 0, 0, 0
    previous = None
    for v in log:
        cards = [g for g in v["devices"] if g["uuid"] == out["uuid"]]
        _require(v["live"] == [0] and len(cards) == 1 and cards[0]["index"] == out["index"],
                 "wrong telemetry device or shard")
        pids = set(cards[0]["pids"])
        t = datetime.fromisoformat(v["utc"])
        _require(t.tzinfo is not None and (previous is None or t > previous), "telemetry UTC")
        previous = t
        in_window = rows[0]["utc"] <= t.timestamp() <= rows[-1]["utc"]
        inside += in_window
        active += int(in_window and out["pid"] in pids)
        other += int(in_window and any(g["pids"] for g in v["devices"] if g["uuid"] != out["uuid"]))
        interference += int(bool(v["interference"] or pids-{out["pid"]}))
    out["telemetry"] = dict(samples=len(log), during_health=inside, with_worker=active,
                            other_devices_busy_samples=other, interference_samples=interference)
    if interference:
        out["issues"].append("external_interference")
    elif not inside or active != inside:
        out["unknown"].append("external_worker_coverage")
    else:
        out["checked"].append("external_occupancy_samples")


def _policy(out, cfg):
    uid = out["uuid"]
    blocked, ranked = cfg.get("rejected_devices", []), cfg.get("device_priority")
    if ranked is None:
        _require(out["tag"] == "T00" and not blocked, "missing device priority")
    else:
        _require(len(blocked+ranked) == len(set(blocked+ranked)) == 8 and uid in ranked,
                 "device partition or eligibility")
        if "device_basis" in cfg:
            basis = cfg["device_basis"]
            _require(ranked == basis["priority"] and set(basis["summary"]) == set(ranked+blocked)
                     and all(v["excluded"] == (u in blocked) for u,v in basis["summary"].items())
                     and basis["summary"][uid]["index"] == out["index"], "device basis")
    out["device_policy"] = dict(excluded=blocked, priority=ranked,
                                rank=ranked.index(uid)+1 if ranked else None)
    out["checked"].append("configured_device_eligibility")
    out["unknown"].append("alternative_devices_at_dispatch")


def _read(out, key, path, *, columns=None, optional=False):
    """Hash the same bytes that are parsed. No predictions are returned to callers."""
    if optional and not path.exists():
        out["hashes"][key] = None
        return []
    if columns is None:
        raw = path.read_bytes()
        out["hashes"][key] = sha256(raw).hexdigest()
        return json.loads(raw)
    h, rows = sha256(), []
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            record = json.loads(line)
            rows.append({k: record[k] for k in columns} if columns else record)
    out["hashes"][key] = h.hexdigest()
    return rows


def _inspect(out, base):
    tag = out["tag"]
    frozen = _read(out, "queue", base/"queue"/(tag+".json"))
    run, cfg = frozen["run_id"], frozen["config"]
    _require(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-gpu41-[a-f0-9]{32}", run), "run id")
    root = base/"runs"/run
    work = root/SHARD
    out.update(run_id=run, config_hash=frozen["config_hash"], pool=cfg["pool"],
               protocol="paced" if tag.startswith("TC") else "continuous")
    _require(cfg["name"] == tag and cfg["stage"] == "latency" and cfg["pool"] in POOLS
             and cfg["samples"] == ["latency_warm", cfg["pool"]]
             and cfg["pool"] == ("latency_A" if tag.startswith("T01") else "scale")
             and cfg["max_workers"] == 1 and cfg["warmup"] == 10 and cfg["passes"] == 2
             and cfg["arms"] and len(cfg["arms"]) == len(set(cfg["arms"])), "protocol")
    if tag.startswith("TC"):
        _require(cfg["idle_before_ns"] == IDLE and cfg["cadence_record"] == "records/T-cadence.md",
                 "paced protocol")
    else:
        _require("idle_before_ns" not in cfg, "continuous protocol")
    reg = _read(out, "register.json", root/"register.json")
    state = _read(out, "state.json", root/"state.json")
    public = _read(out, "public_register", E/"results/runs"/(run+".json"))
    _require(reg == public and reg["phase"] == state["name"] == tag and reg["stage"] == "latency"
             and reg["run_id"] == state["run_id"] == run and reg["status"] == state["status"] == "failed"
             and reg["acceptance"]["state"] == "failed" and reg["artifact_uri"] == "ssh://gpu41"+str(root), "not a registered timing failure")
    _require(frozen == _read(out, "frozen.json", root/"frozen.json")
             and reg["config_hash"] == frozen["config_hash"] == _digest(cfg)
             and reg["samples"] == frozen["samples"] and reg["working_tree_hash"] == frozen["snapshot"]
             and reg["parent_run_ids"] == frozen["parent_run_ids"], "frozen receipt drift")
    out.update(receipt_sha256=out["hashes"]["register.json"], snapshot_sha256=frozen["snapshot"],
               source_status="failed", gpu_hours=state["gpu_hours"])
    if reg["acceptance"].get("reason") is None:
        out["unknown"].append("no_reason_in_register")
    out["checked"].append("failed_register_frozen_binding")
    launch, proc, setup, error, failure = (
        _read(out, SHARD+name+".json", work/(name+".json"))
        for name in ("launch", "pid", "setup", "error", "health"))
    card = launch["card"]
    uid, pid = card["uuid"], proc["pid"]
    health.identity(uid, pid)
    out.update(uuid=uid, pid=pid, index=card["index"], plan_hash=setup["plan"])
    _policy(out, cfg)
    worker, = state["workers"]
    _require(launch["shards"] == 1 and proc["shard"] == launch["shard"] == 0 and card["pids"] == []
             and worker["card"] == card and worker["rc"] != 0 and reg["hardware"]["devices"] == [uid]
             and setup["pid"] == worker["pid"] == pid and setup["uuid"] == launch["env"]["CUDA_VISIBLE_DEVICES"] == uid
             and "RTX 3090" in setup["device"], "launch binding")
    _require(error["oom"] is False and "HealthError" in error["error"] and failure["reason"] in error["error"]
             and "HealthError" in error["trace"], "failure or OOM mismatch")
    _require(reg["gpu_hours"] == state["gpu_hours"] == worker["seconds"]/3600, "resource accounting")
    out["checked"].append("launch_identity_non_oom_gpu_hours")
    if (root/"interference.jsonl").exists():
        out["issues"].append("interference_file_present")
        _read(out, "interference.jsonl", root/"interference.jsonl", columns=())
    log = _read(out, "telemetry.jsonl", root/"telemetry.jsonl",
                columns=("devices", "live", "utc", "interference"), optional=True)
    rows = _read(out, SHARD+"health.jsonl", work/"health.jsonl", columns=())
    columns = ("request", "arm", "id", "sha256", "role", "pass_id", "before", "after",
               "start_ns", "end_ns", "pid", "uuid")
    warm, test = (_read(out, SHARD+name, work/name, columns=columns, optional=True)
                  for name in ("warm.jsonl", "timings.jsonl"))
    out["observed"] = dict(health=len(rows), warm=len(warm), test=len(test))
    # Only evidence already bound by the failed registration can establish old hashes.
    evidence = {e["uri"]: e["sha256"] for e in reg["evidence"]}
    bound = []
    for name in ("frozen.json", "state.json", "telemetry.jsonl", SHARD+"health.json",
                 SHARD+"health.jsonl", SHARD+"error.json", SHARD+"warm.jsonl", SHARD+"timings.jsonl"):
        uri = reg["artifact_uri"]+"/"+name
        if uri in evidence:
            if evidence[uri] != out["hashes"][name]:
                out["issues"].append("registered_hash_mismatch:"+name)
            else:
                bound.append(name)
        elif name in ("frozen.json", "state.json", "telemetry.jsonl"):
            out["unknown"].append("unregistered:"+name)
    out["register_bound"] = bound
    if any(k.startswith(SHARD) and h is not None and k not in bound for k, h in out["hashes"].items()):
        out["unknown"].append("shard_hashes_not_all_in_original_register")
    _require((failure["reason"] == EARLY) == ("timing_abort.py" in frozen["code"])
             or failure["reason"] == FULL and failure.get("flags") == 0, "unexpected rejection mode")
    logged = _health(out, cfg, rows, failure)
    _telemetry(out, log, rows)
    _requests(out, cfg, rows, warm, test, logged, setup["plan"])


def inspect_run(tag):
    """Read only failed T00/T01/TC00 attempts. Missing or invalid evidence never yields approval."""
    if not isinstance(tag, str) or not re.fullmatch(r"T00[ab]?|T01[a-d]?|TC00[a-z]?", tag):
        raise ValueError("outside failed timing audit scope")
    out = dict(tag=tag, usable_for_timing=False, hashes={}, checked=[], issues=[],
               unknown=["between_sample_occupancy", "physical_cause", "manifest_not_reopened"])
    try:
        _inspect(out, Path(os.environ["R"]))
        json.dumps(out, allow_nan=False)
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as exc:
        out["issues"].append("incomplete_or_invalid:"+type(exc).__name__)
        # Never print a raw request or exception payload from a JSON file.
        if isinstance(exc, _Mismatch):
            out["issues"].append(exc.args[0][:100])
        elif isinstance(exc, FileNotFoundError) and exc.filename:
            out["issues"].append("missing:"+Path(exc.filename).name)
        elif isinstance(exc, KeyError):
            out["issues"].append("missing_key:"+str(exc.args[0])[:50])
        out["unknown"].append("checks_after_failure")
        # Avoid exporting invalid numbers from damaged evidence.
        try:
            json.dumps(out, allow_nan=False)
        except (TypeError, ValueError):
            out = {k: out[k] for k in ("tag", "usable_for_timing", "hashes", "checked", "issues", "unknown")}
    return out

