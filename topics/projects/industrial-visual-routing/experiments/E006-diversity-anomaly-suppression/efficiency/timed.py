"""E004 B1 schedule and synchronization boundaries. Profiler code lives in another PID."""
import gc
import gzip
import os
import time

from matrix import BINS, PARTS, DECISION, ROUTE
from common_eff import U, ref, put, load, encode, digest, hashfile, require, TIMER
from gatecheck import proof
import measure as e4
import timing_health
from online import forward
import torch
import pynvml as nv


def parts(clk, event=False):
    """Disjoint components. 'first -> end' is deliberately excluded from the sum."""
    def period(left, right):
        return clk.duration(left, right, event)
    def span(name):
        return period(name+"_a", name+"_b") if name+"_a" in clk.wall else 0.
    out = {k:span(k) for k in BINS}
    taps = span("tap_on") + span("tap_off")
    out["vision"] = span("vision")
    out["process"] = span("prepare") - out["vision"] - taps
    out["features"] = span("features") + taps
    out["bank_transfer"] = span("bank_transfer") + span("window_transfer")
    out["dispatch"] = span("online") - (sum(out[k] for k in BINS) + span("features") + out["bank_transfer"])
    out["gather"] = span("routing")
    out["lm"] = span("prefill") - out["gather"]
    out["projection"] = span("projection")
    out["first_sync"] = period("projection_b", "first")
    out["score"] = period("first", "candidates")
    out["decode"] = period("candidates", "end")
    out["unassigned"] = period("start", "candidates") - sum(out[k] for k in DECISION if k != "unassigned")
    assert set(out) == set(PARTS)
    assert abs(sum(out.values()) - period("start", "end")) < (.005 if event else 1.e-6)
    out.update(decision=period("start","candidates"), ttft=period("start","first"),
               e2e=period("start","end"), postprocess_logits=period("vision_a","projection_b"),
               routing=sum(out[k] for k in ROUTE), step1_to_end=period("first","end"))
    return out


def coactive(watch, devices):
    ledger = {}
    for index, handle in devices.items():
        peers = nv.nvmlDeviceGetComputeRunningProcesses(handle)
        ledger[str(index)] = [p.pid for p in peers]
    return ledger


@torch.inference_mode()
def trial(router, s, im, arm, fixed, segmented, watch, devices, accepted):
    clk = e4.Clock(segmented)
    concurrent = coactive(watch, devices)
    before = watch.read()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_alloc = torch.cuda.memory_allocated()
    clk.mark("start")
    res = forward(router, s, im, arm, fixed, clk)
    after = watch.read()
    concurrency_end = coactive(watch, devices)
    peak = torch.cuda.max_memory_allocated()
    reserve = torch.cuda.max_memory_reserved()
    product = s["source"]+"/"+s["category"]
    cut = router.host.cuts[product, arm]
    check = proof(res, s, arm, fixed, cut)
    expected = accepted[arm][s["id"]][str(fixed)]
    if check != expected:
        from shared.engine import cpu
        print("unexpected output", cpu(res), flush=True)
    require(check == expected, f"acceptance mismatch {arm} {s['id']} {fixed} {check} != {expected}")
    # Only a fingerprint of the order leaves the validation step.
    res.pop("order", None)
    nt = res["nt"]
    assert nt >= 1 and (not fixed or nt == fixed)
    if not segmented:
        assert list(clk.wall) == ["start", "first", "candidates", "last", "end"] and not clk.events
    else:
        assert "vision_a" in clk.wall and clk.wall["prefill_b"] < clk.wall["first"]
        if arm != "D":
            assert clk.wall["routing_b"] <= clk.wall["prefill_b"]
        res.update(wall_parts=parts(clk), event_parts=parts(clk, True))
    res.update(ttft=clk.duration("start","first"), decision=clk.duration("start","candidates"),
               e2e=clk.duration("start","end"), tpot=clk.duration("first","last")/(nt-1) if nt > 1 else None,
               ns=clk.wall, before=before, after=after, pid=os.getpid(), gpu=watch.uuid,
               peers_start=concurrent, peers_end=concurrency_end,
               peak=peak, start_alloc=start_alloc, temporary=peak-start_alloc, reserved=reserve,
               nvml=max(before["memory"],after["memory"]), id=s["id"], source=s["source"], sha=s["sha256"],
               category=s["category"], group=s["group_id"], arm=arm, scale="7B", proof=check,
               alarm=res["s"] > cut, fixed=fixed, rows=res["prompt_kv"]["shape"][2],
               eos=res["generated_ids"][-1] in router.engine.end, truncated=res["stop"]=="limit",
               empty=not bool(res["raw"].strip()))
    return res


def paired(router, request, folder, samples, watch):
    t, suite = request["job"], request["stage"]
    assert suite in ("main","segments")
    assert not torch.autograd._profiler_enabled() and not torch.distributed.is_initialized()
    devices = {int(i):nv.nvmlDeviceGetHandleByUUID(u) for i,u in request["devices"].items()}
    table = load(TIMER)
    seq = list(e4.schedule(t,table))
    cohort = table["real"]
    assert t["predictions"] == len(seq)
    proof_source = request["acceptance"]
    assert hashfile(proof_source["path"]) == proof_source["sha256"]
    accepted = load(proof_source["path"])["proofs"]
    # Do not hand any answer or dispatch choice to the timed implementation.
    from common6 import check_image
    from online import public_input
    images, clean = {}, {}
    for _,item,*_ in seq:
        sid = item["id"]
        if sid in images:
            continue
        s = samples[sid]
        assert s["sha256"] == item["sha"] and s["split"] == "test" and s["gold"] == item["truth"]
        assert s["group_id"] == item["group"] and s["category"] == item["category"]
        images[sid] = check_image(s)
        clean[sid] = public_input(s)
    torch.cuda.empty_cache()
    gc.collect()
    folder = folder.resolve()
    path = folder / "raw.jsonl.gz"
    begin_counters = watch.counters()
    begin = time.time()
    put(folder/"begin.json", dict(start=begin, counters=begin_counters, pid=os.getpid()))
    with gzip.open(path, "xb", compresslevel=1) as log:
        for i, (task, item, phase, j, order, warm, fixed, l) in enumerate(seq):
            sid = item["id"]
            s = clean[sid]
            row = trial(router, s, images[sid], l, fixed, suite == "segments", watch, devices, accepted)
            row.update(task=task, phase=phase, iteration=j, order=order, warm=warm, job=t["name"])
            log.write(encode(row)+b"\n")
            if i % 20 == 0 or i+1 == len(seq):
                log.flush()
                print("progress", time.time(), t["name"], i+1, len(seq), fixed, phase, j, l,
                      round(row["decision"],2), row["after"]["temperature"], flush=True)
    end = time.time()
    final_counters = watch.counters()
    for im in images.values():
        im.close()
    assert not torch.autograd._profiler_enabled()
    rows = list(e4.raw_rows(path))
    assert timing_health.verify_order(t, rows, suite, cohort) == t["lengths"]
    return dict(start=begin, end=end, counters_before=begin_counters, counters_after=final_counters,
                n=len(rows), raw=ref(path), profiler=False, accepted=proof_source["sha256"])
