"""Identify executed attention operators and correlated launches from independent Kineto traces."""

from __future__ import annotations
from pathlib import Path
from collections import Counter
import sys, gzip, json
from shared.evidence import parentruns, load, verify_config, raw_rows, tasks, atomic, digest, R
from shared.statistics_utils import write
from sdpa import check_backend

PARTS = ("image", "prefill", "projection", "decode")


def gpu_family(name):
    x = name.lower()
    if "flash" in x and any(t in x for t in ("fwd", "attn", "attention")):
        return "flash"
    if "attentionkernel" in x or "fmha" in x or "efficient_attention" in x or "attention_kernel" in x:
        return "fused_attention"
    if "softmax" in x:
        return "softmax"
    if "gemm" in x or "gemv" in x:
        return "matrix"
    return "other"


def intervals(kernels, launch):
    """For a new kernel after a gap, was its launch API called after the last kernel ended?"""
    if not kernels:
        return {}
    seq = sorted(kernels, key=lambda x: x["ts"])
    start = end = seq[0]["ts"]
    gaps = late = span_late = blank = active = 0
    for ev in seq:
        a = ev["ts"]
        b = a + ev["dur"]
        t = launch.get(ev["args"].get("correlation"))
        if a > end:
            gaps += 1
            blank += a - end
            if t and t > end:
                late += 1
                span_late += max(0, min(a, t) - end)
        active += max(0, b - max(a, end))
        end = max(end, b)
    assert abs((end - start) - (active + blank)) < 1.0
    return dict(
        instrumented_span_us=end - start,
        kernel_union_us=active,
        internal_gaps=gaps,
        no_kernel_us=blank,
        late_launch_gaps=late,
        before_next_launch_us=span_late,
    )


def describe(path, record, base):
    assert path.stat().st_size == record["trace_bytes"] and digest(path) == record["trace_sha"]
    with gzip.open(path, "rt", errors="replace") as f:
        data = json.load(f)
    events = [v for v in data["traceEvents"] if v.get("ph") == "X" and "dur" in v]
    # Kineto builds can also project user annotations onto a GPU stream.
    # Attribute host dispatch only within the original CPU annotation.
    marks = [v for v in events if v.get("name", "").startswith("ivr.")]
    ranges = [v for v in marks if v.get("cat") == "user_annotation"]
    projected = Counter(v["name"] for v in marks if v.get("cat") == "gpu_user_annotation")
    assert len(ranges) + sum(projected.values()) == len(marks), Counter(v.get("cat") for v in marks)
    bounds = {v["name"][4:]: (v["ts"], v["ts"] + v["dur"]) for v in ranges}
    assert len(ranges) == len(bounds) == 4 and set(bounds) == set(PARTS)
    assert all(bounds[p][1] <= bounds[q][0] for p, q in zip(PARTS, PARTS[1:]))
    kernels = [ev for ev in events if ev.get("cat") == "kernel"]
    assert record["visible_devices"] == 1 and not record["distributed"]
    assert not any("nccl" in k["name"].lower() for k in kernels)
    api = [ev for ev in events if ev.get("cat") in ("cuda_runtime", "cuda_driver")]
    launch = {}
    for e in api:
        if "LaunchKernel" not in e["name"]:
            continue
        c = e.get("args", {}).get("correlation")
        if c is not None:
            launch[c] = min(launch.get(c, e["ts"]), e["ts"])
    assert kernels and launch
    cpu = [ev for ev in events if ev.get("cat") == "cpu_op"]
    by_stage = []
    names = []
    for part in PARTS:
        lo, hi = bounds[part]
        key = dict(**base, stage=part)
        ops = Counter(x["name"] for x in cpu if lo <= x["ts"] < hi)
        runtimes = Counter(e["name"] for e in api if lo <= e["ts"] < hi)
        active = [k for k in kernels if lo <= launch.get(k["args"].get("correlation"), -1) < hi]
        families = Counter(gpu_family(k["name"]) for k in active)
        dispatched = {
            k: n for k, n in ops.items() if "scaled_dot_product" in k or "efficient_attention" in k
        }
        sdpa = ops["aten::scaled_dot_product_attention"]
        expected = {
            "image": record["n_visual"],
            "prefill": record["n_language"],
            "projection": 0,
            "decode": 3 * record["n_language"],
        }[part]
        assert sdpa == (expected if base["backend"] == "sdpa" else 0), (key, sdpa, expected)
        assert active
        counts = Counter(
            k["name"] for k in active if gpu_family(k["name"]) in ("flash", "fused_attention")
        )
        for kind, hist in (("dispatch", dispatched), ("cuda", counts)):
            for name, cnt in sorted(hist.items()):
                names.append(dict(**key, kind=kind, name=name, n=cnt))
        fields = dict(
            **key,
            n_language=record["n_language"],
            n_visual=record["n_visual"],
            sdpa_calls=sdpa,
            linear=ops["aten::linear"],
            bmm=ops["aten::bmm"],
            cat=ops["aten::cat"],
            softmax=ops["aten::softmax"],
            mm=ops["aten::mm"],
            aten_calls=sum(c for k, c in ops.items() if k.startswith("aten::")),
            stream_sync=runtimes["cudaStreamSynchronize"],
            device_sync=runtimes["cudaDeviceSynchronize"],
            flash=ops["aten::_scaled_dot_product_flash_attention"],
            efficient=ops["aten::_scaled_dot_product_efficient_attention"],
            math=ops["aten::_scaled_dot_product_attention_math"],
            cudnn=ops["aten::_scaled_dot_product_cudnn_attention"],
            item=ops["aten::item"],
            local_scalar=ops["aten::_local_scalar_dense"],
            host_sync=sum(c for k, c in runtimes.items() if "Synchronize" in k),
            kernel_launches=sum(c for k, c in runtimes.items() if "LaunchKernel" in k),
            matched_kernels=len(active),
            softmax_kernels=families["softmax"],
            matrix_kernels=families["matrix"],
            attention_kernels=families["fused_attention"] + families["flash"],
            gpu_annotations=projected["ivr." + part],
            trace_hash=record["trace_sha"],
        )
        if part == "decode":
            # Host synchronization marks both boundaries, so the full tail is enclosed.
            tail = [k for k in kernels if lo <= k["ts"] < hi]
            assert tail
            fields.update(intervals(tail, launch))
            fields["decode_kernels"] = len(tail)
            fields["launch_links"] = sum(k["args"].get("correlation") in launch for k in tail)
        by_stage.append(fields)
    return by_stage, names


def main():
    dest = Path(sys.argv[1])
    seen = set()
    details = []
    names = []
    pids = set()
    official = set()
    host_workers = set()
    for run in parentruns():
        cfg = verify_config(run)
        assert cfg["kind"] == "profile"
        if cfg["backend"] == "sdpa":
            check_backend(run, cfg)
        tag = cfg["scale"], cfg["backend"]
        assert tag not in seen
        seen.add(tag)
        (launch,) = list((run / "attempt-01").glob("[0-7].json"))
        receipt = load(launch)
        for p in cfg["parents"]:
            report = R / p
            assert load(report / "complete.json")["at"] < cfg["created"]
            if p in cfg["host_runs"]:
                other = load(report / "attempt-01/4.json")
                assert other["end"] < receipt["start"] and other["exit_code"] == 0
                host_workers.add(other["pid"])
                continue
            for raw in load(report / "config.json")["parents"][1:]:
                for item in (R / raw / "attempt-01").glob("[0-7].json"):
                    worker = load(item)
                    assert worker["end"] < receipt["start"]
                    official.add(worker["pid"])
        ((job, path),) = list(tasks(run))
        for rec, c in zip(raw_rows(path), job["cases"], strict=True):
            assert all(rec[k] == x for k, x in c.items())
            assert rec["prefix"] == rec["captured"]["generated_ids"] and len(rec["prefix"]) == 4
            assert rec["gpu"] == receipt["uuid"] and rec["pid"] == receipt["pid"]
            assert rec["after"]["pids"] == rec["before"]["pids"] == [rec["pid"]]
            pids.add(rec["pid"])
            base = dict(
                scale=cfg["scale"],
                backend=cfg["backend"],
                task=rec["task"],
                arm=rec["arm"],
                card=receipt["index"],
                pid=rec["pid"],
                run=run.name,
            )
            parts, operators = describe(run / rec["trace"], rec, base)
            details.extend(parts)
            names.extend(operators)
    assert seen == {(s, k) for s in ("7B", "3B") for k in ("eager", "sdpa")}
    assert len(details) == 64 and len(pids) == 4 and not (pids & official)
    assert len(host_workers) >= 2 and not (host_workers & pids)
    write(dest / "stages.csv", details)
    write(dest / "operators.csv", names)
    atomic(
        dest / "summary.json",
        dict(
            traces=16,
            formal_pid_overlap=0,
            formal_workers=len(official),
            single_workers=len(host_workers),
            single_pid_overlap=0,
            probe_workers=len(pids),
            visible_devices_per_worker=1,
            distributed=False,
            nccl_kernels=0,
            rows=len(details),
            probed_ids=4,
            operator_rows=len(names),
            matched_warm_prefixes=16,
            use="dispatch evidence; profiled durations must never be used for benchmark timing",
        ),
    )


if __name__ == "__main__":
    main()
