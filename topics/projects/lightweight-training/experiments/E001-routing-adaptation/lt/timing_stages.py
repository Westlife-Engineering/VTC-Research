"""T4. Additive host and stream diagnostics on T1's exact serial first-ID requests."""
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import math
import time

import numpy as np
from PIL import Image
import torch

from . import timing as t1
from .locks import ROOT, digest
from .score_io import check
from .timing_panel import timing_panel, paired_latency, arm_order, SEED

VERSION = "dual-clock-v1"
PARENT = "20261228T021915Z-gpu41-8136164bd89d4fa99822e25c3b6d2aa8"
LEDGER = "d50f983c43964b81cc713d167dbab56251073e013242f08213d0f9c9ee3968b0"
PHASES = ("q_pre", "q_vision", "r_pre", "r_vision", "route", "pack", "prefill", "head", "first")
MARKS = ("start", *PHASES)
DRAWS = 2000


def read(path):
    return json.loads(path.read_bytes())


def prior():
    """T1 is a quality/input lock only. No latency estimates combine the two jobs."""
    d = ROOT/"runs"/PARENT
    reg = read(Path(os.environ["LT_EXP"])/"results/runs"/(PARENT+".json"))
    check(reg["action"] == "timing" and reg["label"] == "T1" and reg["status"] == "passed"
          and reg["artifact_uri"] == str(d)
          and digest(d/"evidence.json") == reg["evidence"][0]["sha256"] == LEDGER, "unregistered T1")
    files = read(d/"evidence.json")
    for file in ("config.json", "measurements.jsonl", "timing_inputs.json"):
        check(digest(d/file) == files[file]["sha256"], "T1 drift "+file)
    return read(d/"config.json"), read(d/"timing_inputs.json"), d/"measurements.jsonl"


def protocol(c, original):
    names = t1.protocol(c)
    mutable = {"source_dir", "source_hash", "commit", "soft_limit", "timeout_seconds", "parents", "label",
               "timing_stages"}
    def fixed(cfg):
        return {k: v for k, v in cfg.items() if k not in mutable}
    check(c.get("timing_stages") == VERSION and fixed(c) == fixed(original)
          and PARENT in c["parents"] and set(original["parents"]) <= set(c["parents"]), "T4 protocol drift")
    return names


class Clock:
    """Record, never wait, at intermediate boundaries. Reuse events only after T1's end fence."""
    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in MARKS]
        for event in self.events:
            event.record(self.stream)  # pay lazy initialization before warm requests

    def reset(self):
        self.ns, self.cost = [], []
        check(torch.cuda.current_stream() == self.stream, "changed request stream")

    def mark(self, stage):
        i = len(self.ns)
        if i >= len(MARKS) or MARKS[i] != stage:
            raise ValueError("unexpected boundary "+stage)
        now = time.perf_counter_ns()
        self.events[i].record(self.stream)
        self.cost.append(time.perf_counter_ns()-now)
        self.ns.append(now)

    @contextmanager
    def observe(self, host):
        def vision(module, args):
            self.mark("q_pre" if len(self.ns) == 1 else "r_pre")
        def language(module, args, output):
            self.mark("prefill")
        with ExitStack() as stack:
            stack.callback(host.vi.register_forward_pre_hook(vision).remove)
            stack.callback(host.lm.register_forward_hook(language).remove)
            yield

    def finish(self):
        self.mark("first")
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns()-self.ns[0]
        check(torch.cuda.current_stream() == self.stream and len(self.ns) == len(MARKS), "missing boundary")
        # Read both the adjacent intervals and the independent endpoint span after final sync.
        ms = [a.elapsed_time(b) for a, b in zip(self.events, self.events[1:])]
        return dict(elapsed_ns=elapsed, stages=dict(host_ns=[t-self.ns[0] for t in self.ns],
                    record_ns=self.cost, stream_ms=ms, span_ms=self.events[0].elapsed_time(self.events[-1])))


def run_one(host, rgb, prompt, cfg, model, clock):
    """T1's execution order. The pre/post hooks report boundaries inside unmodified Host calls."""
    host.text.encode.cache_clear()
    clock.reset()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    clock.mark("start")
    q = host.visual(rgb[0].resize((host.side, host.side), Image.Resampling.BICUBIC))
    clock.mark("q_vision")
    r = host.visual(rgb[1].resize((host.side, host.side), Image.Resampling.BICUBIC))
    clock.mark("r_vision")
    pair = t1.Routes(q, [r])
    slots = t1.inputs(pair, cfg["route"], cfg["k"], cfg, model)
    clock.mark("route")
    packed = host.pack(slots, prompt, model)
    clock.mark("pack")
    logits = host.logits([packed])[0]
    clock.mark("head")
    token = int(logits.argmax().item())
    times = clock.finish()
    peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    check(times["elapsed_ns"] > 0 and torch.isfinite(logits).all(), "invalid timing or logits")
    k = len(slots[-1]["idx"])
    check(len(slots) == 2 and len(slots[0]["idx"]) == 16 and k == cfg["k"], "budget drift")
    code = host.text.tok.decode([token])
    opts = logits[packed[2]].tolist()
    check(code not in prompt["letters"] or opts[prompt["letters"].index(code)] == max(opts), "greedy conflict")
    return dict(**times, baseline_bytes=resident, peak_bytes=peak, peak_reserved=reserved,
                input_length=len(packed[0]), generated=1, first_id=token, pred=code, options=opts,
                kq=k, kr=[16], kextra=0, layout=t1.slot_info(slots), positions=t1.tensor_hash(packed[1]))


def components(x):
    """Two decompositions of the same wall duration. Keep the signed span residual explicit."""
    s = x["stages"]
    end = x["elapsed_ns"]
    h, cost, stream, span = s["host_ns"], s["record_ns"], s["stream_ms"], s["span_ms"]
    check(len(h) == len(cost) == len(MARKS) and len(stream) == len(PHASES) and h[0] == 0
          and all(type(v) is int for v in [*h, *cost, end])
          and all(a < b and 0 <= c <= b-a for a, b, c in zip(h, [*h[1:], end], cost, strict=True)),
          "invalid wall boundaries")
    check(np.isfinite(stream).all() and min(stream) >= 0 and span > 0
          and abs(sum(stream)-span) <= 0.002+2e-6*span, "CUDA interval closure")
    total = end/1e6
    host = dict(zip(PHASES, np.diff(h)/1e6, strict=True), fence=(end-h[-1])/1e6)
    gpu = dict(zip(PHASES, stream, strict=True), residual=total-sum(stream))
    result = {"elapsed": total, "instrument.record": sum(cost)/1e6,
              "instrument.closure": sum(stream)-span, "instrument.abs_residual": abs(gpu["residual"])}
    for key, stages in (("host", host), ("stream", gpu)):
        check(abs(sum(stages.values())-total) < 1e-7, "wall closure")
        grouped = dict(query=stages["q_pre"]+stages["q_vision"], reference=stages["r_pre"]+stages["r_vision"],
                       lm=stages["prefill"]+stages["head"]+stages["first"])
        grouped["after_images"] = grouped["lm"]+stages["route"]+stages["pack"]
        result.update({key+"."+k: v for k, v in {**stages, **grouped}.items()})
    return result


def replay(records, path):
    varying = {"elapsed_ns", "baseline_bytes", "peak_bytes", "peak_reserved", "stages"}
    with path.open() as stream:
        for i, (x, old) in enumerate(zip(records, map(json.loads, stream), strict=True)):
            check(x.keys()-varying == old.keys()-varying, "unexpected T4 fields")
            # Layout meta.hw and source groups may be tuples until the JSON wire format.
            x = json.loads(json.dumps(x, allow_nan=False))
            changed = [k for k in old if k not in varying and x[k] != old[k]]
            check(not changed, f"T1 mismatch at {i}: {changed}")
    return len(records)


def paired(data, names, labels, fields, draws, seed):
    """Additive mean differences. Pair all three rotations and all arms by workpiece."""
    rows = []
    for field in ("all", *sorted(set(fields))):
        band = data if field == "all" else data[np.asarray(fields) == field]
        n = len(band)
        rng = np.random.default_rng(seed)
        indices = rng.integers(n, size=(draws, n))
        weights = np.zeros((draws, n), dtype=float)
        np.add.at(weights, (np.arange(draws)[:, None], indices), 1/n)
        avg = band.mean(1)
        for i, j in ((1, 2), (0, 1), (0, 2)):
            if field != "all" and i != 1:
                continue
            delta = avg[:, j]-avg[:, i]
            lo, hi = np.percentile(weights @ delta, [2.5, 97.5], axis=0)
            for m, stage in enumerate(labels):
                if field != "all" and stage not in ("elapsed", "stream.prefill", "stream.lm",
                                                    "host.lm", "host.after_images", "stream.after_images"):
                    continue
                rows.append(dict(field=field, groups=n, reference=names[i], arm=names[j], stage=stage,
                                 before_ms=avg[:, i, m].mean(), after_ms=avg[:, j, m].mean(),
                                 delta_ms=delta[:, m].mean(), lo=lo[m], hi=hi[m],
                                 repeat_ms=(band[:, :, j, m]-band[:, :, i, m]).mean(0).tolist()))
    return rows


def summary(measured, names, raw, parent_path, draws=DRAWS):
    n = replay(raw, parent_path)
    all_values = [components(x) for x in raw]  # include warm observations in the integrity checks only
    labels = list(all_values[0])
    table, order, length = {}, {}, {}
    for x, y in zip(raw, all_values, strict=True):
        if x["repeat"] < 0:
            continue
        key = (x["qid"], x["repeat"], x["arm"])
        check(key not in table, "duplicate request")
        table[key] = list(y.values())
        order[key], length[key] = x["order"], x["input_length"]
    keys = [(r["questions"][r["field"]]["question_id"], i, a)
            for r in measured for i in range(3) for a in names]
    check(len(keys) == len(table) == 192*3*3 and set(keys) == table.keys(), "missing measurement")
    cube = np.array([table[k] for k in keys]).reshape(192, 3, 3, len(labels))
    ranks = np.array([order[k] for k in keys]).reshape(192, 3, 3)
    lengths = np.array([length[k] for k in keys]).reshape(192, 3, 3)
    check((np.sort(ranks, axis=1) == np.arange(3)[None, :, None]).all(), "unbalanced rotation")
    fields = [r["field"] for r in measured]
    rows, scenarios = [], {}
    for j, a in enumerate(names):
        values = cube[:, :, j]
        p50, p95 = np.percentile(values, [50, 95], axis=(0, 1))
        for k, stage in enumerate(labels):
            v = values[:, :, k]
            rows.append(dict(arm=a, stage=stage, mean_ms=v.mean(), p50_ms=p50[k], p95_ms=p95[k],
                             order_ms=[v[ranks[:, :, j] == i].mean() for i in range(3)]))
    direct = {k: table[k][0] for k in keys if k[2] in names[1:]}
    for name, col in (("observed", None), ("ideal_gpu_resident_ref", "host.reference")):
        levels = direct if col is None else {k: v-table[k][labels.index(col)] for k,v in direct.items()}
        scenarios[name] = paired_latency(measured, names[1:], levels, draws=draws)
    spans = {a: {f: sorted(set(lengths[np.asarray(fields) == f, :, j].ravel().tolist()))
                 for f in sorted(set(fields))} for j,a in enumerate(names)}
    return dict(version=VERSION, t1=PARENT, evidence=LEDGER, replay_exact=n, groups=192,
                lengths=spans, seed=SEED, draws=draws, rows=rows, direct=scenarios,
                contrasts=paired(cube, names, labels, fields, draws, SEED))


@torch.no_grad()
def measure(host, rows, c, out, start):
    original, baseline, path = prior()
    names = protocol(c, original)
    warm, measured, sha = timing_panel()
    available = {r["view_id"]: r for r in rows}
    check(len(rows) == len(available) == 384 and sha == baseline["selection"], "panel drift")
    for r in warm+measured:
        check(available[r["view_id"]]["questions"][r["field"]] == r["questions"][r["field"]], "question")
    models, meta = t1.arm_models(c, host)
    check(meta == baseline["models"] and names == baseline["arms"], "weight drift")
    index = read(out/"request.json")["gpu"]
    t1.put(out, "timing_inputs.json", dict(models=meta, selection=sha, clock="perf_counter_ns",
           timer=time.get_clock_info("perf_counter").implementation, active_pid=os.getpid(), arms=names,
           visible=os.environ["CUDA_VISIBLE_DEVICES"], timing_stages=VERSION, marks=MARKS, t1=PARENT,
           stream="current", device_timer="torch.cuda.Event(enable_timing=True)"))
    clock = Clock(host.device)
    records, samples = [], []
    with clock.observe(host), (out/"measurements.jsonl").open("x") as raw, (out/"device.jsonl").open("x") as telemetry:
        for rep in (-1, 0, 1, 2):
            for i, r in enumerate(warm if rep == -1 else measured):
                if i % 16 == 0:
                    t1.dump(telemetry, t1.observation(index, len(records)))
                    telemetry.flush()
                    raw.flush()
                    t1.note(processed=len(records), repeat=rep, elapsed=time.monotonic()-start)
                    if time.monotonic()-start > c["soft_limit"]:
                        return dict(complete=False, processed=len(records))
                rgb = t1.images(r)
                q = r["questions"][r["field"]]
                for rank, arm in enumerate(arm_order(names, i, max(0, rep))):
                    result = run_one(host, rgb, q, *models[arm], clock)
                    a = dict(**result, repeat=rep, arm=arm, index=i, order=rank, group_id=r["group_id"],
                             view=r["view_id"], reference=r["support_view_ids"][0], field=r["field"],
                             qid=q["question_id"], answer=q["answer"])
                    t1.dump(raw, a)
                    samples.append(a)
                    if rep >= 0:
                        records.append(a)
        t1.dump(telemetry, t1.observation(index, len(records)))
    check(len(samples) == len(names)*(16+192*3) and not host.hits and not host.writes, "cache or count drift")
    stages = summary(measured, names, samples, path)
    report = t1.summaries(measured, names, records)
    t1.put(out, "stages.json", stages)
    t1.put(out, "latency.json", report)
    return dict(complete=True, processed=len(records), warm_samples=16*len(names),
                total_peak=max(v["peak_bytes"] for v in report["quality"].values()),
                metrics=[dict(name=v["percentile"]+"_ms", value=v["ms"], task="latency", arm=v["arm"],
                              split="dev1+dev2", source="latency.json") for v in report["rows"]])


def verify(d):
    """Read-only CPU replay of the summaries of a registered T4 job."""
    from .timing_brief import summarize
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU verification only")
    summarize(d)  # registration, raw receipt hashes, telemetry, rotations, quality and latency
    check(digest(d/"stages.json") == read(d/"evidence.json")["stages.json"]["sha256"], "stage digest")
    original, baseline, path = prior()
    names = protocol(read(d/"config.json"), original)
    meta = read(d/"timing_inputs.json")
    check(meta["marks"] == list(MARKS) and meta["models"] == baseline["models"]
          and meta["timing_stages"] == VERSION and meta["t1"] == PARENT, "incorrect boundary schema")
    _, measured, _ = timing_panel()
    with (d/"measurements.jsonl").open() as stream:
        calculated = summary(measured, names, list(map(json.loads, stream)), path)
    saved = read(d/"stages.json")
    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(v, b[k]) for k,v in a.items())
        if isinstance(a, list):
            return len(a) == len(b) and all(same(x,y) for x,y in zip(a,b))
        return math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-10) if isinstance(a, float) else a == b
    check(same(calculated, saved), "failed stage replay")
    return saved


if __name__ == "__main__":
    import argparse
    arg = argparse.ArgumentParser(description=verify.__doc__)
    arg.add_argument("--run", type=Path, required=True)
    result = verify(arg.parse_args().run)
    for row in result["contrasts"]:
        if row["reference"] == "m512_wide_64":
            print(row["field"], row["stage"], *(round(row[k], 5) for k in ("delta_ms", "lo", "hi")))
