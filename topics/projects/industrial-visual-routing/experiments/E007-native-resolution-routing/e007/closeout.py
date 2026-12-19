"""Collect the lightweight records of the run into runs/ and configs/ before the run tree is
deleted. Nothing here writes inside the run tree.

    python -m e007.closeout            # after every shard is complete (it also runs on a partial run)

runs/index.csv               every shard: state, card, start, end, log, and the hashes of its files
runs/gpu_windows.csv         every worker process: card, window, images, shards, peak memory
runs/jobs.csv                pilot, parity and attention-diagnostic jobs, in GPU windows
runs/cost.csv                seconds per image by stage, dataset and cohort
runs/pilot.csv               the small-scale measurements, read back from the pilot logs
runs/parity672.json          the 672 x 672 parity reports against the E006 archives
runs/attention_variants.json the vision tower under other attention calls, at both resolutions
runs/calibration_gate.json   the record of the calibration gate
runs/checks.csv              completeness and provenance checks
runs/ledger.md               GPU hours, wall-clock, images, disk
configs/native_run.json      the installed plan: settings, code hashes, manifests
configs/grids.csv            actual resolution, rows and budget per product, with every carried position
configs/signal_constants.csv the product constants of the risk, concentration and MS signals

With ``--records`` it also writes the two Run records of the repository convention (the GPU run
and the table evaluation) into the run tree, ready for ``tools/register_run.py``.
"""
from __future__ import annotations

import ast
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .bootstrap import DRAWS
from .common import ARMS, DATASETS, EXP, MODEL, PY, REV, ROOT, R, SRC, code_hashes, digest, load, log, sha256_file
from .data import LOCK, Dataset, budget, partition
from .replay import A5_PHYSICAL_CELLS, carried, write_csv
from .signals import concentration_pair, peak_scales

RUNS, CONFIGS = EXP / "runs", EXP / "configs"
STATES = ("done", "active", "pending", "holding", "failed")
SHARD_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) done (\S+) (\S+) (\d+)s$")
PILOT_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) pilot (\S+) (\S+) \[(\d+), (\d+)\] N (\d+) k (\d+) "
                        r"bank ([\d.]+)s ([\d.]+) s/img peak ([\d.]+) GiB (\{.*\}) (\{.*\})$")
STAGES = ("vision", "merger_search", "layer_search", "features_total", "select", "signals", "total")  # select includes the D1 residual
CARRIED = {"prefix_41": 41, "prefix_178": 178, "prefix_180": 180, "swap_4": 4, "swap_1": 1}
LOAD_SECONDS = 15  # model load before the first time stamp of a job (estimate)
KINDS = {"pilot": "小试", "parity672": "672² 对账", "attention_diag": "注意力实现诊断"}
YES = 9454


def stamp(text):
    return time.mktime(time.strptime(text, "%Y-%m-%d %H:%M:%S"))


def iso(seconds):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(seconds)) if seconds is not None else ""


def read(path):
    return Path(path).read_text(errors="replace")


def completions():
    """The completion lines of the worker logs: key -> card, end, seconds, images, log."""
    out = {}
    for path in sorted((R / "logs").glob("worker-gpu*-*.log")):
        gpu = int(re.match(r"worker-gpu(\d+)-", path.name)[1])
        for line in read(path).splitlines():
            m = SHARD_LINE.match(line)
            if m:
                out.setdefault(m[2], []).append(dict(gpu=gpu, end=stamp(m[1]), seconds=int(m[4]), log=path.name,
                                                     images=int(m[3]) if m[3].isdigit() else None))
    return out


def shards():
    """Every shard of the plan with its queue state and, when completed, its completion line."""
    lines = completions()
    rows = []
    for state in STATES:
        for path in sorted((R / "queue" / state).glob("*.json")):
            if path.name.startswith("."):
                continue
            shard = load(path)
            hits = lines.get(shard["key"], [])
            hit = hits[-1] if hits else {}
            cells = shard.get("cells")
            n = cells[0] * cells[1] if cells else None
            rows.append(dict(
                dataset=shard["ds"], product=shard["cat"], phase=shard.get("phase", "bank"), key=shard["key"], state=state,
                attempt=int(shard.get("attempt", 1)), planned_images=len(shard.get("ids", [])),
                images=shard.get("images", ""), gpu=hit.get("gpu", ""),
                start=iso(hit["end"] - hit["seconds"]) if hit else "", end=iso(hit.get("end")),
                worker_log=hit.get("log", ""), completion_lines=len(hits),
                shard_seconds=round(shard["seconds"], 1) if "seconds" in shard else "",
                gpu_seconds=hit.get("seconds", ""), retried=int("retried" in shard),
                record_file=shard.get("jsonl", ""), record_sha256=shard.get("jsonl_sha256", ""),
                order_sha256=shard.get("npz_sha256", ""), library_sha256=shard.get("bank", ""),
                visual_rows=n if n else "", kept_rows=budget(n) if n else ""))
    return sorted(rows, key=lambda r: (DATASETS.index(r["dataset"]), r["product"], r["phase"], r["key"]))


def records(index):
    """(shard row, per-image record) of every completed score shard."""
    out = []
    for shard in index:
        if shard["state"] == "done" and shard["phase"] != "bank":
            out += [(shard, json.loads(line)) for line in read(R / shard["record_file"]).splitlines()]
    return out


def launches():
    """pid -> the moment the scheduler started that worker process."""
    out = {}
    path = R / "fleet" / "events.jsonl"
    if path.exists():
        for line in read(path).splitlines():
            event = json.loads(line)
            if event.get("event") == "launch":
                out[int(event["pid"])] = float(event["time"])
    return out


def worker_windows():
    """A window runs from the launch of the process (the model load is part of it) to its exit."""
    plan = load(R / "config.json") if (R / "config.json").exists() else {}
    began = launches()
    rows = []
    for path in sorted((R / "workers").glob("gpu*.exit-*.json")):
        w = load(path)
        start = began.get(w["pid"], w["started"])
        rows.append(dict(gpu=w["gpu"], pid=w["pid"], uuid=w.get("uuid", ""), start_epoch=start, end_epoch=w["ended"],
                         start=iso(start), end=iso(w["ended"]), hours=round((w["ended"] - start) / 3600, 4),
                         model_load_seconds=round(w["started"] - start, 1),
                         busy_hours=round(w["busy"] / 3600, 4), images=w["images"], shards=w["shards"], banks=w["banks"],
                         peak_allocated_gib=round(w["peak_allocated"] / 2**30, 3),
                         peak_reserved_gib=round(w["peak_reserved"] / 2**30, 3),
                         ran_final_code=w["code"] == plan.get("code"), git=w.get("git", ""),
                         config=json.dumps(w.get("config", {}), sort_keys=True)))
    return rows


def jobs():
    """Pilot, parity and diagnostic windows. A pilot that left no job record is read from its
    log: first to last time stamp, less the model load."""
    rows, logs = [], {}
    for path in sorted((R / "logs").glob("*.log")):
        marks = [stamp(t) for t in re.findall(r"2026-12-\d\d \d\d:\d\d:\d\d", read(path))]
        if marks and path.name.startswith(("pilot-", "attention-")):
            logs[path.name] = (min(marks), max(marks))
    for path in sorted((R / "jobs").glob("*.json")):
        j = load(path)
        near = []
        if j.get("kind") == "pilot":
            near = sorted((name for name, (_, last) in logs.items() if abs(j["end"] - last) < 120),
                          key=lambda name: abs(j["end"] - logs[name][1]))[:1]
        if j.get("kind") == "attention_diag":
            near = [name for name, (first, last) in logs.items() if name.startswith("attention-") and j["start"] <= last + 60]
        rows.append(dict(kind=j.get("kind", "job"), name=path.stem, log=near[0] if near else "", gpu=j.get("gpu", ""),
                         start_epoch=j["start"] - LOAD_SECONDS, end_epoch=j["end"], start=iso(j["start"] - LOAD_SECONDS),
                         end=iso(j["end"]), hours=round((j["end"] - j["start"] + LOAD_SECONDS) / 3600, 4),
                         images=j.get("images", ""), source="job record, plus the model load"))
        for name in near:
            del logs[name]
    for name, (first, last) in logs.items():
        rows.append(dict(kind="pilot" if name.startswith("pilot-") else "attention_diag", name=name[:-4], log=name, gpu=0,
                         start_epoch=first - LOAD_SECONDS, end_epoch=last,
                         start=iso(first - LOAD_SECONDS), end=iso(last),
                         hours=round((last - first + LOAD_SECONDS) / 3600, 4), images="",
                         source="log time stamps, minus the model load"))
    return sorted(rows, key=lambda r: r["start_epoch"])


def cost(recs):
    rows = []
    for ds in DATASETS:
        for phase in ("cal", "test"):
            mine = [r for s, r in recs if s["dataset"] == ds and s["phase"] == phase]
            if not mine:
                continue
            row = dict(dataset=ds, cohort=phase, images=len(mine))
            row.update({f"{stage}_mean": round(float(np.mean([r["seconds"][stage] for r in mine])), 4) for stage in STAGES})
            row.update({f"{stage}_p95": round(float(np.quantile([r["seconds"][stage] for r in mine], 0.95)), 4)
                        for stage in ("vision", "select", "total")})
            row.update({f"readout_{arm}": round(float(np.mean([r["seconds"]["readout"][arm] for r in mine])), 4) for arm in ARMS})
            row["visual_rows"] = f"{min(r['n'] for r in mine)}-{max(r['n'] for r in mine)}"
            row["kept_rows"] = f"{min(r['k'] for r in mine)}-{max(r['k'] for r in mine)}"
            rows.append(row)
    return rows


def pilot():
    rows = []
    for path in sorted((R / "logs").glob("pilot-*.log")):
        for line in read(path).splitlines():
            m = PILOT_LINE.match(line)
            if m:
                stage, readout = ast.literal_eval(m[11]), ast.literal_eval(m[12])
                rows.append(dict(log=path.name, time=m[1], dataset=m[2], product=m[3], grid=f"{m[4]}x{m[5]}",
                                 visual_rows=int(m[6]), kept_rows=int(m[7]), bank_seconds=float(m[8]),
                                 logged_seconds_per_image=float(m[9]), peak_allocated_gib=float(m[10]),
                                 **{f"{k}_mean": v for k, v in stage.items()},
                                 **{f"readout_{k}": v for k, v in readout.items()}))
    for row in rows:  # the first pilot mixed two clocks in its rate; the stage means were right
        row["seconds_per_image"] = row["total_mean"]
    return rows


def parity():
    out = dict(library_path=[], grouped_window_attention=None)
    for path in sorted((R / "parity672").glob("report-*.json")):
        report = load(path)
        report.update(started=iso(report["started"]), ended=iso(report["ended"]))
        if "grouped" in path.name:
            kinds = Counter((m["arm"], m["what"]) for m in report["mismatches"])
            report["mismatches_by_arm_and_check"] = {f"{arm}/{what}": count for (arm, what), count in sorted(kinds.items())}
            report["mismatches"] = len(report["mismatches"])
            out["grouped_window_attention"] = report
        else:
            out["library_path"].append(report)
    (RUNS / "parity672.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


def attention():
    """The newest attention report: the library call against the chunked math kernel."""
    reports = sorted((R / "diag").glob("report-attention-*.json"))
    if reports:
        report = load(reports[-1])
        report.update(started=iso(report["started"]), ended=iso(report["ended"]))
        (RUNS / "attention_variants.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")


def gate_record():
    """The calibration gate as it happened: the first check (with the alarm that was wrong),
    the hand-made release, and the recheck with the corrected alarm."""
    queue = R / "queue"
    out = {}
    marks = [stamp(t) for name in sorted((R / "logs").glob("gate-*.log")) for t in re.findall(r"2026-12-\d\d \d\d:\d\d:\d\d", read(name))]
    if marks:
        out["gate_started"] = iso(min(marks))
    first = load(queue / "gate.json") if (queue / "gate.json").exists() else {}
    if first:
        out["first_check"] = dict(checked_at=iso(first["time"]), released=bool(first.get("released")),
                                  products_flagged=len(first.get("problems", [])), problems=first.get("problems", []))
    for name, key in (("gate-release.json", "release"), ("gate-recheck.json", "recheck")):
        if (queue / name).exists():
            out[key] = {k: v for k, v in load(queue / name).items() if k != "calibration"}
            if "time" in out[key]:
                out[key]["time_local"] = iso(out[key].pop("time"))
    recheck = queue / "gate-recheck.json"
    calibration = ((load(recheck) if recheck.exists() else first) or {}).get("calibration") or {}
    for entry in calibration.values():
        entry["allowed_calibration_alarms"] = entry["n"] // 20
    out["calibration"] = calibration
    if not out:
        out["note"] = "no gate record in the run tree"
    (RUNS / "calibration_gate.json").write_text(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return out


def sealed_assets(add):
    """The model folder and the S2Prune sources against the sealed E003 asset lock."""
    lock = json.loads(LOCK.read_bytes())
    model = lock["models"]["7B"]
    bad = [name for name, entry in model["files"].items()
           if (MODEL / name).stat().st_size != entry["bytes"] or sha256_file(MODEL / name) != entry["sha256"]]
    add("模型文件与 E003 封存的资产锁一致", model["revision"] == REV and not bad,
        f"修订 {model['revision'][:12]}，{len(model['files'])} 个文件，不一致：{bad or '无'}")
    bad = [name for name, entry in lock["s2prune"]["files"].items() if sha256_file(SRC / "s2prune" / name) != entry["sha256"]]
    head = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    add("S2Prune 源码与封存的资产锁一致", head == lock["s2prune"]["revision"] and not bad,
        f"提交 {head[:12]}，{len(lock['s2prune']['files'])} 个文件，不一致：{bad or '无'}")
    import transformers
    import torch
    add("环境版本", None, f"Python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}, "
                             f"numpy {np.__version__}")


def partitions(add):
    """Banks and query order equal E005's own partition on the two real manifests."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("e005_protocol", LOCK.parents[2] / "E005-divprune-anomaly-routing/protocol.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    for ds in DATASETS:
        source = json.loads((R / "inputs" / f"{ds}.json").read_bytes())
        banks, query = partition(source)
        want_banks, want_query = original.partition([dict(r) for r in source])
        same = ([s["id"] for s in query] == [s["id"] for s in want_query]
                and {c: [s["id"] for s in v] for c, v in banks.items()} == {c: [s["id"] for s in v] for c, v in want_banks.items()})
        add(f"{ds}：正常库和查询顺序与 E005 的协议一致", same,
            f"正常库 {sum(len(v) for v in banks.values())} 张，查询 {len(query):,} 张，{len(banks)} 个产品")


def checks(index, recs, gate):
    rows = []

    def add(name, ok, detail=""):
        rows.append(dict(check=name, status="info" if ok is None else "pass" if ok else "FAIL", detail=str(detail)))

    states = Counter(r["state"] for r in index)
    add("所有分片都已完成", states["done"] == len(index) and len(index) > 0,
        f"完成 {states['done']} 个，共 {len(index)} 个；" + "，".join(
            {"active": "在跑", "pending": "待跑", "holding": "被校准闸扣住", "failed": "失败"}[s] + f" {states[s]}" for s in STATES[1:]
            if states[s]))
    add("没有分片需要重试", not any(r["retried"] or r["attempt"] > 1 for r in index),
        [r["key"] for r in index if r["retried"] or r["attempt"] > 1])
    add("每个完成的分片在 worker 日志里恰有一条完成记录",
        all(r["completion_lines"] == 1 for r in index if r["state"] == "done"),
        [r["key"] for r in index if r["state"] == "done" and r["completion_lines"] != 1])
    wrong = [r["key"] for r in index if r["state"] == "done" and r["phase"] != "bank" and (
        sha256_file(R / r["record_file"]) != r["record_sha256"]
        or sha256_file((R / r["record_file"]).with_suffix(".npz")) != r["order_sha256"])]
    add("逐图记录和选格顺序文件的哈希与分片记录的一致", not wrong, wrong[:5])
    for ds in DATASETS:
        data = Dataset(ds)
        for phase in ("cal", "test"):
            got = Counter(r["id"] for s, r in recs if s["dataset"] == ds and s["phase"] == phase)
            want = [s["id"] for s in getattr(data, phase)]
            add(f"{ds} {phase}：每张图恰有一条记录", len(got) == len(want) and all(got[i] == 1 for i in want),
                f"{sum(got.values()):,} 条记录，清单里 {len(want):,} 张图")
    libs = {}
    for s, r in recs:
        libs.setdefault(f"{s['dataset']}/{s['product']}", set()).add((r["bank"], tuple(r["cells"]), r["n"], r["k"]))
    add("每个产品只有一个正常库、一个网格", all(len(v) == 1 for v in libs.values()),
        {k: len(v) for k, v in libs.items() if len(v) != 1})
    add("保留行数是视觉行数的三分之一（四舍五入）", all(r["k"] == budget(r["n"]) for _, r in recs))
    add("每张图都走未改动的库视觉路径",
        all(r["vision_call"] == "library-sdpa-math" for _, r in recs), Counter(r["vision_call"] for _, r in recs))
    add("所有回答都是有限值", all(np.isfinite(v) for _, r in recs for a in ARMS for v in (r["yes"][a], r["no"][a])))
    add("语言模型的输入长度：D 是文本加全部视觉行，其余是文本加保留行",
        all(r["length"][a] == r["text"] + (r["n"] if a == "D" else r["k"]) for _, r in recs for a in ARMS))
    add("最大概率词与 Yes、No 的比较一致",
        all((r["yes"][a] > r["no"][a]) == (r["argmax"][a] == YES) for _, r in recs for a in ARMS))
    banks = [load(p) for p in sorted((R / "banks").glob("*/bank.json"))]
    add("所有正常库都是为原始分辨率输入建的", bool(banks) and all(
        b["config"] == {} and b["vision_call"] == "library-sdpa-math" and b["references"] <= 32 for b in banks), len(banks))
    bad = [b["category"] for b in banks if (R / "banks" / f"{b['dataset']}-{b['category']}" / "bank.pt").exists()
           and sha256_file(R / "banks" / f"{b['dataset']}-{b['category']}" / "bank.pt") != b["sha256"]]
    add("正常库文件的哈希与其记录一致", not bad, bad)
    plan = load(R / "config.json")
    add("所有 worker 运行的都是最终的运行时代码", all(w["ran_final_code"] for w in worker_windows()),
        [w["pid"] for w in worker_windows() if not w["ran_final_code"]])
    add("磁盘上的运行时代码就是计划里记录的代码", code_hashes() == plan["code"])
    sealed_assets(add)
    partitions(add)
    if gate.get("checked_at"):
        early = [f"{r['key']} ({r['images']} images)" for r in index
                 if r["state"] == "done" and r["phase"] == "test" and r["end"] and r["end"] < gate["checked_at"]]
        add("校准闸放行前完成的测试分片", None, "、".join(early) or "没有")
    return rows


def grids():
    rows = []
    for ds in DATASETS:
        data = Dataset(ds)
        for product in data.cats:
            if not (R / "banks" / f"{ds}-{product}" / "bank.json").exists():
                continue
            meta = load(R / "banks" / f"{ds}-{product}" / "bank.json")
            height, width = meta["cells"]
            n, k = meta["n"], budget(meta["n"])
            pair, wide = concentration_pair(n, False), peak_scales(n, True)
            rows.append(dict(
                dataset=ds, product=product, original_width=data.size[product][0], original_height=data.size[product][1],
                aligned_width=width * 28, aligned_height=height * 28, grid_rows=height, grid_columns=width,
                visual_rows=n, kept_rows=k, kept_fraction=round(k / n, 5), references=meta["references"],
                concentration_pair=f"{pair[0]}/{pair[1]}", wide_peaks="|".join(map(str, wide)),
                **{name: int(carried(value, k, "scaled")) for name, value in CARRIED.items()},
                a5_window_physical=5 if n >= A5_PHYSICAL_CELLS else 3, library_sha256=meta["sha256"],
                library_gib=round(meta["bytes"] / 2**30, 3), library_seconds=round(meta["seconds"]["total"], 1)))
    return rows


def constants():
    """Product constants of the signals: per-layer location and dispersion of the normal maps,
    then the median and MAD of every standardised signal over the normal references."""
    rows = []
    for path in sorted((R / "banks").glob("*/bank.json")):
        meta = load(path)
        state = meta["signals"]
        base = dict(dataset=meta["dataset"], product=meta["category"], visual_rows=state["cells"])
        for kind, values in (("layer_location", state["loc"]), ("layer_dispersion", state["disp"])):
            rows += [dict(base, kind=kind, name=f"map_{i}", value=v) for i, v in enumerate(values)]
        for kind in ("center", "spread"):
            rows += [dict(base, kind=f"signal_{kind}", name=name, value=v) for name, v in state[kind].items()]
    return rows


def disk():
    """(folder, bytes, files) of every top-level entry of the run tree."""
    rows = []
    for path in sorted(R.iterdir()):
        files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        rows.append((path.name, sum(p.stat().st_size for p in files), len(files)))
    return sorted(rows, key=lambda item: -item[1])


def ledger(index, recs, win, jobs, costs, pilots, gate):
    hours = sum(w["hours"] for w in win)
    busy = sum(w["busy_hours"] for w in win)
    begin, end = (min(w["start_epoch"] for w in win), max(w["end_epoch"] for w in win)) if win else (None, None)
    job_hours = sum(j["hours"] for j in jobs)
    by_kind = Counter()
    for j in jobs:
        by_kind[j["kind"]] += j["hours"]
    first = min([j["start_epoch"] for j in jobs] + [w["start_epoch"] for w in win])
    per_card = Counter()
    for w in win:
        per_card[w["gpu"]] += w["hours"]
    lines = ["# E007 资源账", "",
             "local-measurement。gpu41，8 × RTX 3090 24 GiB，一卡一个进程。时间为本机时间。数字由 `python -m e007.closeout` 从运行目录算出，"
             "逐项来源是同目录的 `index.csv`、`gpu_windows.csv`、`jobs.csv`、`cost.csv`、`pilot.csv`。", "",
             "## GPU 小时与挂钟", "",
             "小试、对账和诊断的窗口从进程启动算起。有作业记录的 "
             f"{sum(j['source'].startswith('job record') for j in jobs)} 个，启动时刻是作业记录的时刻减去模型加载时间（{LOAD_SECONDS} 秒，estimate）；"
             "其余按日志里的首末时间戳，同样减去模型加载时间。", "",
             "| 项 | 值 |", "|---|---|",
             f"| 正式运行 worker 进程数 | {len(win)} |",
             f"| 正式运行 GPU 小时（进程启动到退出，含模型加载） | {hours:.3f} |",
             f"| 其中在分片上的时间 | {busy:.2f} |",
             f"| 平均每卡（worker 窗口之和除以用到的卡数） | {hours / max(len({w['gpu'] for w in win}), 1):.2f} 小时 |",
             *( [f"| 正式运行挂钟（第一个 worker 启动到最后一个分片完成） | {(end - begin) / 3600:.2f} 小时，{iso(begin)} → {iso(end)} |"]
                if win else ["| 正式运行挂钟 | 尚无 worker 退出 |"]),
             *( [f"| 卡时（卡数 × 挂钟）与 worker 窗口之和的差，即显卡空着的时间 | {(len({w['gpu'] for w in win}) * (end - begin)) / 3600 - hours:.2f} |"]
                if win else []),
             *(f"| {KINDS[kind]} GPU 小时 | {spent:.3f} |" for kind, spent in sorted(by_kind.items())),
             f"| 小试、672² 对账与注意力实现诊断合计 GPU 小时 | {job_hours:.3f} |",
             f"| 合计 GPU 小时 | {hours + job_hours:.3f} |",
             *( [f"| 全程挂钟（第一次小试到正式运行结束） | {(end - first) / 3600:.2f} 小时，{iso(first)} → {iso(end)} |"]
                if win else []),
             "", "每张卡（正式运行）：", ""]
    lines += [f"- GPU {g}：{per_card[g]:.2f} 小时" for g in sorted(per_card)]
    lines += ["", "## 处理量", "", "| 库 | 队列 | 图 | 分片 | 分片秒/图 |", "|---|---|---:|---:|---:|"]
    for ds in DATASETS:
        for phase in ("bank", "cal", "test"):
            mine = [r for r in index if r["dataset"] == ds and r["phase"] == phase and r["state"] == "done"]
            images = sum(int(r["images"]) for r in mine if r["images"] not in ("", None))
            seconds = sum(float(r["gpu_seconds"]) for r in mine if r["gpu_seconds"] != "")
            rate = (f"{seconds / images:.2f}" if images and phase != "bank"
                    else f"{seconds / len(mine):.0f} 秒/个" if phase == "bank" and mine else "—")
            lines.append(f"| {ds} | {phase} | {images if images else '—'} | {len(mine)} | {rate} |")
    total = sum(int(r["images"]) for r in index if r["state"] == "done" and r["phase"] != "bank")
    lines += ["", f"判分图数合计 {total}，每图 10 个语言回答，共 {total * len(ARMS):,} 次回答。", "",
              "## 单图耗时（正式运行实测，`cost.csv`）", "",
              "| 库 | 队列 | 图 | 视觉塔 | 特征 | 选格 | 读出合计 | 全流程 | 视觉行 | 保留行 |", "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for c in costs:
        readout = sum(c[f"readout_{arm}"] for arm in ARMS)
        lines.append(f"| {c['dataset']} | {c['cohort']} | {c['images']} | {c['vision_mean']:.2f} | {c['features_total_mean']:.2f} | "
                     f"{c['select_mean']:.2f} | {readout:.2f} | {c['total_mean']:.2f} | {c['visual_rows']} | {c['kept_rows']} |")
    lines += ["", "单位为秒，按图平均。特征含正常库检索；选格含 D1 残差；读出合计为 10 个回答之和。", ""]
    if win:
        peak = max(w["peak_allocated_gib"] for w in win)
        lines += [f"正式运行显存峰值（PyTorch 已分配）：{peak:.2f} GiB，容量 23.58 GiB。`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。", ""]
    if pilots:
        latest = [p for p in pilots if p["log"] == max(p["log"] for p in pilots)]
        lines += ["## 小试预计与实际", "",
                  "预计取自最后一次成功的小试（`pilot.csv` 中最后一组行）：每库按小试产品的平均单图全流程秒数乘以该库的校准图和测试图数，"
                  "正常库按小试的平均建库秒数乘以产品数；挂钟按 8 张卡平摊。实际取自分片计时。", "",
                  "| 库 | 小试产品 | 小试秒/图 | 正式秒/图 | 图数 | 预计 GPU 小时 | 实际 GPU 小时 |", "|---|---:|---:|---:|---:|---:|---:|"]
        estimate = 0.0
        for ds in DATASETS:
            mine = [p for p in latest if p["dataset"] == ds]
            data = Dataset(ds)
            done = [r for r in index if r["dataset"] == ds and r["state"] == "done"]
            images = sum(int(r["images"]) for r in done if r["phase"] != "bank")
            seconds = sum(float(r["gpu_seconds"]) for r in done)
            if not mine:
                continue
            want = len(data.cal) + len(data.test)
            planned = want * float(np.mean([p["seconds_per_image"] for p in mine])) + len(data.cats) * float(
                np.mean([p["bank_seconds"] for p in mine]))
            estimate += planned
            rate = f"{seconds / images:.2f}" if images else "—"
            lines.append(f"| {ds} | {len(mine)} | {np.mean([p['seconds_per_image'] for p in mine]):.2f} | {rate} | "
                         f"{images} | {planned / 3600:.2f} | {seconds / 3600:.2f} |")
        wall = f"{(end - begin) / 3600:.2f}" if win else "—"
        lines += ["", f"小试折算的全量预计：{estimate / 3600:.2f} GPU 小时，8 张卡约 {estimate / 3600 / 8:.2f} 小时；"
                      f"实际（含建库）：{hours:.2f} GPU 小时，挂钟 {wall} 小时。", ""]
    lines += ["## 校准闸", ""]
    if gate.get("first_check"):
        first, release, recheck = gate["first_check"], gate.get("release", {}), gate.get("recheck", {})
        lines += [f"校准分片全部完成后，首次检查 {first['checked_at']} 拦下 {first['products_flagged']} 个产品，没有放行；"
                  f"执行者 {release.get('time_local', '')} 手工放行，理由记在 `calibration_gate.json` 的 `release` 里；"
                  f"改正检查后复核 {recheck.get('time_local', '—')}，{'通过' if recheck.get('passed') else '未通过'}。"
                  "逐产品的校准报警数见同一文件的 `calibration`。", ""]
    else:
        lines += ["运行目录里还没有校准闸记录。", ""]
    used = disk()
    lines += ["## 磁盘（收尾时，删除前）", "", "`" + str(R) + "`", "", "| 目录 | GB | 文件数 |", "|---|---:|---:|"]
    lines += [f"| {name} | {size / 1e9:.2f} | {files:,} |" for name, size, files in used]
    lines += [f"| 合计 | {sum(size for _, size, _ in used) / 1e9:.2f} | {sum(files for _, _, files in used):,} |", ""]
    return "\n".join(lines) + "\n"


def utc(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + "+00:00"


def run_records(index, win, jobs):
    """The Run records of the repository convention: the GPU run, and the tables scored on it."""
    import platform
    import transformers
    import torch
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    ids = (R / "records" / "ids.txt").read_text().split()
    plan = load(R / "config.json")
    root = ROOT
    remote = "ssh://gpu41" + str(EXP)
    rel = lambda path: str(Path(path).resolve().relative_to(root))
    cards = sorted({w["gpu"] for w in win})
    with (RUNS / "checks.csv").open(newline="", encoding="utf-8") as fp:
        failed = [r["check"] for r in csv.DictReader(fp) if r["status"] == "FAIL"]
    common = dict(
        experiment_id="E007", git_commit=plan["git"], working_tree_hash=digest(plan["code"]), snapshot_uri=remote + "/e007",
        config_hash=sha256_file(R / "config.json"), config_uri=remote + "/configs/native_run.json",
        model_revision={"qwen": REV, "assets_lock_sha256": sha256_file(LOCK)},
        dataset_revision={ds: {"manifest_sha256": m["sha256"], "revision": m["revision"]} for ds, m in plan["manifests"].items()},
        evaluator_revision=digest({name: sha256_file(EXP / "e007" / name) for name in
                                   ("replay.py", "metrics.py", "bootstrap.py", "tables.py")}
                                  | {"E006/stats_bootstrap6.py": sha256_file(EXP.parent / "E006-diversity-anomaly-suppression/stats_bootstrap6.py")}),
        hardware={"host": "gpu41", "cpu": cpu, "device": "RTX 3090 24 GiB", "gpus": cards, "mode": "one process per card"},
        environment={"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__, "attention": "SDPA; the vision tower stays on the library call (math kernel)",
                     "cuda_alloc_conf": plan["cuda_alloc_conf"]})
    prefix = f"cd {EXP} && PYTHONPATH={EXP} {PY} -B"
    hours = sum(float(w["hours"]) for w in win)
    extra = sum(float(j["hours"]) for j in jobs)
    begin = min([float(w["start_epoch"]) for w in win] + [float(j["start_epoch"]) for j in jobs])
    end = max(float(w["end_epoch"]) for w in win)
    scored = [r for r in index if r["phase"] != "bank"]
    images = sum(int(r["images"]) for r in scored if r["state"] == "done")
    inference = dict(
        common, run_id=ids[0], kind="inference", status="passed" if not failed else "incomplete", parent_run_ids=[],
        split="cal-test", artifact_uri="ssh://gpu41" + str(R), gpu_hours=round(hours + extra, 4), metrics=[],
        command=prefix + " -u -m e007.fleet run",
        dispatch_note="One worker per free card; e007.gate holds the test shards until the calibration shards have passed.",
        source_records=[rel(RUNS / name) for name in ("index.csv", "gpu_windows.csv", "jobs.csv", "cost.csv", "ledger.md", "checks.csv")]
                       + [rel(CONFIGS / "native_run.json")],
        acceptance=dict(
            tag="native-resolution default list", start_utc=utc(begin), end_utc=utc(end), wall_hours=round((end - begin) / 3600, 4),
            gpu_hours_workers=round(hours, 4), gpu_hours_pilot_parity_and_attention_diagnostic=round(extra, 4),
            worker_processes=len(win), cards=len(cards),
            shards=len(index), score_shards=len(scored), banks=sum(1 for r in index if r["phase"] == "bank"),
            unfinished_shards=sum(1 for r in index if r["state"] != "done"), retried_shards=sum(1 for r in index if r["retried"] == "1"),
            images=images, answers_per_image=len(ARMS), failed_checks=failed,
            run_id_allocated="2026-12-18T20:03:56Z, after dispatch: the E007 plan did not call for registration before the first job"),
        evidence=[
            dict(uri="ssh://gpu41" + str(R), retention="temporary", state="cleaned",
                 note="shard records, pick orders, libraries, logs and worker states; deleted at closeout"),
            dict(uri=remote + "/runs/index.csv", retention="key", state="available",
                 note="per shard: card, window, worker log, hashes of its record and order files"),
            *[dict(uri=remote + f"/results/scores_{ds}.csv", retention="key", state="available",
                   size_bytes=(EXP / "results" / f"scores_{ds}.csv").stat().st_size, sha256=sha256_file(EXP / "results" / f"scores_{ds}.csv"),
                   note="per-image scores, signals and kept rows; kept on gpu41, not in Git") for ds in DATASETS],
            dict(uri=remote + "/runs/attention_variants.json", retention="key", state="available",
                 note="a separate one-card diagnostic after the run: the library attention call against the chunked math kernel")])
    metrics = []
    for r in rows_of_results("table2_native_internal"):
        for name, unit in (("micro", "images"), ("fp", "images"), ("tp", "images"), ("auroc", "fraction"), ("ap", "fraction")):
            metrics.append(dict(task=r["dataset"], split="test", arm=r["config"], name=name, unit=unit,
                                source="results/table2_native_internal.csv", value=int(r[name]) if unit == "images" else float(r[name])))
    evaluation = dict(
        common, run_id=ids[1], kind="evaluation", status="passed" if not failed else "incomplete", parent_run_ids=[ids[0]],
        split="test", artifact_uri=remote + "/results", gpu_hours=0.0, command=prefix + " -m e007.tables",
        source_records=[rel(EXP / "results" / name) for name in (
            "table1_same_config.csv", "table2_native_internal.csv", "table2_mapping_variants.csv", "branches.csv",
            "products.csv", "thresholds.csv", "signal_distribution.csv",
            "intervals_table1.csv", "intervals_table2.csv", "intervals_variants.csv")],
        metrics=metrics,
        acceptance=dict(
            tag="tables and paired intervals", configurations=len({m["arm"] for m in metrics}), bootstrap_draws=DRAWS, seed=42,
            reference="E006 archives at 672 x 672, recomputed and checked against the published numbers",
            thresholds="per product and configuration, the ceil(0.95 n)-th smallest calibration score, alarms strictly above"))
    folder = R / "records"
    folder.mkdir(parents=True, exist_ok=True)
    for record in (inference, evaluation):
        (folder / f"{record['run_id']}.json").write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=1) + "\n")
    return inference, evaluation


def rows_of_results(name):
    with (EXP / "results" / f"{name}.csv").open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main(with_records=False):
    RUNS.mkdir(exist_ok=True)
    CONFIGS.mkdir(exist_ok=True)
    index = shards()
    recs = records(index)
    win, job = worker_windows(), jobs()
    pilots = pilot()
    write_csv(RUNS / "index.csv", index)
    write_csv(RUNS / "gpu_windows.csv", win)
    write_csv(RUNS / "jobs.csv", job)
    costs = cost(recs)
    write_csv(RUNS / "cost.csv", costs)
    write_csv(RUNS / "pilot.csv", pilots)
    parity()
    attention()
    gate = gate_record()
    write_csv(RUNS / "checks.csv", checks(index, recs, gate))
    write_csv(CONFIGS / "grids.csv", grids())
    write_csv(CONFIGS / "signal_constants.csv", constants())
    if (R / "config.json").exists():
        shutil.copyfile(R / "config.json", CONFIGS / "native_run.json")
    (RUNS / "ledger.md").write_text(ledger(index, recs, win, job, costs, pilots, gate))
    log("closeout written", RUNS, CONFIGS, f"{len(recs)} records")
    if with_records:
        for record in run_records(index, win, job):
            log("run record", R / "records" / f"{record['run_id']}.json", record["kind"], record["status"], record["gpu_hours"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", action="store_true", help="also write the two Run records")
    main(ap.parse_args().records)
