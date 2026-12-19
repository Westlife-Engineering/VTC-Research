"""Closeout of E008: shard index, GPU windows and ledger, scale, checks, run records, and the removal
of the run tree once everything that the report quotes is in ``results/``.

    python -m e008.closeout records     # runs/: hold.json, index.csv, gpu_windows.csv, scale.json, ledger.md; configs/
    python -m e008.closeout checks      # runs/checks.csv (after collect, intervals, report, figures)
    python -m e008.closeout runs        # two Run records in runs/, registered under results/runs/
    python -m e008.closeout cleanup     # removes .tmp/e008, re-renders the report, writes runs/cleanup.json
"""
from __future__ import annotations

import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .collect import RESULTS, read  # noqa: F401  (also puts E007 on the path)
from .common import DATASETS, EXP, PY, REV, ROOT, R, budget, digest, load, log, sha256_file

RUNS = EXP / "runs"
CONFIGS = EXP / "configs"
E007 = EXP.parent / "E007-native-resolution-routing"
E006 = EXP.parent / "E006-diversity-anomaly-suppression"
TOPIC = "industrial-visual-routing"
EXPERIMENT = "E008"  # the repository's experiment key, not the directory name
WAVE_LABEL = {"core": "主通道", "baselines": "论文基线", "sixteen": "追加 1/16", "six": "追加 1/6", "extra": "追加 1/6 的论文基线"}
# cells compared as text, and as numbers within a tolerance
TEXT_TABLES = ("curve", "variants", "products", "thresholds", "branches", "cp_distribution", "gates", "third", "fractions")
LAUNCHES_WITHOUT_LOG = 0  # worker launches that left no log at all: gone at once, counted as no time on a card
NUMBER_COLUMNS = {"auroc", "ap", "cut", "kept_share_mean", "median", "q05", "q95"}


def write(name, rows):
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / name).open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stamp(seconds):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(seconds)) if seconds else ""


def utc(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + "+00:00"


def np_budget(cells, d):
    return np.array([budget(int(n), d) for n in cells])


def size(path):
    files = [f for f in Path(path).rglob("*") if f.is_file() and not f.is_symlink()]
    return sum(f.stat().st_size for f in files), len(files)


def scheduler_end():
    """The last event with which the scheduler said it was leaving, if it did."""
    path = R / "fleet/events.jsonl"
    last = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("event") in ("stopped", "drained", "holding_without_gate"):
                last = r
    return last


def decisions():
    """Waves taken out of the queue by a decision during the run (``cancelled.jsonl``, written by the
    run tree's ``tools/cancel_wave.py``): when, what, why, and the cards set free at the same time."""
    out = []
    path = R / "cancelled.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out.append(dict(at=stamp(r["time"]), epoch=float(r["time"]), wave=r["wave"], prefix=r["prefix"], shards=len(r["shards"]),
                            keys=set(r["shards"]), images=int(r["images"]), cards=sorted(int(c) for c in r["cards_set_free"]),
                            reason=r["reason"]))
    return out


def set_free():
    """Cards on which no worker was started from a moment on (``EXCLUDE``, read by the scheduler every
    tick); ``since`` is when they were set free."""
    path = R / "EXCLUDE"
    if not path.exists():
        return dict(cards=[], since=0.0, since_text="")
    cards = sorted(int(c) for c in path.read_text().split())
    # EXCLUDE is written before the workers on these cards are interrupted, the decision recorded once they left
    moments = [d["epoch"] for d in decisions() if d["cards"]] + [path.stat().st_mtime]
    return dict(cards=cards, since=min(moments), since_text=stamp(min(moments)))


def hold_instances():
    """Every start of the hold tool on the day of the run, from its own log: the cards, the limit, and
    the end once the instance has left. The hold is not work of this experiment."""
    path = Path("/tmp/vtc-hold-native-resolution/hold.log")
    if not (path.exists() and (R / "config.json").exists()):
        return []
    day = time.strftime("%Y-%m-%d", time.localtime(load(R / "config.json")["created"]))
    earliest = load(R / "config.json")["created"] - 3600  # the hold before the run; earlier instances of the day were not this run's
    out = []
    for line in path.read_text().splitlines():
        if not line.startswith(day):
            continue
        at = time.mktime(time.strptime(line[:19], "%Y-%m-%d %H:%M:%S"))
        if at < earliest:
            continue
        cards = sorted(int(c) for c in line.split("GPU=[")[1].split("]")[0].split()) if "GPU=[" in line else []
        if "启动" in line:
            out.append(dict(started=stamp(at), cards=cards, minutes=int(line.split("时限=")[1].split()[0]),
                            until=stamp(at + 60 * int(line.split("时限=")[1].split()[0])), ended=""))
        elif out and ("已全部退出" in line or "终止" in line):
            open_ = [o for o in out if not o["ended"]]
            same = [o for o in open_ if cards and o["cards"] == cards] or open_
            if same:
                same[0]["ended"] = stamp(at)
    return out

def gpu_of_shard():
    """Card of every finished shard: the one whose worker last reported it done (a shard run again
    after a re-queue is reported by more than one worker log)."""
    out = {}
    for path in sorted((R / "logs").glob("worker-gpu*.log")):
        name = re.match(r"worker-gpu(\d+)-(\d+)", path.name)
        if not name:
            continue
        for m in re.finditer(r"done (\S+) (\S+) (\d+)s", path.read_text(errors="replace")):
            candidate = (int(name.group(2)), int(name.group(1)))
            if out.get(m.group(1), (0, 0)) < candidate:
                out[m.group(1)] = candidate
    return {key: gpu for key, (_, gpu) in out.items()}


def hold():
    """The real-load hold before the run (LLaVA-1.5-7B loops, E007's ``tools/hold/hold.sh``), from its
    logs: the instance that held the cards when the run was planned, and when each card stopped."""
    source = Path("/tmp/vtc-hold-native-resolution")
    plan = load(R / "config.json")
    day = time.strftime("%Y-%m-%d", time.localtime(plan["created"]))
    starts = sorted(time.mktime(time.strptime(line[:19], "%Y-%m-%d %H:%M:%S"))
                    for line in (source / "hold.log").read_text().splitlines() if line.startswith(day) and "启动" in line)
    before = [t for t in starts if t < plan["created"]]
    if not before:
        return dict(day=day, cards={}, events=[], gpu_hours=0.0, note="no hold before the run")
    since, until = stamp(before[-1]), stamp(plan["created"])
    cards = {}
    for path in sorted(source.glob("gpu*.log")):
        lines = [line for line in path.read_text(errors="replace").splitlines() if since <= line[:19] < until]
        if len(lines) < 2:
            continue
        first = time.mktime(time.strptime(lines[0][:19], "%Y-%m-%d %H:%M:%S"))
        last = time.mktime(time.strptime(lines[-1][:19], "%Y-%m-%d %H:%M:%S"))
        cards[path.stem] = dict(started=lines[0][:19], last_line=lines[-1][:19], hours=round((last - first) / 3600, 4),
                                rate=lines[-1].split("it/s=")[1].split()[0] if "it/s=" in lines[-1] else "",
                                peak_mib=int(lines[-1].split("peak_alloc_MiB=")[1]) if "peak_alloc_MiB=" in lines[-1] else "")
    record = dict(day=day, load="LLaVA-1.5-7B, batch 1, 64 tokens per call (E007 tools/hold/hold.sh)", cards=cards,
                  events=[line for line in (source / "hold.log").read_text().splitlines() if since <= line[:19] < until],
                  gpu_hours=round(sum(c["hours"] for c in cards.values()), 3),
                  note="按要求用真实负载占卡，不产出任何结果；各卡从加载完成到日志最后一行计")
    (RUNS / "hold.json").write_text(json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return record


def shards():
    """One line per finished shard. ``failed`` keeps the archived copies of records that were
    re-queued or reset; a failure still open has no record in ``done``."""
    cards = gpu_of_shard()
    rows, open_failures = [], []
    done = {p.name for p in (R / "queue/done").glob("*.json")}
    for path in sorted((R / "queue/done").glob("*.json")):
        rec = load(path)
        ratios, arms = rec.get("ratios") or [], rec.get("arms") or []
        rows.append(dict(dataset=rec["ds"], product=rec["cat"], phase=rec.get("phase", ""), wave=rec.get("wave", ""),
                         kind=rec["kind"], key=rec["key"], attempt=rec.get("attempt", 1),
                         planned_images=len(rec["ids"]), images=rec.get("images", 0), gpu=cards.get(rec["key"], ""),
                         answers=rec.get("images", 0) * len(ratios) * len(arms),
                         start=stamp(rec["finished"] - rec["seconds"]), end=stamp(rec["finished"]),
                         start_epoch=round(rec["finished"] - rec["seconds"], 1), end_epoch=round(rec["finished"], 1),
                         seconds=round(rec["seconds"], 1), retried=int(rec.get("attempt", 1) > 1),
                         record=rec.get("jsonl", ""), record_sha256=rec.get("jsonl_sha256", "")))
    for path in sorted((R / "queue/failed").glob("*.json")):
        if path.name.split(".")[0] + ".json" not in done:
            open_failures.append(load(path)["key"])
    rows.sort(key=lambda r: (r["start_epoch"], r["key"]))
    write("index.csv", rows)
    return rows, open_failures


def code_at(moment, plan):
    """The measurement module a worker had loaded that was launched at ``moment``: the code in force
    then, read from the plan's history of code changes (an entry keeps what its time replaced)."""
    for entry in plan.get("core_history", []):
        if entry["time"] > moment:
            return entry["old"]["e008/sweep.py"]
    return plan["core"]["e008/sweep.py"]


def never_started():
    """The shards still pending when the run ended: what the stop, or nothing, left unstarted."""
    shards = [load(p) for p in (R / "queue/pending").glob("*.json")] if (R / "queue/pending").exists() else []
    return dict(shards=len(shards), images=sum(len(s["ids"]) for s in shards))


def explained_cuts():
    """(dataset, fraction) pairs for which shards were never started: those still pending and those
    taken out of the queue by a decision. A fraction read for some products only is accounted for by
    one of them."""
    out = set()
    for folder in ("pending", "cancelled"):
        if not (R / "queue" / folder).exists():
            continue
        for path in (R / "queue" / folder).glob("*.json"):
            shard = load(path)
            out |= {(shard["ds"], int(d)) for d in shard.get("ratios") or []}
    return out


def windows():
    """Time on the cards: every worker window (start to exit, or up to now while it runs), the pilot and
    the check jobs. ``sweep`` is the hash of the measurement module the worker had loaded. A worker
    that was launched but left no exit record (it crashed before the record was written in
    ``finally``) has a window from the launch to the last line of its log, ``record`` false."""
    global LAUNCHES_WITHOUT_LOG
    from e007.fleet import alive
    rows = []
    for path in sorted((R / "workers").glob("gpu*.exit-*.json")):
        w = load(path)
        rows.append(dict(kind="worker", gpu=w["gpu"], pid=w["pid"], start_epoch=round(w["started"], 1), end_epoch=round(w["ended"], 1),
                         start=stamp(w["started"]), end=stamp(w["ended"]), hours=round((w["ended"] - w["started"]) / 3600, 4),
                         busy_hours=round(w.get("busy", 0.0) / 3600, 4), images=w.get("images", 0), shards=w.get("shards", 0),
                         stopped_mid_shard=bool(w.get("mid_shard")), killed=bool(w.get("killed")),
                         peak_allocated_gib=round(w.get("peak_allocated", 0) / 2**30, 2),
                         sweep=(w.get("core") or {}).get("e008/sweep.py", "")[:12], log=w.get("log", ""), record=True))
    for path in sorted((R / "workers").glob("gpu*.json")):  # a worker still on a card, up to now
        try:
            w = load(path)
        except ValueError:
            continue
        if w.get("kind") == "bank" or not alive(w["pid"]):
            continue
        rows.append(dict(kind="worker", gpu=w["gpu"], pid=w["pid"], start_epoch=round(w["started"], 1), end_epoch=round(time.time(), 1),
                         start=stamp(w["started"]), end=stamp(time.time()) + "（仍在跑）",
                         hours=round((time.time() - w["started"]) / 3600, 4), busy_hours="", images=w.get("done", 0), shards="",
                         stopped_mid_shard=False, killed=False, peak_allocated_gib="", sweep="", log="", record=True))
    known = {str(r["pid"]) for r in rows}
    plan = load(R / "config.json") if (R / "config.json").exists() else {}
    LAUNCHES_WITHOUT_LOG = 0
    if (R / "fleet/events.jsonl").exists() and plan:
        for line in (R / "fleet/events.jsonl").read_text().splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") != "launch" or str(e["pid"]) in known:
                continue
            log = Path(e["log"])
            if not log.exists():
                LAUNCHES_WITHOUT_LOG += 1
                continue
            end = log.stat().st_mtime
            rows.append(dict(kind="worker", gpu=e["gpu"], pid=e["pid"], start_epoch=round(e["time"], 1), end_epoch=round(end, 1),
                             start=stamp(e["time"]), end=stamp(end) + "（没有退出记录）", hours=round((end - e["time"]) / 3600, 4),
                             busy_hours="", images=0, shards="", stopped_mid_shard=False, killed=True, peak_allocated_gib="",
                             sweep=code_at(e["time"], plan)[:12], log=str(log.relative_to(R)), record=False))
    for path in sorted((R / "jobs").glob("*.json")):
        j = load(path)
        rows.append(dict(kind=j.get("kind", "job"), gpu=j.get("gpu", ""), pid="", start_epoch=round(j["start"], 1),
                         end_epoch=round(j["end"], 1), start=stamp(j["start"]), end=stamp(j["end"]),
                         hours=round((j["end"] - j["start"]) / 3600, 4), busy_hours="", images=j.get("images", 0), shards="",
                         stopped_mid_shard=False, killed=False, peak_allocated_gib="", sweep="", log=j.get("name", path.stem), record=True))
    rows.sort(key=lambda r: (r["start_epoch"], str(r["gpu"])))
    write("gpu_windows.csv", rows)
    return rows


def scale(index, windows_rows):
    waves = {}
    for r in index:
        if r["wave"] == "check":
            continue
        w = waves.setdefault(r["wave"], dict(shards=0, bank_shards=0, images=0, answers=0, seconds=0.0, first=1e18, last=0.0,
                                             images_of={}))
        w["shards"] += 1
        w["bank_shards"] += r["kind"] == "bank"
        w["seconds"] += r["seconds"]
        w["answers"] += r["answers"]
        if r["kind"] != "bank":
            w["images"] += r["images"]
            w["images_of"][r["dataset"]] = w["images_of"].get(r["dataset"], 0) + r["images"]
        w["first"], w["last"] = min(w["first"], r["start_epoch"]), max(w["last"], r["end_epoch"])
    workers = [r for r in windows_rows if r["kind"] == "worker"]
    jobs = [r for r in windows_rows if r["kind"] != "worker"]
    held = load(RUNS / "hold.json")["gpu_hours"] if (RUNS / "hold.json").exists() else 0.0
    # Windows of the first version of the measurement module: their calibration shards were run again
    # after CP31 was made to follow the kept rows; the product libraries they built stayed.
    earliest = {}
    for r in workers:
        if r["sweep"]:
            earliest[r["sweep"]] = min(earliest.get(r["sweep"], 1e18), r["start_epoch"])
    superseded = dict(windows=0, hours=0.0, images=0, sweep="")
    if earliest:
        first_hash = min(earliest, key=earliest.get)
        first = [r for r in workers if r["sweep"] == first_hash]
        superseded = dict(windows=len(first), hours=round(sum(r["hours"] for r in first), 3),
                          images=sum(r["images"] for r in first), sweep=first_hash)
    worker_hours = round(sum(r["hours"] for r in workers), 3)
    other_hours = round(sum(r["hours"] for r in jobs), 3)
    core = waves.get("core")
    free = set_free()
    interrupted = sum(1 for r in workers if free["cards"] and free["since"] < r["end_epoch"] <= free["since"] + 120)
    out = dict(
        images=core["images"] if core else 0, images_of=core["images_of"] if core else {},
        images_by_wave={w: v["images"] for w, v in waves.items()},
        answers=sum(v["answers"] for v in waves.values()), answers_by_wave={w: v["answers"] for w, v in waves.items()},
        waves={w: dict(shards=v["shards"], bank_shards=v["bank_shards"], images=v["images"], answers=v["answers"],
                       gpu_hours=round(v["seconds"] / 3600, 3), started=stamp(v["first"]), finished=stamp(v["last"]))
               for w, v in waves.items()},
        gpu_hours=round(worker_hours + other_hours + held, 3), worker_hours=worker_hours, other_hours=other_hours,
        hold_hours=held, shard_hours=round(sum(r["seconds"] for r in index) / 3600, 3), superseded=superseded,
        worker_windows=len(workers), workers_stopped_mid_shard=sum(r["stopped_mid_shard"] for r in workers),
        check_shards=sum(r["wave"] == "check" for r in index), shards=len(index),
        first_start=min((r["start"] for r in workers), default=""), last_end=max((r["end"] for r in workers + jobs), default=""),
        stop_after=stamp(load(R / "config.json")["stop_after"]) if (R / "config.json").exists() else "",
        cancelled=[dict(wave=d["wave"], at=d["at"], shards=d["shards"], images=d["images"], reason=d["reason"]) for d in decisions()],
        cards_used=sorted({int(r["gpu"]) for r in workers if str(r["gpu"]).isdigit()}),
        cards_set_free=dict(cards=free["cards"], since=free["since_text"]), holds=hold_instances(),
        workers_interrupted_when_set_free=interrupted,
        windows_without_record=sum(not r["record"] for r in workers),
        hours_without_record=round(sum(r["hours"] for r in workers if not r["record"]), 3), launches_without_log=LAUNCHES_WITHOUT_LOG,
        never_started=never_started(),
        core_started=stamp(core["first"]) if core else "", core_finished=stamp(core["last"]) if core else "",
        all_finished=stamp(max((v["last"] for v in waves.values()), default=0.0)),
        peaks={str(g): max((r["peak_allocated_gib"] for r in workers if str(r["gpu"]) == str(g) and r["peak_allocated_gib"]), default=0)
               for g in sorted({r["gpu"] for r in workers}, key=str)})
    (RUNS / "scale.json").write_text(json.dumps(out, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return out


def ledger(s, failures):
    free = s["cards_set_free"]
    kept = sorted(set(s["cards_used"]) - set(free["cards"]))
    cards_line = (f"开跑时 8 张卡都用；{free['since'][5:16]} 起 {len(free['cards'])} 张（{'、'.join(str(c) for c in free['cards'])} 号卡）"
                  f"按用户的要求让给别的实验，本实验此后不再在这些卡上起 worker，只用 {len(kept)} 张。这些卡上的占位进程是替用户占的，"
                  "不计入本实验。"
                  + (f"让卡时有 {s['workers_interrupted_when_set_free']} 个 worker 正在跑被取消那一波的分片"
                     "（不只在让出的卡上），它们在分片中途被打断，占卡的时间照常计入上面的数。" if s.get("workers_interrupted_when_set_free") else "")
                  if free["cards"] else "8 张卡都用到了最后。")
    lines = ["# E008 资源账", "",
             f"gpu41 的 RTX 3090。共 {s['gpu_hours']:.3f} GPU 小时：E008 的 worker 占卡的窗口 {s['worker_hours']:.3f}"
             f"（{s['worker_windows']} 个窗口，{s['first_start']} 起），小试 {s['other_hours']:.3f}，开跑前按要求用真实负载占卡 "
             f"{s['hold_hours']:.3f}（`hold.json`）。跑完的分片在卡上实际用时 {s['shard_hours']:.3f} GPU 小时；与窗口的差额是模型加载、"
             "换代码重启，以及停在中途后从头重跑的分片。"
             + (f"其中 {s['windows_without_record']} 个窗口的 worker 崩溃时没有写退出记录：时长按调度器记下的启动时刻到日志最后一行计，"
                f"合计 {s['hours_without_record']:.3f} GPU 小时，已计入上面的数；"
                if s.get("windows_without_record") else "")
             + (f"另有 {s['launches_without_log']} 次启动没有留下日志（进程随即退出），按不占时间计。" if s.get("launches_without_log") else ""),
             "",
             cards_line,
             *(f"按决定取消：{WAVE_LABEL.get(c['wave'], c['wave'])} 这一波 {c['at'][5:16]} 移出队列，{c['shards']} 个分片"
               f"（{c['images']:,} 张图）没有测完，原因记在 `cancelled.jsonl`；已测完的读数保留。" for c in s["cancelled"]),
             "",
             f"作废重跑的部分：第一版代码的 {s['superseded']['windows']} 个 worker 窗口占了 {s['superseded']['hours']:.3f} GPU 小时"
             f"（{s['superseded']['images']:,} 张图的校准读数；集中度 CP31 改成随保留行数取之后全部重跑，建好的正常库保留）。"
             if s["superseded"]["images"] else "",
             "| 波次 | 分片（含建库） | 图数 | 语言回答 | GPU 小时 | 起 | 止 |", "|---|---|---|---|---|---|---|"]
    for wave, v in s["waves"].items():
        lines.append(f"| {wave} | {v['shards']}（{v['bank_shards']}） | {v['images']:,} | {v['answers']:,} | {v['gpu_hours']:.3f} | "
                     f"{v['started'][5:16] if v['started'] else ''} | {v['finished'][5:16] if v['finished'] else ''} |")
    lines += ["", f"另有上卡自检分片 {s['check_shards']} 个，不计入上表。worker 在分片中途被停掉 {s['workers_stopped_mid_shard']} 次"
                  "（换代码时），这些分片都从头重跑。" + (f"最终仍失败的分片：{'、'.join(failures)}。" if failures else "没有最终失败的分片。"), "",
              "各卡 worker 的峰值已分配显存（GiB）：" + "、".join(f"卡 {g} {v:.2f}" for g, v in s["peaks"].items()) + "。", "",
              "当天占位脚本的每一次启动（卡号、时限、结束时间）见 `scale.json` 的 `holds`。", "",
              "逐窗口见 `gpu_windows.csv`，逐分片见 `index.csv`（含每个分片的输出文件和 SHA-256）。实验结束后的占卡另记在 `hold_after.json`。"]
    (RUNS / "ledger.md").write_text("\n".join(lines) + "\n")


def configuration():
    """The resolved configuration kept in the repository: the plan the queue ran under, and per
    product and fraction what the carried quantities come to."""
    CONFIGS.mkdir(parents=True, exist_ok=True)
    shutil.copy(R / "config.json", CONFIGS / "compression_run.json")
    libraries = {}
    for path in sorted((R / "out/score").glob("*/*/*/*.jsonl")):
        if path.stem.startswith("00") or not (R / "queue/done" / f"{path.stem}.json").exists():
            continue
        with path.open() as fp:
            rec = json.loads(fp.readline())
        libraries[(rec["source"], rec["category"])] = rec["bank"]
    with (RESULTS / "gates.csv").open(newline="", encoding="utf-8") as fp:
        gates = list(csv.DictReader(fp))
    rows = []
    for r in gates:
        kept, visual = int(r["kept_rows"]), int(r["visual_rows"])
        assert kept == budget(visual, int(r["fraction"].split("/")[1])), "kept rows differ from round(N/d)"
        rows.append(dict(dataset=r["dataset"], product=r["product"], fraction=r["fraction"], visual_rows=visual, kept_rows=kept,
                         kept_share=round(kept / visual, 5), prefix_41=int(r["prefix_41"]), prefix_178=int(r["prefix_178"]),
                         prefix_180=int(r["prefix_180"]), swaps_1=int(r["swaps_1"]), swaps_4=int(r["swaps_4"]),
                         cp_top=int(r["cp_top"]), cp_over=int(r["cp_over"]),
                         library_sha256=libraries.get(("VisA" if r["dataset"] == "VisA" else "MVTec", r["product"]), "")))
    with (CONFIGS / "grids.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def records():
    hold()
    if (R / "pilot").exists():  # the pilot's readings and timings
        for path in sorted((R / "pilot").glob("native-gpu*.json")):
            shutil.copy(path, RUNS / f"pilot-{path.name.split('-')[1]}.json")
    for source, target in ((R / "queue/gate.json", "gate.json"), (R / "waves.jsonl", "waves.jsonl"), (R / "hold_after.json", "hold_after.json"),
                           (R / "cancelled.jsonl", "cancelled.jsonl")):
        if source.exists():  # what the queue decided, kept with the records
            shutil.copy(source, RUNS / target)
    if (R / "tools").exists():  # how the run was led: the chain after the gate and after the fleet, the code change, the cancellation
        (RUNS / "tools").mkdir(exist_ok=True)
        for path in sorted((R / "tools").glob("*.py")):
            shutil.copy(path, RUNS / "tools" / path.name)
    index, failures = shards()
    win = windows()
    s = scale(index, win)
    ledger(s, failures)
    if (RESULTS / "gates.csv").exists():
        configuration()
    log("records", len(index), "shards", s["gpu_hours"], "GPU hours", "failures left", failures)


def tables_agree(a, b, tolerance=1e-3):
    """Where the point tables in two folders differ: counts and names as text, AUROC, AP and
    thresholds as numbers within ``tolerance``; also the largest such gap."""
    differ, widest = [], 0.0
    for name in TEXT_TABLES:
        pa, pb = Path(a) / f"{name}.csv", Path(b) / f"{name}.csv"
        if not pa.exists() and not pb.exists():
            continue
        if not (pa.exists() and pb.exists()):
            differ.append(f"{name}: only in one folder")
            continue
        with pa.open(newline="", encoding="utf-8") as fp:
            mine = list(csv.reader(fp))
        with pb.open(newline="", encoding="utf-8") as fp:
            other = list(csv.reader(fp))
        if mine[0] != other[0] or len(mine) != len(other):
            differ.append(f"{name}: {len(mine)} rows against {len(other)}")
            continue
        numbers = {j for j, head in enumerate(mine[0]) if head in NUMBER_COLUMNS}
        for i, (x, y) in enumerate(zip(mine[1:], other[1:])):
            for j, (u, v) in enumerate(zip(x, y)):
                if u == v:
                    continue
                if j in numbers:
                    widest = max(widest, abs(float(u) - float(v)))
                    if abs(float(u) - float(v)) <= tolerance:
                        continue
                differ.append(f"{name} row {i} ({x[0]}, {x[1]}, {x[2]}) {mine[0][j]}: {u} against {v}")
    return differ, widest


def tie_sensitivity(measured, on_grid):
    """How far the point readings move when readings on the same grid point are treated as equal
    (tables built from the same records, snapped and not snapped)."""
    out = dict(cells=0, changed=0, worst_count=0, where="", auroc_gap=0.0, ap_gap=0.0)
    for name in ("curve", "variants"):
        with (Path(measured) / f"{name}.csv").open(newline="", encoding="utf-8") as fp:
            mine = list(csv.DictReader(fp))
        with (Path(on_grid) / f"{name}.csv").open(newline="", encoding="utf-8") as fp:
            other = list(csv.DictReader(fp))
        assert len(mine) == len(other), name
        for x, y in zip(mine, other):
            assert (x["dataset"], x["fraction"], x["config"]) == (y["dataset"], y["fraction"], y["config"]), name
            out["cells"] += 1
            gap = max(abs(int(x[m]) - int(y[m])) for m in ("micro", "fp", "tp"))
            out["changed"] += bool(gap) or x["auroc"] != y["auroc"] or x["ap"] != y["ap"]
            if gap > out["worst_count"]:
                out.update(worst_count=gap, where=f"{x['dataset']} {x['fraction']} {x['config']}")
            out["auroc_gap"] = max(out["auroc_gap"], abs(float(x["auroc"]) - float(y["auroc"])))
            out["ap_gap"] = max(out["ap_gap"], abs(float(x["ap"]) - float(y["ap"])))
    return out


def run_records(index, windows_rows, scale_info):
    """The Run records of the repository convention: the GPU run, and the tables scored on it.
    They carry the two IDs allocated at closeout (``runs/run-ids.txt``)."""
    import torch
    import transformers
    from e007.bootstrap import DRAWS
    from e007.data import LOCK
    ids = (RUNS / "run-ids.txt").read_text().split()
    assert len(ids) == 2, "two run IDs: python tools/register_run.py --new-id --host gpu41, twice"
    plan = load(R / "config.json")
    remote = "ssh://gpu41" + str(EXP)
    rel = lambda path: str(Path(path).resolve().relative_to(ROOT))
    with (RUNS / "checks.csv").open(newline="", encoding="utf-8") as fp:
        failed = [r["check"] for r in csv.DictReader(fp) if r["result"] == "FAIL"]
    with (RESULTS / "fractions.csv").open(newline="", encoding="utf-8") as fp:
        cut = [f"{r['dataset']} {r['fraction']}" for r in csv.DictReader(fp) if r["partial"] == "1"]
    never = [load(p) for p in (R / "queue/pending").glob("*.json")]
    unstarted = sum(len(s["ids"]) for s in never)
    explained = explained_cuts()
    unexplained = [name for name in cut if (name.split()[0], int(name.split()[1].split("/")[1])) not in explained]
    workers = [w for w in windows_rows if w["kind"] == "worker"]
    jobs = [w for w in windows_rows if w["kind"] != "worker"]
    cards = sorted({str(w["gpu"]) for w in workers})
    taken = scale_info.get("cancelled", [])
    free = scale_info.get("cards_set_free", {}).get("cards", [])
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    common = dict(
        experiment_id="E008", git_commit=plan["git"], working_tree_hash=digest(plan["core"]), snapshot_uri=remote + "/e008",
        config_hash=sha256_file(CONFIGS / "compression_run.json"), config_uri=remote + "/configs/compression_run.json",
        model_revision={"qwen": REV, "assets_lock_sha256": sha256_file(LOCK)},
        dataset_revision={ds: {"manifest_sha256": m["sha256"], "revision": m["revision"]} for ds, m in plan["manifests"].items()},
        evaluator_revision=digest(
            {f"e007/{name}": sha256_file(E007 / "e007" / name) for name in ("replay.py", "metrics.py", "bootstrap.py", "data.py")}
            | {f"e008/{name}": sha256_file(EXP / "e008" / name) for name in ("collect.py", "intervals.py", "report.py")}
            | {"E006/stats_bootstrap6.py": sha256_file(E006 / "stats_bootstrap6.py")}),
        hardware={"host": "gpu41", "cpu": cpu, "device": "RTX 3090 24 GiB", "gpus": cards, "mode": "one process per card"},
        environment={"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                     "numpy": np.__version__, "attention": "SDPA; the vision tower stays on the library call (math kernel)",
                     "cuda_alloc_conf": plan["cuda_alloc_conf"]})
    prefix = f"cd {EXP} && PYTHONPATH={EXP} {PY} -B"
    begin = min([float(w["start_epoch"]) for w in workers + jobs])
    end = max(float(w["end_epoch"]) for w in workers)
    whole = not failed and not unstarted and not unexplained  # a wave taken out by a decision is a smaller scope, not a shortfall
    status = "passed" if whole else "incomplete"
    shared = [rel(RUNS / name) for name in ("index.csv", "gpu_windows.csv", "scale.json", "ledger.md", "checks.csv", "waves.jsonl",
                                            "hold.json", "hold_after.json", "gate.json", "cancelled.jsonl", "closeout-auto.txt",
                                            "all_path.json", "fastv.json")]
    shared += [rel(CONFIGS / name) for name in ("compression_run.json", "grids.csv")]
    shared = [name for name in shared if (ROOT / name).is_file()]  # a record points only at what exists
    inference = dict(
        common, run_id=ids[0], kind="inference", status=status, parent_run_ids=[], split="cal-test",
        artifact_uri="ssh://gpu41" + str(R), gpu_hours=round(scale_info["worker_hours"] + scale_info["other_hours"], 4), metrics=[],
        command=prefix + " -u -m e008.fleet run",
        dispatch_note="One worker per free card; e008.gate holds the test shards until the calibration shards have passed; "
                      "later waves join the same queue and run in key order."
                      + (f" Cards {free} were set free for the user at {scale_info['cards_set_free']['since']}: no worker was started "
                         "there afterwards." if free else ""),
        source_records=shared,
        acceptance=dict(
            tag="native resolution; kept fractions 1/2, 1/3, 1/4, 1/5, 1/8, 1/12"
                + ("".join(f"; {c['wave']} planned, cancelled on the user's decision at {c['at'][5:16]}" for c in taken)
                   if taken else "; and 1/16 as planned"), start_utc=utc(begin),
            end_utc=utc(end), wall_hours=round((end - begin) / 3600, 4), gpu_hours_workers=scale_info["worker_hours"],
            gpu_hours_pilot=scale_info["other_hours"], gpu_hours_real_load_hold_before_the_run=scale_info["hold_hours"],
            worker_processes=len(workers), cards=len(cards), shards=len(index),
            banks=scale_info["waves"].get("core", {}).get("bank_shards", 0), check_shards=scale_info["check_shards"],
            shards_never_started=len(never), images_never_started=unstarted, images=scale_info["images"], answers=scale_info["answers"],
            answers_by_wave=scale_info["answers_by_wave"], superseded_work=scale_info["superseded"], failed_checks=failed,
            fractions_read_for_some_products_only=cut, fractions_partial_without_a_pending_or_cancelled_shard=unexplained,
            windows_without_an_exit_record=scale_info.get("windows_without_record", 0), launches_without_a_log=scale_info.get("launches_without_log", 0),
            shards_cancelled_on_the_users_decision={c["wave"]: c["shards"] for c in taken},
            images_cancelled_on_the_users_decision={c["wave"]: c["images"] for c in taken}, cards_set_free_for_the_user=free,
            run_id_allocated="at closeout: the plan did not call for registration before the first job"),
        evidence=[
            dict(uri="ssh://gpu41" + str(R), retention="temporary", state="cleaned",
                 note="shard records, product libraries, logs and worker states; deleted at closeout"),
            dict(uri=remote + "/runs/index.csv", retention="key", state="available",
                 note="per shard: card, window, hash of its record file"),
            *[dict(uri=remote + f"/results/scores_{ds}.csv", retention="key", state="available", size_bytes=(RESULTS / f"scores_{ds}.csv").stat().st_size,
                   sha256=sha256_file(RESULTS / f"scores_{ds}.csv"),
                   note="per-image scores, signals and kept rows; kept on gpu41, not in Git") for ds in DATASETS],
            dict(uri=remote + "/results/curve.csv", retention="key", state="available")])
    metrics = []
    with (RESULTS / "curve.csv").open(newline="", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            for name, unit in (("micro", "images"), ("fp", "images"), ("tp", "images"), ("auroc", "fraction"), ("ap", "fraction")):
                metrics.append(dict(task=r["dataset"], split="test", arm=f"{r['config']}@{r['fraction']}", name=name, unit=unit,
                                    source="results/curve.csv", value=int(r[name]) if unit == "images" else float(r[name])))
    tables = ["curve.csv", "variants.csv", "fractions.csv", "products.csv", "thresholds.csv",
              "branches.csv", "gates.csv", "cp_distribution.csv", "cost.csv", "intervals.csv", "route_counts.csv", "timing.csv",
              "grid.json", "repeat.json", "tie_sensitivity.json", "REPORT.md"]
    tables += [name for name in ("third.csv",) if (RESULTS / name).exists()]
    evaluation = dict(
        common, run_id=ids[1], kind="evaluation", status=status, parent_run_ids=[ids[0]], split="test",
        artifact_uri=remote + "/results", gpu_hours=0.0,
        command=prefix + " -m e008.collect && " + prefix + " -m e008.intervals && " + prefix + " -m e008.report --verify",
        source_records=[rel(RESULTS / name) for name in tables],
        metrics=metrics,
        acceptance=dict(
            tag="readings and paired intervals across kept fractions", configurations=len({m["arm"].split("@")[0] for m in metrics}),
            fractions=len({m["arm"].split("@")[1] for m in metrics}), bootstrap_draws=DRAWS, seed=42,
            thresholds="per product, fraction and configuration, the ceil(0.95 n)-th smallest calibration score, alarms strictly above",
            reference="E007's committed table at 1/3, reproduced cell for cell by tests/test_collect.py",
            fractions_read_for_some_products_only=cut, failed_checks=failed))
    made = []
    for record, name in ((inference, "run-inference.json"), (evaluation, "run-evaluation.json")):
        (RUNS / name).write_text(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n")
        made.append(RUNS / name)
    return made


def runs():
    """Allocate the two Run IDs if not yet done, write the records and register them."""
    RUNS.mkdir(parents=True, exist_ok=True)
    tool = ROOT / "tools/register_run.py"
    if not (RUNS / "run-ids.txt").exists():
        ids = [subprocess.run([str(PY), "-B", str(tool), "--new-id", "--host", "gpu41"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
               for _ in range(2)]
        assert all(len(i.split("-")) == 3 for i in ids), ids
        (RUNS / "run-ids.txt").write_text("\n".join(ids) + "\n")
    index, _ = shards()
    win = windows()
    s = scale(index, win)
    for record in run_records(index, win, s):
        out = subprocess.run([str(PY), "-B", str(tool), "--topic", TOPIC, "--experiment", EXPERIMENT, "--record", str(record)],
                             cwd=ROOT, capture_output=True, text=True)
        log("run record", record.name, (out.stdout + out.stderr).strip()[-200:])
        if out.returncode:
            sys.exit(out.returncode)


def read_scope():
    """``results/scope.csv``: products left out of the tables and what they still owed."""
    if not (RESULTS / "scope.csv").exists():
        return []
    with (RESULTS / "scope.csv").open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def checks():
    """Everything the report rests on, one line each."""
    from e007.data import Dataset
    out = []

    def add(check, ok, detail=""):
        out.append(dict(check=check, result="pass" if ok else "FAIL", detail=str(detail)[:300]))
        if not ok:
            log("CHECK FAILED", check, str(detail)[:300])

    plan = load(R / "config.json")
    partial, partial_keys = [], []
    for ds in DATASETS:
        data = Dataset(ds)
        table = read(ds)
        add(f"{ds}: fractions read from the per-image table", bool(table), sorted(table))
        for d, entry in sorted(table.items()):
            where = f"{ds} 1/{d}"
            want = {phase: {s["id"] for s in getattr(data, phase) if s["category"] in entry["products"]} for phase in ("cal", "test")}
            add(f"{where}: every image of its {len(entry['products'])} products read at every named arm",
                set(entry["cal"].ids) == want["cal"] and set(entry["test"].ids) == want["test"],
                f"{len(entry['cal'].ids)} calibration, {len(entry['test'].ids)} test, {len(entry['arms'])} arms")
            for phase in ("cal", "test"):
                split = entry[phase]
                add(f"{where} {phase}: kept rows equal round(N/d) on every image",
                    bool((split.keep == np_budget(split.cells, d)).all()))
                add(f"{where} {phase}: finite scores and signals",
                    bool(np.isfinite(split.scores).all() and np.isfinite(split.sig).all()))
            if entry["partial"]:
                partial.append(f"{ds} 1/{d}: {len(entry['products'])} of {len(data.cats)} products")
                partial_keys.append((ds, d))
    with (RESULTS / "thresholds.csv").open(newline="", encoding="utf-8") as fp:
        cuts = list(csv.DictReader(fp))
    loud = [r for r in cuts if int(r["calibration_alarms"]) > int(r["calibration_images"]) // 20]
    add("every threshold alarms on at most n // 20 calibration images", bool(cuts) and not loud, loud[:3])
    repeat = load(RESULTS / "repeat.json") if (RESULTS / "repeat.json").exists() else {}
    add("signals equal E007's within 1e-6 on every image",
        bool(repeat) and all(v.get("signals_max_relative_gap", 1.0) <= 1e-6 for v in repeat.values()),
        {ds: (v["signals_compared"], v["signals_max_gap"]) for ds, v in repeat.items()})
    add("readings measured twice agree within 0.5", all(v["readings_max_gap"] <= 0.5 for v in repeat.values()), repeat)
    gate = R / "queue/gate.json"
    if gate.exists():
        g = load(gate)
        add("calibration gate released", bool(g.get("released")), g.get("problems"))
    queued = {d: [load(p) for p in (R / "queue" / d).glob("*.json")] for d in ("pending", "active", "holding")}
    index, failures = shards()
    never = queued["pending"]  # pending at the end only where the stop kept the scheduler from starting workers
    end = scheduler_end()
    add("nothing running or held, no shard given up", not queued["active"] and not queued["holding"] and not failures,
        f"active {len(queued['active'])}, holding {len(queued['holding'])}, given up {failures}")
    add("the scheduler left by announcing it", end.get("event") in ("stopped", "drained"), end)
    add("every shard that ran finished all of its images", bool(index) and all(r["images"] == r["planned_images"] for r in index),
        [r["key"] for r in index if r["images"] != r["planned_images"]][:5])
    add("shards never started are the stop's doing",
        (not never and end.get("event") == "drained") or (bool(never) and end.get("event") == "stopped" and end.get("pending") == len(never)),
        f"{len(never)} shards, {sum(len(s['ids']) for s in never)} images, of waves {sorted({str(s.get('wave')) for s in never})}; "
        f"scheduler said {end}")
    taken = decisions()
    add("note: products left out of the tables (they owed an arm where the stop kept their shards from running)",
        True, [(r["dataset"], r["product"], r["missing"]) for r in read_scope()] if (RESULTS / "scope.csv").exists() else [])
    explained = explained_cuts()
    add("every fraction read for some products only has shards the stop or a decision left unstarted",
        not [k for k in partial_keys if k not in explained], partial)
    folder = {p.name[:-5] for p in (R / "queue/cancelled").glob("*.json")} if (R / "queue/cancelled").exists() else set()
    recorded = set().union(*(d["keys"] for d in taken)) if taken else set()
    add("shards taken out of the queue are recorded with the reason",
        folder == recorded and all(d["reason"] for d in taken) and all(k.startswith(d["prefix"]) for d in taken for k in d["keys"]),
        dict(in_folder=len(folder), recorded=len(recorded), only_in_folder=sorted(folder - recorded)[:3],
             only_recorded=sorted(recorded - folder)[:3]))
    late = [r["key"] for r in index for d in taken if r["wave"] == d["wave"] and r["end_epoch"] > d["epoch"] + 60]
    add("no shard of a cancelled wave ran after the wave was taken out", not late, late[:5])
    free = set_free()
    win = windows()
    late = [r for r in win if r["kind"] == "worker" and int(r["gpu"]) in free["cards"] and r["start_epoch"] >= free["since"]]
    add("no worker was started on a card set free for the user after it was set free", not late,
        [(r["gpu"], r["start"], r["end"]) for r in late][:5] if free["cards"] else "no card was set free")
    leaving = [r for r in win if r["kind"] == "worker" and int(r["gpu"]) in free["cards"] and r["end_epoch"] > free["since"]]
    add("the workers that were on the cards set free left within two minutes",
        all(r["end_epoch"] <= free["since"] + 120 for r in leaving), [(r["gpu"], r["start"], r["end"]) for r in leaving])
    add("note: worker windows, with and without an exit record",
        True, dict(windows=sum(r["kind"] == "worker" for r in win), without_record=sum(not r["record"] for r in win if r["kind"] == "worker"),
                   hours_without_record=round(sum(r["hours"] for r in win if r["kind"] == "worker" and not r["record"]), 3),
                   launches_without_a_log=LAUNCHES_WITHOUT_LOG))
    first_code = plan["core_history"][0]["old"]["e008/sweep.py"][:12]
    workers = [w for w in windows() if w["kind"] == "worker"]
    old, seen, unplaced = [], {}, []
    for path in (R / "out/score").glob("*/*/*/*.jsonl"):
        if path.stem.startswith("00") or not (R / "queue/done" / f"{path.stem}.json").exists():
            continue
        with path.open() as fp:
            rec = json.loads(fp.readline())
        seen.setdefault((rec["source"], rec["category"]), set()).add(rec["bank"])
        if "cp" not in rec["ratios"][next(iter(rec["ratios"]))]:
            old.append(path.stem)
        row = next(r for r in index if r["key"] == path.stem)
        hit = [w for w in workers if str(w["gpu"]) == str(row["gpu"]) and w["start_epoch"] <= row["start_epoch"] + 1
               and row["end_epoch"] <= w["end_epoch"] + 5]
        if len(hit) != 1:
            unplaced.append((path.stem, [h["sweep"] for h in hit]))
        elif hit[0]["sweep"] == first_code:
            old.append(path.stem)
    add("every core shard was measured by code whose CP31 follows the kept rows", not old and not unplaced,
        f"under the first version or without a cp: {sorted(set(old))[:5]}; not placed in a worker window: {unplaced[:5]}")
    add("one library per product in every core shard", all(len(v) == 1 for v in seen.values()),
        {k: sorted(v) for k, v in seen.items() if len(v) != 1})
    e007_banks = E007 / "runs/index.csv"
    reference = {}
    with e007_banks.open(newline="", encoding="utf-8") as fp:  # the bank rows are empty; the hashes are on the scored rows
        for r in csv.DictReader(fp):
            if r["library_sha256"]:
                assert reference.setdefault((r["dataset"], r["product"]), r["library_sha256"]) == r["library_sha256"]
    wrong = {k: (sorted(seen.get(k, set())), v) for k, v in reference.items() if len(seen.get(k, set())) != 1 or next(iter(seen[k])) != v}
    add("every product library has E007's hash", not wrong and set(reference) == set(seen),
        dict(list(wrong.items())[:3], only_one_side=sorted(set(reference) ^ set(seen))[:5]))
    env = dict(os.environ, PYTHONPATH=str(EXP), PYTHONDONTWRITEBYTECODE="1")
    test = subprocess.run([str(PY), "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=EXP, capture_output=True, text=True, env=env)
    add("unit tests", test.returncode == 0, test.stderr.strip().splitlines()[-1] if test.stderr else "")
    from .collect import build as collect_build
    scratch = Path(tempfile.mkdtemp(prefix="e008-ties-"))
    try:  # both tables from the records as they are now, so that a fleet still writing cannot come between
        collect_build(out=scratch / "measured")
        collect_build(out=scratch / "on_grid", on_grid=True)
        stale, _ = tables_agree(RESULTS, scratch / "measured")
        add("the tables in results/ are what the records give now", not stale,
            f"{stale[:3]}; rerun python -m e008.collect, e008.intervals and e008.report")
        with (scratch / "measured" / "grid.json").open(encoding="utf-8") as fp:
            grids = json.load(fp)
        off = sum(v["off_grid"] for v in grids.values())
        add("the readings measured here lie on the model's grid of eighths", bool(grids) and not off,
            {ds: (v["readings"], v["max_distance"], v["off_grid"]) for ds, v in grids.items()})
        ties = tie_sensitivity(scratch / "measured", scratch / "on_grid")
        (RESULTS / "tie_sensitivity.json").write_text(json.dumps(ties, indent=1, sort_keys=True) + "\n")
        add("note: counts move when readings on one grid point are treated as equal", True, ties)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    from .report import render, verify
    try:
        report = render()  # rendered once the sensitivity is known, so that the report can state it
    except Exception as error:  # tables on disk that do not agree with each other: said, not raised
        add("report written", False, repr(error)[:250])
    else:
        missing = verify(report, (RESULTS, RUNS, CONFIGS))
        add("every number of the report is in a table", not missing, missing[:20])
        add("report written", report.exists())
    for ds in DATASETS:
        add(f"figures of {ds}", all((RESULTS / "figures" / f"{kind}_{ds}.svg").exists() for kind in ("curve", "fixed", "rivals")))
    write("checks.csv", out)
    log("checks", sum(r["result"] == "pass" for r in out), "pass,", sum(r["result"] == "FAIL" for r in out), "FAIL")
    return out


def cleanup():
    """Remove the run tree once the report stands on the repository alone, then show that it does:
    the report is rendered and its numbers checked again, and the unit tests run, without the tree.
    Virtual environments are not touched."""
    results = list(csv.DictReader((RUNS / "checks.csv").open()))
    assert (RESULTS / "REPORT.md").exists(), "report first"
    assert results and not any(r["result"] == "FAIL" for r in results), "the checks first, and all of them passing"
    running = subprocess.run(["pgrep", "-f", "e008[.](worker|fleet|gate|pilot)"], capture_output=True, text=True).stdout.split()
    assert not running, f"E008 processes still running: {running}"
    assert not subprocess.run(["pgrep", "-f", "tools/after_fleet[.]py"], capture_output=True, text=True).stdout.split(), \
        "the automatic closeout watcher is still waiting"
    for source, target in ((R / "config.json", "config.json"), (R / "waves.jsonl", "waves.jsonl"), (R / "hold_after.json", "hold_after.json"),
                           (R / "CLOSEOUT_AUTO_DONE", "closeout-auto.txt")):  # the plan the queue ran under
        if source.exists():
            shutil.copy(source, RUNS / target)
    before = shutil.disk_usage(R.parent).free
    bytes_, files = size(R)
    removed = dict(path=str(R), bytes=bytes_, files=files)
    shutil.rmtree(R)
    also = []
    for stray in list(EXP.glob("**/__pycache__")) + list(EXP.glob("**/.tmp")):
        more = size(stray)
        removed["bytes"] += more[0]
        removed["files"] += more[1]
        shutil.rmtree(stray)
        also.append(str(stray.relative_to(EXP)))
    after = shutil.disk_usage(EXP).free
    record = dict(time=stamp(time.time()), removed=removed, also_removed=also, home_free_before_gib=round(before / 2**30, 2),
                  home_free_after_gib=round(after / 2**30, 2), checks_before=len(results),
                  kept=["~/vtc-envs/block-local-official/s2prune (untouched)",
                        "the E006 run directory and its isolated packages (read-only use for matplotlib)"])
    (RUNS / "cleanup.json").write_text(json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    from .report import render, verify
    target = render()
    missing = verify(target, (RESULTS, RUNS, CONFIGS))
    env = dict(os.environ, PYTHONPATH=str(EXP), PYTHONDONTWRITEBYTECODE="1")
    test = subprocess.run([str(PY), "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=EXP, capture_output=True, text=True, env=env)
    record["after_removal"] = dict(report=str(target.relative_to(EXP)), numbers_without_a_source=missing[:20],
                                   unit_tests="pass" if test.returncode == 0 else test.stderr[-400:])
    (RUNS / "cleanup.json").write_text(json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    log("cleanup", json.dumps(record, ensure_ascii=False)[:400])
    assert not missing and test.returncode == 0, "the repository alone does not reproduce the report"


if __name__ == "__main__":
    {"records": records, "checks": checks, "runs": runs, "cleanup": cleanup}[sys.argv[1]]()
