"""gpu41 E008 dispatch.

Scheduler, device inventory and re-queue rules are E007's (``e007.fleet``). E008 adds waves: every
``plan`` appends the shards of one kind to the same queue, and the scheduler keeps
``runs/LIVE.md`` current.

    python -m e008.fleet plan --wave core  --ratios 2,4,5,8,12 --cal 100 --test 60 --stop-after "2026-12-19 23:40:00"
    python -m e008.fleet plan --wave baselines --ratios 2,4,5,8,12 --cal 200 --test 120
    python -m e008.fleet plan --wave sixteen   --ratios 16 --cal 150 --test 90
    python -m e008.fleet plan --wave six       --ratios 6  --cal 150 --test 90
    python -m e008.fleet run | status | live | ledger | replan-code
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import subprocess as sp
import time

from .common import ARMS8, DATASETS, EXP, PY, R, code_hashes, core_hashes, git_head, load, log, put  # noqa: F401  (also puts E007 on the path)
from e007.fleet import alive, announce, counts, devices, is_free, requeue, workers_exit

Q = R / "queue"
FLEET = R / "fleet"
LIVE = EXP / "runs/LIVE.md"
# kind of shard, key prefix of its calibration shards, key prefix of its test shards
# A shard of kind "all" measures the arms it names: core selections, baselines, or both.
# Shards run in key order, so the waves run one after another: baselines at the core fractions first,
# then the extra fractions, the one that compresses most first.
WAVES = {"core": ("score", "1", "2"), "baselines": ("all", "3", "3"), "sixteen": ("all", "5", "5"),
         "six": ("all", "6", "6"), "extra": ("all", "7", "7")}
BASELINE_ARMS = ["RAND", "UNIFORM", "NORM", "DIV", "FASTV"]
WAVE_ARMS = {"baselines": BASELINE_ARMS, "sixteen": [*ARMS8, *BASELINE_ARMS], "six": list(ARMS8), "extra": BASELINE_ARMS}
# Seconds per image on one card, estimated before the wave has measured its own (the pilot and the
# check shards: a readout costs about 0.02 s plus 0.00028 s per kept row, VisA adds a longer vision forward).
ESTIMATE = {"baselines": 5.2, "sixteen": 2.8, "six": 2.8, "extra": 2.2}
LIMIT = 2  # e007.fleet.requeue: a shard returns until it has failed LIMIT + 1 times
CONTENT = {
    "core": "主通道：E007 的 9 个固定动作和 SETS，压缩比 1/2、1/4、1/5、1/8、1/12",
    "baselines": "论文基线 5 个（Random、Uniform、Token norm、DivPrune、FastV），压缩比 1/2、1/3、1/4、1/5、1/8、1/12",
    "sixteen": "追加压缩比 1/16：主通道 10 个动作加 5 个论文基线",
    "six": "追加压缩比 1/6：主通道 10 个动作",
    "extra": "追加压缩比 1/6 的 5 个论文基线（时间够才排）",
    "check": "上卡自检",
}


def plan(a):
    from e007.data import Dataset, install_manifests
    kind, cal_order, test_order = WAVES[a.wave]
    ratios = [int(v) for v in a.ratios.split(",") if v]
    assert ratios and len(set(ratios)) == len(ratios), "fractions"
    arms = a.arms.split(",") if a.arms else WAVE_ARMS.get(a.wave, list(ARMS8))
    assert arms and len(set(arms)) == len(arms), "arms"
    if kind == "score":
        assert arms == list(ARMS8), "a score shard measures the ten core selections"
    else:  # --arms may name any non-empty subset of the core selections and of the baselines
        assert set(arms) <= set(ARMS8) | set(BASELINE_ARMS), "an all shard measures core selections and baselines"
    held = sorted(p.name for p in (Q / "holding").glob("*.json")) if (Q / "holding").exists() else []
    assert a.wave == "core" or not held, f"the calibration gate still holds {len(held)} shards"
    manifests = install_manifests()
    stop = time.mktime(time.strptime(a.stop_after, "%Y-%m-%d %H:%M:%S")) if a.stop_after else None
    path = R / "config.json"
    if path.exists():
        cfg = load(path)
        assert stop is None or cfg["stop_after"] == stop, "the stop time was fixed with the plan"
        assert cfg["core"] == core_hashes(), "core code changed since the plan: python -m e008.fleet replan-code"
    else:
        assert a.wave == "core" and stop is not None, "the first wave is the core wave and fixes the stop time"
        cfg = dict(max_pixels=None, resize=None, verify=False, stop_after=stop, created=time.time(),
                   budget="round(N/d) visual rows per image; d is listed in every shard",
                   vision_attention="library SDPA (math kernel), untouched",
                   cuda_alloc_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
                   core=core_hashes(), git=git_head(), manifests=manifests)
        put(path, cfg, pretty=True)
    for d in ("pending", "active", "done", "failed", "holding"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    written, images = 0, 0
    for ds in DATASETS:
        data = Dataset(ds)
        if a.wave == "core":
            for cat in data.cats:
                written += write(dict(kind="bank", key=f"0bank--{ds}-{cat}", wave=a.wave, ds=ds, cat=cat,
                                      ids=[], attempt=1))
        for phase, order, size in (("cal", cal_order, a.cal), ("test", test_order, a.test)):
            groups = {}
            for s in getattr(data, phase):
                groups.setdefault(s["category"], []).append(s["id"])
            index = 0
            for cat in data.cats:
                for j in range(0, len(groups[cat]), size):
                    index += 1
                    mine = groups[cat][j:j + size]
                    written += write(dict(kind=kind, wave=a.wave, key=f"{order}{phase}--{index:03d}--{ds}-{cat}",
                                          ds=ds, cat=cat, phase=phase, ids=mine, ratios=ratios, arms=arms, attempt=1))
                    images += len(mine)
    with (R / "waves.jsonl").open("a") as fp:
        fp.write(json.dumps(dict(time=time.time(), wave=a.wave, kind=kind, ratios=ratios, arms=arms, shards=written,
                                 images=images, cal=a.cal, test=a.test, code=code_hashes()), sort_keys=True) + "\n")
    log("plan", a.wave, written, "new shards,", images, "images", "ratios", ratios, "arms", arms)


def write(shard):
    key = shard["key"]
    for d in ("pending", "active", "done", "failed", "holding"):
        if any(p.name.startswith(key + ".") for p in (Q / d).glob(key + "*")):
            return 0
    put(Q / "pending" / f"{key}.json", shard)
    return 1


def survey():
    """Planned and finished images per wave and per wave and dataset, live cards and failures. A
    shard is in exactly one of pending, active, done and holding; copies in ``failed`` are listed by
    name only. Shards taken out of the queue by a decision (``cancelled``) are counted apart."""
    state = counts()
    planned, finished, seconds, cells, cell_done, cell_seconds = {}, {}, {}, {}, {}, {}
    cards, failed = [], []

    def count(shard, images):
        wave = shard.get("wave", "?")
        planned[wave] = planned.get(wave, 0) + images
        cells[(wave, shard["ds"])] = cells.get((wave, shard["ds"]), 0) + images

    for d in ("pending", "active", "done", "holding"):
        for p in (Q / d).glob("*.json"):
            shard = load(p)
            if shard.get("kind") == "bank":
                continue
            wave, images = shard.get("wave", "?"), len(shard["ids"])
            count(shard, images)
            if d == "done":
                finished[wave] = finished.get(wave, 0) + shard["images"]
                seconds[wave] = seconds.get(wave, 0.0) + shard["seconds"]
                cell_done[(wave, shard["ds"])] = cell_done.get((wave, shard["ds"]), 0) + shard["images"]
                cell_seconds[(wave, shard["ds"])] = cell_seconds.get((wave, shard["ds"]), 0.0) + shard["seconds"]
            elif d == "active":
                cards.append(dict(gpu=None, wave=wave, key=shard["key"], done=0, of=images))
    cancelled = {}
    for p in (Q / "cancelled").glob("*.json") if (Q / "cancelled").exists() else ():  # taken out by a decision
        shard = load(p)
        if shard.get("kind") != "bank":
            cancelled[shard.get("wave", "?")] = cancelled.get(shard.get("wave", "?"), 0) + len(shard["ids"])
    for p in (Q / "failed").glob("*.json"):  # waiting for another attempt, or given up
        shard = load(p)
        if shard.get("kind") != "bank":
            count(shard, len(shard["ids"]))
    live = []
    for p in sorted((R / "workers").glob("gpu*.json")):
        try:
            w = load(p)
        except ValueError:
            continue  # the worker is rewriting its heartbeat
        if w.get("kind") == "bank":
            live.append(dict(gpu=w["gpu"], wave="bank", key="建正常库", done=0, of=0))
            continue
        hit = [c for c in cards if c["key"] == w.get("key")]
        if hit:
            hit[0].update(gpu=w["gpu"], done=w["done"], spw=w["seconds_per_image"], eta=w["eta"])
            live.append(hit[0])
    failed = sorted(f"{p.name.split('.')[0]}（第 {p.name.split('.')[1]} 次，{'已放弃' if int(p.name.split('.')[1]) > LIMIT else '稍后重排'}）"
                    for p in (Q / "failed").glob("*.json"))
    per_image = {wave: seconds[wave] / finished[wave] for wave in finished if finished[wave]}
    per_cell = {cell: cell_seconds[cell] / cell_done[cell] for cell in cell_done if cell_done[cell]}
    return dict(state=state, planned=planned, finished=finished, per_image=per_image, per_cell=per_cell, cells=cells,
                cell_done=cell_done, cards=live, cancelled=cancelled,
                cards_working=len(running_workers()) or len({c["gpu"] for c in live}) or 1,
                queued=sum(len(c["ids"]) for c in (load(p) for p in (Q / "pending").glob("*.json")) if c.get("kind") != "bank"),
                failed=failed)


def finish_time(info):
    """When everything queued is done: what is left of every wave and dataset times the seconds per
    image measured there (or the wave's, or the planning estimate), over the cards now working."""
    left, known = 0.0, True
    for cell, images in info["cells"].items():
        rest = images - info["cell_done"].get(cell, 0)
        if rest <= 0:
            continue
        per_image = info["per_cell"].get(cell) or info["per_image"].get(cell[0]) or ESTIMATE.get(cell[0])
        if per_image is None:
            known = False
            continue
        left += rest * per_image
    # every card with a worker on it counts, also one that is between two shards this second
    return time.time() + left / info["cards_working"] if known else None


def render(info):
    finish = finish_time(info)
    lines = ["# E008 实时状态", "",
             f"调度器每分钟重写本文件。最近更新 {time.strftime('%Y-%m-%d %H:%M:%S')}。", "",
             "| 波次 | 内容 | 计划图数 | 已完成 | 实测秒/图 | 取消未测 |", "|---|---|---|---|---|---|"]
    for wave in sorted(set(info["planned"]) | set(info["cancelled"])):
        spw = info["per_image"].get(wave)
        lines.append(f"| {wave} | {CONTENT.get(wave, wave)} | {info['planned'].get(wave, 0) + info['cancelled'].get(wave, 0):,} | {info['finished'].get(wave, 0):,} | "
                     + (f"{spw:.2f}" if spw else f"约 {ESTIMATE[wave]:.1f}（估计）" if wave in ESTIMATE else "还没有")
                     + f" | {info['cancelled'].get(wave, 0):,} |")
    state = info["state"]
    lines += ["", f"队列：待领 {len(state['pending'])}（{info['queued']:,} 张图），在跑 {len(state['active'])}，"
              f"完成 {len(state['done'])}，失败 {len(state['failed'])}。",
              "预计全部跑完：" + (time.strftime('%H:%M', time.localtime(finish)) if finish else "等各波次都有实测速度后再估")
              + f"。按各波次实测或估计的秒/图和 {info['cards_working']} 张卡算，不含最后一片收尾；23:40 之后不再领新分片。"
              + (f"让出去、不起 worker 的卡：{' '.join(sorted((R / 'EXCLUDE').read_text().split(), key=int))}。"
                 if (R / "EXCLUDE").exists() else ""),
              "失败的分片：" + ("无" if not info["failed"] else "、".join(info["failed"])) + "。",
              "", "| 卡 | 波次 | 分片 | 进度 | 秒/图 | 本片预计结束 |", "|---|---|---|---|---|---|"]
    cards = sorted((c for c in info["cards"] if c.get("gpu") is not None), key=lambda c: c["gpu"])
    for c in cards:
        progress = f"{c['done']}/{c['of']}" if c.get("of") else "—"
        spw = f"{c['spw']:.2f}" if c.get("spw") else "—"
        end = time.strftime('%H:%M', time.localtime(c["eta"])) if c.get("eta") else "—"
        lines.append(f"| {c['gpu']} | {c['wave']} | `{c['key']}` | {progress} | {spw} | {end} |")
    if not cards:
        lines.append("| — | 没有在跑的 worker | | | | |")
    return "\n".join(lines) + "\n"


def write_live():
    LIVE.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIVE.with_suffix(".md.tmp")
    tmp.write_text(render(survey()))
    os.replace(tmp, LIVE)


def running_workers():
    """Cards with a live worker, read from the heartbeats, so a restarted scheduler knows them."""
    out = {}
    for p in (R / "workers").glob("gpu*.json"):
        try:
            w = load(p)
        except ValueError:
            continue
        if alive(w["pid"]):
            out[w["gpu"]] = dict(pid=w["pid"], started=w["started"])
    return out


def gate_alive():
    return subprocess.run(["pgrep", "-f", "e008[.]gate"], capture_output=True, text=True).stdout.strip() != ""


def run():
    assert socket.gethostname().split(".")[0] == "gpu41", "authorized host only"
    FLEET.mkdir(parents=True, exist_ok=True)
    lock = (FLEET / "scheduler.lock").open("a")
    import fcntl
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = load(R / "config.json")
    assert cfg["core"] == core_hashes(), "core code changed since the plan: python -m e008.fleet replan-code"
    workers = running_workers()
    inventory = {g: d["uuid"] for g, d in devices().items()}
    announce("watch", config={k: v for k, v in cfg.items() if k not in ("core", "manifests")}, inventory=inventory)
    tick = 0
    while True:
        state = counts()
        moved = requeue()
        if moved:
            announce("requeue", keys=moved)
        workers = running_workers()
        now = time.time()
        stop = cfg.get("stop_after")
        stopped = bool(stop and now >= stop)
        if stopped and not workers:
            announce("stopped", pending=len(state["pending"]), failed=len(state["failed"]))
            break
        if not (state["pending"] or state["active"] or workers):
            held = len(list((Q / "holding").glob("*.json")))
            if held and gate_alive():
                time.sleep(8)  # the calibration gate still holds the test shards
                continue
            announce("holding_without_gate" if held else "drained", held=held, failed=len(state["failed"]))
            break
        if not stopped and state["pending"]:
            try:
                observed = devices()
            except Exception as exc:
                announce("inventory_unavailable", reason=str(exc))
                observed = {}
            # cards listed in EXCLUDE (their numbers, as text) are left to others: no worker is started there
            excluded = {int(v) for v in (R / "EXCLUDE").read_text().split()} if (R / "EXCLUDE").exists() else set()
            for g, dev in observed.items():
                if g in excluded or g in workers or inventory.get(g) != dev["uuid"] or not is_free(dev):
                    continue
                if not state["pending"]:
                    break
                log_path = R / "logs" / f"worker-gpu{g}-{now:.0f}.log"
                cmd = [str(PY), "-B", "-u", "-m", "e008.worker", "--gpu", str(g), "--uuid", dev["uuid"]]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=dev["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(EXP), HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONNOUSERSITE="1")
                with log_path.open("xb") as fp:
                    proc = sp.Popen(cmd, cwd=EXP, stdout=fp, stderr=sp.STDOUT, env=env, start_new_session=True)
                workers[g] = dict(pid=proc.pid, started=now, log=str(log_path.relative_to(R)))
                announce("launch", gpu=g, pid=proc.pid, log=str(log_path))
        if tick % 6 == 0:
            try:
                write_live()
            except Exception as exc:
                announce("live_failed", reason=repr(exc))
        tick += 1
        time.sleep(8)
    write_live()


def status():
    print(render(survey()))


def ledger():
    """GPU hours: every worker window plus separately logged jobs (E007.fleet.ledger)."""
    from e007.fleet import ledger as rows
    for row in rows():
        print(json.dumps(row, sort_keys=True))
    print("GPU hours", round(sum(r["hours"] for r in rows()), 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "status", "live", "ledger", "replan-code"])
    ap.add_argument("--wave", default="core", choices=sorted(WAVES))
    ap.add_argument("--ratios", default="2,4,5,8,12")
    ap.add_argument("--arms", default="")
    ap.add_argument("--cal", type=int, default=100, help="images per calibration shard")
    ap.add_argument("--test", type=int, default=60, help="images per test shard")
    ap.add_argument("--stop-after", default="")
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(a)
    elif a.cmd == "run":
        run()
    elif a.cmd == "replan-code":
        # Only after a deliberate fix in a core file and before restarting the scheduler.
        path = R / "config.json"
        cfg = load(path)
        old = cfg["core"]
        cfg["core"] = core_hashes()
        cfg.setdefault("core_history", []).append(dict(time=time.time(), old=old))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, sort_keys=True, indent=1))
        os.replace(tmp, path)
        announce("replan_code", old=old, new=cfg["core"])
    elif a.cmd == "status":
        status()
    elif a.cmd == "live":
        write_live()
    else:
        ledger()
