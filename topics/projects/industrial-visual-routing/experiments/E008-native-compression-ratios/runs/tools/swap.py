"""Move every worker onto the code on disk.

The card with the least progress in its shard is stopped at once and its shard queued again
(canary). Once the replacement has measured three images without an error, every other worker is
stopped at its next shard boundary, card by card, and is replaced at once.
"""
import json, os, re, signal, sys, time
from pathlib import Path
R = Path("/home/zengzx/VTC-Research-routing-E007/.tmp/e008"); Q = R / "queue"; FLAG = R / "RESTART"
DYNAMIC = ("updated", "key", "kind", "product", "phase", "done", "of", "seconds_per_image", "eta")

def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def running(pid): return Path(f"/proc/{pid}").exists()
def cards():
    out = {}
    for p in (R / "workers").glob("gpu*.json"):
        if ".exit-" in p.name: continue
        try: w = json.loads(p.read_text())
        except ValueError: continue
        if running(w["pid"]): out[w["gpu"]] = w
    return out
def launch_of(gpu, pid):
    event = {}
    for line in (R / "fleet/events.jsonl").read_text().splitlines():
        try: e = json.loads(line)
        except ValueError: continue
        if e.get("event") == "launch" and e["gpu"] == gpu and e["pid"] == pid: event = e
    return event
def log_of(gpu, pid):
    event = launch_of(gpu, pid); path = Path(event["log"]) if event.get("log") else None
    return path.read_text() if path and path.exists() else ""
def stop(gpu, t, mid_shard):
    event = launch_of(gpu, t["pid"]); os.kill(t["pid"], signal.SIGTERM); time.sleep(3)
    key = t["key"] if mid_shard else t["claimed"]
    src = Q / "active" / f"{key}.json"
    if src.exists(): os.rename(src, Q / "pending" / src.name)
    images = shards = 0
    if event.get("log") and Path(event["log"]).exists():
        for m in re.finditer(r"done (\S+) (\d+) ", Path(event["log"]).read_text()):
            images += int(m.group(2)); shards += 1
    record = {k: v for k, v in t["hb"].items() if k not in DYNAMIC}
    record.update(ended=time.time(), images=images, shards=shards, banks=0, busy=0.0, killed=True, mid_shard=mid_shard, log=event.get("log"))
    (R / "workers" / f"gpu{gpu}.exit-{t['hb']['started']:.0f}.json").write_text(json.dumps(record, sort_keys=True))
    say(f"GPU {gpu}: worker {t['pid']} stopped {'mid-shard' if mid_shard else 'at a boundary'}; requeued {key}; it had finished {shards} shards, {images} images")

live = cards()
gpu = min(live, key=lambda g: live[g].get("done", 0) / max(1, live[g].get("of", 1)))
old = live[gpu]
stop(gpu, dict(pid=old["pid"], key=old["key"], hb=old), mid_shard=True)
deadline = time.time() + 400
while True:
    w = cards().get(gpu)
    if w and w["pid"] != old["pid"]:
        text = log_of(gpu, w["pid"])
        if "FAILED" in text or "Traceback" in text:
            say("CANARY FAILED; the other workers are left alone:", text[-1500:]); sys.exit(1)
        if w.get("done", 0) >= 3:
            say(f"canary ok: GPU {gpu} worker {w['pid']} measured {w['done']} images with the new code"); break
    if time.time() > deadline:
        say("canary not confirmed; the other workers are left alone"); sys.exit(1)
    time.sleep(2)

track = {g: w for g, w in cards().items() if not (g == gpu and w["pid"] != old["pid"])}
def write_flag(): FLAG.write_text(" ".join(str(g) for g in sorted(track)) + "\n")
write_flag(); say("restart at the next boundary of GPUs", sorted(track))
deadline = time.time() + 3000
while track and time.time() < deadline:
    now = cards()
    for g, w in list(track.items()):
        if g not in now or now[g]["pid"] != w["pid"]:
            del track[g]; write_flag(); say(f"GPU {g} left")
    time.sleep(1)
if not track: FLAG.unlink(missing_ok=True); say("done")
else: say("TIMEOUT; still listed:", sorted(track))
