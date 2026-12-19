"""Roll the running workers onto new code.

The worker of one card is stopped at once (canary). Once its replacement has measured three
images with the new code, every other old worker is stopped right after it finishes a shard and
claims the next one, and that claimed shard goes back to the queue. Core shards measured by the
old code are queued again. Finished shards are kept.
"""
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

R = Path("/home/zengzx/VTC-Research-routing-E007/.tmp/e008")
Q = R / "queue"
DYNAMIC = ("updated", "key", "kind", "product", "phase", "done", "of", "seconds_per_image", "eta")
CANARY = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def say(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def heartbeat(gpu):
    try:
        return json.loads((R / "workers" / f"gpu{gpu}.json").read_text())
    except (OSError, ValueError):
        return None


def launch_of(gpu, pid):
    event = {}
    for line in (R / "fleet/events.jsonl").read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "launch" and e["gpu"] == gpu and e["pid"] == pid:
            event = e
    return event


def running(pid):
    return Path(f"/proc/{pid}").exists()


def stop(gpu, t, claimed, mid_shard):
    event = launch_of(gpu, t["pid"])
    os.kill(t["pid"], signal.SIGTERM)
    time.sleep(3)
    moved = ""
    if not mid_shard:
        src = Q / "active" / f"{claimed['key']}.json"
        if src.exists():
            os.rename(src, Q / "pending" / src.name)
            moved = f"; requeued {claimed['key']}"
    else:
        src = Q / "active" / f"{t['key']}.json"
        if src.exists():  # the shard it was measuring goes back, to be measured again from its start
            os.rename(src, Q / "pending" / src.name)
            moved = f"; requeued {t['key']}"
    images = shards = 0
    if event.get("log") and Path(event["log"]).exists():
        for m in re.finditer(r"done (\S+) (\d+) ", Path(event["log"]).read_text()):
            images += int(m.group(2))
            shards += 1
    record = {k: v for k, v in t["hb"].items() if k not in DYNAMIC}
    record.update(ended=time.time(), images=images, shards=shards, banks=0, busy=0.0, killed=True,
                  mid_shard=mid_shard, log=event.get("log"))
    (R / "workers" / f"gpu{gpu}.exit-{t['hb']['started']:.0f}.json").write_text(json.dumps(record, sort_keys=True))
    say(f"GPU {gpu}: old worker {t['pid']} stopped{' mid-shard' if mid_shard else ' at a boundary'}{moved}; "
        f"it had finished {shards} shards, {images} images")


w = heartbeat(CANARY)
assert w, "no worker on the canary card"
stop(CANARY, dict(pid=w["pid"], key=w["key"], hb=w), None, mid_shard=True)
deadline = time.time() + 300
while True:
    w = heartbeat(CANARY)
    event = launch_of(CANARY, w["pid"]) if w else {}
    text = Path(event["log"]).read_text() if event.get("log") and Path(event["log"]).exists() else ""
    if "FAILED" in text or "Traceback" in text:
        say("CANARY FAILED; the other workers are left alone:", event.get("log"))
        sys.exit(1)
    if w and w.get("done", 0) >= 3 and event.get("log"):
        say(f"canary ok: new worker {w['pid']} on GPU {CANARY} has {w['done']} images with the new code ({event['log']})")
        break
    if time.time() > deadline:
        say("canary not confirmed within five minutes; the other workers are left alone")
        sys.exit(1)
    time.sleep(2)

track = {}
for p in (R / "workers").glob("gpu*.json"):
    w = json.loads(p.read_text())
    if w["gpu"] != CANARY:
        track[w["gpu"]] = dict(pid=w["pid"], key=w["key"], hb=w)
say("waiting for shard boundaries of GPUs", sorted(track))
deadline = time.time() + 2400
while track and time.time() < deadline:
    for gpu, t in list(track.items()):
        w = heartbeat(gpu)
        if not w or w.get("pid") != t["pid"] or not running(t["pid"]):
            say(f"GPU {gpu}: old worker already gone")
            del track[gpu]
        elif w.get("key") != t["key"]:
            stop(gpu, t, w, mid_shard=False)
            del track[gpu]
    time.sleep(0.5)
if track:
    say("TIMEOUT; still old:", sorted(track))

again = 0
for p in sorted((Q / "done").glob("*.json")):
    rec = json.loads(p.read_text())
    if rec.get("kind") != "score":
        continue
    out = R / rec["jsonl"]
    if out.exists() and '"cp":' not in out.open().readline():
        out.unlink()
        rec["attempt"], rec["requeued"] = 1, time.time()
        Path(p).with_name(p.name).unlink()
        (Q / "pending" / p.name).write_text(json.dumps(rec, sort_keys=True))
        again += 1
say("queued again:", again, "core shards measured by the old code")
