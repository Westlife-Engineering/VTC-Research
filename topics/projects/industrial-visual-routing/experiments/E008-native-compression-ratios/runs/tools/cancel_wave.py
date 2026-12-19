"""Take the wave ``sixteen`` out of the E008 queue and stop the workers that were on its shards.
Cards listed afterwards in EXCLUDE get no new worker. Run while the scheduler is stopped."""
import json
import os
import pathlib
import signal
import sys
import time

R = pathlib.Path("/home/zengzx/VTC-Research-routing-E007/.tmp/e008")
Q = R / "queue"
WAVE = sys.argv[1]
CARDS = sys.argv[2].split()
REASON = sys.argv[3]
PREFIX = {"sixteen": "5", "six": "6", "extra": "7"}[WAVE]


def alive(pid):
    return os.path.exists(f"/proc/{pid}")


def load(path):
    return json.loads(path.read_text())


(Q / "cancelled").mkdir(exist_ok=True)
began = time.time()  # the moment of the decision: EXCLUDE is written and the workers interrupted after it
taken = []
for p in sorted((Q / "pending").glob("*.json")):  # pending first: nothing new is claimed from the wave
    shard = load(p)
    assert (shard.get("wave") == WAVE) == shard["key"].startswith(PREFIX), shard["key"]
    if shard.get("wave") == WAVE:
        os.rename(p, Q / "cancelled" / p.name)
        taken.append(shard)
print("moved out of pending:", len(taken), "shards,", sum(len(s["ids"]) for s in taken), "images", flush=True)

(R / "EXCLUDE").write_text(" ".join(CARDS) + "\n")
stopped = []
for _ in range(3):
    on_wave = {}
    for p in sorted((R / "workers").glob("gpu*.json")):
        try:
            w = load(p)
        except ValueError:
            continue
        if alive(w["pid"]) and str(w.get("key", "")).startswith(PREFIX):
            on_wave[w["pid"]] = w
    for pid, w in on_wave.items():
        if pid not in stopped:
            os.kill(pid, signal.SIGINT)  # KeyboardInterrupt: the worker writes its window and leaves
            stopped.append(pid)
            print("interrupted worker", pid, "gpu", w["gpu"], "on", w["key"], flush=True)
    if not on_wave:
        break
    for pid in on_wave:
        for _ in range(120):
            if not alive(pid):
                break
            time.sleep(0.5)
        print("worker", pid, "gone" if not alive(pid) else "STILL ALIVE", flush=True)
time.sleep(1)
active = [p for p in sorted((Q / "active").glob("*.json")) if p.name.startswith(PREFIX)]
for p in active:  # the shards the interrupted workers had claimed
    os.rename(p, Q / "cancelled" / p.name)
    taken.append(load(Q / "cancelled" / p.name))
print("moved out of active:", len(active), active and [p.name for p in active], flush=True)
left = [str(p) for d in ("pending", "active", "holding", "failed") for p in (Q / d).glob("*.json") if p.name.startswith(PREFIX)]
assert not left, left
record = dict(time=began, at=time.strftime("%F %T", time.localtime(began)), wave=WAVE, prefix=PREFIX, shards=[s["key"] for s in taken],
              images=sum(len(s["ids"]) for s in taken), cards_set_free=CARDS, reason=REASON)
with (R / "cancelled.jsonl").open("a") as fp:
    fp.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
print("cancelled:", record["at"], WAVE, len(taken), "shards", record["images"], "images; cards set free", CARDS)
for p in sorted((R / "workers").glob("gpu*.json")):
    try:
        w = load(p)
    except ValueError:
        continue
    print("still on a card: gpu", w["gpu"], "pid", w["pid"], "alive", alive(w["pid"]), w.get("key"))
