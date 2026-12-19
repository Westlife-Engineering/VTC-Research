"""Have every running worker leave at its next shard boundary, card by card.

The file RESTART lists the cards whose worker is to leave. A card leaves the list as soon as its
worker is gone, so the scheduler refills it at once; the file goes when the list is empty.
"""
import json, time
from pathlib import Path
R = Path("/home/zengzx/VTC-Research-routing-E007/.tmp/e008")
flag = R / "RESTART"
pids = {}
for p in (R / "workers").glob("gpu*.json"):
    if ".exit-" in p.name:
        continue
    w = json.loads(p.read_text())
    if Path(f"/proc/{w['pid']}").exists():
        pids[w["pid"]] = w["gpu"]
flag.write_text(" ".join(str(g) for g in sorted(set(pids.values()))) + "\n")
print(time.strftime("%H:%M:%S"), "restart requested for GPUs", sorted(set(pids.values())), flush=True)
deadline = time.time() + 3000
while pids and time.time() < deadline:
    for pid in list(pids):
        if not Path(f"/proc/{pid}").exists():
            gpu = pids.pop(pid)
            flag.write_text(" ".join(str(g) for g in sorted(set(pids.values()))) + "\n")
            print(time.strftime("%H:%M:%S"), f"GPU {gpu} left", flush=True)
            if not pids:
                flag.unlink(missing_ok=True)
    time.sleep(1)
print(time.strftime("%H:%M:%S"), "done; still running:", sorted(pids.values()), flush=True)
