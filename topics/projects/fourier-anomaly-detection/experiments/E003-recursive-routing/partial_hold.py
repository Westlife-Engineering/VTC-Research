"""Single operator in control.switch. Only after a quality wave has claimed every assigned UUID."""
from control import R,get,smi,occupied,disks,holding,switch,event,ensure_hold,hold_processes
from launch import TASKS,FROZEN,ACTIVE
import sys


def ready_cards(observed,assigned,finished):
    # Every active shard has already reported its first real output. Only a
    # shard with a completed evidence ledger may retire before handback.
    cards={g["uuid"]:g for g in observed}
    assert set(finished)<=set(assigned)<=set(cards)
    for uid,pid in assigned.items():
        if uid not in finished:
            assert cards[uid]["pids"]==[pid]
    return [g["index"] for g in observed if not g["pids"] and
            (g["uuid"] not in assigned or g["uuid"] in finished)]


PARTIAL_STAGES=frozenset(("support","inference","resize","audit","row_audit","width_audit","corner_audit","mosaic","partition","directed","origin","geometry","overlap","budget","budget_rgb","mask_audit","carrier","resolution_bank","resolution","propagation","anchor_mix","anchor_dose","packed_query","packed_exchange","depth","phase_grid","angular","confirmation"))


def restore_spares(job):
    f=get(FROZEN/(job+".json"))
    assert f["config"]["stage"] in PARTIAL_STAGES
    root=TASKS/f["run_id"]
    assert get(ACTIVE)["run_id"]==root.name and get(ACTIVE)["status"]=="running"
    assert occupied("scheduler") and occupied("workers") and occupied("watcher") and not holding()
    assert not any(get(TASKS/get(file)["run_id"]/"state.json")["status"]=="ready" for file in FROZEN.glob("*.json"))
    workers=sorted(root.glob("attempt-001/shard-*/first.json"))
    assert workers and len(workers)==get(workers[0].parent/"launch.json")["shards"]
    assigned={get(w.parent/"launch.json")["card"]["uuid"]:get(w.parent/"pid.json")["pid"] for w in workers}
    assert len(assigned)==len(workers)
    def retired():
        return {get(w.parent/"launch.json")["card"]["uuid"] for w in workers if (w.parent/"done.json").exists()}
    free=None
    for _ in range(2):
        observed=smi()
        now=set(ready_cards(observed,assigned,retired()))
        free=now if free is None else now&free
    assert free
    assert get(ACTIVE)["run_id"]==root.name and get(ACTIVE)["status"]=="running"
    disks(f["config"]["reserve_bytes"],enforce=True)
    switch("start")
    ensure_hold()
    after=smi()
    ready_cards(after,assigned,retired())
    event("partial-restoration",job=job,idle=sorted(free),occupied=assigned,retired=sorted(retired()),processes=hold_processes())


if __name__=="__main__":
    restore_spares(sys.argv[1])
