"""Regenerate supplementary audit evidence for hardware-rejected attempts, never include performance."""
from pathlib import Path
import sys
from control import E,R,get,put,sha
from reject_audit import inspect_run,SHARD
from tables import output

TAGS="T00 T00a T00b T01 T01a T01b T01c T01d TC00 TC00a TC00b TC00c TC00d TC00e TC00f TC00g".split()


def publish(last):
    keys=TAGS[:TAGS.index(last)+1]
    assert len(keys)>=11
    tags={k:inspect_run(k) for k in keys}
    table=[]
    for i,(k,rec) in enumerate(tags.items()):
        assert not rec["usable_for_timing"] and not rec["issues"] and rec["source_status"]=="failed",rec["issues"]
        health=rec["observed"]; trigger=rec.get("trigger") or {}
        bound=[]
        for child in keys[i+1:]:
            assets=get(R/"queue"/(child+".json"))["assets"]
            n=0
            for file in ("health.json","health.jsonl","error.json"):
                path=R/"runs"/rec["run_id"]/SHARD/file
                if str(path) in assets:
                    assert assets[str(path)]==rec["hashes"][SHARD+file]
                    n+=1
            assert n in (0,3)
            if n==3:bound.append(child)
        rec["subsequent_asset_hash_matches"]=bound
        table.append(dict(tag=k,run=rec["run_id"],gpu=rec["index"],pool=rec["pool"],
                   logged_warm=health["warm"],logged_test=health["test"],health=health["health"],
                   alerts=rec["mode"],trigger_mask=trigger.get("masked"),minimum_gap_ns=rec["gaps"]["min_ns"],
                   required_gap_ns=rec["gaps"]["required_ns"],short=rec["gaps"]["short"],
                   interference_samples=rec["telemetry"]["interference_samples"],
                   subsequent_bindings=len(bound),gpu_hours=rec["gpu_hours"],timing_valid="no"))
    folder=E/"results"/"timing_rejections"
    folder.mkdir(exist_ok=True)
    output(folder,"attempts",table)
    put(folder/"evidence.json",dict(files={n:sha(E/n) for n in
        ("reject_audit.py","reject_export.py","test_reject_audit.py","REJECT_AUDIT.md","health.py","timing_abort.py")},
        rows=sha(folder/"attempts.csv"),attempts=tags))
    print(len(table),sum(r["health"] for r in table),sum(r["subsequent_bindings"]>0 for r in table))


if __name__=="__main__":publish(sys.argv[1])
