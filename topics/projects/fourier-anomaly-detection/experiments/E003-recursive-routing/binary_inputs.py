"""Cross-check immutable LM actions and gates on aligned, already scored A and calibration."""
from __future__ import annotations
import json
import math
import os
from collections import Counter
from paired import check,product,label,manifests,write
import switches as s
import study as st

LOW,HIGH=s.PAIRS["act"]
BGS=s.GATES
CORE=("R01","G06")
SOURCE=(*s.MATCH,"readout_arm","steps")


def sources(state,*,compare_rank=False):
    keys=(*CORE,"G07") if compare_rank else CORE
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU replay only")
    check(state["config"]["pred"]==list(keys),"prediction sources")
    hash0={r:st.sha(st.manifest(r)) for r in ("A","calibration")}
    check(all(state["samples"].get(k)==v for k,v in hash0.items()),"manifest changed")
    items=manifests(st.manifest("A"),st.manifest("calibration"))
    readers=[]
    receipt={}
    for tag in keys:
        root,config,run,files=st.info(tag)
        check(run["receipt"]==state["receipts"][tag] and root.name in state["parents"],"receipt")
        check(config["samples"]==hash0,"role mismatch")
        if tag=="R01":
            arms=config["config"]["arms"]
        else:
            check(config["receipts"]==receipt,"replay lineage")
            arms=st.get(st.path_for(tag,"out/summary.json"))["arms"]
        receipt[tag]=run["receipt"]
        readers.append(s.blocks(files,arms))
    seen=set()
    for original,derived,*others in zip(*readers,strict=True):
        sid,group=original
        check(sid in items and sid not in seen and sid==derived[0],"id mismatch")
        seen.add(sid)
        gates={k:derived[1][f"b6_{k}_bin"] for k in BGS}
        tested={r["arm"]:r for r in s.derive(items[sid],group,gates)}
        if compare_rank:
            check(len(others)==1 and others[0]==(sid,tested),"G07 mismatch")
        yield items[sid],group,gates
    check(seen==set(items),"missing images")


def copy_action(row,arm,high,action,signals=None):
    check(type(high) is bool and action==row["arm"]==row["action"],"action identity")
    r={k:row[k] for k in SOURCE}
    r.update(arm=arm,branch="H" if high else "L",action=action,x=None)
    if signals is not None:
        check(all(math.isfinite(v) for v in signals.values()),"gate values")
        r["signals"]=signals
    return r


class Replay:
    def __init__(self,folder,arms):
        assert len(set(arms))==len(arms)>0
        self.folder=folder
        self.arms=tuple(arms)
        self.counts=Counter()
        self.dispatch=Counter()
        self.seen=set()
        folder.mkdir()
        self.handle=(folder/"predictions.jsonl").open("x")

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.handle.close()

    def emit(self,record,sequence):
        sid=record["id"]
        check(sid not in self.seen,"duplicate question")
        self.seen.add(sid)
        for arm,r in zip(self.arms,sequence,strict=True):
            check((r["id"],r["role"],r["sha256"],r["arm"])==(sid,record["role"],record["sha256"],arm),
                  "replay identity")
            self.handle.write(json.dumps(r,separators=(",",":"),ensure_ascii=False,allow_nan=False)+"\n")
            self.dispatch[(*product(record),record["role"],label(record),arm,r["branch"])]+=1
            self.counts[arm]+=1

    def finish(self,state,**meta):
        check(self.handle.closed,"prediction stream still open")
        check(len(self.seen)==12221 and self.counts=={a:len(self.seen) for a in self.arms},"coverage")
        dispatch=[dict(dataset=d,product=p,role=r,label=y,arm=a,branch=b,n=v)
                  for (d,p,r,y,a,b),v in sorted(self.dispatch.items())]
        write(self.folder/"summary.json",dict(images=len(self.seen),arms=self.arms,counts=self.counts,
                                              dispatch=dispatch,**meta))
        write(self.folder/"audit.json",dict(inputs=state["receipts"],samples=state["samples"],
              outputs={p.name:st.sha(p) for p in self.folder.iterdir()}))
        print("validated",len(self.seen),len(self.arms),sum(self.counts.values()),flush=True)
