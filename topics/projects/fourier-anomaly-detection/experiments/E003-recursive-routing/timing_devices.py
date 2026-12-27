"""Rank otherwise eligible timing devices from health signals only."""
from __future__ import annotations
from collections import Counter,defaultdict
import json
from health import REJECT


def qualify(path,exclude=()):
    # Passive system readings only, no method timings or accuracy used here.
    samples=defaultdict(list)
    with path.open() as handle:
        for line in handle:
            r=json.loads(line)
            samples[r["uuid"]].append(r)
    report={}
    for uuid,items in samples.items():
        n=len(items)
        assert [r["sample"] for r in items]==list(range(n))
        assert all(r["uuid"]==uuid and r["index"]==items[0]["index"] and
                   r["run"]==items[0]["run"] for r in items)
        reasons=Counter(r["reason"]&REJECT for r in items)
        report[uuid]=dict(index=items[0]["index"],samples=n,reject=n-reasons[0],
                          flags={str(k):v for k,v in reasons.items()},max_temperature=max(r["temp"] for r in items),
                          excluded=uuid in exclude)
    assert len(samples)==8 and {r["index"] for r in report.values()}==set(range(8))
    assert len({r["samples"] for r in report.values()})==1
    assert len({items[0]["run"] for items in samples.values()})==1
    assert set(exclude)<=set(report)
    choices=sorted((k for k,v in report.items() if not v["excluded"]),
                   key=lambda k:(report[k]["reject"],report[k]["max_temperature"],report[k]["index"]))
    assert choices
    return dict(priority=choices,summary=report,run=next(iter(samples.values()))[0]["run"])


def arrange(stable,ranked):
    if ranked is None:
        return stable
    assert ranked and len(set(ranked))==len(ranked) and all(k.startswith("GPU-") for k in ranked)
    known={v["uuid"]:v for v in stable}
    assert len(known)==len(stable)
    assert all(not v["pids"] and v["used"]<400 and v["free"]>=23500 for v in stable)
    q=[known[uuid] for uuid in ranked if uuid in known]
    if not q:
        raise RuntimeError("no eligible idle timing GPU")
    return q
