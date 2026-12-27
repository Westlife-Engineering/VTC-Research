"""OU03a. Read previously generated MQT-LLaVA records and apply the OU03 occupancy grammar."""
from batchrule.solve import PAIRS,grade,state
from mqtqa.score import collect
from scorecard import parents,read
from slotqa.design import panel
from slotqa.measure import parse
from temporalqa.freeze import restore


def inputs(ids):
    uid,asset,pilot,rest = ids[:4]
    atlas,verify = read(uid)["inputs"][:2]
    receipt = read(asset)
    assert receipt["inputs"][1]==atlas and read(verify)["inputs"][0]==atlas
    rows = panel(atlas)
    labels = {r["ticket"]:r for r in restore(verify,"labels")}
    opts = receipt["opts"]
    lengths = {k:len(z["ids"])-1 for k,z in opts.items()}
    assert all(z["ids"].count(-200)==1 for z in opts.values())
    counts,states = [],{}
    for phase,run in (("pilot",pilot),("rest",rest)):
        h,raw,ctrl,blind,_ = collect(run,asset,atlas)
        assert h["part"]==phase
        if phase=="pilot":
            methods = h["arms"]
            control = (ctrl,blind)
        assert methods==h["arms"] and control==(ctrl,blind)
        for z in h["checks"]:
            assert lengths[z["key"]]+z["k"]==z["length"]
        expected = [r for r in rows if (r["ticket"] in receipt["pilot"])==(phase=="pilot")]
        for x,r in zip(expected,raw,strict=True):
            ticket = x["ticket"]
            assert r["ticket"]==ticket and r["sha256"]==x["sha256"]
            a = labels[ticket]["slots"]
            gold = tuple(int(k!="E") for k in a)
            for arm in methods:
                info = r["arms"][arm]
                z = info["answers"]
                bits = {k:parse(k,z[k]) for k in ("count","upper","lower")}
                for method,keys in PAIRS.items():
                    obs = state(keys,bits)
                    cost = dict(rows=info["k"]*2,words=sum(lengths[k] for k in keys),
                                tokens=sum(len(z[k]["tokens"]) for k in keys))
                    assert (ticket,method,arm) not in states
                    states[ticket,method,arm] = obs,cost
                    counts.append(dict(arm=arm,field=method,truth=a,valid=int(obs is not None),hit=int(obs==gold),**cost))
    assert len(states)==60*len(PAIRS)*len(methods)
    return states,counts,methods,methods


if __name__=="__main__":
    ids = parents()
    grade(ids,*inputs(ids),"OU03a MQT external rule")
