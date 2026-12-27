"""PU01. Validate order, exact generations, monitored occupancy, paired costs."""
from itertools import combinations
import numpy as np
from common import OUT, parent_file, read_jsonl, save
from latecost.service import ARRAY, lock_array, ARMS, PLAN, lock_plan, stages
from phrasebox.rules import parse
from scorecard import dump_metrics, metric, parents, read, table
from timing import stat


def check(ids):
    q, g, _, w, k = ids[:5]
    wall, kernel = read(w), read(k)
    assert wall["inputs"] == ids[:3] and kernel["inputs"][:4] == ids[:4]
    assert all(read(x)["plan"] == PLAN for x in (q, g, w, k))
    array = "array" in read(q)
    if array:
        lock_array()
        assert read(q)["inputs"][3] == g and read(q)["matched"] == 72
        for r in (q,w,k):
            assert parent_file(r, "array.md").read_bytes() == (OUT/"array.md").read_bytes()
    else:
        assert read(g)["inputs"][0] == q
    assert parent_file(w, "check.md").read_bytes() == parent_file(k, "check.md").read_bytes()
    for p in ("latecost/service.py", "latecost/wall.py"):
        assert read(w,"source.json")[p] == read(k,"source.json")[p]
    gpu = read(w, "config.json")["hardware"]
    samples = read(w, "occupancy.json")
    assert gpu["uuid"] == wall["uuid"] and len(samples["samples"]) == wall["obs"] > 1
    for s in samples["samples"]:
        assert s["state"].split(",")[0] == gpu["uuid"] and not s["foreign"]
        assert int(s["processes"].split(",")[0]) == samples["pid"]
    refs = read_jsonl(parent_file(q, "reports.jsonl"))
    log = read_jsonl(parent_file(w, "latency.jsonl"))
    assert len(log) == wall["n"] == 174
    data = {}
    for j, (expected, row) in enumerate(zip(stages(), log, strict=True)):
        phase, i, arm = expected
        assert (row["phase"], row["i"], row["arm"]) == expected and row["j"] == j
        assert row["ok"] and row["output"] == refs[i]["arms"][arm] and row["ticket"] == refs[i]["ticket"]
        assert 0 < row["join_ns"] < row["sixteen_ns"] < row["ns"]
        assert 0 < row["peak_mib"] <= row["reserved_mib"]
        if phase != "warm":
            data[expected] = row
    assert len(data) == 144
    assert [r["arm"] for r in kernel["ops"]] == ["prepare", *ARMS]
    table("sdpa.csv", kernel["ops"])
    for name in ("quality.csv", "swaps.csv"):
        (OUT/name).write_bytes(parent_file(g, name).read_bytes())
    return data, wall["costs"], dict(gpu=gpu, obs=wall["obs"], measured=len(data),
            max_gap_s=max(np.diff([s["time"] for s in samples["samples"]])))


def aggregate(data, costs, array):
    trial = np.array([[z[k] for k in ("form_ns","blind_ns")] for z in costs])/1e6
    assert trial.shape == (21,2)
    table("setup.csv", [dict(stage=s, first_ms=trial[0,i], **stat(trial[11:,i]))
                        for i,s in enumerate(("form", "blind"))])
    common, extra = trial[11:].mean(0)
    durations, pairs = [], []
    times = {}
    lengths = {a:np.array([len(data["f",i,a]["output"]["tokens"]) for i in range(24)]) for a in ARMS}
    for a in ARMS:
        setup = common + (extra if a=="late" else 0)
        for key in ("join","sixteen","total"):
            times[a,key] = x = np.array([[data[p,i,a]["ns" if key=="total" else key+"_ns"]
                                            for p in ("f","r")] for i in range(24)])/1e6
            durations.append(dict(arm=a, stage=key, **stat(x.ravel()), f_ms=x[:,0].mean(), r_ms=x[:,1].mean(),
                with_setup_ms=x.mean()+setup/24, peak_mib=max(r["peak_mib"] for r in data.values()
                                                               if r["arm"] == a) if key=="total" else ""))
    for a,b in combinations(ARMS, 2):
        both = np.array([all(parse(data["f",i,v]["output"]) is not None for v in (a,b))
                         for i in range(24)])
        for key in ("join","sixteen","total"):
            for subset, mask in [("all", np.ones(24,bool)), ("equal", lengths[a]==lengths[b]), ("both_valid", both)]:
                if subset != "all" and key != "total":
                    continue
                if not mask.any():
                    continue
                x, y = times[a,key][mask], times[b,key][mask]
                d = x-y
                pairs.append(dict(source=a, target=b, stage=key, subset=subset, images=len(d),
                    source_ms=x.mean(), target_ms=y.mean(), saved_ms=d.mean(), saved_pct=d.mean()/x.mean()*100,
                    f_saved=d[:,0].mean(), r_saved=d[:,1].mean(),
                    faster=int((d.mean(1)>0).sum()), faster_twice=int((d>0).all(1).sum())))
    table("timing.csv", durations)
    table("pairs.csv", pairs)
    dump_metrics([metric("PU03-cost" if array else "PU01-cost","development24",r["arm"],"wall_"+r["stage"],
                         r["mean_ms"],"ms","timing.csv") for r in durations if r["stage"] == "total"])


if __name__ == "__main__":
    lock_plan()
    ids = parents()
    data, costs, details = check(ids)
    aggregate(data, costs, "array" in read(ids[0]))
    save("summary.json", dict(inputs=ids, plan=PLAN, **details))
