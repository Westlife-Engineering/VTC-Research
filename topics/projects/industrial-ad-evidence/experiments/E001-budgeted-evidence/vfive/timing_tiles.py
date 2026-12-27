"""V06. DINO5a tile certificates, paired on the same resident Vial scene features."""
import csv
import sys
import time

import numpy as np
import torch

from accelerated.bench import stamp
from common import OUT, auc, expired, parent_file, paired, save, sha
from crossdata.records import LOCK, samples
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.bounds import MARGIN, score, reduce_order
from smalltower.encoder import Small, digest
from smalltower.search import Bank, feature, summarize, verify_one
from timing import observe, profile_host, stat

LIGHTS = ("regular", "underexposed", "shift_1")
ARMS = {"all": (0, ()), "t4": (4, (64,256))}
REPEATS = 10
WARM = 10


def inventory(run, side):
    refs, rows = samples("vial")
    d = read(run)
    assert d["manifest_sha256"] == LOCK and d["product"] == "vial" and d["layer"] == 12
    assert [r["id"] for r in rows] == d["ids"] and [r["id"] for r in refs] == d["refs"]
    checks = [r for r in csv.DictReader(parent_file(run,"checks.csv").open()) if int(r["side"])==side]
    paired(checks, rows)
    data = np.load(parent_file(run,f"{side}.npy"),allow_pickle=False)
    assert all(r["sha"]==sha(v.tobytes()) for r,v in zip(checks,data,strict=True))
    assert d["support"][2]=="global"
    idx = [i for i,r in enumerate(rows) if i<16 or r["source_lighting"] in LIGHTS]
    selected = [rows[i] for i in idx]
    assert len(selected)==76
    scenes = {}
    for i,r in enumerate(selected[16:],16):
        scenes.setdefault(r["group"],{})[r["source_lighting"]] = i
    assert len(scenes)==20 and all(set(d)==set(LIGHTS) for d in scenes.values())
    return refs,selected,scenes,data[idx,2],d


def checks(bank,features,rows,truth):
    archived = score(truth)
    poses = reduce_order(truth)
    vals = {"v05":archived}
    obs = []
    for i,(x,r) in enumerate(zip(features,rows,strict=True)):
        expired()
        res = {k:bank.refine(x,*a) for k,a in ARMS.items()}
        check = verify_one(bank,x,truth[i],res)
        line = dict(id=r["id"],group=r["group"],light=r["source_lighting"],label=r["label"],
                    role=r["role"],v05=archived[i],**check)
        for name,(cells,work,calls,level) in res.items():
            v = float(summarize(cells))
            vals.setdefault(name,[]).append(v)
            pick = torch.argsort(cells,descending=True,stable=True)[:2].cpu().numpy()
            line.update({name:v,name+"_abs":abs(v-archived[i]),name+"_work":work,name+"_level":level,
                         name+"_rounds":calls,name+"_position":int(not np.array_equal(pick,poses[i]))})
        obs.append(line)
    cuts = {k:float(max(scores[:16])) for k,scores in vals.items()}
    for i,line in enumerate(obs):
        for k,cut in cuts.items():
            line[k+"_alarm"] = int(vals[k][i]>cut)
    table("checks.csv",obs)
    return obs,cuts


def run_pairs(bank,xs,rows,scenes,obs):
    lights = list(LIGHTS)
    groups = sorted(scenes)
    def run(i,name):
        start = stamp()
        result = bank.refine(xs[i],*ARMS[name])
        value = float(summarize(result[0]))
        ms = (stamp()-start)*1e-6
        assert value==obs[i][name] and result[1]==obs[i][name+"_work"]
        return ms
    before_warm = profile_host()
    assert not before_warm["foreign"]
    warm = []
    for n in range(WARM):
        for l in lights:
            i = scenes[groups[n]][l]
            for name in list(ARMS)[::1 if n%2 else -1]:
                warm.append(dict(id=rows[i]["id"],light=l,arm=name,ms=run(i,name)))
    events = []
    occupancy = []
    for rep in range(REPEATS):
        expired()
        sample = dict(rep=rep)
        occupancy.append(sample)
        order = 1 if rep%2==0 else -1
        shifted = groups[rep//2:]+groups[:rep//2]
        sequence = [(j, scenes[g][lights[(j+k+rep//2)%3]]) for j,g in enumerate(shifted) for k in range(3)]
        before = time.time()
        for j,i in sequence[::order]:
            names = list(ARMS)[::order if j%2==0 else -order]
            for name in names:
                events.append(dict(rep=rep,id=rows[i]["id"],group=rows[i]["group"],
                   light=rows[i]["source_lighting"],arm=name,first=int(name==names[0]),
                   ms=run(i,name),work=obs[i][name+"_work"],level=obs[i][name+"_level"]))
        sample["batch_start"] = before
        sample["batch_end"] = time.time()
    after = profile_host()
    assert not after["foreign"]
    table("warmup.csv",warm)
    save("batches.json",dict(observations=occupancy,before_warm=before_warm,after=after))
    table("timing.csv",events)
    return events


def aggregate(events,obs,side):
    n = (side//14)**2
    result = []
    stage = []
    for l in LIGHTS:
        checks = [r for r in obs if r["role"]=="dev" and r["light"]==l]
        assert len(checks)==20
        y = np.array([r["label"] for r in checks],bool)
        assert y.sum()==15
        for k in ARMS:
            data = [e for e in events if e["arm"]==k and e["light"]==l]
            assert len(data)==20*REPEATS and sum(r["first"] for r in data)==len(data)//2
            times = [e["ms"] for e in data]
            work = np.mean([e["work"] for e in data])
            flags = np.array([r[k+"_alarm"] for r in checks],bool)
            z = np.array([r[k] for r in checks])
            baseline = np.array([r["v05_alarm"] for r in checks],bool)
            result.append(dict(side=side,light=l,arm=k,scenes=len(checks),**stat(times),
                first_ms=np.mean([e["ms"] for e in data if e["first"]]),
                second_ms=np.mean([e["ms"] for e in data if not e["first"]]),
                max_abs=max(r[k+"_abs"] for r in checks),
                changed=sum(r[k+"_position"] for r in checks),
                up=int((flags&~baseline).sum()),down=int((baseline&~flags).sum()),
                auc=auc(z,y),tp=int((flags&y).sum()),fp=int((flags&~y).sum()),
                work=work,frac=work/n+(16/(n/4) if k=="t4" else 0),
                level64=sum(r[k+"_level"]==64 for r in checks),
                level256=sum(r[k+"_level"]==256 for r in checks),
                full=sum(r[k+"_level"]==n for r in checks)))
            for level in sorted({v["level"] for v in data}):
                part = [v for v in data if v["level"]==level]
                stage.append(dict(side=side,arm=k,light=l,level=level,work=part[0]["work"],
                       scenes=len(part)//REPEATS,**stat([v["ms"] for v in part])))
    table("tiers.csv",stage)
    table("latency.csv",result)
    return result


@torch.inference_mode()
def main():
    run,score_run = parents()[:2]
    assert run in read(score_run)["parents"]
    side = int(sys.argv[1])
    assert side in (672,896)
    refs,rows,scenes,truth,d = inventory(run,side)
    with observe():
        tower = Small(d["asset"])
        def encode(r):
            expired()
            return feature(tower,side,load_rgb(r))
        bank = Bank(torch.stack([encode(r) for r in refs]),tiles=(4,))
        assert digest(bank.keys)==d["keys"][str(side)]
        xs = [encode(r) for r in rows]
        obs,cuts = checks(bank,xs,rows,truth)
        events = run_pairs(bank,xs,rows,scenes,obs)
        result = aggregate(events,obs,side)
    save("summary.json",dict(source=run,score=score_run,manifest=LOCK,side=side,product="vial",
         n=len(events),warm_per_light_arm=WARM,repeats=REPEATS,cuts=cuts,margin=MARGIN,
         peak_mib=torch.cuda.max_memory_allocated()/2**20,
         max_gap=max(r["worst_bound_gap"] for r in obs),max_dense=max(r["dense_error"] for r in obs),
         max_pair=max(r["score_error"] for r in obs),
         position=sum(r["location"] for r in obs),tile_bytes=bank.bytes(),
         full_bytes=bank.keys.numel()*bank.keys.element_size(),
         scope="Resident features to host score. Inference, image load, prefill and threshold action excluded."))


if __name__=="__main__":
    main()
