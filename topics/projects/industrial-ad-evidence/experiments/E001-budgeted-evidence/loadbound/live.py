"""DINO21c. Rebuild the two observations and choose radii directly on GPU trainfit outputs."""
import json
import sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,expired,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare,device_rgb
from fastpixels.probe import runtime
from roles.data import load_rgb
from scorecard import read,parents
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.service import shuffle
from smalltower.stream import cycle,request
from smalltower.views import View,Trial,Forward,views
from timing import observe
from loadbound.design import VIEWS,FIRST,proposals

REVIEW = {"far":View(784,(12,),"far32"),"g2":View(784),"dual":View(588,(11,12))}
SINGLE = {"first":280,"only392":392,"only504":504,"fixed":588}
CANDIDATES = {"far":("sym5","sym_12","sym_08","sym_10","veto5"),
              "g2":("sym5","sym_12"), "dual":("sym5","sym_12","sym_07","sym8")}


def plan(bridge=False):
    if bridge:
        by = plan(False)
        return dict(only336=Trial(View(336)),only392=by['only392'],
                    **{k:by[k] for k in ('far.sym5','dual.sym5')})
    table = {k:Trial(View(side)) for k,side in SINGLE.items()}
    for route,options in CANDIDATES.items():
        for opt in options:
            modes = ["need","all","perm"] if opt=="sym5" and route!="g2" else ["need"]
            for mode in modes:
                key = route+"."+opt+("."+mode if mode!="need" else "")
                table[key] = Trial(View(280),REVIEW[route],"r15",mode)
    return table


def configure(fit):
    policy = {}
    raw = np.array(fit[FIRST]["raw"]).T
    for name,v in VIEWS.items():
        if v not in fit:
            continue
        b = np.array(fit[v]["raw"]).T
        train = np.vstack([raw,b])
        x,y = (np.array(fit[k]["z"]) for k in (FIRST,v))
        for key,(d,u,ft,lo,bad) in proposals(train[None],True):
            if key in CANDIDATES[name]:
                score = np.clip((x+y)/2,x-d,x+u)
                policy[name+"."+key] = (float(score.max()),float(d[0]),float(u[0]))
    for k,side in dict(SINGLE,only336=336).items():
        if View(side).name not in fit:
            continue
        policy[k] = (max(fit[View(side).name]["z"]),0.,0.)
    return policy


def decision(service,im,a,t,d,u,force):
    rgb = device_rgb(im)
    head = service.score_view(a.x,rgb)
    x = head[0]
    if not (a.mode=="all" or (a.mode=="need" and x-d<=t<x+u) or (a.mode=="perm" and force)):
        return x>t,[head]
    tail = service.score_view(a.y,rgb)
    score = min(x+u,max(x-d,(x+tail[0])/2))
    return score>t,[head,tail]


def run_product(p,programs,table,run,log):
    rows,h,g,refs = groups(p)
    inputs = [device_rgb(load_rgb(r)) for r in refs]
    train = [device_rgb(load_rgb(r)) for r in rows[:16]]
    service = Forward(programs,inputs,train,table)
    del inputs,train
    named = {v.name:cfg for v,cfg in service.fit.items()}
    rules,cost = timed(lambda:configure(named))
    dev = rows[16:]
    ids = [r["id"] for r in rows]
    # Use offline aggregate counts only for the permuted controls.
    prev = read(run,p+".json")
    assert ids==prev["ids"]
    controls = {}
    for arm,a in table.items():
        label = ".".join(arm.split(".")[:2])
        if label in prev["states"]:
            old = prev["states"][label]
            np.testing.assert_allclose(rules[label],[old["t"],old["d"],old["u"]],rtol=0,atol=1.e-10)
        if a.mode=="perm":
            controls[arm] = shuffle(p,len(dev),sum(i>=16 for i in old["call"]))
    free = torch.cuda.memory_allocated()/2**20
    save(p+".json",dict(ids=ids,refs=[r["id"] for r in refs],fit=named,rules=rules,
                        overhead=cost,controls=controls,resident_mib=free))
    records = [load_rgb(r) for r in dev]
    seen = {}
    n = 0
    for phase,order,ix in cycle(records,table,p):
        for arm in order:
            expired()
            a = table[arm]
            t,d,u = rules[".".join(arm.split(".")[:2])]
            for i in ix:
                force = controls[arm][i] if a.mode=="perm" else False
                (flag,obs),stats = request(lambda im:decision(service,im,a,t,d,u,force),records[i])
                assert seen.setdefault((arm,i),(flag,obs))==(flag,obs)
                e = dict(product=p,arm=arm,id=dev[i]["id"],index=i,phase=phase,threshold=t,
                         called=len(obs)>1,obs=obs,alert=flag,above_mib=stats["peak_mib"]-free,**stats)
                print(json.dumps(e,allow_nan=False),file=log)
                n += 1
            log.flush()
        print(p,phase,len(ix),flush=True)
    assert len(seen)==len(dev)*len(table)
    return n


@torch.inference_mode()
def main():
    prior,live,asset,pixels = parents()[:4]
    assert read(prior)["live"]==live and read(live)["asset"]==asset and read(live)["pixels"]==pixels
    bridge = "--bridge" in sys.argv
    table = plan(bridge)
    needed = list(dict.fromkeys((v.side,v.taps) for v in views(table)))
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        net,model = timed(lambda:Small(asset))
        _,warm = timed(lambda:prepare(sorted(set(s for s,t in needed))))
        programs = {}
        prep = {}
        for s,t in needed:
            programs[s,t],prep[View(s,t).name] = timed(lambda:Several(net,s,t))
        n = sum(run_product(p,programs,table,prior,log) for p in P)
    assert n==len(table)*(2*506+6*10)
    save("summary.json",dict(prior=prior,live=live,asset=asset,pixels=pixels,model=model,resize=warm,programs=prep,
        arms=list(table),total=n,products=P,env=runtime(),warm=10,batch=1,bridge=bridge,
        scope="From current RGB PIL image to host binary decision and two patch positions per evaluated tap. Resident setup."))
if __name__=="__main__":
    main()
