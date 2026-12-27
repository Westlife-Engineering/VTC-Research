"""DINO26d2. Spend additional localization work if the two low peaks are separated.

Only the diagnostic shuffles get an offline action bit. Live methods see RGB
and the fixed prefit parameters. Dense answers are checked outside timing.
"""
import sys
import numpy as np
import torch
from accelerated.bench import timed
from common import OUT,save,parent_file,sha
from contrast.score import P
from fastpixels import prepare
from fastpixels.probe import runtime
from mapfusion.subpixel import SUB
from scorecard import read,parents
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from subpatch.online import SIZES
from subpatch.service import Early,bench
from timing import observe

STAGES=("504b12","588b12","588b12f","672b12","784b12f",
        "shape50.need","shape50.wide","shape50.wider","shape50.positive",
        "shape50.draw0","shape50.draw1","shape50.draw2")
GROUP={"early":("VH","median","HR"),"late":("VHR","MG","plainMG")}


def designs(group):
    return tuple(stage+"."+k for k in GROUP[group] for stage in STAGES)


class Plan:
    def __init__(self,job,p):
        config=read(job,p+".json")
        with np.load(parent_file(job,p+".npz")) as f:
            self.dev=f["dev"]
            self.early=f["early"][0]
            self.actions={}
            for k,key in (("wide","far__100.0"),("wider","far__200.0")):
                self.actions[k]=f["actions"][config["strategies"].index(key),0]
        n=int(self.actions["wide"].sum())
        for j in range(3):
            rank=sorted(np.flatnonzero(self.early),key=lambda i:sha(f"D26d2/v1/{p}/{j}/{i}".encode()))
            take=np.zeros(len(self.dev),bool)
            take[rank[:n]]=True
            self.actions["draw"+str(j)]=take
        assert all(not np.any(a&~self.early) for a in self.actions.values())
        assert np.array_equal(self.dev,np.arange(16,len(self.dev)+16))

    def __call__(self,arm,i):
        stage,method=arm.rsplit(".",1)
        mode=stage.split(".")[-1]
        if mode not in self.actions:
            return arm,arm
        expected="shape50."+("positive" if self.actions[mode][i] else "need")+"."+method
        return (expected if mode.startswith("draw") else arm),expected


@torch.inference_mode()
def main():
    asset,job,cheap,selector=parents()[:4]
    assert read(selector)["job"]==job and read(cheap)["fit"]==read(job)["fit"]
    group=sys.argv[1]
    keys=designs(group)
    probe="--probe" in sys.argv
    products=P[:1] if probe else P
    with observe(),(OUT/"latency.jsonl").open("x") as log:
        tower,init=timed(lambda:Small(asset))
        _,resize=timed(lambda:prepare(SIZES))
        programs={False:{},True:{}}
        prep={}
        for early in programs:
            for s in SIZES:
                programs[early][s],prep[str((early,s))]=timed(lambda:Early(tower,s) if early else Several(tower,s,(12,)))
        count=sum(bench(job,read(job)["fit"],cheap,p,programs,keys,probe,log,Plan(selector,p)) for p in products)
    assert count==len(keys)*(30 if probe else 1072)
    save("summary.json",dict(asset=asset,source=job,fit=read(job)["fit"],cheap=cheap,selector=selector,
        group=group,keys=keys,products=products,batch=1,probe=probe,warm=10,events=count,sub=SUB,
        programs=prep,resize=resize,model=init,env=runtime(),
        boundary="Resident programs, banks and heads. Alert first. Positive returns two 15x centers. Only draw0/1/2 consume offline assignment."))


if __name__=="__main__":
    main()
