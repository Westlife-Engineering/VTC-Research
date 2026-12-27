"""L10. Same process on the second timing sample, with an area-matched 560 baseline."""
import argparse

from common import PRODUCTS,OUT,save,read_jsonl
from evidence.memory import data
from scorecard import parents,read
import timing
from windows.check import bank_for
from windows.early import prepare
from windows.etime import Runner
from windows.runtime import dispatch
from windows.small import Compare,Edge

ARMS=["fixed.23@560","fixed.8","fixed.15","fixed.23","exact.23.only","crop.23.only",
      "stale.23.only","normal.23.only","delta.23.only","delta.23.mix"]


class Match(Runner):
    def prepare(self,arms):
        self.bank={}
        for p in PRODUCTS:
            refs,_=data(p)
            self.params[p]=prepare(self.e,refs,(8,15,23))
            self.bank[p,560,23]=Edge(bank_for(self.e,refs,560,(23,))[23],560)

    def __call__(self,arm,p,image,fit):
        if arm=="fixed.23@560":
            return Compare.__call__(self,arm,p,image,fit)
        return super().__call__(arm,p,image,fit)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile",action="store_true")
    ap.add_argument("--offset",type=int,default=4)
    args=ap.parse_args()
    source,a,b,*prior=parents()
    truth={}
    cuts={}
    for p,sub in zip(PRODUCTS,(a,b),strict=True):
        assert read(sub)["product"]==p and read(sub)["precheck"]
        old=read(source,p+".json")
        cuts[p]=old["scales"]
        for key in ARMS[1:]:
            for i,z in zip(old["ids"],old["values"][key],strict=True):
                truth[key,i]=z
        for r in read(sub,"predictions-560.json"):
            truth[ARMS[0],r["id"]]=r["score"]
    if args.profile:
        return dispatch(cuts,Match,ARMS)
    timing.measure(ARMS,4,request_factory=Match,cuts=cuts,offset=args.offset)
    items=read_jsonl(OUT/"latency.jsonl")
    diff=[abs(r["score"]-truth[r["arm"],r["id"]]) for r in items]
    assert max(diff)<1e-10,max(diff)
    save("checked.json",dict(rows=len(items),max_abs=max(diff),same=sum(x==0 for x in diff)))


if __name__=="__main__":
    main()
