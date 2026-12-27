"""Bind each paired-event study to all and only the registered score contrasts."""
import sys
from control import E,get
from designs import write
from timing_sensitivity import config


def stage(tag):
    clock=get(E/"configs"/(tag+".json"))
    base=get(E/"configs"/("S"+tag+".json"))
    design=get(E/base["design"])
    assert base["timing"]==[tag] and clock["pool"]=="latency_A" and clock["health_policy"]=="paired-events-v1"
    assert set(design["timed_arms"])==set(clock["arms"])
    keys=set(clock["arms"])
    chosen=[(a,b) for a,b in design["pairs"] if {a,b}<=keys]
    assert {k for pair in chosen for k in pair}==keys
    post="D"+tag+"e"
    cfg=config(tag,post,chosen,clock["decision"])
    write(post,cfg)
    print(tag,post,len(chosen),"paired contrasts")


if __name__=="__main__":
    stage(sys.argv[1])
