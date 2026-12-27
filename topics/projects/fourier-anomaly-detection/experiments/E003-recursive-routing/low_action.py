"""R11 isolate action choices at a fixed full or one-layer gate."""
from __future__ import annotations
from pathlib import Path
import sys

from binary_inputs import LOW,HIGH,Replay,copy_action,sources
from paired import check
from switches import verify
from study import get

LOWS=dict(lf=LOW,ff="ff",fg="fg",u="uniform")
HIGHS=dict(ub=HIGH,a="A192")
BACKGROUNDS=("p","s")


def which(bg,lo,hi):
    check(bg in BACKGROUNDS and lo in LOWS and hi in HIGHS,"unknown intervention")
    if (lo,hi)==("lf","ub"):
        return f"b6_{bg}_bin"
    if (lo,hi)==("fg","a"):
        return f"g7_{bg}_rank"
    return f"l11_{bg}_{lo}_{hi}"


ARMS={which(b,l,h):(b,lo,hi) for b in BACKGROUNDS for l,lo in LOWS.items() for h,hi in HIGHS.items()
      if which(b,l,h).startswith("l11_")}


def dispatch(flags):
    check(set(flags)==set(BACKGROUNDS) and all(type(v) is bool for v in flags.values()),"branch source")
    return [(arm,flags[b],hi if flags[b] else lo) for arm,(b,lo,hi) in ARMS.items()]


def derive(rec,group,gates):
    for arm in ("uniform","ff"):
        verify(group[arm],group,rec)
        check(group[arm]["action"]==arm,"unexpected static action")
    check(group["ff"]["r"]==group["fg"]["r"] and group["ff"]["order"][:2]==group["fg"]["order"][:2],
          "frozen and updated settings")
    flags={k:gates[k]["branch"]=="H" for k in BACKGROUNDS}
    for arm,high,action in dispatch(flags):
        yield copy_action(group[action],arm,high,action)


def main(file):
    state=get(file)
    cfg=state["config"]
    assert cfg["name"]=="G11" and cfg["kind"]=="replay" and cfg["parents"]==["R01","G06","G07"]
    assert cfg["arms"]==list(ARMS)
    with Replay(file.parent/"out",list(ARMS)) as replay:
        for rec,group,gates in sources(state,compare_rank=True):
            replay.emit(rec,derive(rec,group,gates))
    replay.finish(state,actions=ARMS,checked_anchors=["G06","G07"])


if __name__=="__main__":
    main(Path(sys.argv[1]))
