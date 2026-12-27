"""D39d. Post hoc union. Original separation first, only compute proposal when necessary."""
import numpy as np
from depthbudget.design import ranks
from depthbudget.early import MID
from actionvalue.serve import Display, policies as plan, verify as basic, main

ARMS = ("fixed588","fixed11","mixed","high11","far11","axis11","either11","replay11")


def policies(p,raw,pair,where,neg=None):
    z = plan(p,raw,pair,where,neg)
    selected = z["far11"]["extra"] | z["axis11"]["extra"]
    active = z["mixed"]["early"]
    order = ranks(p, active.shape[-1])[0]
    rank = np.where(active,order,len(order)+order).argsort(-1).argsort(-1)
    draw = rank < selected.sum(-1,keepdims=True)
    assert np.all(~draw | active)
    for arm,extra in (("either11",selected),("replay11",draw)):
        base = z["mixed"]
        z[arm] = dict(base,extra=extra,call=base["req"]|extra,kind=np.where(extra,MID,base["kind"]))
    return z


class Union(Display):
    def call(self,img,arm,draw=None):
        self.either = arm in ("either11","replay11")
        route = dict(either11="axis11", replay11="drawAxis11").get(arm,arm)
        return super().call(img,route,draw)

    def decide(self,low,orig,first,far,t,engine):
        if self.either and far:
            return True if self.reassigned is None else self.reassigned
        return super().decide(low,orig,first,far,t,engine)


def verify(v,arm,j,raw,pair,where,expected):
    if arm not in ("either11","replay11"):
        return basic(v,arm,j,raw,pair,where,expected)
    # The only true exceptions to computing the proposal are already-far upgrades.
    from depthbudget.early import verify as core
    core(v,arm,j,raw,pair,where,expected)
    if v["early"] and (not v["far"] or not v["extra"]):
        assert v["proposal"]==where["mix"][j].tolist()
    else:
        assert v["proposal"] is None
    if v["early"] and not v["far"]:
        assert v["wide_mix"]==expected["axis11"]["extra"][j]
    else:
        assert v["wide_mix"] is None


if __name__ == "__main__":
    main((ARMS,Union,policies,verify,"replay11"))
