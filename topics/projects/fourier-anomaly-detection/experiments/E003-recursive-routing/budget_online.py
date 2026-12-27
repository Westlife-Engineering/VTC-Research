"""R123. Fresh R94 schedule 11 requests, with the R109 budget set after classification."""
from __future__ import annotations

import torch

import overlap_path as op


SCHEDULE = "r94_11"
TRACE = op.TRACE
# Ordered pairs are (low, high). The two normal-pool controls are fixed across products.
_LENGTHS = {
    "b109_Hnormal": (180, 180),
    "b109_short": (72, 72),
    "b109_H_short": (192, 72),
    "b109_L_short": (72, 192),
    "b109_Lnormal": (84, 84),
}
ARMS = list(_LENGTHS)


def budget(arm, branch):
    low, high = _LENGTHS[arm]
    if branch == "L":
        return low
    if branch == "H":
        return high
    raise ValueError("expected R69 branch L or H")


def needs(arm):
    if arm not in _LENGTHS:
        raise KeyError(arm)
    return op.needs(SCHEDULE)


class _Host(op._Host):
    def __init__(self, shared, arm):
        needs(arm)
        # _Request uses source.arm to look up both stream flags in overlap_path.RULE.
        super().__init__(shared, SCHEDULE)
        self.policy = arm

    def _run(self, host, rgb, k, request):
        # Inherited route creates one fresh _Request. Its k is the protocol sentinel.
        p = None
        try:
            assert k == 192
            request.prefetch()
            with request.hooks(host):
                request.note("prepare")
                p = op.prepare(host, rgb, op.TAP, edge=672)
                request.note("prepared")
            assert torch.cuda.current_stream(request.device) == request.main
            f = op._Fields(p, self, request)
            maps = request.merge(f)
            branch, action, signals = op.r69.classify(maps, self.cut)
            steps = budget(self.policy, branch)
            low = branch == "L"
            if low:
                residual = f.residual
            else:
                f._sim_parts = None
                residual = None
            gram = f.gram
            order, info = op.native.select(action, op.FULL_GRID, steps, gram, maps[0], residual,
                                           trace=False)
            assert info["action"] == action and info["steps"] == steps == len(order)
            assert info["tracks"] == {action: steps}
            assert low == ("nn" in f.saved) == (f._residual is not None)
            assert f._sim_parts is None and f._local is None
            assert request.transferred == self.metadata["tensor_bytes"]
            request.note("selected")
            info.update(branch=branch, signals=signals, dual=False, residual_used=low,
                        local_used=False, **request.ledger())
            info.update({key: self.metadata[key] for key in TRACE})
            if request.timeline is not None:
                info.update(op._inspect(f, maps, gram, residual, request))
            return p, order, info
        except BaseException:
            if p is not None:
                p.blocks.clear()
            request.abort()
            raise


def bind(shared, arm):
    return _Host(shared, arm)
