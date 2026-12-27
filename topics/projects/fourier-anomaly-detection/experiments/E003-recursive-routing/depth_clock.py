"""TA12. An RGB input and an ordinary host-side bank, without an image ID."""
from frontend import prepare, prompt_signature
from online import Online
from runio import sha_tensor
from depth_model import _check, _individual
from depth_timing import parse, base, roster
from packed_plan import BASE, EXT
from depth_plan import schedule


class DepthOnline:
    def __init__(self, arms, products, k, extensions):
        assert k == 192 and extensions == EXT and arms == roster(parse(arms[1])[2])
        self.raw = Online(BASE, products, k, extensions)
        self.resident = {a:self.raw.resident[base(a)] for a in arms}
        self.meta = {a:self.raw.meta[base(a)] for a in arms}
        self.execution_payload_bytes = self.raw.execution_payload_bytes

    def request(self, host, rgb, product, arm):
        if arm in BASE:
            return self.raw.request(host, rgb, product, arm)
        layout, mode, _ = parse(arm)
        h = self.raw.source[product, base(arm)]
        if layout == "R":
            p, order, info = h.route(host, rgb, 192)
        else:
            p = prepare(host, rgb, self.raw.taps[base(arm)], edge=672)
            order, info = h.pick(p, 192)
        rank = order.tolist()
        assert len(rank) == len(set(rank)) == 192 and min(rank) >= 0 and max(rank) < 576
        # timing.run supplies inference_mode. Only the requested LM path is run.
        return p, rank, info, _individual(host, p, layout, rank, mode)

    def describe(self, response, product, arm):
        if arm in BASE:
            row = self.raw.describe(response, product, arm)
            layout = {"Full":"F","r94_11":"R","ag_random_16":"A"}[arm]
            _check(response[0], layout, row["selected"], evidence=False)
            return row
        layout, mode, _ = parse(arm)
        path = schedule(layout, mode)
        p, rank, info, (diff, yes, no, pos) = response
        # Check the unpadded visual span after the clock, as for all parents.
        _check(p, layout, rank, evidence=False)
        assert pos.shape == (3,1,path["projected"])
        k = path["visual"]
        if info.get("branch") is None:
            info["branch"] = "single"
        return dict(score=diff, yes=yes, no=no, selected=sorted(rank[:k]), k=k,
                    position_hash=sha_tensor(pos), priority=rank, schedule=path,
                    **prompt_signature(p), **info)
