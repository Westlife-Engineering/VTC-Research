"""PU01. Probe dispatch only after the timing process exits."""
import torch
from torch.profiler import ProfilerActivity, profile
from common import expired, save
from latecost.service import ARMS, PLAN, blind, form, request
from latecost.wall import setup
from scorecard import parents, read


@torch.inference_mode()
def main():
    ids = parents()
    assert read(ids[3])["inputs"] == ids[:3]
    e, q, images, rows = setup(ids)
    ops = []
    supplied = 'array' in q
    t = form(e, supplied)
    i = 5
    for a in ["prepare", *ARMS]:
        expired()
        probe = profile(activities=[ProfilerActivity.CPU])
        if supplied and a != "prepare":
            # Trace vision, image-specific prefill, and the first step consuming "[".
            # Continue decoding outside the trace and verify every emitted token.
            calls = []
            def limit(module, args, result):
                calls.append(result.last_hidden_state.size(1))
                if len(calls) == 2:
                    torch.cuda.synchronize()
                    probe.stop()
            hook = e.lm.register_forward_hook(limit)
            try:
                probe.start()
                ans, _ = request(e, images[i], a, t, reuse)
            finally:
                hook.remove()
            assert calls[:2] == [211 if a == "late" else 190+ARMS[a], 1]
            assert len(calls) == len(ans["tokens"])
            expected = 32+36*2
        else:
            with probe:
                if a == "prepare":
                    reuse = blind(e, t)
                else:
                    ans, _ = request(e, images[i], a, t, reuse)
                torch.cuda.synchronize()
            expected = 72 if a == "prepare" else 32+36*len(ans["tokens"])
        if a != "prepare":
            assert ans == rows[i]["arms"][a]
        counts = {x.key:x.count for x in probe.key_averages()
                  if "scaled_dot_product" in x.key or "efficient_attention" in x.key}
        assert counts["aten::scaled_dot_product_attention"] == expected
        ops.append(dict(arm=a, **counts))
        print(ops[-1], flush=True)
        del probe
    save("summary.json", dict(inputs=ids, plan=PLAN, i=i, ops=ops))


if __name__ == "__main__":
    main()
