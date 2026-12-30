"""V5. Tiny SDPA towers on the full 672² lattice. CPU and synthetic tensors only."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import torch

from e002 import adcopilot, inc_isolate_vision as iso, inc_write_vision as v, qwen, vision
from e002.runlog import tensor_digest
from tests.test_inc_sender_vision import Host, image, P, T, tiny

U = [c for c in range(576) if (c//96)*6 + c%24//4 not in T+P]
GLOBAL = (8, 16, 24, 32)


@contextmanager
def dims():
    with tiny(), patch.multiple(iso, HIDDEN=8, WIDTH=12), patch.object(qwen, "HIDDEN", 8), \
            patch.object(adcopilot, "HIDDEN", 8):
        yield


def endpoints(vi, geometry, windows, split):
    """Reconstruct packed global blocks directly, no intervention or S9 helpers."""
    h, pos, full, local, order = geometry
    first = len(h)-2304
    front = torch.zeros(6, 6, dtype=torch.bool)
    for win in windows:
        front[divmod(win, 6)] = True
    selected = front.flatten().repeat_interleave(64)
    rows = torch.arange(first, len(h))
    ix = torch.cat([torch.arange(first), rows[selected], rows[~selected]])
    back = ix.argsort()
    cu = full
    if split:
        cu = torch.cat([full[:-1], full.new_tensor([first + int(selected.sum())]), full[-1:]])
    result = {}
    for i, b in enumerate(vi.blocks, 1):
        if i in GLOBAL:
            result[f"h{i-1}"] = h
            write = b.attn(b.norm1(h[ix]), cu_seqlens=cu, position_embeddings=tuple(t[ix] for t in pos))
            result[f"write{i}"] = write[back]
            residual = h[ix] + write
            result[f"res{i}"] = residual[back]
            h = result[f"h{i}"] = (residual + b.mlp(b.norm2(residual)))[back]
        else:
            h = b(h, cu_seqlens=local, position_embeddings=pos)
    result["norm"] = vi.merger.ln_q(h)
    result["z"] = vi.merger(h)[order.argsort()][-576:]
    return result


def all_rows(vi, geometry, x, y, bits):
    """Independent, unshared replay. Change T and P along with U.

    The library does the entire block, including running SDPA. Swap all
    projected rows on return. Only windows U need agree with the V5 result.
    """
    _, pos, full, local, order = geometry
    with ExitStack() as hooks:
        for bit, i in zip(bits, GLOBAL):
            value = (y if bit == "1" else x)[f"write{i}"]
            hooks.enter_context(vi.blocks[i-1].attn.proj.register_forward_hook(
                lambda module, args, out, value=value: value))
        h = vision.blocks(vi, x["h7"], 7, 32, full, local, pos)
    return vi.merger(h)[order.argsort()][-576:]


class WriteVision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with dims(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1849)
            cls.ref, cls.qry = image(), image()
            cls.runs = {}
            for ad in (False, True):
                host = Host(ad)
                calls = []
                with ExitStack() as hooks:
                    for i, block in enumerate(host.vi.blocks, 1):
                        hooks.enter_context(block.attn.register_forward_hook(
                            lambda m, a, y, i=i: calls.append(("attn", i))))
                        hooks.enter_context(block.mlp.register_forward_hook(
                            lambda m, a, y, i=i: calls.append(("mlp", i))))
                    hooks.enter_context(host.vi.merger.register_forward_hook(lambda m, a, y: calls.append("merge")))
                    if ad:
                        hooks.enter_context(host.vi.compare_visual_encoder.register_forward_hook(
                            lambda m, a, y: calls.append("compare")))
                    ref, states, trace = v.encode(host, cls.ref if ad else None, cls.qry, ad, T, P)
                cls.runs[ad] = host, calls, ref, states, json.loads(json.dumps(trace, allow_nan=False))

    def test_s9_and_calls(self):
        for ad, (host, calls, ref, states, trace) in self.runs.items():
            with dims():
                v.check_trace(trace, ad, T, P)
                self.assertEqual(trace["counts"], {"paired_tower" if ad else "query_vision": 1,
                                                  "geometry_prefix": 1, "replay_global_mlp": 60,
                                                  "replay_blocks": 378, "replay_merger": 39,
                                                  "replay_compare": 39 if ad else 0})
                for i in range(1, 33):
                    local = 2 if i < 8 else 8 + 2*2**(i//8)
                    self.assertEqual(calls.count(("attn", i)), 8 if i in GLOBAL else local)
                    self.assertEqual(calls.count(("mlp", i)), local)
                self.assertEqual(calls.count("merge"), 40)
                self.assertEqual(calls.count("compare"), 40 if ad else 0)
                expected, arms, cert = iso.encode(host, self.ref if ad else None, self.qry, ad, T, P)
                self.assertEqual(trace["s9"], cert)
                self.assertEqual(trace["pixels"], tensor_digest(self.qry[0]))
                if ad:
                    self.assertEqual(tensor_digest(ref), tensor_digest(expected))
                    self.assertEqual(trace["ref_pixels"], tensor_digest(self.ref[0]))
                else:
                    self.assertIsNone(ref)
                for g in "tp":
                    self.assertEqual(set(states[g]), {f"{i:04b}" for i in range(16)})
                    for bits, arm in [("0000", g), ("1111", "r"+g)]:
                        self.assertEqual(tensor_digest(states[g][bits]), tensor_digest(arms[arm]["z"][U]))

    def check_delta(self, proof, a, b):
        diff = (a.float()-b.float()).abs()
        self.assertEqual(proof["mean_abs"], float(diff.mean()))
        self.assertAlmostEqual(proof["median_abs"], float(torch.quantile(diff.mean(1), .5)), places=8)
        self.assertEqual(proof["changed_rows"], int((a != b).any(1).sum()))

    @torch.no_grad()
    def test_oracle(self):
        for ad, (host, _, _, states, trace) in self.runs.items():
            vi = host.vi
            px = torch.cat([self.ref[0], self.qry[0]]) if ad else self.qry[0]
            geometry = vision.prefix(vi, px, host.grid(1+ad))
            physical = geometry[-1].argsort()[torch.tensor(U)+576*ad]
            u = (physical[:, None]*4 + torch.arange(4)).flatten()
            fixed = torch.ones(len(px), dtype=torch.bool)
            fixed[u] = False
            for g, windows in [("t", T), ("p", P)]:
                x, y = [endpoints(vi, geometry, windows, split) for split in (True, False)]
                self.assertEqual(tuple(x), v.STAGES)
                self.assertTrue((x["h32"][fixed] != y["h32"][fixed]).any())
                for name, row in trace["stages"][g].items():
                    index = U if name == "z" else u
                    a, b = x[name][index], y[name][index]
                    self.assertEqual(row["x"], tensor_digest(a))
                    self.assertEqual(row["y"], tensor_digest(b))
                    self.check_delta(row, a, b)
                for prefix, row in trace["prefixes"][g].items():
                    name = f"write{GLOBAL[len(prefix)-1]}"
                    applied = (x if prefix[-1] == "0" else y)[name][u]
                    self.assertEqual(row["u"], tensor_digest(applied))
                    self.assertEqual(row["fixed"], tensor_digest(x[name][fixed]))
                    self.check_delta(row, x[name][u], applied)
                for bits, state in states[g].items():
                    self.assertEqual(state.shape, (len(U), 12))
                    self.assertEqual(state.dtype, torch.bfloat16)
                    self.assertFalse(state.requires_grad)
                    row = trace["variants"][g][bits]
                    self.assertEqual(row["u"], tensor_digest(state))
                    self.check_delta(row, x["z"][U], state)
                    expected = all_rows(vi, geometry, x, y, bits)
                    self.assertEqual(tensor_digest(expected[U]), row["u"], (ad, g, bits))

    def test_counters_and_evidence_tamper(self):
        trace = self.runs[True][-1]
        for path, value in [
            (("counts", "replay_global_mlp"), 64),
            (("counts", "replay_compare"), 7),
            (("indices", "u"), "0"*64),
            (("s9", "runs", "t", "boundaries", 1), [0, 2304, 4608]),
            (("stages", "t", "h16", "mean_abs"), 0.5),
            (("stages", "p", "h7", "y"), "1"*64),
            (("stages", "p", "res8", "median_abs"), float("inf")),
            (("prefixes", "t", "1", "arm"), "t"),
            (("prefixes", "p", "0111", "u"), "3"*64),
            (("prefixes", "p", "0111", "fixed"), "2"*64),
            (("prefixes", "p", "01", "local_blocks"), 6),
            (("prefixes", "t", "010", "changed_rows"), 1),
            (("variants", "t", "0000", "u"), "7"*64),
            (("variants", "t", "1111", "u"), "8"*64),
            (("variants", "p", "1001", "u"), trace["stages"]["p"]["z"]["x"]),
        ]:
            bad = node = deepcopy(trace)
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                v.check_trace(bad, True, T, P)

    def test_faults_and_scoped_hooks(self):
        host = self.runs[False][0]
        vi = host.vi
        def hooks():
            return [(list(m._forward_pre_hooks), list(m._forward_hooks)) for m in vi.modules()]

        # Window 0 belongs to T and window 1 to U. Change the first row only.
        for module, call, row, msg in [(vi.blocks[7].attn, 3, 0, "projection residual"),
                                       (vi.blocks[8], 9, 0, "non-U leak"),
                                       (vi.blocks[31].mlp, 24, 64, "endpoint drift")]:
            seen = []
            def change(module, args, out):
                seen.append(1)
                if len(seen) == call:
                    out = out.clone()
                    out[row] += 10
                    return out
            old = hooks()
            with self.subTest(msg=msg), dims(), module.register_forward_hook(change):
                before = hooks()
                with self.assertRaisesRegex(ValueError, msg):
                    v.encode(host, None, self.qry, False, T, P)
                self.assertEqual(before, hooks())
            self.assertEqual(old, hooks())

    def test_invalid_regions(self):
        for t, p in [([0], [0]), ([], []), ([1], [2, 3]), ([0], [36]), ([0, 0], [2, 3])]:
            with self.assertRaisesRegex(ValueError, "forbidden"):
                v.encode(None, None, None, False, t, p)


if __name__ == "__main__":
    unittest.main()
