"""O7 CPU-only synthetic controls. No checkpoints, archived rows or scores."""
import csv
import json
from contextlib import contextmanager
from types import SimpleNamespace
from io import BytesIO, StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from e002 import inc_affinity as a


CELLS = torch.tensor([0, 5, 6, 23, 24, 99, 144, 174, 202, 300, 499, 575])


def rand(*shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(1950+sum(shape)))


def small_weights():
    # Three input channels suffice to test the actual output layout.
    values = {"input_layernorm.weight": torch.tensor([.7, -.2, 1.4])}
    for name, width in (("q", 3584), ("k", 512)):
        values[f"self_attn.{name}_proj.bias"] = rand(width)
        values[f"self_attn.{name}_proj.weight"] = rand(width, 3)
    return values


def independent_rope(x, ids, offset):
    """Complex multiplication in FP64, using explicitly assigned time, height and width."""
    ids = ids.tolist()
    positions = torch.tensor([[offset, offset+i//24, offset+i%24] for i in ids], dtype=torch.float64)
    axis = [0]*16 + [1]*24 + [2]*24
    theta = positions[:, axis] / (1_000_000 ** (torch.arange(64).double()/64))
    z = torch.complex(x[..., :64].double(), x[..., 64:].double())
    y = z * torch.polar(torch.ones_like(theta), theta)
    return torch.cat((y.real, y.imag), -1)


class Projection(unittest.TestCase):
    def test_offsets_and_coordinates(self):
        phases = a.query_phases(CELLS)
        self.assertEqual(phases.shape, (13, 12))
        for j in range(12):
            self.assertEqual(phases[j].tolist(), [CELLS[(i-j)%12].item() for i in range(12)])
        self.assertTrue(torch.all(phases[12] == 300))
        self.assertEqual(a.targets(CELLS).tolist(), [0,0,1,3,0,0,4,5,5,10,15,15])
        self.assertEqual(a.targets(torch.tensor(a.design.POOL)).tolist(), list(range(16)))

    def test_qk_norm_bias_head_layout(self):
        params = small_weights()
        for kind, nheads, n in (("q", 28, 12), ("k", 4, 16)):
            x = rand(2, n, 3).bfloat16()
            x[:, 0, :] = 0
            x[:, 1, :] *= .0001
            y = a.project(x, params, kind)
            self.assertEqual(y.shape, (2, nheads, n, 128))
            w = params[f"self_attn.{kind}_proj.weight"]
            b = params[f"self_attn.{kind}_proj.bias"]
            torch.testing.assert_close(y[0, :, 0].flatten(), b, rtol=0, atol=0)
            for i in range(2):
                norm = ((x[i].float()**2).sum(1)/3+1e-6).sqrt()
                expected = (x[i].float()*params["input_layernorm.weight"]/norm[:, None]) @ w.T + b
                torch.testing.assert_close(y[i].transpose(0, 1).flatten(1), expected)
            with self.assertRaises(ValueError):
                a.project(x.float(), params, kind)

    def test_causal_visibility_and_mrope(self):
        # A packed sequence with 15 text, 16 refs, 2 text and 12 queries.
        # Compute a full causal distribution, then condition on the refs.
        q, raw = rand(28, 12, 128), rand(2, 4, 16, 128)
        pool = torch.tensor(a.design.POOL)
        keys = a.rotate(raw, pool, 15)
        phases = a.query_phases(CELLS)
        mask = torch.arange(45)[None, :] > torch.arange(33, 45)[:, None]
        self.assertFalse(mask[:, 15:31].any())
        self.assertTrue(mask[0, 34:].all())
        for gap in (26, 102):
            got = a.conditional(q, keys, phases, gap)
            self.assertEqual(got.shape, (13, 2, 28, 12, 16))
            for j in (0, 1, 11, 12):
                qr = independent_rope(q, phases[j], 15+gap)
                for mode in range(2):
                    kr = independent_rope(raw[mode], pool, 15)
                    all_keys = rand(28, 45, 128).double()
                    all_keys[:, 15:31] = kr[torch.arange(28)//7]
                    logits = torch.einsum("hqd,hkd->hqk", qr, all_keys) / 128**.5
                    p = logits.masked_fill(mask, -torch.inf).softmax(-1)[:, :, 15:31]
                    p = p/p.sum(-1, keepdim=True)
                    torch.testing.assert_close(got[j, mode].double(), p, atol=4e-6, rtol=3e-5)
        with self.assertRaises(ValueError):
            a.conditional(q, keys.transpose(1, 2), phases, 26)
        with self.assertRaises(ValueError):
            a.conditional(q, keys, phases, 25)

    def test_inventory_rejects_tampered_bias(self):
        # Emulate a small shard and the frozen inventory entirely in memory.
        shapes = {"input_layernorm.weight": (4,), "self_attn.q_proj.weight": (4, 4),
                  "self_attn.k_proj.weight": (2, 4), "self_attn.q_proj.bias": (4,),
                  "self_attn.k_proj.bias": (2,)}
        values = {"model.layers.0."+k:rand(*shape).bfloat16() for k, shape in shapes.items()}
        hashes = {k:a.sha(x.view(torch.uint8).numpy().tobytes()) for k, x in values.items()}
        audit = dict(revisions={}, qwen=dict(index=str(a.QWEN_DIR/"model.safetensors.index.json"),
                     sha256="index"), sha={"parameters.csv":"parameters"})
        files = {"index":dict(weight_map={k:"part" for k in hashes}), a.inc_lens.PARAMS:audit,
                 a.CONFIG["qwen"]:{}}
        seen = []

        def checked(path, h, proof):
            if h == "parameters":
                rows = ["key,qwen"] + [k+","+v for k, v in hashes.items()]
                return SimpleNamespace(open=lambda:StringIO(chr(10).join(rows)))
            return SimpleNamespace(read_bytes=lambda:json.dumps(files[h]).encode())

        @contextmanager
        def safe_open(path, framework, device):
            self.assertEqual((path, framework, device), (a.QWEN_DIR/"part", "pt", "cpu"))

            def tensor(key):
                seen.append(key)
                return values[key]

            yield SimpleNamespace(get_tensor=tensor)

        with (patch.object(a.inc_lens, "checked", checked), patch.object(a, "safe_open", safe_open),
              patch.object(a, "check_config"), patch.object(a, "load_pilot", return_value={"revisions":{}}),
              patch.multiple(a, HEADS=2, KV=1, DIM=2)):
            loaded, proof = a.weights("qwen", Path("synthetic"), {})
            self.assertCountEqual(seen, values.keys())
            self.assertTrue(all(t.dtype == torch.float32 for t in loaded.values()))
            self.assertEqual({k:v["sha256"] for k,v in proof.items()}, hashes)
            for kind in ("q","k"):
                key = "model.layers.0.self_attn."+kind+"_proj.bias"
                with patch.dict(values, {key:-values[key]}), self.assertRaisesRegex(ValueError, "content"):
                    a.weights("qwen", Path("synthetic"), {})

    def test_config_rejects_drift(self):
        for model in ("qwen", "ad"):
            rope = dict(type="mrope", mrope_section=[16,24,24])
            if model == "ad":
                rope.update(type="default", rope_type="default")
            cfg = dict(rope_scaling=rope, hidden_size=3584, num_attention_heads=28, num_key_value_heads=4,
                       rms_norm_eps=1e-6, rope_theta=1e6, use_sliding_window=False)
            if model == "ad":
                cfg["text_config"] = cfg.copy()
            a.check_config(model, cfg)
            for field, value in (("num_key_value_heads", 28), ("rope_theta", 1e4),
                                 ("rope_scaling", dict(rope, mrope_section=[24,24,16]))):
                with self.assertRaises(ValueError):
                    a.check_config(model, {**cfg, field:value})
            if model == "ad":
                cfg["text_config"]["layer_types"] = ["sliding_attention"]
                with self.assertRaises(ValueError):
                    a.check_config(model, cfg)


class Statistic(unittest.TestCase):
    def test_shared_preference_and_repeated_targets(self):
        target = torch.tensor([0]*9 + [7]*3)
        prob = torch.zeros(13, 12, 16)
        prob[:, :, 0] = 1
        m = a.summarize(prob, target)
        torch.testing.assert_close(m, torch.tensor([[0., .75, .75]]).repeat(3, 1))
        prob[:, 9:, 0], prob[:, 9:, 7] = 0, 1
        m = a.summarize(prob, target)
        torch.testing.assert_close(m, torch.tensor([[.375, 1., .625]]).repeat(3, 1))
        # Deduplicating the two target IDs would give a wrong baseline of .5.
        prob = prob.flip(-2)
        self.assertLess(a.summarize(prob, target)[0, 0], 0)

    def test_roll_uses_original_targets_and_exactly_11_nonzero_offsets(self):
        target = torch.arange(12)
        prob = torch.zeros(13, 12, 16)
        for i in range(12):
            prob[i, target, target.roll(i)] = 1
        prob[12, :, 10] = 1
        expected = torch.tensor([[11/12, 1, 1/12], [-1/12, 0, 1/12], [0, 1/12, 1/12]])
        torch.testing.assert_close(a.summarize(prob, target), expected)
        prob[4] = prob[0]
        self.assertAlmostEqual(a.summarize(prob, target)[1, 1].item(), 1/11)
        prob[0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            a.summarize(prob, target)


def fixture():
    pairs, donors, entries = {}, {}, {}
    for pid, other in (("u", "v"), ("v", "u")):
        p = dict(product="g", camera=pid, batch="b", support={"R1": pid+"1", "R2": pid+"2"})
        pairs[pid] = p
        donors[pid] = dict(a=pid+"1", b=other+"1", c=pid+"2", d=other+"2")
        for role in a.design.ROLES:
            v = pid+role
            p[role] = dict(view_id=v)
            for m in a.design.MODELS:
                for s, rid in p["support"].items():
                    entries[m,s,v] = dict(ref=rid, ref_pixels=rid, ref_z_sha=m+rid, row_hashes=[m+rid],
                                          query_cells=CELLS.tolist() if s == "R1" else list(range(12)))
    return pairs, donors, entries


class Identity(unittest.TestCase):
    def test_banks_and_support_specific_cells(self):
        pairs, donors, entries = fixture()
        jobs, refs = a.bindings(pairs, donors, entries)
        self.assertEqual(len(jobs), 8)
        self.assertEqual(len(refs), 8)
        e = entries["ad", "R1", "unormal"]
        for k in ("ref", "query_cells", "ref_pixels", "ref_z_sha", "row_hashes"):
            with self.subTest(field=k), patch.dict(e, {k:"wrong"}), self.assertRaises(ValueError):
                a.bindings(pairs, donors, entries)
        donors["u"]["b"] = "u1"
        with self.assertRaises(ValueError):
            a.bindings(pairs, donors, entries)

    def test_shift_changes_only_bank_and_heads_equal_case(self):
        pairs, donors, entries = fixture()
        jobs, _ = a.bindings(pairs, donors, entries)
        bank = {r:rand(16, 3).roll(i, 0).bfloat16() for i, r in enumerate(("u1","u2","v1","v2"))}
        query = rand(12, 3).bfloat16()

        def packet(root, stream, e):
            return bank[e["ref"]], dict(a=query, r=query*0)

        f, g = StringIO(), StringIO()
        with patch.object(Path, "open", return_value=BytesIO()), patch.object(a.design, "read_rows", packet):
            a.process("ad", Path("synthetic"), entries, jobs, small_weights(), csv.writer(f), csv.writer(g))
        cases = list(csv.DictReader(f.getvalue().splitlines(), a.FIELDS))
        heads = list(csv.DictReader(g.getvalue().splitlines(), (*a.FIELDS, "head")))
        self.assertEqual((len(cases), len(heads)), (96, 96*28))
        by_ref = {}
        for i, row in enumerate(cases):
            hh = heads[i*28:(i+1)*28]
            self.assertEqual([int(z["head"]) for z in hh], list(range(28)))
            for k in ("H", "matched", "baseline"):
                self.assertAlmostEqual(float(row[k]), sum(float(z[k]) for z in hh)/28, places=6)
            pid, s = row["pair_id"], row["support"]
            mode = a.MODES.index(row["camera_mode"])
            self.assertEqual(row["ref_id"], donors[pid][a.DONORS[s][mode]])
            key = row["ref_id"], row["gap"], row["phase"]
            self.assertEqual(by_ref.setdefault(key, row["H"]), row["H"])
        self.assertEqual(len(by_ref), 24)
        self.assertNotEqual(by_ref["u1","26","live"], by_ref["v1","26","live"])


if __name__ == "__main__":
    unittest.main()
