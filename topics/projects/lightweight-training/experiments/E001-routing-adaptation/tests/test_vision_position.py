"""Z5 CPU-only replay. A local processor and the installed tower forward, without GPU weights."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel as Vision,
    Qwen2_5_VisionRotaryEmbedding, apply_rotary_pos_emb_vision,
)

from lt.host import AutoProcessor, Host, MODEL, tensor_hash
from lt.locks import ROOT, digest
from lt.resolution import LOW
from lt import vision_position as vp


class Observe(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        self.fail = False

    def forward(self, hidden, *, position_embeddings, cu_seqlens):
        if self.fail:
            raise RuntimeError("deliberate failure")
        self.observed = position_embeddings, cu_seqlens
        # Record the position actually passed to this block. Preserve input
        # coordinates and encode each block's received phase in a separate channel.
        out = hidden.clone()
        out[:, self.i] = position_embeddings[1][:, 0]+2*position_embeddings[1][:, 20]
        return out


class Tower(nn.Module):
    get_window_index = Vision.get_window_index
    rot_pos_emb = Vision.rot_pos_emb
    forward = Vision.forward
    fullatt_block_indexes = vp.GLOBAL
    patch_size, window_size, spatial_merge_size, spatial_merge_unit = 14, 112, 2, 4
    gradient_checkpointing = False

    def __init__(self):
        super().__init__()
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(40)
        self.blocks = nn.ModuleList([Observe(i) for i in range(32)])

    def patch_embed(self, x):
        return torch.cat([x, x[:, :104]], 1)

    def merger(self, x):
        return x.reshape(-1, 5120)[:, :3584].contiguous()


class LocalHost:
    visual = Host.visual
    device = "cpu"
    side, n, taps = 448, 256, (16,)
    grid = torch.tensor([[1, 32, 32]])

    def __init__(self, proc, pixels, folder=None):
        self.proc, self.pixels, self.cache_dir = proc, pixels, folder
        self.vi = Tower().eval()
        self.inverse = self.vi.get_window_index(self.grid)[0].argsort()
        self.hits = self.writes = 0

    def rgb(self, uri):
        if uri.startswith("r#"):
            return self.pixels.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return self.pixels


def row():
    return dict(image="q#"+"a"*64, view_id="query", image_sha256="a"*64, role="design",
                supports=["r#"+"b"*64], support_view_ids=["ref"], support_sha256s=["b"*64],
                support_role="bank")


def hooks(tower):
    return [(tuple(b._forward_hooks), tuple(b._forward_pre_hooks)) for b in tower.modules()]


class PositionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
        rgb = np.random.default_rng(58).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
        cls.rgb = LOW.rgb(Image.fromarray(rgb))

    def test_coordinate_axes_before_merge(self):
        # Raster -> 112px windows -> 2x2 merged groups -> child patches.
        raw = torch.arange(1024).reshape(32, 32)
        def packed(x):
            return x.view(4, 4, 2, 4, 4, 2).permute(0, 3, 1, 4, 2, 5).flatten()
        for axis, dim in (("h", 1), ("v", 0)):
            p = torch.tensor(vp.permutation(axis))
            self.assertTrue(torch.equal(packed(raw)[p], packed(raw.flip(dim))))
            self.assertTrue(torch.equal(p[p], torch.arange(1024)))
            self.assertEqual(int((p == torch.arange(1024)).sum()), 0)
        self.assertEqual(set(vp.GLOBAL) | set(vp.WINDOW), set(range(32)))
        self.assertTrue(set(vp.GLOBAL).isdisjoint(vp.WINDOW))

    def test_actual_forward_all_depths(self):
        host = LocalHost(self.proc, self.rgb)
        clean = hooks(host.vi)
        original = host.visual(self.rgb)
        native = host.vi.blocks[0].observed[0]
        raw = self.proc.image_processor(images=[self.rgb], return_tensors="pt").pixel_values.bfloat16()
        expected = raw.view(256, 4, 1176)
        observed = set()
        for plan, (axis, blocks) in vp.PLANS.items():
            if plan == "identity":
                continue
            got, trace = vp._Patch(host, plan).run(host, self.rgb)
            self.assertEqual(trace["pixels_sha256"], tensor_hash(raw))
            self.assertEqual(trace["seen"], list(range(32)))
            self.assertEqual(tuple(trace["changed"]), blocks)
            self.assertEqual(hooks(host.vi), clean)
            self.assertTrue(torch.equal(got["h16"][:, :, 32:1176], expected[:, :, 32:]))
            self.assertTrue(torch.equal(got["z"][:, 32:1176], expected[:, 0, 32:]))
            for i, layer in enumerate(host.vi.blocks):
                applied, seq = layer.observed
                self.assertEqual(seq.tolist(), [0, 1024] if i in vp.GLOBAL else list(range(0, 1025, 64)))
                for v, t in zip(applied, native):
                    if i in blocks:
                        target = t[list(vp.permutation(axis))]
                        self.assertTrue(torch.equal(v, target))
                        for j in (0, 1):
                            changed = j == (1 if axis == "h" else 0)
                            self.assertEqual(not torch.equal(v.view(-1, 2, 2, 20)[:, :, j],
                                                             t.view(-1, 2, 2, 20)[:, :, j]), changed)
                    else:
                        self.assertTrue(torch.equal(v, t))
            if plan == "zero":
                self.assertEqual(vp._hashes(got), vp._hashes(original))
            observed.add(tensor_hash(got["z"]))
        self.assertEqual(len(observed), 7)
        self.assertEqual(vp._hashes(host.visual(self.rgb)), vp._hashes(original))

    def test_real_qk_rotation(self):
        host = LocalHost(self.proc, self.rgb)
        host.vi.rotary_pos_emb.bfloat16()
        _, trace = vp._Patch(host, "global_h").run(host, self.rgb)
        q = torch.randn((1024, 1, 80), generator=torch.Generator().manual_seed(42)).bfloat16()
        out = [apply_rotary_pos_emb_vision(q, q, *host.vi.blocks[i].observed[0])[0] for i in (6, 7)]
        self.assertEqual(trace["rope_dtype"], "torch.bfloat16")
        self.assertTrue(torch.equal(out[0][:, :, :20], out[1][:, :, :20]))
        self.assertTrue(torch.equal(out[0][:, :, 40:60], out[1][:, :, 40:60]))
        self.assertFalse(torch.equal(out[0][:, :, 20:40], out[1][:, :, 20:40]))

    def test_cleanup_registration_and_forward_failure(self):
        host = LocalHost(self.proc, self.rgb)
        clean = hooks(host.vi)
        base = vp._hashes(host.visual(self.rgb))
        with patch.object(host.vi.blocks[19], "register_forward_pre_hook", side_effect=RuntimeError("hook")):
            with self.assertRaisesRegex(RuntimeError, "hook"):
                vp._Patch(host, "all_v").run(host, self.rgb)
        self.assertEqual(hooks(host.vi), clean)
        host.vi.blocks[17].fail = True
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            vp._Patch(host, "window_v").run(host, self.rgb)
        self.assertEqual(hooks(host.vi), clean)
        host.vi.blocks[17].fail = False
        self.assertEqual(vp._hashes(host.visual(self.rgb)), base)
        self.assertIs(Tower.forward, Vision.forward)

    def test_smoke_jobs(self):
        path = Path(os.environ["LT_EXP"])/"configs/z5-smoke.json"
        cfg = json.loads(path.read_bytes())
        self.assertEqual({j["vision_position"] for j in cfg["jobs"]}, set(vp.PLANS)-{"identity"})
        for job in cfg["jobs"]:
            vp.validate(dict(side=448, slots=[0], taps=[16], ref_k=[16], start=0, stride=1,
                             **cfg["common"], **job))

    def test_cache_lifecycle(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as path:
            folder, r = Path(path), row()
            host = LocalHost(self.proc, self.rgb, folder)
            keys = {vp._ident(vp.cache_key("query", "a"*64, p)) for p in vp.PLANS}
            self.assertEqual(len(keys), len(vp.PLANS))
            self.assertIn(LOW.ident("query", "a"*64, (16,)), keys)
            native = vp.VisionPositionHost(host, "identity")
            with self.assertRaises(FileNotFoundError):
                native.images(r)
            for uri, vid, sha in native._sources(r):
                key = vp.cache_key(vid, sha, "identity")
                ident = vp._ident(key)
                data = host.visual(host.rgb(uri))
                torch.save(dict(key=key, id=ident, data=data), folder/(ident+".pt"))
            old = {f: digest(f) for f in folder.glob("*.pt")}
            before = native.images(r, must_hit=True)
            check = vp.VisionPositionHost(host, "zero", prepare=True)
            self.assertTrue(torch.equal(before.q["z"], check.images(r).q["z"]))
            self.assertEqual(check.position_trace[0]["status"], "zero_exact")
            self.assertEqual((check.position_calls, host.writes), (1, 0))
            self.assertFalse((folder/vp.VERSION).exists())
            fresh = vp.VisionPositionHost(host, "global_v", prepare=True)
            reader = vp.VisionPositionHost(host, "global_v")
            with self.assertRaises(FileNotFoundError):
                reader.images(r)
            transformed = fresh.images(r)
            trace = fresh.trace(r)
            self.assertEqual(reader.trace(r), trace)
            self.assertEqual(trace["native"]["key"], trace["query"]["native_key"])
            self.assertNotEqual(trace["native"]["key"], trace["query"]["key"])
            self.assertEqual((fresh.position_calls, host.writes), (1, 1))
            with patch.object(host, "visual", side_effect=AssertionError("unexpected encoder")):
                hit = fresh.images(r)
                again = reader.images(r, [0], must_hit=True)
                self.assertEqual(fresh.position_trace[-1]["status"], "hit")
                self.assertEqual(reader.position_calls, 0)
                self.assertEqual((fresh.position_calls, host.writes), (1, 1))
                self.assertEqual(vp._hashes(hit.q), vp._hashes(again.q))
                self.assertEqual(vp._hashes(transformed.q), vp._hashes(again.q))
                self.assertNotEqual(vp._hashes(again.q), vp._hashes(before.q))
                self.assertEqual(vp._hashes(again.native.q), vp._hashes(before.q))
                self.assertIs(again.refs[0], again.native.refs[0])
                self.assertEqual(vp._hashes(again.refs[0]), vp._hashes(before.refs[0]))
            self.assertTrue(all(digest(f) == value for f, value in old.items()))
            target = folder/vp.VERSION/(trace["query"]["key"]+".pt")
            item = torch.load(target, map_location="cpu", weights_only=True)
            self.assertFalse(vp._publish(target, item))
            item["data"]["z"][0, 0] += 1.
            with self.assertRaisesRegex(ValueError, "receipt"):
                vp._publish(target, item)
            self.assertFalse(list(folder.rglob("*.tmp")))
            item["data"]["z"][0, 0] += 1.
            torch.save(item, target)
            with self.assertRaisesRegex(ValueError, "receipt"):
                reader.images(r)

    def test_reject(self):
        host = LocalHost(self.proc, self.rgb)
        cfg = dict(vision_position="global_v", action="eval", deterministic=True, side=448, taps=[16],
                   slots=[0], ref_k=[16], k=64, routes=["wide", "fixed_select"], feature="map",
                   panels=["dev1", "dev2"], require_cache=True, fields=["vis", "type", "loc", "binding"])
        vp.validate(cfg)
        for key, value in (("action", "train"), ("vision_position", "zero"), ("taps", [8, 16, 24]),
                           ("panels", ["dev1"]), ("slots", [1]), ("require_cache", False),
                           ("pixel_mirror", "identity"), ("scan_order", "wide")):
            with self.assertRaises(ValueError):
                vp.validate({**cfg, key: value})
        small = dict(cfg, action="prepare", stop=8, panels=["dev1"], require_cache=False,
                     vision_position="zero", feature=None)
        vp.validate(small)
        with self.assertRaises(ValueError):
            vp.validate(dict(small, stop=16))
        with self.assertRaises(ValueError):
            vp.VisionPositionHost(host, "identity", prepare=True)
        with self.assertRaises(ValueError):
            vp.VisionPositionHost(host, "zero")
        reader = vp.VisionPositionHost(host, "window_h")
        with self.assertRaises(ValueError):
            reader.images(row(), must_hit=False)
        with self.assertRaises(ValueError):
            reader.trace(dict(row(), role="calibration"))


@unittest.skipUnless(os.environ.get("LT_Z5_REPLAY") == "1", "optional native dev1/2 CPU replay")
class NativeReplay(unittest.TestCase):
    def test_native_read_only(self):
        import gzip
        from lt.control_score import load_panels, read
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertLessEqual(len(os.sched_getaffinity(0)), 4)
        run = "20261228T015049Z-gpu41-4203accbf9284b9486a79d5549665570"
        record = read(Path(os.environ["LT_EXP"])/"results/runs"/(run+".json"))
        self.assertEqual((record["label"], record["status"]), ("X5-000", "passed"))
        path = ROOT/"runs"/run/"layouts.jsonl.gz"
        self.assertEqual(digest(path), "64d1fe173a0efe96ef66ff5c1c5c5dcb21e5312a2a69be651a0ec0da09fe484b")
        panels = load_panels(ROOT/"manifests", ("dev1", "dev2"), 1, [])
        rows = [r for part in panels.values() for r in part]
        stub = SimpleNamespace(side=448, n=256, taps=[16], device="cpu", hits=0, writes=0,
                               cache_dir=ROOT/"cache/vision-448")
        host = vp.VisionPositionHost(stub, "identity")
        tags = set()
        with gzip.open(path) as stream:
            for r, raw in zip(rows, stream, strict=True):
                old = json.loads(raw)
                self.assertEqual(old["view_id"], r["view_id"])
                ref, query = old["slots"]
                pair = host.images(r, [0], must_hit=True)
                self.assertIs(pair.q, pair.native.q)
                z = pair.q["z"][query["idx"]]
                pooled = pair.refs[0]["z"][torch.tensor(ref["sources"])].float().mean(1).bfloat16()
                self.assertEqual(tensor_hash(z), query["feature_sha256"])
                self.assertEqual(tensor_hash(pooled), ref["feature_sha256"])
                tags.add(r["support_view_ids"][0])
        self.assertEqual((stub.hits, stub.writes, host.position_calls), (768, 0, 0))
        self.assertEqual((len(rows), len(tags)), (384, 118))
        h = sha256(json.dumps(host.position_trace, sort_keys=True).encode()).hexdigest()
        print(json.dumps(dict(queries=len(rows), supports=len(tags), native_trace=h)), flush=True)


if __name__ == "__main__":
    unittest.main()
