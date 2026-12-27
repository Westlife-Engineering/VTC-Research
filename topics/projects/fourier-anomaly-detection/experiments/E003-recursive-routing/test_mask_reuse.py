"""R126 synthetic CPU checks with the pinned HF source and random tiny weights only."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import mask_reuse as mr


def tiny():
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
    hf, _ = mr._source()
    cfg = Qwen2_5_VLVisionConfig(depth=32, hidden_size=8, num_heads=1, intermediate_size=16,
                                 out_hidden_size=8, fullatt_block_indexes=[7,15,23,31])
    cfg._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(126)
        vi = hf.Qwen2_5_VisionTransformerPretrainedModel(cfg).eval()
    return SimpleNamespace(vi=vi, device=torch.device("cpu"))


def footprint(vi):
    return [(id(x), "forward" in vars(x), x.forward.__func__,
             tuple(x._forward_pre_hooks), tuple(x._forward_hooks)) for x in vi.modules()]


class Geometry(unittest.TestCase):
    def test_three_actual_geometries(self):
        for edge, n, windows, last in ((532,1444,25,36),(616,1936,36,16),(672,2304,36,64)):
            bounds = mr.geometry(edge)
            self.assertEqual(bounds["global"], [0, n])
            cu = bounds["local"]
            self.assertEqual((cu[0], cu[-1], len(cu), cu[-1]-cu[-2]), (0,n,windows+1,last))
            for kind, breaks in bounds.items():
                actual = mr._build(breaks, torch.device("cpu"))
                self.assertEqual(actual.dtype, torch.bool)
                self.assertEqual(actual.shape, (1, n, n))
                self.assertEqual(actual.nbytes, n*n)
                self.assertTrue(torch.equal(actual, mr._oracle(edge, kind)))
                self.assertEqual(int(actual.sum()), sum((b-a)**2 for a,b in zip(breaks, breaks[1:])))
        for size in (0, 336, 615, 672., True):
            with self.assertRaises(ValueError):
                mr.geometry(size)


class Tower(unittest.TestCase):
    def setUp(self):
        # Exercise 32 original HF blocks on a 6 x 6 merger canvas with partial windows.
        self.enterContextCompat(patch.multiple(mr, WIDTH=8, HEADS=1, DTYPE=torch.float32, EDGES=(168,)))
        self.host = tiny()
        self.vi = self.host.vi
        self.grid = torch.tensor([[1,12,12]])
        self.pixel = torch.randn(144,1176,generator=torch.Generator().manual_seed(126))
        self.original = footprint(self.vi)

    def enterContextCompat(self, cm):
        cm.start()
        self.addCleanup(cm.stop)

    def restored(self):
        self.assertEqual(footprint(self.vi), self.original)
        self.assertFalse(hasattr(self.vi, mr._SCOPE))

    @torch.inference_mode()
    def test_native_bounds_reuse_and_hooks(self):
        report = mr.preflight(self.host)
        self.assertEqual(report["source_sha"], mr.SOURCE_SHA)
        captured = []
        def capture(_module, _args, result):
            captured.append(result.clone())
        handles = [self.vi.blocks[i].register_forward_hook(capture) for i in (7, 15, 23)]
        try:
            bare = self.vi(self.pixel, self.grid)
            expected = captured.copy()
            self.assertEqual(len(expected), 3)
            reference = None
            for mode in mr.MODES:
                captured.clear()
                with mr.mask_mode(self.host, mode, audit=True) as info:
                    result = self.vi(self.pixel, self.grid)
                self.assertTrue(torch.equal(bare.view(torch.uint8), result.view(torch.uint8)))
                self.assertEqual(len(captured), 3)
                for a, b in zip(expected, captured, strict=True):
                    self.assertTrue(torch.equal(a.view(torch.uint8), b.view(torch.uint8)))
                self.assertEqual((info["mode"], info["edge"], info["layers"]), (mode,168,32))
                self.assertEqual(info["verified_calls"], 32)
                self.assertEqual(info["global_blocks"], [7,15,23,31])
                self.assertEqual(info["local_cu"], [0,64,96,128,144])
                self.assertEqual(info["global_cu"], [0,144])
                self.assertEqual(info["visible"], {"local":64**2+2*32**2+16**2, "global":144**2})
                if reference is None:
                    reference = info["mask_sha"]
                self.assertEqual(info["mask_sha"], reference)
                self.assertNotEqual(reference["local"], reference["global"])
                count = 2 if mode == "reuse" else 32
                self.assertEqual(info["mask_builds"], count)
                self.assertEqual(info["mask_bytes_built"], count*144*144)
                self.assertEqual(info["mask_bytes_retained"], 2*144*144 if count==2 else 0)
                self.assertEqual(json.loads(json.dumps(info)), info)
        finally:
            for h in handles:
                h.remove()
        self.restored()

    @torch.inference_mode()
    def test_fresh_masks_and_no_audit_work(self):
        masks = []
        build = mr._build
        def keep(cu, device):
            masks.append(build(cu, device))
            return masks[-1]
        with patch.object(mr, "_oracle", side_effect=AssertionError), patch.object(mr, "_build", keep):
            for mode in ("bounds", "reuse", "reuse"):
                with mr.mask_mode(self.host, mode) as info:
                    result = self.vi(hidden_states=self.pixel, grid_thw=self.grid)
                self.assertTrue(torch.equal(result, self.vi(self.pixel, self.grid)))
                self.assertNotIn("mask_sha", info)
                self.assertNotIn("verified_calls", info)
                self.restored()
        self.assertEqual(len({id(x) for x in masks}), 4)
        self.assertEqual(len(masks), 4)

    @torch.inference_mode()
    def test_broken_masks_or_layer_identity_fail_closed(self):
        make = mr._build
        def corrupt(cu, device):
            mask = make(cu, device)
            mask[0,0,0] = False
            return mask
        with patch.object(mr, "_build", corrupt), self.assertRaises(AssertionError):
            with mr.mask_mode(self.host, "reuse", audit=True):
                self.vi(self.pixel, self.grid)
        self.restored()

        def clone(_block, args, kwargs):
            return args, dict(kwargs, cu_seqlens=kwargs["cu_seqlens"].clone())
        h = self.vi.blocks[1].register_forward_pre_hook(clone, with_kwargs=True)
        try:
            for mode in mr.MODES:
                with self.assertRaises(AssertionError):
                    with mr.mask_mode(self.host, mode):
                        self.vi(self.pixel, self.grid)
        finally:
            h.remove()
        self.restored()

    @torch.inference_mode()
    def test_scope_exit_and_invalid_usage(self):
        with self.assertRaises(ValueError):
            with mr.mask_mode(self.host, "other"):
                pass
        with self.assertRaises(AssertionError):
            with mr.mask_mode(self.host, "reuse"):
                pass
        with self.assertRaises(RuntimeError):
            with mr.mask_mode(self.host, "bounds"), mr.mask_mode(self.host, "reuse"):
                pass
        self.restored()
        with self.assertRaises(AssertionError):
            with mr.mask_mode(self.host, "reuse"):
                self.vi(self.pixel, self.grid)
                self.vi(self.pixel, self.grid)
        self.restored()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with mr.mask_mode(self.host, "bounds", audit=True):
                raise RuntimeError("abort")
        self.restored()
        self.vi.train()
        with self.assertRaises(AssertionError):
            mr.preflight(self.host)


if __name__ == "__main__":
    unittest.main()
