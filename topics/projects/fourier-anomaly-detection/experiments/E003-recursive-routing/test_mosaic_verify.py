"""R97 contract tests on synthetic inputs. No credentials, pixels or evaluation records."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from mosaic_worker import capture, choices, prepare_mixed
from mosaic_verify import (ARMS, DENSE, GLOBAL, LEVELS, MIXED, expected, physical,
                           check_audit, spec, validate)
import mosaic_tower as mt


class Physical(unittest.TestCase):
    def test_geometry(self):
        rng = np.random.default_rng(74)
        for count in (0,1,16,37,144):
            mask = np.zeros((12,12),bool)
            mask.ravel()[rng.choice(144,count,replace=False)] = True
            for corner in range(4):
                layout = mt.layout(mask,corner)
                ids = layout.fine.tolist()
                record = expected(ids,corner)
                self.assertEqual(layout.keep.tolist(), record.pop("keep"))
                self.assertEqual(mt._sha(layout.source), record["source_sha"])
                self.assertEqual(mt._sha(layout.keep[layout.window]), record["window_sha"])
                self.assertEqual(np.diff(layout.cu).tolist(), record["window_lengths"])
                n = 144+3*count
                info = dict(**record, fine_count=count, coarse_count=144-count, patch_rows=4*n,
                            merger_rows=n, corner=corner, block_rows=[4*n]*32, global_blocks=GLOBAL)
                physical(info,ids,layout.keep.tolist(),corner,"7"*64)
                info["block_rows"][10] += 1
                with self.assertRaises(AssertionError):
                    physical(info,ids,layout.keep.tolist(),corner,"7"*64)

    def test_control_pixels(self):
        rng = np.random.default_rng(2)
        pair = mt.views(Image.fromarray(rng.integers(0,256,(301,439,3),dtype=np.uint8)))
        with patch.object(mt,"prepare",return_value=(None,None,{})) as prep:
            details = {}
            for arm,(method,c,blur) in MIXED.items():
                fine = prepare_mixed(None,pair,arm,False)[-1]
                args, kw = prep.call_args
                self.assertIs(args[2],fine)
                self.assertEqual(kw,dict(corner=c,check=False))
                details[arm] = fine
                large,small = args[1]
                self.assertIs(small, pair[1])
                if blur:
                    self.assertNotEqual(large.tobytes(),pair[0].tobytes())
                    self.assertEqual(large.tobytes(),small.resize((672,672),Image.Resampling.BICUBIC).tobytes())
                else:
                    self.assertIs(large, pair[0])
                self.assertEqual(int(fine.sum()),16 if method != "none" else 0)
            z = details["m97_residual"]
            np.testing.assert_equal(z,details["m97_corner"])
            np.testing.assert_equal(z,details["m97_blur"])
            for name in ("m97_shift","m97_blur_shift"):
                np.testing.assert_equal(np.roll(z,6,axis=1),details[name])

    def test_bad_claims(self):
        witness = dict(physical=[768]*34+[192],hashes={})
        with self.assertRaises(AssertionError):
            check_audit(witness,dict(k=192,arm="m97_residual"))
        with self.assertRaises(AssertionError):
            check_audit(witness,dict(k=196,arm="m97_392"))

    def test_no_leaked_hooks(self):
        vi = SimpleNamespace(patch_embed=nn.Identity(),blocks=[nn.Identity() for _ in range(32)],
                             merger=nn.AvgPool1d(4))
        with capture(vi,True) as trace:
            x = vi.patch_embed(torch.zeros((768,4)))
            for b in vi.blocks:
                x = b(x)
            vi.merger(x)
        self.assertEqual(trace,[768]*35)
        self.assertFalse(vi.merger._forward_hooks)
        self.assertFalse(vi.patch_embed._forward_pre_hooks)
        with self.assertRaises(RuntimeError):
            with capture(vi,True):
                raise RuntimeError()
        self.assertFalse(any(b._forward_pre_hooks for b in vi.blocks))

    def test_config(self):
        from stage_mosaic import SUITE
        cfg = dict(level="smoke",stage="mosaic",round="R97",arms=ARMS,samples=LEVELS["smoke"],
                   audit=True,mixed=spec(),dense=DENSE,size=[672,336],k=0,max_workers=6,
                   code=SUITE+["frontend.py"],requires=["R00c","R01"],repeat_parent=None,
                   model="cc594898137f460bfe9f0759e9844b3ce807cfb5",dtype="BF16",backend="sdpa",tf32=False,
                   readout="all; FP32 log_softmax Yes 9454 - No 2753")
        validate(cfg)
        for k,v in (("size",[672]), ("samples",["A"]),("audit",False),("cache_run","R01"),
                    ("max_workers",7),("level","regression"),("k",192)):
            with self.assertRaises(AssertionError):
                validate(dict(cfg,**{k:v}))
        other = copy.deepcopy(cfg)
        other["mixed"]["m97_blur"]["blurred"] = False
        with self.assertRaises(AssertionError):
            validate(other)


if __name__ == "__main__":
    unittest.main()
