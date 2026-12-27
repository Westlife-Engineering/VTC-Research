"""D27 CPU synthetic checks. Tiny replacement dimensions, no registered inputs."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch

import prototype_memory as pm
from control import digest, put, sha
from refs import plan


def setup_plan(n):
    ids = [f"synthetic/图-{i}" for i in range(n)]
    pairs = np.zeros((n, n, 576), np.float32)
    order = plan(pairs, ids, "random", seed=42).tolist()
    return ids, dict(n=n, ordered_id_hash=digest(ids), methods={"random": {"order": order}})


class PrototypeTest(unittest.TestCase):
    def test_config_and_random_identity(self):
        cfg = pm.config()
        self.assertEqual(cfg["samples"], ["support"])
        self.assertEqual(cfg["parents"], ["R00a1", "D01"])
        self.assertEqual(cfg["reserve_bytes"], 3_000_000_000)
        for n in (12, 32):
            ids, spec = setup_plan(n)
            indices = pm.chosen(ids, spec)
            order = spec["methods"]["random"]["order"]
            self.assertEqual(indices, sorted(order[:8]))
            rows = pm.positions(n, indices)
            self.assertEqual(rows.tolist(), [i * 576 + j for i in indices for j in range(576)])
            with self.assertRaises(AssertionError):
                pm.chosen(ids[::-1], spec)
            order.reverse()
            with self.assertRaises(AssertionError):
                pm.chosen(ids, spec)

    @patch.multiple(pm, CELLS=1, WIDTH=2)
    def test_collisions_ties_rounding_and_no_renormalization(self):
        # The tiny component between +1 and -1 would be lost by FP32 summation.
        raw = torch.tensor([[1, 0]] * 8 + [[0, 1], [1, 2**-25], [0, -1], [0, 0]],
                           dtype=torch.bfloat16)
        ids = list(range(8))
        means, owners = pm.fit(raw, ids)
        self.assertEqual(owners.tolist(), ids + [0] * 4)
        self.assertEqual(owners.dtype, torch.int16)
        self.assertEqual(means.dtype, torch.float32)
        self.assertTrue(torch.equal(means[0], torch.tensor([2 / 5, 2**-25 / 5])))
        self.assertTrue(torch.equal(means[1:], raw[1:8].float()))
        pm.rebuild(raw, ids, means, owners)
        owners[-1] = 1
        with self.assertRaises(AssertionError):
            pm.rebuild(raw, ids, means, owners)

    @patch.multiple(pm, CELLS=3, WIDTH=7)
    def test_direct_full_matrix_and_means(self):
        for n in (12, 32):
            ids, spec = setup_plan(n)
            indices = pm.chosen(ids, spec)
            x = torch.randn(n * 3, 7, generator=torch.Generator().manual_seed(n)).bfloat16()
            raw = x.clone()
            means, owners = pm.fit(x, indices)
            z = torch.nn.functional.normalize(x.float(), dim=1, eps=1.e-8)
            pos = [3 * i + j for i in indices for j in range(3)]
            expect = (z @ z[pos].T).argmax(1)
            expect[pos] = torch.arange(len(pos))
            centers = torch.stack([z[expect == j].double().mean(0) for j in range(len(pos))])
            self.assertTrue(torch.equal(expect, owners.long()))
            self.assertTrue(torch.equal(centers.float(), means))
            self.assertTrue(torch.equal(raw, x))
            pm.rebuild(x, indices, means, owners)
            means[0, 0] += 1
            with self.assertRaises(AssertionError):
                pm.rebuild(x, indices, means, owners)

    @patch.multiple(pm, CELLS=2, WIDTH=5)
    def test_product_round_trip_and_binding(self):
        ids, spec = setup_plan(12)
        key = "Synthetic/toothbrush"
        group = [dict(id=i, sha256=digest(i), role="support", official="train") for i in ids]
        raw = torch.randn(24, 5, generator=torch.Generator().manual_seed(5)).bfloat16()
        refs = [dict(id=i, image=digest(i), visual_hash=pm.sha_tensor(block))
                for i, block in zip(ids, raw.split(2), strict=True)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(pm, "R", Path(tmp)):
            folder = Path(tmp) / "bank" / key
            folder.mkdir(parents=True)
            save_file({"merger": raw}, str(folder / "bank.safetensors"))
            stamp = folder / "verified.json"
            rec = dict(product=key, refs=refs, files={}, fields={"merger": {"sha": pm.sha_tensor(raw)}})
            put(stamp, rec)
            index = dict(stamp=sha(stamp), files={}, images=12)
            out = Path(tmp) / "out"
            desc = pm._product(out, key, group, index, spec)
            summary = dict(name="D27", seed=42, cap=8, products={key: desc})
            path = out / "summary.json"
            put(path, summary)
            x, selected = pm.load(key, path)
            self.assertEqual(selected, pm.chosen(ids, spec))
            self.assertTrue(x.is_contiguous() and torch.equal(x, pm.fit(raw, selected)[0]))
            self.assertEqual((desc["means_bytes"], desc["members_bytes"]), (16 * 5 * 4, 24 * 2))
            wrong = "Synthetic/other"
            summary["products"][wrong] = desc
            put(path, summary)
            with self.assertRaises(AssertionError):
                pm.load(wrong, path)
            for field in ("sha256", "members_sha", "means_sha"):
                summary["products"][key] = dict(desc, **{field: "bad"})
                put(path, summary)
                with self.assertRaises(AssertionError):
                    pm.load(key, path)
            summary["products"][key] = dict(desc, binding=dict(desc["binding"], stamp="bad"))
            put(path, summary)
            with self.assertRaises(AssertionError):
                pm.load(key, path)
            refs[0]["visual_hash"] = "bad"
            put(stamp, rec)
            with self.assertRaises(AssertionError):
                pm._product(Path(tmp) / "bad", key, group, dict(index, stamp=sha(stamp)), spec)

    @patch.multiple(pm, CELLS=1, WIDTH=2)
    def test_reject(self):
        ids = list(range(8))
        raw = torch.ones(12, 2, dtype=torch.bfloat16)
        for bad in (ids[::-1], ids[:-1], ids[:-1] + [6], ids[:-1] + [12]):
            with self.assertRaises(AssertionError):
                pm.fit(raw, bad)
        for bad in (raw.float(), raw[:11], raw[:, :1]):
            with self.assertRaises(AssertionError):
                pm.fit(bad, ids)
        raw[-1, 1] = float("nan")
        with self.assertRaises(AssertionError):
            pm.fit(raw, ids)


if __name__ == "__main__":
    unittest.main()
