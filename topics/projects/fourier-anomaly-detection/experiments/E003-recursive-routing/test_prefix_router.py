"""U09 synthetic CPU regression. No registered support or query files are opened."""

from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

import prefix_router as u
from control import digest
from frontend import Fields, FULL_GRID, P61, TAP
from refs import plan


def product_fixture():
    # Ten references exercise a noncontiguous 8+2 partition using full-size
    # [2304,1280] raw patches and the original two-image FP32 GEMM width.
    n = 10
    ids = [f"synthetic/{i}" for i in range(n)]
    pairs = np.zeros((n, n, 576), dtype=np.float32)
    order = plan(pairs, ids, "random", seed=42).tolist()
    entry = dict(n=n, ordered_id_hash=digest(ids), methods=dict(random=dict(order=order)))
    rng = np.random.default_rng(9)
    normal = rng.uniform(.1, .3, size=(n, 4, 576)).astype(np.float32)
    generator = torch.Generator().manual_seed(19)
    merger = torch.randn((n * 576, 8), generator=generator).bfloat16()
    product = NS(n=n, ids=ids, name="synthetic", raw={"merger": merger},
                 stats={P61: u.bg.old.fit(normal)}, normal_sha="fit", source_sha="source")
    query = torch.zeros((2304, 1280), dtype=torch.bfloat16)
    query[torch.arange(2304), torch.arange(2304) % 4] = 1
    left, right = query.clone(), query.clone()
    # No single stage exactly matches all four subpatches, but their union does.
    left.reshape(576, 4, -1)[:, 2:, 4] = .25
    right.reshape(576, 4, -1)[:, :2, 4] = .25
    for layer in TAP:
        values = torch.cat([left if i in order[:8] else right for i in range(n)])
        values[::2304, 5] = torch.arange(n, dtype=torch.bfloat16)
        product.raw[f"layer{layer}"] = values
    prompt = NS(shape=FULL_GRID, query=merger[:576].clone(), inverse=None,
                blocks={layer: query for layer in TAP})
    return product, entry, prompt


class PrefixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.entry, cls.prompt = product_fixture()
        cls.hosts = {arm: u._Host(cls.bank, arm, entry=cls.entry) for arm in u.ARMS}
        cls.bank._u09_hosts = cls.hosts

    def test_interface_and_split(self):
        self.assertEqual(u.ARMS, ["u09_full", "u09_staged", "u09_early"])
        for arm in u.ARMS:
            self.assertEqual(u.needs(arm), u.bg.needs("b6_p_bin"))
        with self.assertRaises(KeyError):
            u.needs("other")
        with self.assertRaises(TypeError):
            u.pick(None, "u09_full", label=0)
        full, staged, early = self.hosts.values()
        order = self.entry["methods"]["random"]["order"]
        self.assertEqual(staged.metadata["prefix_indices"], sorted(order[:8]))
        self.assertEqual(staged.metadata["suffix_indices"], sorted(order[8:]))
        self.assertEqual(staged.signature, early.signature)
        self.assertNotEqual(full.signature, early.signature)
        self.assertEqual(full.new_statistic_bytes, 0)
        self.assertEqual(staged.new_statistic_bytes, 3 * 10 * 2304 * 1280 * 2)
        self.assertEqual(early.new_statistic_bytes, 0)
        for layer in TAP:
            original = self.bank.raw[f"layer{layer}"]
            self.assertIs(full.raw[f"layer{layer}"], original)
            for part, ids in (("pre", sorted(order[:8])), ("post", sorted(order[8:]))):
                key = f"{part}{layer}"
                self.assertIs(early.raw[key], staged.raw[key])
                self.assertTrue(staged.raw[key].is_contiguous())
                self.assertNotEqual(original.data_ptr(), staged.raw[key].data_ptr())
                for block, j in zip(staged.raw[key].split(2304), ids, strict=True):
                    self.assertTrue(torch.equal(block, original[j*2304:(j+1)*2304]))
        for host in self.hosts.values():
            self.assertIs(host.raw["merger"], self.bank.raw["merger"])
            self.assertEqual(host.resident_bytes, full.resident_bytes)
            self.assertEqual(host.metadata["statistic_bytes"], 80)
            self.assertEqual(host.resident_bytes, host.metadata["tensor_bytes"] + 80)
            self.assertIs(host.fit["layers"], self.bank.stats[P61]["layers"])
            self.assertIs(host.fit["PKB0131"], self.bank.stats[P61]["PKB0131"])

    def test_mixed_winners_and_margin(self):
        one = torch.ones(2304)
        a, b = one.clone(), one.clone()
        a[0], b[1] = -1.1, -1.1
        self.assertEqual(u._maps(one[:576], [a, b])[1, 0], 2.)
        self.assertEqual(u._maps(one[:576], [a, b])[2, 0], 2.)
        self.assertEqual(u._maps(one[:576], [torch.maximum(a, b)])[1, 0], 0.)
        self.assertEqual(u.THRESHOLD, 1.255)
        edge = u.THRESHOLD - 1.e-10
        self.assertFalse(u._eligible(edge))
        self.assertTrue(u._eligible(np.nextafter(edge, -np.inf)))
        for risk in (u.THRESHOLD, u.THRESHOLD + 1., np.nextafter(edge, np.inf)):
            self.assertFalse(u._eligible(risk))
        for risk in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                u._eligible(risk)

    def test_reject_order_drift(self):
        for entry in (dict(self.entry, n=12), dict(self.entry, ordered_id_hash="wrong"),
                      dict(self.entry, methods=dict(random=dict(order=[0] * 10)))):
            with self.assertRaises(AssertionError):
                u._partition(self.bank, entry)

    def compare(self, prompt, low):
        f = Fields(prompt, self.bank, {"a": None, "nn": None, "layer8": None})
        original = u.bg._Host(self.bank, u.PARENT)
        truth, original_info = original.pick(prompt)
        reports = {}
        for arm in u.ARMS:
            selected, info = u.pick(f, arm)
            np.testing.assert_array_equal(selected, truth)
            for key in ("branch", "action", "tracks", "steps", "x", "residual_used", "local_used"):
                self.assertEqual(info[key], original_info[key])
            self.assertEqual(info["branch"], "L" if low else "H")
            self.assertEqual(info["bank_bytes"] + info["saved_bytes"], original_info["bank_bytes"])
            self.assertEqual(info["bank_bytes"], sum(info[k] for k in
                             ("whole_bytes", "merger_bytes", "prefix_bytes", "suffix_bytes")))
            self.assertEqual(info["merger_bytes"], self.bank.raw["merger"].nbytes)
            if not info["early_exit"]:
                self.assertEqual(info["signals"], original_info["signals"])
                self.assertEqual(info["signal_scope"], "full")
                self.assertEqual(info["loaded_n"], 10)
            reports[arm] = info
        self.assertEqual(f.transferred, 0)
        self.assertEqual(f.saved, {"a": None, "nn": None, "layer8": None})
        full, staged, early = reports.values()
        self.assertEqual(len({r["merger_sha"] for r in reports.values()}), 1)
        self.assertEqual(staged["maps_sha"], full["maps_sha"])
        self.assertEqual(staged["prefix_maps_sha"], early["prefix_maps_sha"])
        self.assertEqual(staged["bound"], early["bound"])
        self.assertGreaterEqual(early["bound"] + u.GAP, full["signals"]["PKB0131"])
        self.assertEqual(early["margin"], u.THRESHOLD - early["bound"])
        self.assertEqual(early["eligible"], low)
        self.assertEqual(staged["eligible"], low)
        self.assertFalse(staged["early_exit"])
        self.assertEqual(early["early_exit"], low)
        self.assertEqual(early["prefix_bytes"], 3 * 8 * 2304 * 1280 * 2)
        self.assertEqual(staged["suffix_bytes"], 3 * 2 * 2304 * 1280 * 2)
        if low:
            self.assertEqual(early["signal_scope"], "prefix")
            self.assertGreater(early["bound"], full["signals"]["PKB0131"])
            self.assertEqual(early["signals"], {"PKB0131": early["bound"]})
            self.assertEqual(early["maps_sha"], staged["prefix_maps_sha"])
            self.assertEqual(early["loaded_n"], 8)
            self.assertEqual(early["suffix_bytes"], 0)
            self.assertEqual(early["saved_bytes"], staged["suffix_bytes"])
        else:
            self.assertEqual(early, staged)
        return reports

    def test_low_skip_and_online(self):
        reports = self.compare(self.prompt, True)
        host = u._Host(self.bank, "u09_early", entry=self.entry)
        # Any actual suffix read will now fail, including an accounting-only read.
        for key in u._POST:
            del host.raw[key]
        _, live = host.pick(self.prompt)
        expected = {key: value for key, value in reports["u09_early"].items()
                    if key not in ("maps_sha", "merger_sha", "prefix_maps_sha")}
        self.assertEqual(live, expected)

    def test_high_must_complete(self):
        blocks = {layer: torch.roll(x, 12, 1) for layer, x in self.prompt.blocks.items()}
        prompt = NS(shape=FULL_GRID, query=self.prompt.query, inverse=None, blocks=blocks)
        self.compare(prompt, False)


if __name__ == "__main__":
    unittest.main()
