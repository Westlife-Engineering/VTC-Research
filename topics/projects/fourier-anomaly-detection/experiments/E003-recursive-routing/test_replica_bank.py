"""Synthetic CPU tests for R13. No real product, query or receipt is opened."""

from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from control import R, digest
from frontend import Fields, FULL_GRID, MERGER, fit
from e007.features import local_stats
from runio import sha_tensor
import reduced
import replica_bank as rb


def permutation(ids, seed):
    # refs.plan uses the SHA-256 of compact UTF-8 JSON [seed, ordered IDs].
    entropy = int(digest([seed, ids]), 16)
    return np.random.Generator(np.random.PCG64(entropy)).permutation(len(ids)).tolist()


class ReplicaTest(unittest.TestCase):
    def product(self, n):
        temp = tempfile.TemporaryDirectory(dir=R / "tmp")
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        rng = np.random.default_rng(n)
        ids = [f"合成/{n}/normal-{i}" for i in range(n)]
        rows = torch.from_numpy(rng.normal(size=(n * 576, 8))).bfloat16()
        query = torch.from_numpy(rng.normal(size=(576, 8))).bfloat16()
        pairs = rng.random((n, n, 576), dtype=np.float32) * .24
        pairs[np.arange(n), np.arange(n)] = 2
        refs = [dict(id=sid, visual_hash=sha_tensor(x))
                for sid, x in zip(ids, rows.split(576), strict=True)]
        window = local_stats(torch.from_numpy(pairs.min(1)), 3, FULL_GRID)
        fields = dict(merger=dict(shape=list(rows.shape), sha=sha_tensor(rows)),
                      window3=dict(sha=sha_tensor(window)))
        record = dict(product=f"synthetic/{n}", fields=fields, refs=refs)
        save_file(dict(merger=rows), str(folder / "bank.safetensors"))
        plan = dict(n=n, ordered_id_hash=digest(ids),
                    methods={"random": {"order": permutation(ids, 42), "seconds": .001}})
        parent = reduced._Builder(folder, record, plan, pairs, False)
        p = SimpleNamespace(query=query, shape=FULL_GRID)
        return parent, rows, p

    def test_specs(self):
        self.assertEqual(len(set(rb.ARMS + rb.CHECKS)), 8)
        for new, check in zip(rb.ARMS, rb.CHECKS, strict=True):
            self.assertEqual(rb.SPECS[new][0], 314159)
            self.assertEqual(rb.SPECS[check][0], 42)
            self.assertEqual(rb.SPECS[new][1], rb.SPECS[check][1])
            for arm in (new, check):
                self.assertEqual(rb.needs(arm), ((), ()))
                s = reduced.SPECS[rb.SPECS[arm][1]]
                self.assertEqual(s.search, s.risk)
                self.assertIn(s.search, (8, 16))
                self.assertEqual(s.method, "random")
        self.assertEqual(set(parent for seed, parent in rb.SPECS.values()),
                         {"ag_random_8", "merger_random_8", "ag_random_16", "merger_random_16"})
        for bad in ("ag", "ag_random_8", "merger_cover_8_s314159", "ag_random_4_s42"):
            with self.assertRaises(KeyError):
                rb.needs(bad)
        with self.assertRaises(TypeError):
            rb.pick(None, rb.ARMS[0], label=1)

    def test_nested_selection_signatures_and_refit(self):
        base, rows, _ = self.product(32)
        old_plan = deepcopy(base.plan)
        original_specs = dict(reduced.SPECS)
        builder = rb._Builder(base)
        for seed in (42, 314159):
            order = permutation(base.ids, seed)
            self.assertEqual(builder.orders[seed], order)
            self.assertEqual(builder.hashes[seed], digest(order))
            previous = set()
            for cap in (8, 16):
                indices = sorted(order[:cap])
                self.assertTrue(previous < set(indices))
                previous = set(indices)
                lookup = torch.tensor(indices)
                physical = rows.view(32, 576, -1).index_select(0, lookup).flatten(0, 1)
                loo = np.stack([base.pairs[i, [j for j in indices if j != i]].min(0)
                                for i in indices])
                ag = builder.host(f"ag_random_{cap}_s{seed}")
                mer = builder.host(f"merger_random_{cap}_s{seed}")
                for host in (ag, mer):
                    meta = host.metadata
                    self.assertEqual(meta["indices"], indices)
                    self.assertEqual(meta["distribution_indices"], indices)
                    self.assertEqual(meta["selected_ids_sha"], digest([base.ids[i] for i in indices]))
                    self.assertEqual(meta["distribution_ids_sha"], meta["selected_ids_sha"])
                    self.assertEqual(meta["merger_sha"], sha_tensor(physical))
                    self.assertEqual(meta["loo_sha"], reduced.row_signature(loo))
                    self.assertEqual(host.signature, digest(meta))
                    self.assertTrue(torch.equal(host.raw["merger"], physical))
                    self.assertEqual(host.raw["merger"].untyped_storage().nbytes(), physical.nbytes)
                self.assertIs(ag.raw["merger"], mer.raw["merger"])
                np.testing.assert_array_equal(ag.dist, np.sort(loo, axis=1)[:, -2])
                self.assertTrue(torch.equal(mer.raw["window3"],
                                            local_stats(torch.from_numpy(loo), 3, FULL_GRID)))
                for field, pair in fit(loo[:, None, :]).items():
                    for x, y in zip(pair, mer.stats[MERGER][field], strict=True):
                        np.testing.assert_array_equal(x, y)
        self.assertNotEqual(set(builder.orders[42][:16]), set(builder.orders[314159][:16]))
        self.assertEqual(len(base.banks), 4)
        self.assertEqual(base.plan, old_plan)
        self.assertEqual(reduced.SPECS, original_specs)

    def test_seed42_matches_independent_r03(self):
        base, _, prompt = self.product(32)
        original = reduced._Builder(base.folder, base.record, base.plan, base.pairs, False)
        prior = Fields(prompt, SimpleNamespace(_reduced_builder=original))
        replica = rb._Builder(base)
        f = Fields(prompt, SimpleNamespace(_replica_builder=replica), {"a": None, "nn": None})
        for arm in rb.CHECKS:
            parent = rb.SPECS[arm][1]
            truth, expected = reduced.pick(prior, parent, 192)
            order, info = rb.pick(f, arm, 192)
            np.testing.assert_array_equal(order, truth)
            self.assertEqual(info, dict(expected, reference_seed=42,
                                        reference_order_sha=replica.hashes[42]))
            self.assertEqual(replica.host(arm).metadata, original.host(parent).metadata)

    def test_new_seed_routing_and_query_isolation(self):
        base, _, prompt = self.product(32)
        replica = rb._Builder(base)
        product = SimpleNamespace(_replica_builder=replica, raw={"merger": None})
        for p in (prompt, SimpleNamespace(query=prompt.query.flip(0), shape=FULL_GRID)):
            f = Fields(p, product, {"a": None, "nn": None})
            for arm in rb.ARMS:
                order, info = rb.pick(f, arm, 72)
                self.assertEqual(info["reference_seed"], 314159)
                self.assertEqual(info["reference_order_sha"], replica.hashes[314159])
                self.assertFalse(info["route_reused"])
                independently, live = replica.host(arm).pick(p, 72)
                self.assertFalse(live["search_reused"])
                np.testing.assert_array_equal(order, independently)
                for key in ("bank_signature", "branch", "action", "steps", "x",
                            "bank_bytes", "signals", "r", "tracks"):
                    self.assertEqual(info.get(key), live.get(key))
                self.assertEqual(info["maps_sha"], reduced.row_signature(
                    Fields(p, replica.host(arm)).a.numpy()))
                repeated, again = rb.pick(f, arm, 72)
                self.assertTrue(again["route_reused"])
                self.assertEqual(again["bank_bytes"], 0)
                np.testing.assert_array_equal(order, repeated)
            self.assertFalse(hasattr(f, "_reduced_cache"))
            self.assertNotIn("reference_seed", f.saved)

    def test_cap_and_identical_routes(self):
        base, _, prompt = self.product(12)
        replica = rb._Builder(base)
        f = Fields(prompt, SimpleNamespace(_replica_builder=replica))
        for name in ("ag", "merger"):
            new, old = [f"{name}_random_16_s{seed}" for seed in (314159, 42)]
            self.assertIs(replica.host(new), replica.host(old))
            self.assertEqual(replica.host(new).metadata["indices"], list(range(12)))
            order, info = rb.pick(f, new)
            same, check = rb.pick(f, old)
            np.testing.assert_array_equal(order, same)
            self.assertEqual((info["search_n"], info["risk_n"]), (12, 12))
            self.assertFalse(info["search_reduced"] or info["risk_reduced"])
            self.assertTrue(check["route_reused"])
            self.assertEqual(check["bank_bytes"], 0)
            self.assertEqual(info["bank_signature"], check["bank_signature"])
            self.assertNotEqual(info["reference_order_sha"], check["reference_order_sha"])
        self.assertEqual(len(base.banks), 1)
        self.assertEqual(len(base.hosts), 2)

    def test_cross_family_does_not_copy_telemetry(self):
        base, _, prompt = self.product(32)
        f = Fields(prompt, SimpleNamespace(_replica_builder=rb._Builder(base)))
        _, a = rb.pick(f, rb.ARMS[0])
        old = f._replica_fields["ag"]._reduced_cache[0]
        next(iter(old.values()))[0].fill_(0.125)
        _, b = rb.pick(f, rb.ARMS[1])
        self.assertEqual(a["maps_sha"], b["maps_sha"])
        self.assertEqual(a["second"], b["second"])
        self.assertIsNot(old, f._replica_fields[reduced.MERGER]._reduced_cache[0])

    def test_reject_reference_drift(self):
        base, _, _ = self.product(12)
        with self.assertRaises(AssertionError):
            reduced._Builder(base.folder, base.record, dict(base.plan, ordered_id_hash="bad"),
                             base.pairs, False)
        order = base.plan["methods"]["random"]["order"]
        order.reverse()
        with self.assertRaises(AssertionError):
            rb._Builder(base)
        order.reverse()
        replica = rb._Builder(base)
        i = replica.orders[314159][0]
        base.record["refs"][i]["visual_hash"] = "bad"
        with self.assertRaises(AssertionError):
            replica.host("ag_random_8_s314159")


if __name__ == "__main__":
    unittest.main()
