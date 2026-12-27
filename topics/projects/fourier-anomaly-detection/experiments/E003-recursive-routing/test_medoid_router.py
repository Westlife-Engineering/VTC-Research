"""Synthetic CPU coverage for physical R39 compaction and G22 gate identity."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

import medoid_router as r
from frontend import Fields, FULL_GRID, TAP, native
import row_gate as g22
from row_subset import compact


def fixture(directory, n):
    name = "sim/item"
    ids = [f"source/{i}" for i in range(n)]
    generator = torch.Generator().manual_seed(n)
    full = {key: torch.randn((n * 2304, r.WIDTH), generator=generator).bfloat16()
            for key in r.mem.FIELDS}
    merger = torch.randn((n * 576, r.DIM), generator=generator).bfloat16()
    path = directory / "bank.safetensors"
    save_file(dict(merger=merger, **full), str(path))
    fields = {k: dict(dtype=str(t.dtype), shape=list(t.shape), bytes=t.nbytes, sha=r.sha_tensor(t))
              for k, t in full.items()}
    product = NS(name=name, folder=directory, raw=full, n=n, ids=ids, source_sha=r.sha(path),
                 normal_sha=r.digest("normal"), pinned=False, receipt=dict(product=name, fields=fields))
    desc, local = r.mem.material(product, list(range(n // 4)))
    product.raw = dict(merger=merger)
    index = directory / "local.npy"
    np.save(index, local, allow_pickle=False)
    desc.update(sha256=r.sha(index))
    book = dict(products={name: desc}, fields=list(r.mem.FIELDS), methods=list(r.mem.POLICIES), bf16=True)
    normal = np.random.default_rng(n).random((n, 4, 576), dtype=np.float32)
    models, report = g22.fit(normal)
    fits = {name: dict(models=dict(typical=report), n=n, ids=desc["ids"], whole=desc["whole"])}
    paths = {("D22", "out/summary.json"): directory / "summary.json",
             ("D22", f"out/{name}.npy"): index, ("G22", "out/fits.json"): directory / "fits.json"}
    paths["D22", "out/summary.json"].write_text(json.dumps(book))
    paths["G22", "out/fits.json"].write_text(json.dumps(fits))
    return product, desc, full, paths, models, report


def restore(x, cells, device, inverse):
    assert x.shape == (4 * cells, r.WIDTH) and x.device == device
    return x.reshape(cells, 4, -1).index_select(0, inverse).reshape_as(x)


class MedoidTest(unittest.TestCase):
    def setup_bank(self, n=12):
        # Shrink feature widths only. Keep 576 cells, four quadrants, image counts and chunk tails.
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.multiple(r, WIDTH=8, DIM=16, _patches=restore))
        stack.enter_context(patch.multiple(r.mem, WIDTH=8, BLOCK_BYTES=576 * 8 * 2))
        bank, desc, full, paths, models, report = fixture(directory, n)
        stack.enter_context(patch.object(r, "path_for", side_effect=lambda tag, key: paths[tag, key]))
        return bank, desc, full, paths, models, report

    def test_metadata_and_g22(self):
        prod, desc, full, _, fit, report = self.setup_bank(32)
        self.assertEqual(r.needs(r.ARMS[0]), (TAP, ("merger",)))
        with self.assertRaises(KeyError):
            r.needs("r22_typical_pkb")
        with self.assertRaises(TypeError):
            r.pick(None, r.ARMS[0], label=1)
        hosts = [r._Host(prod, a) for a in reversed(r.ARMS)]
        size = 32 * 576 * 2
        self.assertEqual([h.new_statistic_bytes for h in hosts], [size * 3 * 8 + 80, 0, 16])
        self.assertIs(hosts[0].fit, hosts[1].fit)
        self.assertIs(hosts[0].fit["layers"], hosts[2].fit["layers"])
        self.assertEqual(set(prod.raw), {"merger"})
        for key, value in full.items():
            expected = compact(value.reshape(32, 2304, 8), "typical")[0].reshape(-1, 8)
            self.assertTrue(torch.equal(hosts[0].raw[key], expected))
            self.assertEqual(hosts[0].raw[key].untyped_storage().nbytes(), value.nbytes // 4)
        for host in hosts:
            self.assertIs(host.raw, hosts[0].raw)
            self.assertIs(host.raw["merger"], prod.raw["merger"])
            self.assertEqual(host.metadata["bank_signature"], r.bank_signature(desc))
            self.assertEqual(host.metadata["fit_sha"], r.fit_signature(report, host.arm))
            self.assertEqual(host.metadata["statistic_bytes"], 80)
            self.assertEqual(host.resident_bytes, size * (16 + 3 * 8) + 80)
            self.assertEqual(host.metadata["pair_count"], 3 * 2304 * 32 * 576)
            self.assertFalse(host.metadata["pinned"])
            for x in (np.zeros((4, 576), np.float32), np.full((4, 576), 2., np.float32),
                      np.random.default_rng(93).random((4, 576), dtype=np.float32)):
                high, y = g22.score(x, fit)[r.RULE[host.arm]]
                branch, action, signals = r._classify(host.arm, x, host.fit, 192)
                self.assertEqual(branch, "H" if high else "L")
                self.assertEqual(action, host.metadata["high_action"] if high else "X_RO_2_FO")
                key = "PKB0131" if host.arm == r.ARMS[0] else "gate_value"
                self.assertEqual(signals, {key: y})

    def test_corruption(self):
        prod, desc, _, files, _, _ = self.setup_bank()
        with patch.object(prod, "ids", list(reversed(prod.ids))):
            with self.assertRaises(AssertionError):
                r._description(prod)
        for key in ("positions", "raw", "quadrants", "bytes"):
            with patch.dict(desc["fields"]["layer8"]["methods"]["typical"], {key: None}):
                with self.assertRaises(AssertionError):
                    r._compact(prod, desc)
        index = files["D22", "out/sim/item.npy"]
        index.write_bytes(index.read_bytes() + b"!")
        with self.assertRaises(AssertionError):
            r._compact(prod, desc)
        with self.assertRaises(AssertionError):
            r._report(prod, [3, 4, 5])
        with self.assertRaises(AssertionError):
            r._pair(([0], [0]), (1,))
        with self.assertRaises(AssertionError):
            r._pair(([float("nan")], [1]), (1,))

    def test_fresh_search(self):
        prod, _, full, files, _, _ = self.setup_bank()
        path = files["G22", "out/fits.json"]
        table = r.get(path)
        stats = table[prod.name]["models"]["typical"]["fits"]
        # Force one low LF, one high UB and one high J from the same four maps.
        stats["pkb"]["location"] = 1e6
        stats["no_mean"]["location"] = -1e6
        path.write_text(json.dumps(table))
        gen = torch.Generator().manual_seed(92)
        p = NS(query=torch.randn((576, 16), generator=gen).bfloat16(), shape=FULL_GRID,
               inverse=torch.randperm(576, generator=gen),
               blocks={t: torch.randn((2304, 8), generator=gen).bfloat16() for t in TAP})
        ref = Fields(p, prod)
        expected = [ref.a]
        for t, field in zip(TAP, r.mem.FIELDS, strict=True):
            short = compact(full[field].view(12, 2304, 8), "typical")[0].view(-1, 8)
            q = p.blocks[t].view(576, 4, 8)[p.inverse].reshape(-1, 8)
            expected.append(r.patch_scores(q, short, 576)[0])
        maps = torch.stack(expected).numpy()
        prod._r39_hosts = {a: r._Host(prod, a) for a in r.ARMS}
        with patch.object(r, "path_for", side_effect=AssertionError("request accessed disk")), \
                patch.object(r, "patch_scores", wraps=r.patch_scores) as search:
            for arm, action in zip(r.ARMS, ("X_RO_2_FO", "X_OO_8_FO", "j12_joint"), strict=True):
                order, info = r.pick(NS(bank=prod, p=p), arm, 72)
                self.assertEqual(info["maps_sha"], r.row_signature(maps))
                self.assertEqual(info["action"], action)
                self.assertEqual(info["residual_used"], arm == r.ARMS[0])
                self.assertEqual(info["bank_bytes"], prod._r39_hosts[arm].resident_bytes - 80)
                self.assertEqual(info["middle_bytes"], sum(t.nbytes for t in full.values()) // 4)
                self.assertEqual(info["pair_count"], 3 * 2304 * 12 * 576)
                if arm == r.ARMS[2]:
                    target = r.joint.select(maps[0], ref.gram, 72, "joint")[0]
                else:
                    residual = ref.residual if arm == r.ARMS[0] else None
                    target = native.select(action, FULL_GRID, 72, ref.gram, maps[0], residual)[0]
                np.testing.assert_array_equal(order, target)
            repeated, plain = prod._r39_hosts[arm].pick(p, 72)
            np.testing.assert_array_equal(repeated, order)
            self.assertEqual(plain, {k: v for k, v in info.items() if k not in
                                     ("maps_sha", "gram_sha", "merger_sha")})
            self.assertEqual(search.call_count, 12)
            for call in search.call_args_list:
                self.assertEqual(call.args[1].shape, (12 * 576, 8))
                self.assertEqual(call.args[1].dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
