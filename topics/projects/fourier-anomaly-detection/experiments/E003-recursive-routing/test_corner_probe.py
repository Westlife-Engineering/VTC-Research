"""CPU-only synthetic checks of Q62 identities, phase layout and independent raw masking."""
from copy import deepcopy
from io import BytesIO
import unittest

import numpy as np
import torch

import corner_probe as probe
import corner_verify as cv
from row_subset import compact
from runio import sha_tensor


class CornerTest(unittest.TestCase):
    def test_cycle_and_partition(self):
        for n in (12, 32):
            ids = probe.indices(n)
            self.assertEqual(ids.shape, (4, n, 576))
            self.assertEqual([sha_tensor(x) for x in ids], list(cv.positions(n)))
            raw = torch.arange(n*2304, dtype=torch.long)
            tags = torch.stack((raw//2304, raw//(24*4)%24, raw//4%24, raw%4), 1).bfloat16()
            cycle, local = compact(tags.view(n, 2304, 4), "cycle")
            self.assertTrue(torch.equal(tags[ids[0]], cycle))
            self.assertTrue(torch.equal(local, ids[0]%4))
            self.assertTrue(torch.equal(ids.flatten().sort().values, raw))
            for j in range(4):
                self.assertTrue(torch.equal(ids[j]%4, (local+j)%4))
                self.assertTrue((ids[j].flatten().diff() > 0).all())
            for omit in (None, 0, 3, n-1):
                chosen = probe.leave_out(ids, omit)
                self.assertEqual(chosen.shape, (4, (n-int(omit is not None))*576))
                images = [i for i in range(n) if i != omit]
                self.assertTrue(torch.equal(chosen, ids[:, images].flatten(1)))
                if omit is not None:
                    self.assertFalse((chosen//2304 == omit).any())
                    self.assertTrue(torch.equal(chosen[0], ids[0, images].flatten()))

    def test_physical_vs_mask(self):
        g = torch.Generator().manual_seed(620)
        raw = torch.randn(5*64, 9, generator=g).bfloat16()
        query = torch.randn(64, 9, generator=g).bfloat16()
        ids = probe.indices(5, side=4)
        for omit in (None, 0, 2, 4):
            legal = probe.leave_out(ids, omit)
            full = raw.view(5, 64, 9)[[i for i in range(5) if i != omit]].flatten(0, 1)
            expected = probe.patch_scores(query, full, 16)[0]
            values, audit = probe.measure(query, raw, legal, omit, expected=expected, side=4)
            self.assertEqual(values.shape, (4, 16))
            self.assertEqual(audit["masks"], 4)
            self.assertLessEqual(audit["masked_gap"], 1.e-5)
            self.assertTrue(torch.equal(probe.patch_scores(query, raw[legal[0]], 16)[0], values[0]))
            # Compute a direct full-precision witness from each physical raw subset.
            q = torch.nn.functional.normalize(query.double())
            for j in range(4):
                b = torch.nn.functional.normalize(raw[legal[j]].double())
                distance = 1-(q @ b.T).amax(1).clamp(-1, 1)
                torch.testing.assert_close(values[j].double(), distance.view(16, 4).amax(1), atol=1.e-6, rtol=0)
            if omit is not None:
                altered = raw.clone()
                altered[64*omit:64*(omit+1)] = query
                measured, _ = probe.measure(query, altered, legal, omit, expected=expected, side=4)
                self.assertTrue(torch.equal(measured, values))

    def test_max_before_corner_reduction(self):
        # Every query is covered in the union, but each phase leaves at least two rows uncovered.
        query = torch.eye(4).bfloat16()
        raw = query.repeat(2, 1)
        for omit in (None, 0, 1):
            observed, complete = probe.masked(query, raw, omit, 1)
            self.assertTrue(torch.equal(observed, torch.ones(4, 1)))
            self.assertEqual(complete.item(), 0.)
            ids = probe.leave_out(probe.indices(2, 1), omit)
            values, check = probe.measure(query, raw, ids, omit, expected=complete, side=1)
            self.assertTrue(torch.equal(values, observed))
            self.assertEqual(check["masked_changes"], 0)

    def test_mapping_and_evidence_block(self):
        d = np.zeros(cv.SHAPE, dtype=np.float32)
        d[:, 0] = np.arange(13)/8
        for j, arm in enumerate(cv.ALL):
            block = cv.four(d, arm)
            np.testing.assert_array_equal(block, cv.four(d, j))
            np.testing.assert_array_equal(block[1:], d[1+3*j:4+3*j])
        np.testing.assert_array_equal(cv.four(d, (0, 1, 2)), d[[0, 1, 5, 9]])
        np.testing.assert_array_equal(cv.four(d, (3, 0, 1)), d[[0, 10, 2, 6]])
        for bad in (-1, 4, True, 1., "j4", [1, 2], (0, 1, 4)):
            with self.assertRaises(ValueError):
                cv.four(d, bad)
        source = BytesIO()
        meta = cv.maps.save_block(source, d)
        record = dict(dataset="d", product="p", role="A", sha256="image", id="q")
        evidence = cv.CornerEvidence.__new__(cv.CornerEvidence)
        evidence.handles = {1: source}
        evidence.index = {"q": dict(id="q", key="d/p", image="image", role="A", distances=meta, shard=1)}
        with evidence:
            np.testing.assert_array_equal(evidence.read(record), d)
            source.seek(0)
            source.write(b"x")
            with self.assertRaises(AssertionError):
                evidence.read(record)
        self.assertTrue(source.closed)

    def test_exact_parent_and_receipt(self):
        rec = dict(id="q", dataset="d", product="p", role="A", sha256="img")
        d = np.zeros(cv.SHAPE, dtype=np.float32)
        d[1:4] = .5
        cycle = d[:4].copy()
        basis = dict(id="q", key="d/p", n=32, role="A", image="img", support_index=None,
                     visual="1"*64, signature="2"*64, query=["3"*64]*3,
                     merger=cv.rv.sha_array(d[0]), row_counts={"cycle": 32*576})
        row = dict(basis, bank="b"*64, row_count=32*576,
                   checks=[dict(masks=0, masked_gap=0., masked_changes=0) for _ in range(3)])
        args = rec, basis, row["bank"], d, cycle, False
        cv.check_row(row, *args)
        for key, bad in (("bank", "c"*64), ("support_index", 0), ("query", ["2"*64]*3),
                         ("signature", "9"*64), ("row_count", 31*576)):
            with self.assertRaises(AssertionError):
                cv.check_row(dict(row, **{key: bad}), *args)
        bad = deepcopy(row)
        bad["checks"][0]["masked_changes"] = 1
        with self.assertRaises(AssertionError):
            cv.check_row(bad, *args)
        cycle[2, 110] = np.nextafter(np.float32(.5), np.float32(1))
        with self.assertRaises(AssertionError):
            cv.check_row(row, *args)

    def test_product_stamps(self):
        group = [dict(id=f"q{i}") for i in range(12)]
        stamps = dict(n=12, ids=cv.digest([r["id"] for r in group]), source="2"*64,
                      layers=["1"*64]*3, positions=[sha_tensor(x) for x in probe.indices(12)])
        bank = dict(key="MVTec/toothbrush", bank=cv.digest(stamps), **stamps)
        self.assertEqual(cv.bank_record(bank, group), bank["bank"])
        with self.assertRaises(AssertionError):
            cv.bank_record(bank, group[::-1])
        with self.assertRaises(AssertionError):
            cv.bank_record(dict(bank, positions=bank["positions"][::-1]), group)

    def test_invalid_index(self):
        for n, side in ((1, 24), (3, 0), (4, 3.5), (True, 4)):
            with self.assertRaises(ValueError):
                probe.indices(n, side)
        for omit in (-1, 4, True, 1.):
            with self.assertRaises(ValueError):
                probe.leave_out(probe.indices(4, 3), omit)


if __name__ == "__main__":
    unittest.main()
