"""R79 CPU fixtures. Exercise the codec and the LF/J selection separately from any real bank."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import code_router as r
import code_verify as v
from arm_checks import VISUAL, EVIDENCE
from frontend import P61, fit


def plan(n):
    ids = [f"support-{j}" for j in range(n)]
    book = dict(n=n, ordered_id_hash=r.digest(ids), stamp="test", merger_sha="f"*64, methods={})
    cells = n*576*r.mc.WIDTH
    for i, mode in enumerate(r.METHODS):
        book["methods"][mode] = dict(mode=mode, meta=r.mc.metadata(mode), rows=n*576, zero_rows=0,
                                     raw_sha=book["merger_sha"], raw_bytes=2*cells, decoded_bytes=4*cells,
                                     bytes=cells*r.mc.bits(mode)//8, packed_sha=str(i)*64,
                                     decoded_sha=str(i+4)*64)
    return ids, json.loads(json.dumps(book))


def output(a, order, info):
    row = dict.fromkeys((*VISUAL, *EVIDENCE), 1)
    row.update(arm=a, readout_arm=a, k=192, id="fixture", order=order.tolist(), selected=sorted(order.tolist()),
               defect=None, hit=None, coverage=None, **info)
    return row


def witness(f):
    lp = r.dr.lp
    base = lp.original(f, 192)
    parent = output(r.PARENT, base["order"], base["common"])
    order, _ = lp.native.select(lp.LOW, lp.FULL_GRID, 192, f.gram, f.maps[0], f.residual, trace=False)
    # R27 builds every key eagerly, although full1 only reads full.
    f._r27 = dict(base, audit=True, full=f.indices, small=f.normal, indices=f.indices,
                  proto=f.normal, chosen=f.indices[:, 0], proof=dict(full_nn=r.sha_tensor(f.indices)))
    return {r.PARENT: parent, r.ANCHOR: output(r.ANCHOR, *lp.pick(f, r.ANCHOR)),
            v.LOW: output(v.LOW, order, {}), v.MERGER: output(v.MERGER, order, dict(maps_sha=parent["merger_sha"]))}


class CodeRouter(unittest.TestCase):
    def test_binding(self):
        for n in (12, 32):
            ids, book = plan(n)
            self.assertEqual(r.validate(ids, "test", "f"*64, book), book["methods"])
            for key in ("meta", "raw_sha", "decoded_sha", "rows", "bytes", "mode"):
                bad = deepcopy(book)
                bad["methods"]["mixed4"][key] = "drift"
                with self.subTest(key=key), self.assertRaises(AssertionError):
                    r.validate(ids, "test", "f"*64, bad)
            with self.assertRaises(AssertionError):
                r.validate(ids[::-1], "test", "f"*64, book)
        with self.assertRaises(KeyError):
            r.needs("r79_unknown")
        self.assertTrue(all(r.needs(a) == r.dr.lp.needs(r.ANCHOR) for a in r.ALL))

    def test_real_codec_and_fail_closed(self):
        raw = torch.randn((13, 3584), generator=torch.Generator().manual_seed(79)).bfloat16()
        raw[0].zero_()
        for mode in r.METHODS:
            packed = r.mc.encode(raw, mode)
            item = r.mc.audit(raw, packed, mode)
            units = r._unit(raw, mode, item, raw.device)
            self.assertTrue(torch.equal(units, r.dr.lp.unit_rows(r.mc.decode(packed, mode))))
            with self.assertRaises(AssertionError):
                r._unit(raw, mode, dict(item, packed_sha="x"), raw.device)
            with self.assertRaises(RuntimeError):
                r._unit(raw, mode, dict(item, decoded_sha="x"), raw.device)

    def test_physical_roles_and_identity(self):
        gen = torch.Generator().manual_seed(179)
        rng = np.random.default_rng(68)
        ids, book = plan(12)
        methods = book["methods"]
        # Smaller width for a real two-plus-chunk nearest search. No D79 I/O or codec in this fixture.
        raw = torch.randn((12*576, 17), generator=gen).bfloat16()
        raw[2] = raw[0]
        q = torch.nn.functional.normalize(torch.randn((576, 17), generator=gen))
        support = r.dr.lp.unit_rows(raw)
        idx = r.dr.lp.neighbors(q, support, verify=True)
        residual = r.dr.lp._residual_gram(q, support, idx).numpy()
        banks = {mode: support.roll(i+1, 0) for i, mode in enumerate(r.METHODS)}
        normal = rng.random((12, 4, 576), dtype=np.float32)
        receipt = {"fields": {"merger": {"sha": book["merger_sha"]}}}
        product = NS(name="fixture", n=12, ids=ids, raw={"merger": raw}, receipt=receipt,
                     normal=normal, stats={P61: fit(normal)})
        product._r79_bank = product.name, raw, q.device, methods, banks
        for low in (False, True):
            maps = rng.random((4, 576), dtype=np.float32)*.1
            if not low:
                maps[:, :4] += 1.2
            f = NS(p=NS(query=q), bank=product, query=q, maps=maps, gram=(q@q.T).numpy(),
                   normal=support, residual=residual, indices=idx, saved={})
            refs = witness(f)
            with patch.object(r.dr.lp, "neighbors", wraps=r.dr.lp.neighbors) as search:
                group = {a: output(a, *r.pick(f, a)) for a in r.ALL}
                self.assertEqual(search.call_count, 5 if low else 0)
            self.assertEqual(v.check(group, refs, methods), low)
            if not low:
                group[r.CENTER]["nn_sha"] = "unexpected"
                with self.assertRaises(AssertionError):
                    v.check(group, refs, methods)
                continue
            mixed = r.dr.lp.neighbors(q, banks["mixed4"])
            self.assertFalse(torch.equal(idx, mixed))
            for arm, index, centers in ((r.MIXED4, mixed, banks["mixed4"]), (r.INDEX, mixed, support),
                                        (r.CENTER, idx, banks["mixed4"]), (r.CHECK, idx, support)):
                matrix = r.dr.lp._residual_gram(q, centers, index)
                self.assertEqual(group[arm]["nn_sha"], r.sha_tensor(index))
                self.assertEqual(group[arm]["residual_sha"], r.sha_tensor(matrix))
            for arm, key in ((r.CHECK, "one_order_sha"), (r.INDEX, "nn_sha"), (r.CENTER, "center_mode"),
                             (r.MIXED4, "packed_sha"), (r.RAW8, "full_nn"), (r.MIXED8, "decoded_sha")):
                bad = deepcopy(group)
                bad[arm][key] = "mismatch"
                with self.subTest(arm=arm, key=key), self.assertRaises(AssertionError):
                    v.check(bad, refs, methods)
            del f._r79
            f.saved["nn"] = idx
            with patch.object(r.dr.lp, "neighbors", wraps=r.dr.lp.neighbors) as search:
                cached = {a: output(a, *r.pick(f, a)) for a in r.ARMS}
                self.assertEqual(search.call_count, 4)
            self.assertEqual(cached, {a: group[a] for a in r.ARMS})
            self.assertTrue(v.check(cached, refs, methods))
            for a in r.ARMS:
                c = v.counts(cached[a], refs[r.PARENT], cached[r.MIXED4])
                self.assertEqual((c["images"], c["low"], c["cells"], c["slots"]), (1, 1, 576, 5760))
                self.assertNotIn("random_shared", c)
        product.name = "different"
        with self.assertRaises(AssertionError):
            r._banks(product, q.device)


if __name__ == "__main__":
    unittest.main()
