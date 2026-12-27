"""Synthetic CPU-only R88 checks. No run assets, vision tower, native code or CUDA."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pin_router as r
import pin_verify as v


def fixture(n=12):
    # Repeated maxima. Cells 288 and 575 test wraparound.
    sim = np.zeros((n, 7488), np.float32)
    sim[:, :576] = 1.
    sim[:, [288, 575]] = 0.
    sim[:, 576:] = .5
    d = v.expand(sim)
    best = sim[:, 576:].max(0).reshape(3, 2304)
    return sim, d, best


def actual(arm, d, best, cut, delta=0.):
    """Retain row identifiers through a nontrivial inverse window."""
    inverse = torch.arange(575, -1, -1)
    # Two exactly representable BF16 digits per patch.
    raw = torch.zeros(2304, 1280, dtype=torch.bfloat16)
    ids = torch.arange(2304).view(576, 4).flip(0).reshape(-1)
    raw[:, 0] = ids // 64
    raw[:, 1] = ids % 64
    p = NS(query=raw, inverse=inverse, blocks={t: raw for t in r.TAP})
    used = []
    measured = []

    def upload(key):
        assert key not in used
        used.append(key)
        return NS(shape=(12*2304, 1280), channel=int(key[5:])//8-1)

    def maximum(q, ref):
        patch_ids = q[:, 0].long()*64 + q[:, 1].long()
        measured.append((ref.channel, patch_ids.tolist()))
        values = torch.from_numpy(best[ref.channel, patch_ids.numpy()])
        if len(q) == 8 and ref.channel == 1:
            values[0] -= delta
        return values

    fields = NS(device=raw.device, p=p, a=torch.from_numpy(d[0]), upload=upload, bank=NS(n=12))
    with patch.object(r, "_maxima", side_effect=maximum):
        _, score, details = r._search(fields, arm, True)
    assert sorted(used) == ["layer16", "layer24", "layer8"]
    _, cells, _, value = v.expected(d, arm)
    for channel, received in measured:
        target = ([4*i+j for i in cells for j in range(4)]
                  if channel+1 in v.PLAN[arm][1] else list(range(2304)))
        assert received == target
    row = dict(id="synthetic", arm=arm, signals=dict(pool=score, cut=cut), **details)
    ref = dict(signals=dict(pool=value, cut=cut), maps_sha=v.signature(d))
    keep, missing, _ = v.PLAN[arm]
    if missing:
        ref.update(nominees=v.expected(d, arm)[0], supplement_ids=[cells]*len(missing),
                   base_sha=v.signature(d[list(keep)]), supplement_sha=v.signature(d[np.ix_(missing, cells)]))
    return json.loads(json.dumps(row)), ref


class Pin(unittest.TestCase):
    def test_nomination_and_f64(self):
        base = np.ones((3, 576), np.float32)
        base[2] = 0
        self.assertEqual(r.nominate(base)[0].tolist(), [0, 1])
        base[2, 575] = 2.**-24
        top, score = r.nominate(base)
        self.assertEqual(top.tolist(), [575, 0])
        self.assertEqual(score, 4. + 2.**-24)
        for invalid in (base.T, base[:2], base.astype(float), base*np.float32(np.nan)):
            with self.assertRaises(ValueError):
                r.nominate(invalid)
        with self.assertRaises(KeyError):
            r.needs(r.GATES[0])

    def test_gemm_tail_winner(self):
        q = torch.eye(8).bfloat16()
        ref = -torch.ones(2*r.BLOCK, 8, dtype=torch.bfloat16)
        ref[-1] = q[0]
        ref[8] = q[1]
        with patch.object(r, "normalize", wraps=r.normalize) as norm:
            got = r._maxima(q, ref)
            self.assertEqual([len(c.args[0]) for c in norm.call_args_list], [8, 9216])
        self.assertEqual(got.dtype, torch.float32)
        self.assertTrue(torch.equal(got, torch.tensor([1., 1., 0., 0., 0., 0., 0., 0.])))
        with self.assertRaises(AssertionError):
            r._maxima(q[:4], ref)
        with self.assertRaises(AssertionError):
            r._maxima(q, ref[:-1])

    def test_all_queries(self):
        sim, d, best = fixture()
        sim[0, 576::7] = .625
        sim[-1, 578::11] = .875
        d, best = v.expand(sim), sim[:, 576:].max(0).reshape(3, 2304)
        for arm, n in zip(r.ARMS, [4616, 24, 4616, 6912], strict=True):
            self.assertEqual(r.needs(arm), (r.TAP, r.FIELDS))
            row, ref = actual(arm, d, best, 4.)
            counts, diag = v.compare(row, ref, d, best, 4.)
            self.assertEqual(counts["changed_rows"], 0)
            self.assertEqual(diag["gap"], 0.)
            self.assertEqual(row["query_rows"], n)
            self.assertEqual(row["pair_count"], n*2304*12)
            if arm == "r88_b_shift":
                self.assertEqual(row["checked_cells"], [0, 287])
            for key in ("nominees", "checked_cells", "maxima_sha", "merger_sha", "supplement_sha",
                        "base_sha", "maps_sha", "signals"):
                broken = dict(row)
                broken[key] = {} if key != "signals" else dict(pool=100., cut=4.)
                with self.subTest(arm=arm, key=key), self.assertRaises(AssertionError):
                    v.compare(broken, ref, d, best, 4.)

    def test_gap_flip_and_refusal(self):
        _, d, best = fixture()
        arm = r.ARMS[0]
        eps = 2.**-23
        cut = v.expected(d, arm)[-1] + eps
        row, ref = actual(arm, d, best, cut, eps)
        stats, evidence = v.compare(row, ref, d, best, cut)
        self.assertEqual(evidence["live"], cut)
        self.assertTrue(evidence["flip"])
        self.assertEqual(stats["up"], 1)
        self.assertEqual(stats["changed_rows"], 1)
        self.assertEqual(evidence["changes"][0]["patch"], 288*4)
        self.assertEqual(stats["max_abs"], eps)
        row, ref = actual(arm, d, best, cut, -eps)
        stats, _ = v.compare(row, ref, d, best, cut)
        self.assertEqual((stats["nonexact"], stats["changed_cells"], stats["pool_changed"]), (1, 0, 0))
        row, ref = actual(arm, d, best, cut, 2*v.LIMIT)
        with self.assertRaises(AssertionError):
            v.compare(row, ref, d, best, cut)

    def test_support_and_payload(self):
        for n in (12, 32):
            raw, fields = {}, {}
            for key in r.FIELDS:
                shape = (576*n, 3584) if key == "merger" else (2304*n, 1280)
                size = shape[0]*shape[1]*2
                raw[key] = NS(shape=shape, dtype=torch.bfloat16, device=torch.device("cpu"),
                              is_contiguous=lambda: True, is_pinned=lambda: True, nbytes=size)
                fields[key] = dict(bytes=size)
            product = NS(n=n, name="mock", receipt=dict(fields=fields), raw=raw,
                         ids=list(range(n)), normal_sha="normal", source_sha="source")
            normal = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None]/32, (n, 4, 576))
            gates = {g: v.refit(normal, a) for a, g in zip(r.ARMS, r.GATES, strict=True)}
            entry = dict(n=n, source="normal", ids=v.digest(product.ids), gates=gates)
            handle = NS(read_bytes=lambda: json.dumps({"mock": entry}).encode())
            with patch.object(r, "path_for", return_value=handle):
                for arm, gate in zip(r.ARMS, r.GATES, strict=True):
                    host = r.bind(product, arm)
                    price = v.price(n, arm)
                    self.assertEqual(host.cut, gates[gate]["cut"])
                    self.assertEqual(host.resident_bytes, price["resident_bytes"])
                    self.assertEqual(host.new_statistic_bytes, 8)
                    self.assertEqual(host.metadata["tensor_bytes"], price["bank_bytes"])
                    self.assertTrue(all(host.raw[k] is raw[k] for k in raw))
                entry["ids"] = "bad"
                with self.assertRaises(AssertionError):
                    r.bind(product, r.ARMS[0])

    def test_r01_and_readout(self):
        sim, d, best = fixture()
        group, basis = {}, {}
        desc = dict(n=12, fits={}, cuts={}, fits_sha="file", bank_signature="bank")
        for action in (v.LOW, v.HIGH):
            template = dict.fromkeys((*v.VISUAL, *v.EVIDENCE, *v.PROMPT), 1)
            template.update(arm=action, action=action, k=192, id="synthetic", steps=192, x=None,
                            selected=[action], order=[action], readout_arm=action, role="A")
            basis[action] = template
        for i, (arm, gate) in enumerate(zip(r.ARMS, r.GATES, strict=True)):
            cut = 0. if i % 2 else 10.
            desc["cuts"][gate], desc["fits"][gate] = cut, gate
            row, ref = actual(arm, d, best, cut)
            low = ref["signals"]["pool"] < cut
            action = v.LOW if low else v.HIGH
            data = dict(basis[action], branch="L" if low else "H")
            basis[gate] = {**data, **ref, "arm": gate, "action_source": "R01", "readout_source": "R01"}
            group[arm] = dict({**data, **row, **v.price(12, arm)}, gate_arm=gate, gram_sha="gram",
                              bank_signature="bank", fits_sha="file", fit_sha=gate, readout_arm=arm,
                              tracks={action: 192}, dual=False, local_used=False, residual_used=low,
                              nearest_sha="nearest" if low else None)
        witness = dict(n=12, support_index=None, maps=v.signature(d), visual=1, nearest="nearest",
                       signature=v.digest(dict.fromkeys(v.PROMPT, 1)))
        rec = dict(role="A", sha256=1)
        self.assertEqual(set(v.check(group, basis, desc, rec, witness, sim)), set(r.ARMS))
        for key in ("bank_bytes", "action", "selected", "score", "fit_sha", "nearest_sha", "branch"):
            broken = deepcopy(group)
            broken[r.ARMS[0]][key] = "drift"
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.check(broken, basis, desc, rec, witness, sim)

    def test_lazy_action(self):
        class MockFields:
            def __init__(self, prompt, bank):
                self.transferred = bank.metadata["tensor_bytes"]
                self.loaded = set(r.FIELDS)
                self.saved = {}
                self._residual = self._local = None
                self._sim_parts = ["pending"]
                self.gram = np.eye(576, dtype=np.float32)

            @property
            def residual(self):
                assert self._sim_parts == ["pending"]
                self._residual = self.gram
                self._sim_parts = None
                self.saved["nn"] = True
                return self._residual

        host = object.__new__(r._Host)
        host.arm = r.ARMS[0]
        host.metadata = dict.fromkeys(r.TRACE, 1)
        host.metadata["tensor_bytes"] = 15
        host.cut = np.float64(4.)
        for value in (4., np.nextafter(4., 0.)):
            low = value < host.cut
            call = (np.zeros(576, np.float32), float(value), {})
            with patch.object(r, "Fields", MockFields), patch.object(r, "_search", return_value=call), \
                    patch.object(r.native, "select", return_value=(None, {})) as select:
                _, trace = host.pick(NS(shape=(24, 24)))
                select.assert_called_once()
                self.assertEqual(select.call_args.args[0], v.LOW if low else v.HIGH)
                self.assertEqual(select.call_args.args[5] is not None, low)
                self.assertEqual(trace["branch"], "L" if low else "H")


if __name__ == "__main__":
    unittest.main()
