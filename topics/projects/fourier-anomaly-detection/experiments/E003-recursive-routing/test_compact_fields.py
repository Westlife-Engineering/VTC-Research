"""D101f synthetic identities, reconstruction and read-only file checks."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import compact_fields as cf


def row(i, role="A", product="p"):
    return dict(id=str(i), dataset="D", product=product, sha256=f"sha{i}", group_id=f"g{i}", role=role)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class Compact(unittest.TestCase):
    def test_identity(self):
        rows = [row(1), row(2, "calibration")]
        expected = cf._axis(rows, digest)
        self.assertNotEqual(cf._axis(rows[::-1], digest), expected)
        swapped = [dict(rows[0], role="calibration"), dict(rows[1], role="A")]
        self.assertNotEqual(cf._axis(swapped, digest), expected)
        for field in ("sha256", "group_id", "product", "dataset"):
            self.assertNotEqual(cf._axis([rows[0], dict(rows[1], **{field: "other"})], digest), expected)
        with self.assertRaises(AssertionError):
            cf._axis(rows+rows, digest)

    def test_binding(self):
        config = cf.config()
        self.assertEqual(config["decision"], "COMPACT_FIELDS.md")
        self.assertEqual(config["reserve_bytes"], 300_000_000)
        parent = dict(config=config, code={k: k for k in [config["program"], *config["code"]]},
                      samples={k: k for k in cf.SAMPLES}, receipts={k: k for k in cf.PARENTS},
                      parents=list(cf.PARENTS))
        child = deepcopy(parent)
        child["samples"]["latency_A"] = "extra"
        cf._bind(child, "D101f", parent, deepcopy(parent))
        for item, key in (("code", "compact_fields.py"), ("receipts", "Q09"), ("samples", "support")):
            bad = deepcopy(parent)
            bad[item][key] = "unexpected"
            with self.assertRaises(AssertionError):
                cf._bind(bad, "D101f", parent, parent)
            with self.assertRaises(AssertionError):
                cf._bind(child, "D101f", parent, bad)

    def test_shards(self):
        rows = [row(i) for i in range(5)]
        source = SimpleNamespace(index={str(i): dict(shard=i%2, maxima={"offset": 7*(i//2), "length": 7})
                                        for i in range(5)})
        dst = np.zeros((len(rows), 4, 576), np.float32)
        groups = {("D", "p"): range(12)}
        cache = {r["id"]: r["sha256"] for r in rows}
        sequence = []

        def extract(r, meta, cached, n, evidence):
            self.assertIs(evidence.index[r["id"]], meta)
            self.assertEqual(cached, r["sha256"])
            self.assertEqual(n, 12)
            sequence.append(r["id"])
            return np.full((4, 576), int(r["id"])/4, np.float32)

        def collect():
            return cf._stream(dst, rows[::-1], source, cache, groups, extract, lambda: None)

        self.assertEqual(collect(), 35)
        self.assertEqual(sequence, list("02413"))
        self.assertEqual(dst[:, 2, 9].tolist(), [1., .75, .5, .25, 0.])
        source.index["3"]["maxima"]["offset"] = 8
        with self.assertRaises(AssertionError):
            collect()

    def test_read_only_and_interleaved(self):
        refs = [row(i, "support", key) for i, key in enumerate("abbac")]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"s.npy"
            s = cf._create(path, len(refs))
            s[:] = np.arange(5)[:, None, None]/4
            s.flush()
            del s
            x = cf._open(path, len(refs))
            banks = cf._grouped(x, refs)
            self.assertEqual(banks["D", "a"][:, 0, 0].tolist(), [0, .75])
            self.assertTrue(np.shares_memory(banks["D", "b"], x))
            for v in [x, *banks.values()]:
                with self.assertRaises(ValueError):
                    v[0, 0, 0] = 0
            with self.assertRaises(AssertionError):
                cf._open(path, len(refs)+1)
            broken = Path(tmp)/"bad.npy"
            for bad in (np.zeros(x.shape, np.float64), np.full(x.shape, np.nan, "f4"),
                        np.full(x.shape, -1., "f4"), np.full(x.shape, 3., "f4")):
                np.save(broken, bad, allow_pickle=False)
                with self.assertRaises(AssertionError):
                    cf._open(broken, len(refs))

    def test_six_fields_and_one_ulp(self):
        import early_fields as ef
        rng = np.random.default_rng(42)
        bank = rng.random((12, 4, 576), dtype=np.float32)
        x = rng.random((137, 4, 576), dtype=np.float32)
        rows = [row(i) for i in range(len(x))]
        params = ef.fit(bank)
        values = ef.score(x, params)
        data = dict(ids=np.array([r["id"] for r in rows]), cues=np.column_stack(list(values.values())[:2]))
        prior = dict(scores={k: cf._hash(v) for k, v in values.items()},
                     products={"D/p": dict(scores={k: cf._hash(v) for k, v in ef.score(bank, params).items()})})
        matrix = np.column_stack(list(values.values()))

        def check():
            f = BytesIO()
            np.savez(f, ids=data["ids"], scorers=np.asarray(ef.FIELDS), readings=matrix)
            f.seek(0)
            return cf._check_scores(x, {("D", "p"): bank}, rows, data, prior, f)

        self.assertEqual(check(), prior["scores"])
        matrix[100, 3] = np.nextafter(matrix[100, 3], np.inf)
        with self.assertRaises(AssertionError):
            check()


if __name__ == "__main__":
    unittest.main()
