"""CPU unit tests. LT_SCAN_REPLAY=<outdir> enables the training-only structural replay."""
import copy
import hashlib
import json
import os
from pathlib import Path
import unittest

import torch

from lt.scan_order import POLICIES, permutation, transform


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def fixture(k=16, seed=86):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randperm(256, generator=gen)[:k].sort().values
    x = torch.randn(39+k, 12, generator=gen).bfloat16()
    p = torch.arange(len(x)).repeat(3, 1)
    p[:, 28:28+k] = 52 + torch.stack([ids*0, ids//16, ids%16])
    packed = (x, p, [23, 35, 61], [(4, 20), (28, 28+k)])
    q = dict(idx=ids, z=x[28:28+k].clone()*2, sources=[[i] for i in ids.tolist()],
             extra=torch.randn(k, 8, generator=gen), adapted=x[28:28+k].clone(),
             meta=dict(name="wide", hw=[16, 16], k=k, selected_wide=list(range(k))))
    return packed, [dict(idx=torch.arange(16), z=x[4:20].clone()), q]


def check(case, packed, slots, policy):
    x, pos, opts, spans = packed
    (r0, r1), (a, b) = spans
    (y, p, options, bounds), meta = transform(packed, slots, policy, return_meta=True)
    case.assertIs(options, opts)
    case.assertIs(bounds, spans)
    case.assertEqual(y.dtype, torch.bfloat16)
    case.assertTrue(torch.equal(y[:a], x[:a]) and torch.equal(y[b:], x[b:]))
    case.assertTrue(torch.equal(p[:, :a], pos[:, :a]) and torch.equal(p[:, b:], pos[:, b:]))
    perm = meta["permutation"]
    idx = slots[-1]["idx"].tolist()
    case.assertEqual(meta["input_idx"], idx)
    case.assertEqual(meta["source_idx"], [idx[i] for i in perm])
    case.assertEqual(meta["source_idx"], meta["rope_idx"])
    case.assertEqual(meta["source_yx"], [[i//16, i%16] for i in meta["source_idx"]])
    case.assertEqual(meta["reference_idx"], slots[0]["idx"].tolist())
    case.assertEqual(meta["query_span"], [a, b])
    case.assertEqual(meta["reference_span"], [r0, r1])
    case.assertTrue(torch.equal(y[a:b], slots[1]["adapted"][perm]))
    case.assertTrue(torch.equal(p[:, a:b], pos[:, a:b][:, perm]))
    case.assertTrue(torch.equal(y[a:b][meta["inverse"]], x[a:b]))
    case.assertEqual(meta["before_sha256"], digest(x[a:b]))
    case.assertEqual(meta["restored_sha256"], digest(x[a:b]))
    case.assertEqual(meta["after_sha256"], digest(y[a:b]))
    case.assertEqual(meta["reference_sha256"], digest(x[r0:r1]))
    case.assertEqual(meta["positions_before_sha256"], digest(pos))
    case.assertEqual(meta["positions_after_sha256"], digest(p))
    return meta


class ScanTest(unittest.TestCase):
    def test_audited_operator(self):
        for k in (16, 64):
            packed, slots = fixture(k)
            original = copy.deepcopy((packed, slots))
            for policy in POLICIES:
                meta = check(self, packed, slots, policy)
                json.dumps(meta, allow_nan=False)
                p = transform(packed, slots, policy)
                self.assertEqual(digest(p[1]), meta["positions_after_sha256"])
                self.assertEqual(digest(p[0][28:28+k]), meta["after_sha256"])
                if policy == "identity":
                    torch.testing.assert_close(p, packed, rtol=0, atol=0)
            torch.testing.assert_close(packed, original[0], rtol=0, atol=0)
            for key in ("z", "idx", "extra", "adapted"):
                self.assertTrue(torch.equal(slots[1][key], original[1][1][key]))
            self.assertEqual(slots[1]["meta"], original[1][1]["meta"])
            self.assertEqual(slots[1]["sources"], original[1][1]["sources"])

    def test_hierarchies_independent_enumeration(self):
        test_sets = [list(range(16)), list(range(0, 256, 16)),
                     [16*y+x for y in range(8) for x in range(8)]]
        for k in (16, 64):
            test_sets.extend(fixture(k, seed)[1][-1]["idx"].tolist() for seed in range(20))
        for idx in test_sets:
            self.assertEqual(permutation(idx, "identity"), list(range(len(idx))))
            for suffix, sides in [("", [0, 1]), ("_rev", [1, 0])]:
                cols = list(range(16))[::-1] if suffix else list(range(16))
                for family, expected in [
                    ("column", [i for x in cols for i in idx if i%16 == x]),
                    ("quad", [i for y in (0, 1) for x in sides for i in idx
                              if i//128 == y and i%16//8 == x]),
                    ("half", [i for x in sides for i in idx if i%16//8 == x]),
                ]:
                    actual = [idx[j] for j in permutation(idx, family+suffix)]
                    self.assertEqual(actual, expected)

    def test_random_by_rank_only(self):
        for k in (16, 64):
            expected = sorted(range(k), key=lambda j: hashlib.sha256(
                f"X3/scan/v1/20261228/{k}/{j}".encode()).digest())
            self.assertNotEqual(expected, list(range(k)))
            for seed in (9, 810):
                p, s = fixture(k, seed)
                self.assertEqual(check(self, p, s, "random")["permutation"], expected)

    def test_reject_source_or_position_drift(self):
        for err in ("nonwide", "duplicate", "unordered", "outside", "budget", "source",
                    "badref", "shift_y", "shift_x", "temporal", "policy", "shape"):
            p, s = fixture()
            q = s[-1]
            if err == "nonwide":
                q["meta"]["name"] = "quad"
            elif err == "duplicate":
                q["idx"][1] = q["idx"][0]
            elif err == "unordered":
                q["idx"] = q["idx"].flip(0)
            elif err == "outside":
                q["idx"][-1] = 256
            elif err == "budget":
                p, s = fixture(32)
            elif err == "source":
                q["sources"][0].append(177)
            elif err == "badref":
                p[3][0] = (5, 20)
            elif err in ("shift_y", "shift_x", "temporal"):
                p[1][["temporal", "shift_y", "shift_x"].index(err), 32] += 1
            elif err == "shape":
                q["meta"]["hw"] = (8, 32)
            with self.assertRaises(ValueError, msg=err):
                transform(p, s, "order_v" if err == "policy" else "column_rev")


def movement(meta):
    idx, p = meta["source_idx"], meta["permutation"]
    k = len(idx)
    # Within-image probability a left (top) element precedes a right (bottom) one.
    def precedence(bits):
        n = sum(bits)
        return (sum(j for j, b in enumerate(bits) if b) - n*(n-1)//2)/(n*(k-n)) if 0 < n < k else None

    return dict(left=precedence([i%16//8 for i in idx]), top=precedence([i//128 for i in idx]),
                inversions=sum(v > w for j, v in enumerate(p) for w in p[j+1:])/(k*(k-1)/2),
                moved=sum(j != v for j, v in enumerate(p))/k,
                step=sum(abs(i//16-j//16)+abs(i%16-j%16) for i, j in zip(idx, idx[1:]))/(k-1))


@unittest.skipUnless(os.environ.get("LT_SCAN_REPLAY"), "optional locked training replay")
class ReplayTest(unittest.TestCase):
    @torch.no_grad()
    def test_route(self):
        from collections import defaultdict
        from functools import lru_cache
        import statistics
        from types import SimpleNamespace
        from lt.evidence import add_evidence
        from lt.host import Host, make_slots
        from lt.locks import ROOT, digest as file_hash
        from lt.routes import Routes

        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        self.assertLessEqual(len(os.sched_getaffinity(0)), 4)
        out = Path(os.environ["LT_SCAN_REPLAY"])
        trace = ROOT / "scores/spatial-readout-20261228T002148Z-gpu41-b6a5dfda-1300-40cb-aa44-f437236a1c9e/route-inputs.jsonl"
        self.assertEqual(file_hash(trace), "479d1c2372138ce39e5ae3a3f4092f358556955dd6f379cb9ac57363aeeaf126")
        rows = [json.loads(s) for s in trace.read_text().splitlines()]
        self.assertEqual(len(rows), 768)
        self.assertEqual(len({r["query"] for r in rows}), len(rows))

        def load(key, sha):
            path = ROOT / "cache/vision-448" / (key+".pt")
            self.assertEqual(file_hash(path), sha)
            item = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(item["id"], key)
            self.assertEqual(hashlib.sha256(json.dumps(item["key"], sort_keys=True).encode()).hexdigest(), key)
            self.assertEqual((item["key"]["side"], item["key"]["taps"]), (448, [16]))
            return item["data"]

        # Synthetic text, placeholder embeddings and a nonzero map injection. No model or answers.
        grid = torch.arange(256)
        ids = torch.zeros(532, dtype=torch.long)
        pos = torch.arange(len(ids)).repeat(3, 1)
        for a, offset in ((3, 3), (267, 27)):
            pos[:, a:a+256] = offset + torch.stack((grid*0, grid//16, grid%16))
        encoded = ids, pos, [(0, 3), (259, 267), (523, 532)], [1, 2], None
        host = SimpleNamespace(device="cpu", n=256, text=SimpleNamespace(encode=lambda *_: encoded),
                               model=SimpleNamespace(get_input_embeddings=lambda: (
                                   lambda t: torch.zeros(1, 3584, dtype=torch.bfloat16).expand(len(t), -1))))

        def inject(z, extra):
            v = z.clone()
            v[:, :8] = extra
            return v

        ref = lru_cache(maxsize=120)(load)
        summary = defaultdict(list)
        with (out/"audit.jsonl").open("x") as stream:
            for row in rows:
                pair = Routes(load(row["query"], row["qsha"]), [ref(row["ref"], row["rsha"])])
                for k in (16, 64):
                    slots = make_slots(pair, "wide", k, [16])
                    self.assertEqual(slots[1]["idx"].tolist(), row[f"idx{k}"])
                    add_evidence(pair, slots[1], "map")
                    packed = Host.pack(host, slots, dict(prompt="", letters=["A", "B"]), inject)
                    for policy in POLICIES:
                        meta = check(self, packed, slots, policy)
                        stats = movement(meta)
                        summary[k, policy].append(stats)
                        print(json.dumps(dict(key=row["query"], k=k, stats=stats, meta=meta),
                                         allow_nan=False, separators=(",", ":")), file=stream)
        for (k, name), vals in summary.items():
            report = {"k": k, "policy": name, "n": len(vals),
                      "unchanged": sum(v["moved"] == 0 for v in vals)}
            for field in vals[0]:
                valid = [v[field] for v in vals if v[field] is not None]
                report[field] = statistics.mean(valid)
                report[field+"_n"] = len(valid)
            print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
