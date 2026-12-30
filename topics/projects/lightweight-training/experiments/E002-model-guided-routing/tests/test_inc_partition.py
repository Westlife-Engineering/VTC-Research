"""Independent CPU enumeration and audit checks for K3."""
import hashlib
import json
import unittest

import torch

from e002 import inc_partition as k3
from e002.features import TAPS
from e002.inc_rank import agree
from e002.signals import topk_stable


def sample():
    g = torch.Generator().manual_seed(71)
    return dict(z=torch.randn(576, 3584, generator=g).bfloat16(),
                dev=torch.rand(len(TAPS), 576, generator=g))


def independent(order):
    # Explicitly choose one rank from each pair, then count the quadrants.
    rows = []
    for code in range(2048):
        a = [0] + [2*j + ((code >> (j-1)) & 1) for j in range(1, 12)]
        b = [i ^ 1 for i in a]
        delta = [0]*5
        counts = [0]*4
        for half, sign in ((a, 1), (b, -1)):
            for j in half:
                y, x = divmod(order[j], 24)
                counts[2*(y >= 12) + (x >= 12)] += sign
                for t, v in enumerate((23*x, 23*y, x*x, y*y, x*y)):
                    delta[t] += sign*v
        if max(map(abs, counts)) <= 1:
            rows.append((sum(d*d for d in delta), code, a, b))
    return sorted(rows)


class PartitionTests(unittest.TestCase):
    def test_independent_geometry_and_scores(self):
        x, seed = sample(), "72"*32
        routes, meta = k3.partition(x, seed)
        self.assertEqual(tuple(routes), k3.ARMS)
        json.dumps([routes, meta], allow_nan=False)
        dev = x["dev"][TAPS.index(24)]
        order = topk_stable(dev, 24)
        self.assertEqual(routes["top"], sorted(order[:12]))
        self.assertEqual(routes["core"], sorted(topk_stable(agree(x), 12)))
        self.assertEqual(meta["h24_order"], order)
        rows = independent(order)
        keep = rows[:(len(rows)+3)//4]
        self.assertEqual(meta["counts"], dict(all=2048, balanced=len(rows), retained=len(keep)))
        self.assertEqual(k3._candidates(order)[0].tolist(), [r[1] for r in keep])

        unit = torch.nn.functional.normalize(x["z"][order].double())
        full = unit.mean(0)
        def cosine(u):
            return float(torch.cosine_similarity(u.mean(0), full, 0))
        scores = [(cosine(unit[a]) + cosine(unit[b]))/2 for _, _, a, b in keep]
        h = meta["hash"]
        for key in ("side", "split"):
            prefix = "e002/k3/" + key + "/v1/"
            self.assertEqual(h[key+"_sha256"], hashlib.sha256((prefix+seed).encode()).hexdigest())
        side = int(h["side_sha256"], 16) % 2
        ix = int(h["split_sha256"], 16) % len(keep)
        for kind, i in (("near", scores.index(max(scores))), ("far", scores.index(min(scores))), ("hash", ix)):
            sq, code, a, b = keep[i]
            info = meta["split"][kind]
            self.assertEqual((info["id"], info["index"]), (code, i))
            self.assertAlmostEqual(info["cos"], scores[i], places=13)
            self.assertAlmostEqual(info["position_sq"], sq/(12*23**2)**2, places=14)
            for k in (0, 1):
                arm = kind + str(k)
                which = (a, b)[side ^ k]
                cells = sorted(order[j] for j in which)
                self.assertEqual(routes[arm], cells)
                self.assertEqual(len(set(cells)), 12)
                stats = meta["stats"][arm]
                u = unit[which]
                self.assertAlmostEqual(stats["cos"], cosine(u), places=13)
                self.assertAlmostEqual(stats["mean_norm"], float(u.mean(0).norm()), places=13)
                self.assertAlmostEqual(stats["pair_cos"], float((u @ u.T).triu(1).sum()/66), places=13)
                self.assertAlmostEqual(stats["row_norm"], float(x["z"][cells].double().norm(dim=1).mean()))
                self.assertAlmostEqual(stats["h24"], float(dev[cells].double().mean()))
            first, second = [meta["stats"][kind + k]["moments"] for k in "01"]
            for a1, a2, diff in zip(first, second, info["position_delta"]):
                self.assertAlmostEqual(a1-a2, diff, places=14)

    def test_ties_pure_and_same_orientation(self):
        x = dict(z=torch.ones(576, 3584, dtype=torch.bfloat16), dev=torch.ones(len(TAPS), 576))
        seed = "0"*64
        routes, m = k3.partition(x, seed)
        self.assertEqual((routes, m), k3.partition(dict(x, mask=None, truth_semantic="unused"), seed))
        self.assertEqual(routes["top"], list(range(12)))
        self.assertEqual(m["counts"], dict(all=2048, balanced=2048, retained=512))
        self.assertEqual(m["split"]["near"]["index"], 0)
        self.assertEqual(m["split"]["near"], m["split"]["far"])
        self.assertEqual(k3._candidates(list(range(24)))[0].tolist(),
                         [r[1] for r in independent(list(range(24)))[:512]])
        for k in ("near", "far", "hash"):
            self.assertIn(0, routes[k+str(m["hash"]["side"])])
            self.assertEqual(sorted(routes[k+"0"]+routes[k+"1"]), list(range(24)))

    def test_invalid_data(self):
        x, seed = sample(), "a"*64
        for data, s in ((x, "bad"), (dict(x, z=x["z"].float()), seed), (dict(x, dev=x["dev"][:1]), seed)):
            with self.assertRaises(ValueError):
                k3.partition(data, s)
        x["z"].zero_()
        with self.assertRaisesRegex(ValueError, "undefined"):
            k3.partition(x, seed)
        x["dev"][TAPS.index(16), 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            k3.partition(x, seed)

    def test_audit_rejects_changed_order_and_missing_complement(self):
        routes, m = k3.partition(sample(), "f"*64)
        order = m["h24_order"]
        expected = dict(order=order, cells=sorted(order))
        k3._check(routes, m, expected)
        with self.assertRaisesRegex(ValueError, "H24 order"):
            k3._check(routes, m, dict(expected, order=order[::-1]))
        with self.assertRaisesRegex(ValueError, "complementarity"):
            k3._check(dict(routes, far1=routes["far0"]), m, expected)


if __name__ == "__main__":
    unittest.main()
