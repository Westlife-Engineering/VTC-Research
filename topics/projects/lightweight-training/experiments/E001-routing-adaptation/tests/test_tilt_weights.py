"""CPU-only DScale10 checks, including an independent optimality certificate."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from lt import tilt_weights as tw

PATH = tw.ROOT/"manifests/scale_new_2304.jsonl"


class Locks(unittest.TestCase):
    def test_bad_inputs(self):
        for mode in ("", None, "new", "SOFTEN"):
            with self.assertRaisesRegex(ValueError, "tilt mode"):
                tw.weights(mode)
        with patch.object(Path, "read_bytes", return_value=b"{}\n"):
            with self.assertRaisesRegex(ValueError, "training manifest"):
                tw.weights("soften")


@unittest.skipUnless(PATH.is_file(), "requires locked training manifest")
class Tilt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = PATH.read_bytes()
        assert sha256(raw).hexdigest() == tw.MANIFEST_SHA256
        rows = [json.loads(line) for line in raw.splitlines()[-768:]]
        cls.product = [r["category"] for r in rows]
        cls.ref = [r["support_view_ids"][0] for r in rows]
        cls.state = [r["visibility"] for r in rows]
        cls.visible = [s == "visible" for s in cls.state]
        names = sorted(set(cls.product))
        high = dict(zip(names, tw.pd.split(names)))
        cls.h = [bool(high[p]) for p in cls.product]
        cls.soft = tw.weights("soften")
        cls.sharp = tw.weights("sharpen")
        cls.a = [int((v-1)/.75) for v in cls.soft]

    def test_stream(self):
        rows = [json.loads(line) for line in PATH.read_bytes().splitlines()]
        cfg = dict(routes=["global", "div", "pool"], k=64, slots=[0], fields=["vis", "type", "loc"])
        order = tw.sf.learn.stream(rows, cfg)[1536:]
        self.assertEqual(tw.content(order), tw.ORDER_SHA256)
        for s, expected in (("visible", [-7,7,0]), ("normal", [7,-7,0]), ("invisible", [0,0,0])):
            self.assertEqual([sum(self.a[i] for i in range(j,768,3) if self.state[i] == s)
                              for j in range(3)], expected)

    def test_fail_closed(self):
        with patch.object(tw.fit, "ROUTES", ["div", "global", "pool"]):
            with self.assertRaisesRegex(ValueError, "training order"):
                tw.weights("soften")
        with patch.object(tw, "ACTIVE", tw.ACTIVE[1:]):
            with self.assertRaisesRegex(ValueError, "tilt direction"):
                tw.weights("soften")
        with patch.dict(tw.WEIGHT_SHA256, soften="0"*64):
            with self.assertRaisesRegex(ValueError, "tilt weights"):
                tw.weights("soften")

    def test_opposite(self):
        for w in self.soft, self.sharp:
            self.assertIsInstance(w, tuple)
            self.assertEqual(Counter(w), {.25:82, 1.:604, 1.75:82})
            self.assertTrue(all(type(v) is float for v in w))
            self.assertEqual([sum(w[j::3]) for j in range(3)], [256]*3)
            self.assertEqual(sum(v for i,v in enumerate(w) if self.h[i]), 351)
        for i in range(768):
            self.assertEqual(self.soft[i]+self.sharp[i], 2)
            if self.a[i]:
                self.assertEqual(self.a[i] < 0, self.h[i] == self.visible[i])
        self.assertEqual([sum(w[i] for i in range(768) if self.visible[i] and self.h[i])
                          for w in (self.soft, self.sharp)], [275.25,336.75])

    def test_coverage_bounds(self):
        capacity = Counter()
        possible = changed = 0
        for b in range(0,768,8):
            cap = 0
            for s in ("visible","normal","invisible"):
                ids = [i for i in range(b,b+8) if self.state[i] == s]
                self.assertEqual(sorted(self.soft[i] for i in ids), sorted(self.sharp[i] for i in ids))
                h = sum(self.h[i] for i in ids)
                n = min(h,len(ids)-h)
                capacity[s] += n
                cap += n
            possible += cap > 0
            changed += any(self.a[b:b+8])
        self.assertEqual(capacity, dict(visible=66,normal=40,invisible=1))
        self.assertEqual(changed, possible)
        self.assertEqual(changed, 71)
        # H totals require equal numbers of visible and negative pairs.
        self.assertEqual(sum(map(abs,self.a)), 4*min(capacity["visible"],capacity["normal"]+capacity["invisible"]))

    def test_residual_cost(self):
        # Only visible pairs can still vary after maximizing coverage. Send 41 units
        # H -> product -> reference -> batch in/out -> reference -> product -> L.
        # Route prices cancel on every feasible alternative. A residual graph with
        # no negative cycle certifies minimum cost even after relaxing route balance.
        edges = []
        def arc(u,v,cost,reverse=False):
            edges.append((v,u,-cost) if reverse else (u,v,cost))

        for b in range(0,768,8):
            ids = [i for i in range(b,b+8) if self.visible[i]]
            h = sum(self.h[i] for i in ids)
            used = sum(abs(self.a[i]) for i in ids)//2
            lower = int(0 < h < len(ids) and not any(self.a[i] for i in range(b,b+8) if not self.visible[i]))
            if used < min(h,len(ids)-h):
                arc((b,True),(b,False),0)
            if used > lower:
                arc((b,False),(b,True),0)
            for i in ids:
                u,v = self.ref[i],(b,self.h[i])
                if not self.h[i]:
                    u,v = v,u
                price = (2002,4,0)[i%3] * (-1 if self.h[i] else 1)
                arc(u,v,price,bool(self.a[i]))

        for labels,scale,expected in ((self.product,1000,52),(self.ref,1,166)):
            square = 0
            for key in sorted(set(labels)):
                ids = [i for i,x in enumerate(labels) if x == key]
                i = ids[0]
                u = self.h[i] if labels is self.product else self.product[i]
                u,v = (u,key) if self.h[i] else (key,u)
                used = sum(abs(self.a[j]) for j in ids if self.visible[j])
                delta = used - sum(abs(self.a[j]) for j in ids if not self.visible[j])
                square += delta**2
                arc(u,v,scale*(2*delta+1))
                if used:
                    arc(v,u,scale*(1-2*delta))
            self.assertEqual(square, expected)

        dist = dict.fromkeys({k for u,v,c in edges for k in (u,v)},0)
        for _ in range(len(dist)):
            old = dist.copy()
            for u,v,c in edges:
                dist[v] = min(dist[v],dist[u]+c)
            if dist == old:
                break
        else:
            self.fail("negative cycle in residual network")
