"""Synthetic CPU coverage of F6 scoring, independent calibration and refits."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from e002 import inc_geom_fuse as g

ARM = "late24.pool"


def example(prefix, batches):
    pairs, tables = {}, {}
    for b in range(batches):
        for j in range(18):
            pid = f"{prefix}/{b}/{j:02d}"
            pairs[pid] = dict(product=str(j), camera="c", bin="larger", code="HS", batch=str(b),
                              support={"R1":"a", "R2":"b"})
            for s, sup in enumerate(g.SUPPORTS):
                for k, name in enumerate((*g.GEOM, ARM)):
                    tables.setdefault((sup, name), {})[pid] = (j*b+k+1., j+100*b+s+k*j*j)
    return pairs, tables


class GeometryTests(unittest.TestCase):
    def test_top4(self):
        class Field:
            def __init__(self, a):
                self.numpy = lambda: np.array(a)
        layer = dict(g=Field([.8, .7, .6, .5, .5]), f_local=dict(worst=Field([0]*5)),
                     f_global=dict(dev=Field([.8, .7, .6, .5, .9]),
                                   distances=Field([[.8], [.7], [.6], [.5], [.500001]])))
        r = g.top4(layer)
        self.assertEqual((r["overlap"], r["g_cells"]), (3, [0,1,2,3]))
        self.assertAlmostEqual(r["global16"], .75)
        layer["g"] = Field([.9, .7, .6, .5, .5])
        with self.assertRaises(ValueError):
            g.top4(layer)

    def test_raw_ties_and_z(self):
        train = np.arange(170.)[:,None]
        val, cuts, _, _ = g.fit(train, np.array([[[152.],[161.]]]))
        self.assertEqual(cuts, dict(t10=152., t5=161.))
        self.assertFalse(val[0,0] > cuts["t10"])
        x = np.array([[1.,2.,2.], [3.,6.,6.]])
        np.testing.assert_array_equal(g.fit(x, x)[0], [-3.,3.])
        with self.assertRaises(ValueError):
            g.fit(x*0, x)

    def test_held_product_exclusion_and_support(self):
        pairs, tables = example("Y", 4)
        prior, old = example("X", 2)
        before, _ = g.evaluate(pairs, tables, [ARM], (prior, old))
        def get(rows, policy):
            return [r for r in rows if r["method"]=="m+g16" and r["product"]=="2" and r["policy"]==policy]
        for key in old:
            for pid in old[key]:
                v,n = old[key][pid]
                old[key][pid] = (1e6, 1e6 if prior[pid]["product"]=="2" else n)
        after, folds = g.evaluate(pairs, tables, [ARM], (prior, old))
        self.assertEqual(get(before, "frozen"), get(after, "frozen"))
        self.assertEqual(len({r["t10"] for r in get(before, "frozen") if r["support"]=="R2"}), 1)
        tables["R1", "g16"]["Y/0/05"] = (33., 1e6)
        changed, _ = g.evaluate(pairs, tables, [ARM], (prior, old))
        self.assertEqual(get(before, "frozen"), get(changed, "frozen"))
        diff = [(a["batch"],a["support"]) for a,b in zip(get(after,"batch"),get(changed,"batch")) if a!=b]
        self.assertEqual(diff, [("0","R1")])
        self.assertEqual({r["n_fit"] for r in folds}, {17,34})
        del pairs["Y/1/02"]
        with self.assertRaises(ValueError):
            g.evaluate(pairs, tables, [ARM])

    def test_paired_counts_and_bootstrap(self):
        pairs, tables = example("Y", 2)
        rows, folds = g.evaluate(pairs, tables, [ARM], example("X", 1))
        summary = list(g.summarize(rows))
        ci = list(g.intervals(rows, folds, [ARM], 10, 42))
        self.assertEqual(len(ci), 16)
        for r in ci:
            self.assertEqual(r["count"]-r["ref_count"], r["add"]-r["drop"])
            main, = [t for t in summary if t["axis"]=="all" and
                     all(t[k]==r[k] for k in ("method","arm","support","policy"))]
            self.assertEqual(main[r["metric"]], r["count"])
        with self.assertRaises(ValueError):
            list(g.intervals(rows+[next(r for r in rows if r["method"]=="m+g16")], folds, [ARM], 10, 42))
        next(r for r in rows if r["method"]=="m+g16")["hit10"] ^= 1
        with self.assertRaises(ValueError):
            list(g.intervals(rows, folds, [ARM], 10, 42))


    def test_frozen_files_and_isolation(self):
        old, values = example("X", 1)
        new, _ = example("Y", 2)
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            data = root/"dataset/data"
            data.mkdir(parents=True)
            items = []
            for i,p in old.items():
                p["pair_id"] = i
                for role in ("normal","visible"):
                    view = i+role
                    p[role] = dict(view_id=view, group_id=view, area_bin=p["bin"])
                    items.append(dict(pair_id=i, view_id=view, role=role, product=p["product"], camera=p["camera"],
                                      group_id=view, defect_code=p["code"]))
            lock = []
            for name, rows in (("items", items), ("pairs", old.values())):
                file = data/(name+".jsonl")
                file.write_text("".join(json.dumps(r)+"\n" for r in rows))
                lock.append(g.f.sha(file.read_bytes())+" "+file.name)
            manifest = data/"MANIFEST.sha256"
            manifest.write_text("\n".join(lock)+"\n")
            table = root/"inputs.csv"
            with table.open("w", newline="") as stream:
                w = csv.writer(stream)
                w.writerow(("support","key","pair_id","support_view","v","n"))
                for (s,k), tab in values.items():
                    for i,(v,n) in tab.items():
                        w.writerow((s,k,i,old[i]["support"][s],v,n))
            audit = dict(schema=g.SCHEMA, frozen=None, root=str(root), manifest=g.f.sha(manifest.read_bytes()),
                         sha={"inputs.csv":g.f.sha(table.read_bytes())})
            (root/"audit.json").write_text(json.dumps(audit))
            self.assertEqual(g.restore(root, new, set(), values, {})[1], values)
            with self.assertRaises(ValueError):
                g.restore(root, new, {items[0]["group_id"]}, values, {})
            with self.assertRaises(ValueError):
                g.restore(root, old, set(), values, {})
            table.write_text(table.read_text()+"\n")
            with self.assertRaises(ValueError):
                g.restore(root, new, set(), values, {})


if __name__ == "__main__":
    unittest.main()
