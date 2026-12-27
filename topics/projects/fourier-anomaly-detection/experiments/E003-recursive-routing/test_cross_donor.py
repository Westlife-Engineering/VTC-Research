"""CPU-only synthetic G48 checks. No study inputs or fitted values are loaded."""

import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

import cross_donor as g


def group():
    result = {}
    for action in (g.bi.LOW, g.bi.HIGH):
        row = dict.fromkeys(g.bi.SOURCE, 0)
        row.update(arm=action, action=action, steps=192, visual_hash="visual", id="id")
        result[action] = row
    return result


def synthetic_support():
    rng = np.random.default_rng(48)
    n = 12
    order = rng.permutation(n).tolist()
    pairs = rng.random((n, n, 576), dtype=np.float32)
    taps = rng.random((3, n, n, 2304), dtype=np.float32)
    i = np.arange(n)
    pairs[i, i] = 2
    taps[:, i, i] = np.inf
    taps[:, order[0], order[8]] = 0
    normal = np.empty((n, 4, 576), dtype=np.float32)
    normal[:, 0] = pairs.min(1)
    normal[:, 1:] = taps.min(2).reshape(3, n, 576, 4).max(3).transpose(1, 0, 2)
    return normal, pairs, taps, order


class CrossDonorTest(unittest.TestCase):
    def test_crossed_corners(self):
        order = list(reversed(range(12)))
        sim = np.zeros((12, g.maps.WIDTH), dtype=np.float32)
        # A different donor supplies each corner. Only the ninth image can
        # lower the worst corner, and it is outside every eight-image prefix.
        for corner, donor in enumerate(order[:4]):
            sim[donor, 576 + corner] = 1.
        sim[order[8], 576:580] = .5
        full, data = g.online(sim, order)
        self.assertEqual(full[1, 0], 0.)
        self.assertEqual(data[g.FULL_J][1, 0], .5)
        for arm, parent in g.SPECS.items():
            self.assertEqual(data[parent][1, 0], 0.)
            self.assertEqual(data[arm][1, 0], 1.)
            np.testing.assert_array_equal(data[arm][0], full[0])
        np.testing.assert_array_equal(data[g.ARMS[0]], data[g.OLD_J])

    def test_support_rules(self):
        normal, pairs, taps, order = synthetic_support()
        values, selections = g.support(normal, pairs, taps, order)
        old = g.dm.support(normal, taps, order)
        for key in (g.FULL_J, g.OLD_J, g.q.WITNESS):
            np.testing.assert_array_equal(values[key], old[key])
        self.assertTrue(np.all(values[g.OLD_J][order[0], 1:] > 0))
        self.assertTrue(np.all(values[g.ARMS[0]][order[0], 1:] == 0))
        for j in range(len(order)):
            chosen = g.q.choose(pairs[j], order, omit=j)
            for arm, parent in g.SPECS.items():
                keep = selections[parent][j]
                self.assertNotIn(j, keep)
                self.assertEqual(len(set(keep)), 8)
                self.assertEqual(keep, chosen[parent].tolist())
                sub = taps[:, j][:, keep].reshape(3, 8, 576, 4)
                np.testing.assert_array_equal(values[parent][j, 1:], sub.min(1).max(-1))
                np.testing.assert_array_equal(values[arm][j, 1:], sub.max(-1).min(1))
                np.testing.assert_array_equal(values[arm][j, 0], normal[j, 0])

    def test_six_witnesses_and_roles(self):
        normal, pairs, taps, order = synthetic_support()
        support, _ = g.support(normal, pairs, taps, order)
        fitted = {a: g.ref.estimate(x) for a, x in support.items()}
        anchors = {b: g.ref.estimate(normal[:, idx, :]) for b, idx in g.ref.bg.KEEP.items()}
        rng = np.random.default_rng(480)
        sim = rng.uniform(-1.001, 1.001, (len(order), g.maps.WIDTH)).astype(np.float32)
        full, previous, selected, _, d = g.q.online(sim, order)
        _, old, _ = g.dm.online(sim, order)
        rows = group()
        settings = {"sim/p": (anchors, order, fitted)}
        gates = {b: g.ref.emit(f"b6_{b}_bin", full[list(idx)], anchors[b], rows)
                 for b, idx in g.ref.bg.KEEP.items()}
        controls = {a: g.ref.emit(a, old[a], fitted[a], rows) for a in (g.OLD_J, g.FULL_J, g.q.WITNESS)}
        parents = {a: g.ref.emit(a, previous[a], fitted[a], rows) for a in g.SPECS.values()}
        row = dict(key="sim/p", visual="visual", support_index=None, n=len(order), maps=g.gate.sha_array(full))
        summary = g.Summary()
        summary.observe(("sim", "p", "support", "support"), normal[0],
                        {a: x[0] for a, x in support.items()}, anchors["p"], fitted)
        for role in ("A", "calibration"):
            item = dict(dataset="sim", product="p", role=role, id="id", label=0)
            args = item, rows, gates, row, sim, settings, controls, parents
            results = g.derive(*args, summary)
            self.assertEqual([x["arm"] for x in results], g.ARMS)
            for out in results:
                a = out["arm"]
                expected = full.copy()
                expected[1:] = g.dm.company(d[selected[g.SPECS[a]]])["joint"]
                self.assertEqual(out, g.ref.emit(a, expected, fitted[a], rows))
        gate_rows, cell_rows = summary.records()
        self.assertEqual({r["role"] for r in gate_rows}, {"A", "calibration", "support"})
        self.assertEqual(len(gate_rows), 9)
        self.assertEqual(len(cell_rows), 54)
        for r in cell_rows:
            self.assertEqual(r["cells"], 576 if r["field"] == "grid" else 2)
            self.assertAlmostEqual(r["joint_rise"], r["independent_rise"] + r["parent_rise"])
        for record in (*controls.values(), *parents.values()):
            for key in ("maps_sha", "score", "signals"):
                with patch.dict(record, {key: "changed"}), self.assertRaises(AssertionError):
                    g.derive(*args, g.Summary())

    def test_registry_lineage(self):
        runs = {tag: (NS(name="run"+tag), {"config": {}}, {"receipt": tag+"-ok"}, [])
                for tag in g.PARENTS}
        runs["D01"][1]["config"]["seed"] = 42
        for tag, names, arms, program in (("G42", g.dm.PARENTS, g.dm.ARMS, "donor_match.py"),
                                          ("G45", g.q.PARENTS, g.q.ARMS, "query_library.py")):
            runs[tag][1].update(parents=["run"+x for x in names], receipts={x: x+"-ok" for x in names},
                                samples={}, config=dict(program=program, arms=arms, pred=g.PRED, parents=names))
        cfg = dict(name="G48", kind="replay", parents=g.PARENTS, pred=g.PRED, arms=g.ARMS,
                   maps="Q09", samples=g.SAMPLES, outputs=g.OUTPUTS)
        state = dict(config=cfg, samples={}, parents=["run"+x for x in g.PARENTS],
                     receipts={x: x+"-ok" for x in g.PARENTS})
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""), patch.object(g, "info", side_effect=runs.get):
            self.assertEqual(g.registry(state), runs)
            with patch.dict(runs["G45"][1]["receipts"], G42="stale"), self.assertRaises(AssertionError):
                g.registry(state)


if __name__ == "__main__":
    unittest.main()
