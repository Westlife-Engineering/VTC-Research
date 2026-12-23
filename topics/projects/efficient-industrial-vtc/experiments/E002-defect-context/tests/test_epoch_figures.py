"""Cross-check plotting inputs against their paired margins, using synthetic records."""
from __future__ import annotations

import importlib.util
import unittest


def tables():
    import epoch_figures as graph
    data = {k: [] for k in graph.TABLES}
    for h, e, k in (*graph.ARMS, graph.FULL):
        base = dict(head=h, epoch=e, k=k, scope="all")
        data["binary_metrics"].append(dict(base, phase="first", pairs=96, tp=60, fp=12, tpr=.625, fpr=.125,
                                            accuracy_tau=.75, accuracy_strict=0, accuracy_tolerant=.6,
                                            auroc=.78, ap=.76, pair_order=.75))
        if h == "full":
            continue
        base.update(contrast="full", ref_k=576, ref_head="full", ref_epoch=0)
        data["grid"].append(dict(base, visibility="visible", n=96, ref_hit=1., ref_recall=1., ref_area=1.,
                                 hit=.9, recall=.55, area=.76))
        for (vis, kind, rule), (_, n) in graph.TASKS.items():
            count = 60 if vis == "visible" else 12
            row = dict(base, visibility=vis, kind=kind, rule=rule, n=n, events=count, ref_events=count)
            data["answers"].append(row)
            if e == 140:
                data["late"].append(dict(row, contrast="late", ref_head=h, ref_epoch=20, ref_k=k,
                                         plus=3, minus=3, delta=0., delta_lo=-.05, delta_hi=.05, p=1., p_holm=1.))
    return data


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "requires the CPU plotting environment")
class EpochFigureTest(unittest.TestCase):
    def test_population(self):
        import epoch_figures as graph
        values, late = graph.prepare(tables())
        self.assertEqual((len(values), len(late)), (25, 24))
        self.assertIn(("global", 9, 72), values)
        self.assertNotIn(("global", 7, 72), values)
        self.assertAlmostEqual(values[graph.FULL]["location"], 60/86)

    def test_wrong_population_and_mixed_measurements(self):
        import epoch_figures as graph
        for name, changed in (("binary_metrics", {"tp": 1}), ("grid", {"n": 95}),
                              ("late", {"plus": 0}), ("late", {"ref_epoch": 4}),
                              ("answers", {"ref_events": 20}), ("binary_metrics", {"auroc": float("nan")})):
            with self.subTest(name=name, changed=changed), self.assertRaises(ValueError):
                data = tables()
                data[name][0].update(changed)
                graph.prepare(data)

    def test_missing_or_repeated_observation(self):
        import epoch_figures as graph
        for name in ("answers", "late", "grid", "binary_metrics"):
            data = tables()
            data[name][0] = data[name][1]
            with self.subTest(name=name), self.assertRaises(ValueError):
                graph.prepare(data)
