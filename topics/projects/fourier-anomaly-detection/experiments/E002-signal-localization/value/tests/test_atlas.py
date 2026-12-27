"""Synthetic fixtures only. All CSVs live in a private temporary directory."""

import csv
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from value import atlas


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (gzip.open if path.suffix == ".gz" else open)(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _panel(study, methods):
    """One A2 class at 100%, three at 0%, and all Real classes at 50%."""
    raw = {k: [] for k in atlas._paths(study)}
    for arm in "LMHN":
        for method, family in methods.items():
            ref = family if family in ("K4", "K16") else "main"
            key = dict(arm=arm, method=method)
            metrics = {k: 0.1 for k in atlas._METRICS}
            metrics.update({k: 1 for k in atlas._COUNTS})
            metrics.update(coverage=.375, miss=.625, ap="", empty_images=0)
            cost = dict(p50_ms=3.2, p95_ms=5.6)
            meta = cost if study == "P2b" else dict(ref=ref)
            raw["main"].append(dict(**key, **meta, family=family, role="control", **metrics))
            if family == "geometry":
                continue
            for db, categories in atlas._CLASSES.items():
                for c in categories:
                    value = .5 if db == "real" else float(c == "vial")
                    info = dict(**key, db=db, category=c)
                    if study != "P2b":
                        info.update(ref=ref, area="10", hot="1.0")
                    row = {**info, **metrics, "coverage": value, "miss": 1 - value}
                    raw["classes"].append(row)
                    if study != "P2b":
                        raw["classes"].append({**row, "area": "20", "coverage": 0})
            if study == "P2b":
                pooled = dict(**key, **cost, platform="gpu41/RTX3090/FP32/GPU-id",
                              category="all", db="all", ref="main", repeats=40, samples=10)
                raw["timing"] += [pooled, {**pooled, "category": "rice", "db": "a2", "p50_ms": 1}]
            elif "timing" in raw:
                raw["timing"].append(dict(**key, **cost, family="bank", gpu="3",
                                          platform="cuda", calls=40, samples=10))
        if "controls" in raw:
            pair = dict(arm=arm, method="Q11", control="Q19", status="eligible",
                        candidate_mean=.375, opponent_mean=.375, delta=0, ci_low=-.1, ci_high=.2,
                        miss=0, a2=0, real=0, without_vial=0, worst_omission=0, gated_coverage=0,
                        false_open=0, paired_groups=42, group_increased=11, group_decreased=12,
                        change_groups=23, group_tied=19, better_classes=3, worse_classes=3,
                        omitted_at_min="vial", bootstrap_valid=2000, miss_lo=-.1, miss_hi=.1,
                        first=0, region_miss=0, tiny_open=0, a2_miss=0, a2_gated=0,
                        real_miss=0, real_gated=0, gated_coverage_lo=-.1, gated_coverage_hi=.1,
                        false_open_lo=-.1, false_open_hi=.1, gated_actual=0,
                        interval_positive=False, both_positive=False, fixed_support=False,
                        miss_not_higher=True, gated_conditions=False, gated_support=False, focal=False)
            raw["controls"] += [pair, {**pair, "control": "Q11"}]
    return raw


class AtlasTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = patch.object(atlas, "_ROOT", Path(temp.name))
        root.start()
        self.addCleanup(root.stop)

    def build(self, **panels):
        for study, raw in panels.items():
            for key, path in atlas._paths(study).items():
                _write(path, raw[key])
        with patch.object(atlas, "_STUDIES", tuple(panels)):
            return atlas.build()

    def test_full_original_and_extra_timing_blocks(self):
        base = _panel("P2b", {**{f"Q{i:02}": "Q" for i in range(1, 25)},
                              **{f"R{i:02}": "R" for i in range(1, 9)}})
        extra = _panel("extension", dict(Q19="Q", K4Near="K4", gt="geometry"))
        extra["timing"].append({**extra["timing"][0], "family": "hybrid_test",
                                "gpu": "5", "platform": "hybrid", "p50_ms": 1.0})
        tables = self.build(P2b=base, extension=extra)
        rows = tables["atlas"]
        self.assertEqual(len(rows), 128 + 8)
        self.assertEqual(len(tables["atlas_class"]), len(rows) * 7)
        self.assertEqual(len(tables["atlas_timing"]), len(rows) + 1)
        self.assertEqual(rows[0]["a2_coverage"], .25)
        self.assertEqual(rows[0]["real_coverage"], .50)
        self.assertEqual(rows[0]["without_vial_coverage"], .25)
        self.assertEqual(rows[0]["without_vial_miss"], .75)
        self.assertIsNone(rows[0]["ap"])
        self.assertEqual(rows[0]["p50_ms"], 3.2)
        self.assertEqual(rows[0]["calls"], 40)
        self.assertEqual(rows[0]["gpu"], "GPU-id")
        self.assertEqual(rows[24]["normal_refs"], 1)
        self.assertEqual(rows[24]["reference_arm"], "L")
        self.assertIsNone(rows[128]["p50_ms"])
        self.assertEqual(rows[128]["timing_rows"], 2)
        self.assertEqual(rows[129]["normal_refs"], 4)
        self.assertNotEqual(rows[0]["cohort"], rows[129]["cohort"])

    def test_archived_contrasts_and_model_boundaries(self):
        methods = dict(Q11="Q", Q19="Q")
        tables = self.build(frequency=_panel("frequency", methods),
                            harmonics=_panel("harmonics", methods),
                            regrid=_panel("regrid", dict(Raw="regrid", DctJoin="regrid")))
        controls = tables["atlas_controls"]
        self.assertEqual(len(controls), 8)
        self.assertEqual({r["control"] for r in controls}, {"Q19"})
        self.assertEqual({r["host"] for r in controls}, {"gpu39", "gpu41"})
        self.assertTrue(all(r["fixed_support"] is False for r in controls))
        self.assertTrue(all(r["miss_not_higher"] is True for r in controls))
        self.assertTrue(all(r["omitted_at_min"] == "vial" for r in controls))
        model = tables["atlas"][-2:]
        self.assertEqual([r["query"] for r in model], ["E001_block16", "E001_block16+RGB"])
        self.assertTrue(all(r["arm"] == "N" and r["reference_arm"] == "M"
                            and r["timing_rows"] == 0 and r["p95_ms"] is None for r in model))

    def test_mixed_timing_pool_and_different_reference_arm(self):
        rows = [dict(arm="H", method=m, ref="main", db="all", category="all",
                     platform="host/gpu", samples=8, repeats=32, p50_ms=ms, p95_ms=ms+1)
                for m, ms in [("Q08", 8), ("Q08_b1", 6)]]
        path = atlas._paths("P2b")["timing"]
        _write(path, rows)
        a=atlas._timings("P2b", path, {("H","Q08"):rows[0]})
        b=atlas._timings("P2b_controls", path, {("H","Q08_b1"):rows[1]})
        self.assertEqual(list(a), [("H","Q08")])
        self.assertEqual(list(b), [("H","Q08_b1")])
        self.assertEqual(b["H","Q08_b1"][0]["p50_ms"], 6)
        _write(path, [*rows, rows[1]])
        with self.assertRaisesRegex(ValueError, "repeated timing"):
            atlas._timings("P2b_controls", path, {("H","Q08_b1"):rows[1]})
        meta=atlas._identity("P2b_M", dict(arm="H", method="R01", family="R", ref="M", role="reference"))
        self.assertEqual((meta["arm"],meta["normal_refs"],meta["reference_arm"]),("H",1,"M"))

    def test_invalid_support(self):
        for mutate, error in [
            (lambda d: d["main"].pop(), "incomplete"),
            (lambda d: d["classes"].pop(0), "class support"),
            (lambda d: d["classes"][0].update(ref="K4"), "reference"),
            (lambda d: d["classes"].append(d["classes"][0]), "duplicate class"),
            (lambda d: d["classes"][0].update(coverage=1), "macro coverage"),
            (lambda d: d["timing"].append(d["timing"][0]), "repeated timing"),
            (lambda d: d["controls"][0].update(candidate_mean=.8), "comparison support"),
        ]:
            with self.subTest(error=error):
                raw = _panel("frequency", dict(Q11="Q", Q19="Q"))
                mutate(raw)
                with self.assertRaisesRegex(ValueError, error):
                    self.build(frequency=raw)
