"""Synthetic, in-memory D139i evidence and shard tests."""
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import depth_plan as plan
import depth_source as ds


def fixture(product="bottle"):
    samples = {}
    streams = {tag: [] for tag in plan.PARENTS}
    for i, role in enumerate(("A", "calibration")):
        sid = "image-"+str(i)
        stamp = dict(id=sid, role=role, sha256=str(i)*64)
        samples[sid] = dict(**stamp, dataset="MVTec", product=product)
        prompt = dict(**stamp, visual_hash=str(i+2)*64, position_hash_full="4"*64, ids_hash="5"*64,
                      mask_hash="6"*64, grid=[24, 24], n=576, text_rows=37)

        def item(arm, branch, action, order, pos, **extra):
            return dict(**prompt, arm=arm, branch=branch, action=action, order=order,
                        selected=sorted(order), position_hash=pos*64, score=1., yes=-1., no=-2.,
                        steps=len(order), k=len(order) or 576, **extra)

        branch = ("H", "L")[i]
        streams["R01"].append(item("Full", "single", "Full", [], "4"))
        for step, (side, action) in enumerate(ds.ACTIONS.items()):
            order = list(reversed(range(192*step, 192*(step+1))))
            streams["R01"].append(item(action, "single", action, order, str(step+7)))
            if side == branch:
                streams["R69"].append(item("r69_mad", side, action, order.copy(), str(step+7),
                       tracks={action:192}, signals=dict(pool=2.-i, cut=2.),
                       gate_arm="r66_typical_uen_mad", bank_signature="a"*64, fit_sha="b"*64))
        n = 12 if product == "toothbrush" else 16
        streams["R03"].append(item("ag_random_16", "single", "ag", list(reversed(range(384,576))),
                                   "9", r=.5, original_r=.5, search_n=n, risk_n=n, bank_signature="c"*64))
    streams["R01"].reverse()
    streams["R03"].reverse()
    return samples, streams


def lookup(rows, ids):
    payload = b"".join(json.dumps(r).encode()+b"\n" for r in rows)
    with patch.object(Path, "open", return_value=io.BytesIO(payload)):
        return ds.load(Path("/synthetic/choices.jsonl"), ids)


class DepthEvidence(unittest.TestCase):
    def test_config_and_selection(self):
        cfg = ds.config()
        self.assertEqual(cfg["parents"], ["R01", "R69", "R03"])
        self.assertEqual(cfg["pred"], cfg["parents"])
        self.assertEqual(json.loads(json.dumps(cfg)), cfg)
        inputs, sources = fixture()
        records = ds.build(inputs, sources)
        self.assertEqual(records.keys(), inputs.keys())
        self.assertEqual(lookup(records.values(), {"image-1"}), {"image-1":records["image-1"]})
        for i, branch in enumerate(("H", "L")):
            row = records[f"image-{i}"]
            self.assertEqual(set(row), {*ds.COMMON, "layouts"})
            self.assertEqual(set(row["layouts"]), {"R", "A", "F"})
            self.assertEqual(row["layouts"]["R"]["branch"], branch)
            for name, q in row["layouts"].items():
                self.assertEqual(set(q), set(ds.FIELDS))
                self.assertEqual(q["arm"], plan.LAYOUTS[name])
                if name == "F":
                    self.assertEqual((q["order"], q["selected"]), ([], []))
                else:
                    self.assertEqual(q["order"], q["selected"][::-1])
                    for k in (48, 96, 144):
                        self.assertNotEqual(sorted(q["order"][:k]), q["selected"][:k])

    def test_equal_sets_allow_different_order(self):
        samples, streams = fixture("toothbrush")
        a, r = streams["R03"][1], streams["R69"][0]
        a.update(order=r["selected"].copy(), selected=r["selected"].copy(), position_hash=r["position_hash"])
        ds.build(samples, streams)
        a.update(no=-3., score=2.)
        with self.assertRaises(ValueError):
            ds.build(samples, streams)

    def test_origin_mismatch(self):
        for tag, field, value in [
                ("R03", "risk_n", 12), ("R03", "action", "ag_random_16"),
                ("R03", "r", .1), ("R03", "visual_hash", "e"*64),
                ("R03", "ids_hash", "f"*64), ("R03", "sha256", "d"*64),
                ("R69", "signals", dict(pool=1., cut=2.)), ("R69", "tracks", None),
                ("R69", "branch", "L"), ("R69", "score", float("inf")),
                ("R69", "order", list(range(192))), ("R01", "mask_hash", "d"*64)]:
            with self.subTest(tag=tag, field=field):
                samples, streams = fixture()
                streams[tag][0][field] = value
                with self.assertRaises(ValueError):
                    ds.build(samples, streams)
        for tag in plan.PARENTS:
            samples, streams = fixture()
            streams[tag].append(streams[tag][0])
            with self.assertRaises(ValueError):
                ds.build(samples, streams)
            streams[tag] = streams[tag][1:-1]
            with self.assertRaises(ValueError):
                ds.build(samples, streams)

    def test_index_errors(self):
        rows = list(ds.build(*fixture()).values())
        with self.assertRaises(ValueError):
            lookup(rows, {"absent"})
        with self.assertRaises(ValueError):
            lookup(rows+rows, {"image-0"})
        with self.assertRaises(ValueError):
            ds.load("relative.jsonl", set())
        for layout, key, value in [
                ("F", "selected", [0]), ("F", "position_hash", "8"*64),
                ("A", "selected", [1]*192), ("A", "order", [576]*192),
                ("R", "selected", [False, *range(1,192)]), ("R", "order", [191]*192),
                ("R", "score", 2.), ("R", "branch", "L"), ("A", "label", 0)]:
            with self.subTest(key=key):
                row = json.loads(json.dumps(rows[0]))
                row["layouts"][layout][key] = value
                with self.assertRaises(ValueError):
                    lookup([row], {row["id"]})


if __name__ == "__main__":
    unittest.main()
