"""Synthetic CPU fixtures for the W L10 design, independent of W and the model."""
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from e002 import inc_charge_design as d


class ChargeDesign(unittest.TestCase):
    def test_rank_and_roles_ignore_insertion_order_and_singletons(self):
        pairs = {i:dict(product="p", camera="c", code=code)
                 for i, code in zip("uvwxyz", ["Q", "Z", "Z", "A", "A", "A"])}
        expected = {key:sorted(ids, key=lambda i: hashlib.sha256(b"L10-charge-"+i.encode()).digest())[:2]
                    for key, ids in [("A", "xyz"), ("Z", "vw")]}
        for arg in [pairs, dict(reversed(pairs.items()))]:
            groups = d.allocate(arg)
            self.assertEqual(list(groups["p", "c"].items()), list(expected.items()))
        pairs["x"]["camera"] = "other"
        self.assertEqual(d.allocate(pairs)["p", "other"], {})

    def test_score_alignment_and_sign(self):
        pairs = {"p":{"support":{"R1":"a", "R2":"b"}}}
        r1 = dict(key="full.full", pair_id="p", support="R1", support_view="a", v="2", n="4")
        r2 = dict(r1, support="R2", support_view="b", v="7")
        scores = d.separation([r2, dict(r1, key="q16.pool"), r1], pairs)
        self.assertEqual(scores["p"], {"R1":-2., "R2":3.})
        for rows in ([r1], [r1, r1, r2], [r1, dict(r2, support_view="a")], [r1, dict(r2, n="nan")]):
            with self.assertRaises(ValueError):
                d.separation(rows, pairs)

    def test_binary_identity(self):
        v = dict(kind="binary", role="visible", view_id="v", question_id="v::binary", pair_id="p",
                 camera="c", product="o", prompt="ask", stem="s", body="s", prefix="", truth_letter="Yes",
                 max_new_tokens=32, menu={}, options={})
        n = dict(v, role="normal", view_id="n", question_id="n::binary", truth_letter="No")
        items = {"v":v, "n":n}
        d.questions([n, v], items)
        for bad in ([n], [n, v, n], [v, dict(n, prompt="different")], [n, dict(v, question_id="n::binary")]):
            with self.assertRaises(ValueError):
                d.questions(bad, items)

    def test_annotation_and_nonzero_cell_rule(self):
        item = dict(coverage=[[0.]*24 for _ in range(24)], mask_pixels=1, view_id="x_20261231235959.jpg")
        with self.assertRaises(ValueError):
            d.annotate(item, {"R1":1, "R2":2})
        item["coverage"][1][3] = 1e-9
        row = d.annotate(item, {"R1":-2, "R2":3})
        self.assertEqual(row["strength"], .5)
        self.assertEqual(row["cells"], {27})
        self.assertEqual(row["time"], datetime(2026, 12, 31, 23, 59, 59))

    def test_exact_ties_strict_strength_and_any_overlap(self):
        groups = {"A":["da","ra"], "QS":["db","rb"]}
        data = {key:dict(area=a, cells={a}, strength=s, time=datetime(2026,1,1)+timedelta(seconds=a))
                for key, a, s in zip(("da", "db", "ra", "rb"), (3, 13, 23, 49), (7, 2, 0, 1))}

        def block():
            return d.contrast(("p","c"), "A", "QS", groups, data)

        row = block()
        self.assertFalse(row["no_qs"])
        self.assertTrue(row["no_overlap"])
        self.assertTrue(row["area_reverse"] and row["area_tie"])
        self.assertTrue(row["time_reverse"] and row["time_tie"])
        self.assertTrue(row["strength_reverse"])
        data["ra"].update(cells={13}, strength=1, area=3, time=data["da"]["time"])
        row = block()
        self.assertEqual(row["touch_ba"], 1)
        self.assertFalse(any(row[k] for k in d.STRATA))
        self.assertTrue(row["strength_tie"])
        data["ra"], data["rb"] = data["rb"], data["ra"]
        row = block()
        self.assertTrue(row["area_reverse"] and row["time_reverse"])
        self.assertFalse(row["area_tie"] or row["time_tie"])
        self.assertFalse(next(d.summary([row]))["interval_eligible"])

    def test_pixel_chain_checks_each_hash(self):
        from PIL import Image
        import torch
        from e002 import images
        from e002.runlog import tensor_digest

        with TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            path = base/"sample.png"
            Image.new("RGB", (10, 8), (1, 2, 3)).save(path)
            item = dict(image=path.name)
            x = torch.zeros((2304, 1176), dtype=torch.bfloat16)
            pixel = dict(image=d.digest(path), rgb=images.resized_digest(images.rgb(path)), sha0=tensor_digest(x))
            with patch.object(images, "pixels", return_value=(x, torch.tensor([[1, 48, 48]]))):
                d.verify_image(base, item, pixel)
                for field in pixel:
                    with self.assertRaises(ValueError):
                        d.verify_image(base, item, dict(pixel, **{field:"broken"}))

    def test_index_recomputes_even_if_audit_table_hash_is_changed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out = root/"summary/charge-design"
            out.mkdir(parents=True)
            tables = {"main.csv":[dict(rows=274)]}
            raw = d.encode(tables["main.csv"])
            source = (({}, {}, []), tables, {}, {})
            with patch.object(d, "design", return_value=source):
                for expected, payload in [(True, raw), (False, b"rows\n273\n")]:
                    (out/"main.csv").write_bytes(payload)
                    audit = dict(schema=d.SCHEMA, root=str(root), manifest=d.MANIFEST, module=d.digest(d.__file__),
                                 verified_views=1060, inputs={}, sha={"main.csv":hashlib.sha256(payload).hexdigest()})
                    (out/"audit.json").write_text(json.dumps(audit))
                    if expected:
                        self.assertEqual(d.index(root), source[0])
                    else:
                        with self.assertRaises(ValueError):
                            d.index(root)


if __name__ == "__main__":
    unittest.main()
