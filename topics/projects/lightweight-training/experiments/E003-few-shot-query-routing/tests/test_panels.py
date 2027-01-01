"""CPU checks of deterministic pilot selection, reference routing, and mask grid alignment."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import unittest
from unittest.mock import patch

from PIL import Image

import panels


class PanelTests(unittest.TestCase):
    def test_pilot_ranks_within_visibility(self):
        rows = [
            {"group_id": f"{state}-{i}", "visibility": state}
            for state in ("normal", "invisible", "visible")
            for i in range(30)
        ]
        pilot = panels.pilot_rows(list(reversed(rows)))
        self.assertEqual(Counter(row["visibility"] for row in pilot), panels.VISIBILITY)
        for state, count in panels.VISIBILITY.items():
            candidates = (row for row in rows if row["visibility"] == state)
            expected = sorted(candidates, key=lambda row: sha256(f"42/{row['group_id']}".encode()).digest())
            self.assertEqual([row for row in pilot if row["visibility"] == state], expected[:count])

    def test_llm_has_only_a_router_retains_ab(self):
        row = {
            "group_id": "query-object", "view_id": "query-image", "category": "bolt",
            "camera": "C2", "seed": 42, "questions": {"vis": {"prompt": "Use A."}},
            "support_view_ids": ["normal-A-C2", "normal-B-C2"],
            "support_group_ids": ["normal-A", "normal-B"],
            "supports": ["uri-A", "uri-B"], "support_sha256s": ["hash-A", "hash-B"],
        }
        (main,), (router,) = panels.main_and_router([row])
        for field in ("support_view_ids", "support_group_ids", "supports", "support_sha256s"):
            self.assertEqual(main[field], row[field][:1])
        self.assertEqual(main["questions"], row["questions"])
        self.assertEqual(router["llm_support_ids"], ["normal-A-C2"])
        self.assertEqual(router["router_support_ids"], row["support_view_ids"])
        self.assertEqual(router["group_id"], row["group_id"])

    def test_router_rejects_duplicate_workpiece(self):
        row = {
            "support_view_ids": ["normal-A-C1", "normal-A-C2"],
            "support_group_ids": ["normal-A", "normal-A"],
            "supports": ["uri-A1", "uri-A2"], "support_sha256s": ["hash-A1", "hash-A2"],
        }
        with self.assertRaisesRegex(ValueError, "two distinct"):
            panels.main_and_router([row])

    def test_visible_training_mask_grid_orientation(self):
        image = Image.new("L", (1024, 1024))
        image.putpixel((64, 1023), 1)
        image.putpixel((63, 64), 255)
        png = BytesIO()
        image.save(png, format="PNG")
        digest = sha256(png.getvalue()).hexdigest()
        row = dict(role="train", visibility="visible", mask_uri="zip://archive!mask#" + digest,
                   mask_sha256=digest, mask_pixels=2)
        with patch.object(panels, "read_member", return_value=png.getvalue()) as read:
            grid = panels.training_mask_grid(row)
            read.assert_called_once_with(row["mask_uri"])
            self.assertEqual(grid.shape, (16, 16))
            self.assertTrue(grid[15, 1])
            self.assertTrue(grid[1, 0])
            self.assertEqual(grid.sum(), 2)
            with self.assertRaisesRegex(ValueError, "training mask"):
                panels.training_mask_grid(row | {"role": "design"})


if __name__ == "__main__":
    unittest.main()
