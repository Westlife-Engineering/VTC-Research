"""Only a documented, other-view validation object may overlap the design batch."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import check_rosters as audit


class RosterAudit(TestCase):
    def setUp(self):
        patcher = patch.dict(audit.SIZES, {key: 2 for key in audit.SIZES})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sample = {name: [dict({k: f"{name}/{i}/{k}" for k in audit.KEYS}, visibility="normal")
                              for i in range(n)] for name, n in audit.SIZES.items()}
        for field in ("object_id", "group_id"):
            self.sample["design"][0][field] = self.sample["validation"][1][field]

    def test_known_pair_and_clean_confirmation(self):
        result = audit.intersections(self.sample)
        self.assertEqual(len(result), 10)
        self.assertEqual(sum(sum(x.values()) for x in result.values()), 2)
        self.assertEqual(result["validation/design"]["object_id"], 1)

    def test_repeated_view_group_pixel_or_source(self):
        for attr in audit.KEYS:
            for name in audit.SIZES:
                with self.subTest(attr=attr, name=name):
                    bad = deepcopy(self.sample)
                    bad["confirmation"][1][attr] = bad[name][0][attr]
                    with self.assertRaises(ValueError):
                        audit.intersections(bad)

    def test_overlap_must_be_a_different_view_of_a_normal_object(self):
        for attr in ("view_id", "source_sha256", "rgb_sha256", "visibility"):
            bad = deepcopy(self.sample)
            bad["design"][0][attr] = ("visible" if attr == "visibility" else bad["validation"][1][attr])
            with self.assertRaises(ValueError):
                audit.intersections(bad)
