"""CPU validation of generated binding menus and a synthetic allocation network."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
import os
from pathlib import Path
import unittest

from lt.balanced_binding import (NONE, WITNESS, FULL, OPTIONS, counts, encode, flow_roles, load, make,
                                 menus, pair_mates, prior_check, verify)

ROOT = Path(os.environ["LT_ROOT"]) / "manifests"
DIGESTS = {
    "warm": "6a77aca06f5118f3e568eadb5c70c873669c7269fcdab7e2d05117b577a3f606",
    "tune": "d8b08b1b011914207171bccc8feacc778c5b6c52ba5863975cd4e87355feac04",
    "dev1": "b85c0d44d7eabdb55ea7fc37f04f923250590390ae91cadfa7a8b37fb0f88b0d",
    "dev2": "bdb970e7758f38127212beaa5ed1b793530d64b3c8c406f0eb00edfde065a107",
}


class BindingDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = load(ROOT)
        cls.panels = {n: make(n, rows) for n, rows in cls.original.items()}

    def test_certificates_preserve_all_cells(self):
        for name, rows in self.original.items():
            ids = WITNESS[name]
            self.assertEqual(Counter(cell for i in ids for cell in OPTIONS[i]), counts(rows))
            self.assertEqual(sum(i < len(FULL) for i in ids), dict(warm=94, tune=47, dev1=22, dev2=22)[name])
            self.assertEqual(len(set(map(tuple, menus(name, ids)))), len(ids))

    def test_release_bytes_and_identity(self):
        for n, rows in self.panels.items():
            wire = encode(rows)
            self.assertEqual(sha256(wire).hexdigest(), DIGESTS[n])
            info = verify(n, self.original[n], rows)
            self.assertEqual(info["visible_text_ceiling"], len(WITNESS[n]))
            self.assertEqual(info["pairs"]["same_camera_and_product"],
                             info["pairs"]["same_camera_and_product_max_without_blocks"])

    def test_anti_leak_per_prompt(self):
        for rows in self.panels.values():
            prompts = Counter(r["questions"]["binding"]["prompt"] for r in rows)
            for prompt, n in prompts.items():
                items = [r["questions"]["binding"] for r in rows if r["questions"]["binding"]["prompt"] == prompt]
                labels = Counter(q["semantic_answer"] for q in items)
                self.assertEqual(labels.pop(NONE), n//2)
                self.assertEqual(set(labels.values()), {1})
                for j in range(2):
                    self.assertEqual(sorted(Counter(v.split("@")[j] for v in labels).values()), [n//4, n//4])

    def test_text_priors(self):
        for info in prior_check(self.panels).values():
            for joint, t, q in info["all"]["forced_joint_type_loc"].values():
                self.assertTrue(22 <= joint <= 26)
                self.assertEqual((t, q), (48, 48))
            for counts_ in info["full"]["forced_joint_type_loc"].values():
                self.assertEqual(counts_, [22, 44, 44])

    def test_mutations_rejected(self):
        for mutation in ("support", "prompt", "id", "single", "pair", "size"):
            with self.subTest(mutation=mutation):
                rows = deepcopy(self.panels["dev1"])
                first = rows[0]
                if mutation == "support":
                    first["support_view_ids"].reverse()
                elif mutation == "prompt":
                    first["questions"]["binding"]["prompt"] += " "
                elif mutation == "id":
                    first["questions"]["binding"]["question_id"] = first["questions"]["binding"]["parent_question_id"]
                elif mutation == "single":
                    first["questions"]["type"]["target"] = -1
                elif mutation == "pair":
                    first["mate_view_id"] = first["view_id"]
                else:
                    first["block_size"] += 1
                with self.assertRaises(AssertionError):
                    verify("dev1", self.original["dev1"], rows)

    def test_role_assignment_against_enumeration(self):
        def fake(i, category, camera, visibility="visible"):
            return dict(view_id=str(i), category=category, camera=camera, visibility=visibility)

        pos = [fake(i, a, b) for i, (a, b) in enumerate([(1, 2), (1, 3), (2, 4), (3, 1), (3, 2), (1, 2)])]
        rows = pos + [fake(6, 1, 2, "normal"), fake(7, 1, 3, "normal"), fake(8, 3, 1, "normal"),
                      fake(9, 1, 2, "invisible"), fake(10, 2, 4, "invisible"), fake(11, 3, 1, "invisible")]
        blocks = [pos[:4], pos[4:]]
        roles = flow_roles(blocks, rows)

        def score(mapping):
            mates = pair_mates(rows, pos, mapping)
            matches = [(p, mates[p["view_id"]]) for p in pos]
            return tuple(sum(all(a[k] == b[k] for k in fields) for a, b in matches)
                         for fields in (("category",), ("category", "camera")))

        opts = []
        for left, right in product(combinations(range(4), 2), range(4, 6)):
            opts.append(score({str(i): "normal" if i in (*left, right) else "invisible" for i in range(6)}))
        self.assertEqual(score(roles), max(opts))


if __name__ == "__main__":
    unittest.main()
