import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_restore_input as restore


def synthetic():
    iso = restore.iso
    masks = dict(a=[0], b=[1], c=[1], d=[1, 2], e=[0, 1], f=[35], g=[35])
    masks.update({f"x{i}": [5] if i < 351 else [0, 35] for i in range(7, 360)})
    options = {tuple(t): iso.match(t, np.zeros((36, 5))) for t in masks.values()}
    options[()] = iso.match([0], np.arange(180).reshape(36, 5))
    rows = []
    for i, (pid, t) in enumerate(masks.items()):
        for s in iso.SUPPORTS:
            key = () if (pid, s) == ("a", "R1") else tuple(t)
            rows.append(dict(pair_id=pid, support=s, support_id="ref"+s,
                             product="q" if pid == "g" else "p",
                             camera="other" if pid == "f" else "pad" if i >= 7 else "cam",
                             batch=pid, mask_sha256="m", pair_bin="tiny", pair_code=pid,
                             unguarded_eligible=i < 357, **options[key]))
    return rows


GRAPH = dict(pairs=351, covered=4, edges=3, groups=1, products=1, equal_edges=2,
             equal_covered=3, equal_products=1, changed=1)


class TestRestoreInput(unittest.TestCase):
    def test_reciprocal_all_and_only_disjoint_edges(self):
        parent = restore.iso.validate(synthetic()[::-1])
        by = restore.build(parent)
        self.assertEqual(list(by), sorted(by))
        self.assertEqual(restore.inventory(by), GRAPH)
        for s in restore.SUPPORTS:
            self.assertEqual([d["peer"] for d in by["a", s]], ["", "b", "c", "d"])
            for pid in ("e", "f", "g"):
                self.assertEqual(len(by[pid, s]), 1)
            self.assertNotIn(("x351", s), by)
            for (pid, r), docs in by.items():
                self.assertEqual(docs[0]["placebo"], parent[pid, r]["placebo"])
                self.assertEqual(docs[0]["readable"], parent[pid, r]["readable"])
            d = by["a", s][-1]
            back = by["d", s][1]
            self.assertEqual((d["n_t"], d["n_p"], back["n_t"], back["n_p"]), (1, 2, 2, 1))
            self.assertEqual((d["truth"], d["placebo"]), ([0], [1, 2]))
            self.assertEqual((back["truth"], back["placebo"]), ([1, 2], [0]))
            self.assertEqual((d["code"], d["bin"], d["batch"]), ("a", "tiny", "a"))
            self.assertEqual(d["readable"], [i for i in range(576) if i >= 96 or i % 24 >= 12])
            self.assertEqual(back["readable"], d["readable"])
        self.assertEqual(by["a", "R1"][0]["placebo"], [1])
        self.assertNotEqual(by["a", "R2"][0]["placebo"], [1])
        tabs = restore.reports(by)
        self.assertEqual([d["rows"] for d in tabs["main.csv"]], [351, 6, 351, 6])
        self.assertEqual([d["larger_t"] for d in tabs["main.csv"]], [0, 1, 0, 1])
        a, b = tabs["degrees.csv"][:2]
        self.assertEqual((a["degree"], a["equal_degree"], a["duplicate_swaps"]), (3, 2, 1))
        self.assertEqual(json.loads(a["matching_peers"]), ["b", "c"])
        self.assertEqual(b["same_as_original"], 0)

    def test_conflicting_strata(self):
        parent = restore.iso.validate(synthetic())
        parent["a", "R2"]["pair_code"] = "changed"
        with self.assertRaisesRegex(ValueError, "support mismatch"):
            restore.build(parent)

    def test_hashes_and_recomputed_rows(self):
        iso = restore.iso
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root/"dataset/data/MANIFEST.sha256"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("synthetic")
            src = root/"summary/isolate-input"
            src.mkdir(parents=True)
            inp = src/"inputs.jsonl"
            inp.write_text("".join(json.dumps(z)+"\n" for z in synthetic()))
            iso.write_json(src/"audit.json", dict(gate=True, manifest=iso.digest(manifest),
                           module=iso.digest(iso.__file__), helpers=iso.helpers(),
                           sha={inp.name: iso.digest(inp)}))
            out = root/"summary/restore-input"
            with patch.object(iso, "X_MANIFEST", iso.digest(manifest)), patch.object(
                    restore, "X_GRAPH", GRAPH), patch.object(restore, "print", create=True):
                restore.run(root, out)
                with self.assertRaisesRegex(ValueError, "fresh"):
                    restore.run(root, out)
                rows = (out/"inputs.jsonl").read_bytes().splitlines(keepends=True)
                self.assertEqual(len(rows), 714)
                self.assertEqual(list(map(json.loads, rows)),
                                 [d for docs in restore.index(root).values() for d in docs])
                for name in ("main.csv", "degrees.csv", "inputs.jsonl"):
                    path = out/name
                    raw = path.read_bytes()
                    path.write_bytes(raw+b" ")
                    with self.assertRaisesRegex(ValueError, "output hashes"):
                        restore.index(root)
                    path.write_bytes(raw)
                path = src/"audit.json"
                raw = path.read_bytes()
                path.write_bytes(raw+b" ")
                with self.assertRaisesRegex(ValueError, "input audit"):
                    restore.index(root)
                path.write_bytes(raw)
                rows[1], rows[2] = rows[2], rows[1]
                (out/"inputs.jsonl").write_bytes(b"".join(rows))
                audit = json.loads((out/"audit.json").read_bytes())
                audit["sha"]["inputs.jsonl"] = iso.digest(out/"inputs.jsonl")
                iso.write_json(out/"audit.json", audit)
                with self.assertRaisesRegex(ValueError, "geometry or order"):
                    restore.index(root)
                inp.write_text("changed")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    restore.index(root)
