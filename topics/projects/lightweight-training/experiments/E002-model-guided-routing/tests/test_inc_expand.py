"""Synthetic train metadata only. These tests do not call image extraction."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from e002 import inc_expand as ex, split
from e002.config import digest, load_pilot
from tests.test_data_split import product


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.config = load_pilot()
        self.rows = product("test", normal=40, abnormal=40)
        for row in self.rows:
            row["s0_exposed"] = row["camera"] == "C1"
        self.book = dict(rows=self.rows)
        self.frozen = split.plan_category(self.rows, self.config["data"], self.config["seed"])
        self.prior = dict(test=self.frozen.pop("pairs"))
        self.old = dict(products=dict(discovery=["test"], reserved=[]), per_product=dict(test=self.frozen),
                        excluded_views={}, inputs={"catalog_role": "train"})

    def plan(self, sizes=(3, 3)):
        return ex.plan_pairs(self.old, self.prior, self.book, self.config, sizes)

    def test_batches_capacity_exposure_and_order(self):
        plan, meta = self.plan()
        pairs = split.pairs_of(plan)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(meta["capacities"]["test"]["capacity"], 29)
        self.assertEqual(meta["isolation"]["between_batches"]["previous_queries"]["groups"], 4)
        for label, batch in meta["cohorts"].items():
            part = [p for p in pairs if p["batch"] == label]
            self.assertEqual(len(part), 3)
            self.assertEqual(batch["s0_exposed_views"], 2 * sum(p["camera"] == "C1" for p in part))
            self.assertEqual(set(batch["area_bins"]), {"tiny", "larger"})
            self.assertEqual(len(batch["cameras"]), 3)
        self.rows.reverse()
        self.assertEqual((plan, meta), self.plan())

    def test_original_pairing_rule_and_support(self):
        historical = {p[s]["group_id"] for p in self.prior["test"] for s in ex.SIDES}
        found = ex.available(self.rows, self.frozen, historical, self.config)
        options = [(v, n) for v in found["visible"] for n in found["normal"] if v["camera"] == n["camera"]]
        expected = split.select(options, 10, 42)
        actual = split.pairs_of(self.plan([10])[0])
        self.assertEqual([p["pair_id"] for p in actual], [b.hex() for b in split.pair_ids(42, expected)])
        lookup = ex.catalog.index(self.rows)
        for pair in actual:
            for key, view in pair["support"].items():
                self.assertEqual(lookup[view]["group_id"], self.frozen["support"][key]["group_id"])
                self.assertEqual(lookup[view]["camera"], pair["camera"])

    def test_shortage_and_quarantine_exclude_entire_group(self):
        p = split.pairs_of(self.plan()[0])[0]
        self.old["excluded_views"][p["normal"]["view_id"]] = ["quarantine"]
        plan, meta = self.plan([25, 9])
        self.assertEqual(meta["cohorts"]["expand_2"]["deficits"], {"test": 6})
        self.assertNotIn(p["normal"]["group_id"], split.roles(plan)["query"])
        with self.assertRaises(ValueError):
            self.plan([3, 0])

    def test_nonquery_sibling_fingerprint_leak_detected(self):
        p = split.pairs_of(self.plan()[0])[0]
        sibling = next(r for r in self.rows if r["group_id"] == p["normal"]["group_id"]
                       and r["camera"] != p["camera"])
        old = self.prior["test"][0]["normal"]
        sibling["rgb_sha256"] = ex.catalog.index(self.rows)[old["view_id"]]["rgb_sha256"]
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.plan()

    def test_restricted_cameras_preserve_feasible_matching(self):
        # N1 has C1,C2. N2 has C1 only. V2 has only a C2 view and must keep N1.
        found = dict(normal=[], visible=[])
        for side, groups in (("normal", (("N1", "12"), ("N2", "1"))), ("visible", (("V1", "1"), ("V2", "2")))):
            for group, cameras in groups:
                for cam in cameras:
                    found[side].append(dict(category="test", group_id=group, object_id=group, view_id=group + cam,
                                            camera="C" + cam, visibility=side, area_bin="tiny" if side == "visible" else side))
        self.assertEqual(ex.capacity(found), (2, False))
        for seed in range(10):
            pairs = ex.choose(found, {"C1": {}, "C2": {}}, [2], seed)
            self.assertEqual({p["visible"]["group_id"]: p["normal"]["group_id"] for p in pairs},
                             {"V1": "N2", "V2": "N1"})

    def test_reject_parent_destination_and_changed_candidates_or_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parent = root / "parent"
            parent.mkdir()
            run = root / "new"
            run.mkdir()
            with self.assertRaises(ValueError):
                ex.verify_destination(parent, parent)
            spec = root / "candidates"
            spec.write_text("A vs B")
            args = SimpleNamespace(parent=parent, run=run, candidate_file=spec,
                                   candidate_sha256=digest(spec), batches=[3, 3])
            payload = args, self.old, self.prior, self.book, self.config
            args.lock_sha256 = ex.lock(*payload)["lock_sha256"]
            frozen = ex.read_lock(*payload)
            with self.assertRaises(FileExistsError):
                ex.lock(*payload)
            frozen["plan"]["per_product"]["test"]["pairs"][0]["normal"]["view_id"] = "bad"
            dest = run / "expansion.json"
            dest.write_text(json.dumps(frozen))
            with patch.object(ex.materialize, "extract") as extract:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    ex.freeze(*payload)
                args.lock_sha256 = digest(dest)
                with self.assertRaisesRegex(ValueError, "plan"):
                    ex.freeze(*payload)
                (run / "expansion-candidates.lock").write_text("changed")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    ex.freeze(*payload)
                extract.assert_not_called()

    def test_failed_qc_retry_keeps_original_candidates_and_quarantines_group(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            spec = root / "methods"
            spec.write_text("A vs B")
            run = root / "failed"
            qc = run / ".expand-staging/data/qc.json"
            qc.parent.mkdir(parents=True)
            args = SimpleNamespace(parent=root / "parent", run=run, candidate_file=spec,
                                   candidate_sha256=digest(spec), batches=[3, 3])
            payload = args, self.old, self.prior, self.book, self.config
            args.lock_sha256 = ex.lock(*payload)["lock_sha256"]
            old = ex.read_lock(*payload)
            side = split.query_views(old["plan"])[0]
            qc.write_text(json.dumps(dict(lock_sha256=args.lock_sha256, thresholds=ex.materialize.QC,
                                          quarantine={side["view_id"]: ["near-duplicate"]})))
            args.retry_qc, args.retry_qc_sha256 = qc, digest(qc)
            args.run = root / "retry"
            args.run.mkdir()
            args.lock_sha256 = ex.lock(*payload)["lock_sha256"]
            retry = ex.read_lock(*payload)
            self.assertNotIn(side["group_id"], split.roles(retry["plan"])["query"])
            self.assertEqual(len(split.pairs_of(retry["plan"])), 6)
            args.batches = [6]
            with self.assertRaisesRegex(ValueError, "batch sizes"):
                ex.retry_exclusions(args)

    def test_assemble_only_new_rows_and_skip_type_when_sibling_conflicts(self):
        import numpy as np

        plan, _ = self.plan([2])
        entry = plan["per_product"]["test"]
        first = entry["pairs"][0]["visible"]
        sibling = next(r for r in self.rows if r["group_id"] == first["group_id"] and r["camera"] != first["camera"])
        sibling["filename_code"] = "CH"

        def metadata(row, base, edge):
            fields = dict(image="originals/" + row["view_id"], image_sha256=row["source_sha256"],
                          rgb_sha256=row["rgb_sha256"], resized_sha256="synthetic",
                          mask="originals/" + row["mask_member"] if row["mask_member"] else None,
                          mask_sha256=row["mask_sha256"])
            mask = None
            if row["mask_pixels"]:
                mask = np.zeros((1024, 1024), dtype=bool)
                mask.flat[:row["mask_pixels"]] = True
            return fields, None, mask

        comparison = dict(mad=10., ncc=.8, ncc_flip=.1, shift_cells=[0, 0], ncc_aligned=.8)
        job = "test", entry, self.prior["test"], ex.catalog.index(self.rows), Path("."), Path("."), self.config
        with patch.object(ex.materialize, "inspect", side_effect=metadata), \
                patch.object(ex.materialize, "comparison", return_value=comparison), \
                patch.object(ex.materialize, "cell_coverage", return_value=[]):
            pairs, items, asks, gaps, supports, comparisons, quarantine = ex.build_category(job)
        self.assertFalse(quarantine)
        self.assertEqual(pairs, entry["pairs"])
        self.assertEqual((len(items), len(supports), len(asks) + len(gaps)), (4, 4, 12))
        self.assertTrue(any(g["view_id"] == first["view_id"] and g["kind"] == "type" for g in gaps))
        previous = {p[s]["view_id"] for p in self.prior["test"] for s in ex.SIDES}
        self.assertFalse(previous & {i["view_id"] for i in items})
        for item in items:
            compared = {c["b"] for c in comparisons if c["a"] == item["view_id"] and c["relation"] == "query-vs-query"}
            self.assertTrue(previous <= compared)
