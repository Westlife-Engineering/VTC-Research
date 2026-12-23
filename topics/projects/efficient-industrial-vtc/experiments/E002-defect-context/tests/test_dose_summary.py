"""Check pinned dose scope, exact denominators and safe figure selection."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import dose_summary as dose
from diagnostics import exhibit


def export_scope(m, offset, k=192):
    nominal = sorted({0, 1, (m + 1) // 2, m})
    return dict(original_rows=k, treated_rows=k, swaps=m, dose_m=m, dose_offset=offset,
                doses=[[f"dose-{i}", offset + i] for i in nominal],
                dose_fractions={f"dose-{i}": (offset + i) / k for i in nominal},
                true_zero_dose=offset == 0)


def signed_stats(kind, before, after, first, last, n):
    binary = kind == "binary"
    rules = exhibit.RULES if binary else exhibit.RULES[:2]
    terms = [[before, -1], [after, 1]]

    def arm(p, margin):
        reads = {r: dict(correct=p, valid=1) for r in rules}
        if binary:
            for item in reads.values():
                item["alarm"] = p
        result = dict(margin=margin, reads=reads)
        if binary:
            result.update(s=margin, s_minus_tau=margin + .875)
        return result

    delta, margin_delta = (last - first) / n, (last - first) / 4
    means = {"margin": margin_delta}
    if binary:
        means["s"] = margin_delta
    for prefix in ("correct", "alarm") if binary else ("correct",):
        means.update({f"{prefix}_{rule}": delta for rule in rules})
    effects = {key: dict(mean=value, class_macro=value, ci95=(min(0, value), max(0, value)) if n > 1 else None)
               for key, value in means.items()}
    gain, loss = max(last - first, 0), max(first - last, 0)
    both, neither = min(first, last), n - max(first, last)
    stat = dict(n=n, pieces=n, bootstrap_draws=2000 if n > 1 else 0, effects=effects,
                arms={before: arm(first / n, first / 4), after: arm(last / n, last / 4)},
                transitions={r: dict(wrong_to_right=gain, right_to_wrong=loss, both_right=both, both_wrong=neither)
                             for r in rules})
    if binary:
        stat["alarm_transitions"] = {r: dict(new_yes=gain, removed_yes=loss, both_yes=both, neither_yes=neither)
                                     for r in rules}
    return terms, stat


def write_exhibit(root, label, *, match=True, missing_middle=False, omit_location=False, offset=0,
                  stable_endpoint=False, legacy=False):
    source = dict(schema="e002-effects-v1", method="effects", split="sealed-review" if label == "review" else "design",
                  cohort_sha256=("a" if label != "review" else "b") * 64, pairs=4, views=8, frozen_pairs=4,
                  visibility_counts={"visible": 4, "normal": 4}, threshold=-.875, band=0.,
                  divisors=[3, 8], selectors=["uniform"], intervention_seeds=[42, 43, 44],
                  bootstrap_draws=2000, bootstrap_seed=42, analysis_code_sha256={"effect": "1" * 64},
                  plan_code_sha256={"dose": "2" * 64})
    sources = [source]
    if match:
        sources.append(source | dict(method="matchcheck", schema="e002-matchcheck-v2"))
    out = exhibit.Tables(root)
    fixed = export_scope(3, offset)
    varying = {"by_seed": {"42": export_scope(2, 0), "43": export_scope(3, 0), "44": export_scope(2, 1)}}
    labels = [label for label, _ in fixed["doses"]]
    specs = [(labels[0], labels[-1], "dose-endpoint")]
    specs.extend((labels[0], arm, "dose-vs-control") for arm in labels[1:-1])
    specs.extend((lo, hi, "dose-step") for lo, hi in zip(labels[1:-1], labels[2:]))
    for side in dose.SIDES:
        for divisor in (3, 8):
            for zone in dose.ZONES:
                base = dict(selector="uniform", divisor=divisor, comparison=zone, visibility=side, area="all")
                active = divisor == 3 and zone == dose.ZONES[0]
                eligible = 4 if active else 0
                out.add("coverage", base | dict(n=4, design_total=4, planned=4, eligible=eligible,
                           excluded=4 - eligible, varying_seed_scope=int(active),
                           observed_all_questions=eligible, eligible_all_selectors=eligible, eligible_pairs=eligible,
                           excluded_reasons={} if active else {"zero-matched-dose-capacity": 4}))
                if not active:
                    continue
                if match:
                    for scope, count in ((fixed, 3), (varying, 1)):
                        out.add("common-coverage", base | dict(scope=scope, roster_views=4,
                                eligible_by_selector={"uniform": count}, tight_by_selector={"uniform": 0}))
                for kind in dose.KINDS[:-1] if omit_location else dose.KINDS:
                    pop = 2 if kind == "location" else 3
                    for before, after, role in specs:
                        gap = int(missing_middle and kind == "type" and before != labels[0])
                        n = pop - gap
                        first = 0 if side == "visible" else n
                        last = n if side == "visible" else 0
                        # The middle values match on complete columns.
                        values = dict(zip(labels, (first, first, last, last), strict=True))
                        terms, stat = signed_stats(kind, before, after, values[before], values[after], n)
                        row = base | dict(kind=kind, scope=fixed, contrast=f"{after}-vs-{before}",
                                         contrast_role=role, terms=terms)
                        obj = dict(first=stat, stable=None, eligible=pop, missing_initial=gap,
                                   stable_n=n, unstable_n=0, missing_replay_n=0)
                        if stable_endpoint and role == "dose-endpoint" and kind == "type":
                            _, stable = signed_stats(kind, before, after, 0, 1, n - 1)
                            obj.update(stable=stable, stable_n=n - 1, unstable_n=1)
                        if legacy:
                            add = out.add
                            with patch.object(out, "add", side_effect=lambda table, r: add(table, r | {"missing_truth": 0})):
                                exhibit.effect_table(out, "dose", row, obj, "available")
                        else:
                            exhibit.effect_table(out, "dose", row, obj, "available")
    out.finish()
    manifest = dict(schema="e002-exhibit-v1", calibration_sha256="c" * 64, sources=sources, files=out.files,
                    rows=out.rows)
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return dose.sha(root / "manifest.json")


class DoseTests(unittest.TestCase):
    def test_common_tight_replay_uses_individual_and_joint_counts(self):
        selectors = ["uniform", "visionselector", "s0"]
        terms, first = signed_stats("type", "dose-0", "dose-3", 1, 2, 2)
        _, stable = signed_stats("type", "dose-0", "dose-3", 0, 1, 1)
        by_selector = {}
        for selector in selectors:
            gap = int(selector == "visionselector")
            by_selector[selector] = dict(first=first, stable=stable,
                replay_audit=dict(stable_n=2-gap, unstable_n=gap, missing_replay_n=0))
        contrast = dict(kind="type", contrast="dose-3-vs-dose-0", contrast_role="dose-endpoint",
                        eligible=2, missing_truth=0, missing_initial=0, first_n=2, stable_n=1,
                        terms=terms, by_selector=by_selector)
        counts = dict.fromkeys(selectors, 2)
        common = dict(divisor=3, comparison=dose.ZONES[0], visibility="visible", area="all",
                      scope=export_scope(3, 0), status="ok", eligible_by_selector=counts,
                      tight_by_selector=counts, roster_views=2, common_eligible=2, common_tight=2,
                      selectors=selectors, contrasts=[contrast])
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "table"
            out = exhibit.Tables(root)
            with patch.object(exhibit, "records", side_effect=lambda p, t: [common] if t == "common-effects" else []):
                exhibit.process_tight(out, root)
            out.finish()
            with next(root.glob("tight-common-*.csv")).open(newline="") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 6)
            for r in records:
                self.assertEqual(int(r["stable_n"]), 2 - int(r["selector"] == "visionselector"))
                self.assertEqual(int(r["stable_n"]) + int(r["unstable"]), int(r["first_n"]))
                self.assertEqual(r["sensitivity_n"], "1")
                self.assertEqual(int(r["n"]), 2 if r["phase"] == "first" else 1)

    def keys(self, batch, side="visible", kind="type"):
        return next(key for key in batch.endpoints if key[0].visibility == side and key[3] == kind)

    def test_exact_scope_reconciles_zero_and_truth_gaps(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "design"
            digest = write_exhibit(root, "design", offset=1, legacy=True)
            batch = dose.Batch.read(root, digest, "design")
            key = self.keys(batch, kind="location")
            row = batch.endpoints[key]
            self.assertEqual((row["from_dose"], row["to_dose"], row["missing_truth"], row["n"]), (1, 4, 1, 2))
            self.assertEqual(row["trajectory"], "complete")
            self.assertEqual([r["dose"] for r in dose.trajectory_points(key, batch.trajectories[key])], [1, 2, 3, 4])
            c = next(row for row in batch.coverage if row["eligible"])
            self.assertEqual((c["zero_all_three"], c["zero_exactly_two"], c["zero_none"]), (0, 1, 3))

    def test_unresolved_seed_ranges_and_absent_location(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "design"
            digest = write_exhibit(root, "design", match=False, omit_location=True)
            batch = dose.Batch.read(root, digest, "design")
            c = next(row for row in batch.coverage if row["eligible"])
            self.assertEqual((c["unresolved_zero"], c["fixed_true_zero"], c["zero_all_three"]), (1, 3, None))
            estimate = batch.endpoints[self.keys(batch, kind="location")]
            self.assertEqual((estimate["status"], estimate["n"], estimate["missing_truth"]), ("no-truth", 0, 3))

    def test_partial_dose_edges_are_not_used_for_trajectory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "design"
            digest = write_exhibit(root, "design")
            batch = dose.Batch.read(root, digest, "design")
            key = self.keys(batch)
            g, scope, *_ = key
            first, second, third, last = scope.labels
            row = batch.endpoints[key]
            low_edges = {pair: row.copy() for pair in ((first, second), (first, third), (first, last))}
            low_edges[first, second].update(n=2, missing_initial=1)
            self.assertEqual(dose.span_status(key, low_edges), ("all-dose-overlap-unproven", ()))
            pure = self.keys(batch, kind="binary")
            self.assertIsNotNone(dose.example_key([batch], g.visibility, "binary"))
            batch.endpoints[pure]["pieces"] = 1
            self.assertIsNone(dose.example_key([batch], g.visibility, "binary"))

    def test_one_missing_adjacent_read_disproves_complete_populations(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "design"
            digest = write_exhibit(root, "design", missing_middle=True)
            with self.assertRaisesRegex(ValueError, "adjacent dose roster"):
                dose.Batch.read(root, digest, "design")

    def test_replay_sensitivity_keeps_separate_endpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "design"
            digest = write_exhibit(root, "design", stable_endpoint=True)
            batch = dose.Batch.read(root, digest, "design")
            first = self.keys(batch)
            stable = (*first[:-1], "stable")
            self.assertEqual(batch.endpoints[first]["n"], 3)
            self.assertEqual(batch.endpoints[stable]["n"], 2)
            self.assertEqual(batch.endpoints[stable]["trajectory"], "stable-overlap-unproven")
            self.assertIn(first, batch.trajectories)
            self.assertNotIn(stable, batch.trajectories)

    def test_comparison_cannot_splice_offsets_and_refuses_changed_shard(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            a, b = (base / d for d in ("design", "review"))
            da = write_exhibit(a, "design")
            db = write_exhibit(b, "review", offset=1)
            batches = [dose.Batch.read(a, da, "design"), dose.Batch.read(b, db, "review")]
            receipt = dose.publish(batches, base / "out", None, tables_only=True)
            self.assertEqual(receipt["rows"]["comparison"]["endpoints"], 12)
            with (base / "out/comparison/endpoints-01.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(all({r["design_range_present"], r["review_range_present"]} == {"0", "1"} for r in rows))
            self.assertTrue(all(key is None for key in dose.examples(batches).values()))
            with self.assertRaisesRegex(ValueError, "Batch label"):
                dose.Batch.read(b, db, "design")
            with (a / "dose-01.csv").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError, "Changed exhibit shard"):
                dose.Batch.read(a, da, "design")

    def test_small_pool_and_sharding(self):
        g = dose.Group("uniform", 192, dose.ZONES[0], "visible")
        self.assertEqual(dose.Scope.read(g, 1, 2, [["dose-0", 2], ["dose-1", 3]], 192, 192, 1)
                         .record(192)["small_pool"], 1)
        with self.assertRaisesRegex(ValueError, "dose vector"):
            dose.Scope.read(g, 3, 0, [["dose-0", 0], ["dose-3", 3]], 192, 192, 3)
        with TemporaryDirectory() as tmp, patch.object(dose, "LIMIT", 28):
            tables = dose.Tables(Path(tmp) / "out")
            tables.write("demo", (dict(name="view", value=n) for n in range(9)))
            self.assertEqual(tables.counts["demo"], 9)
            self.assertEqual(len(tables.files), 5)
            for file, spec in tables.files.items():
                self.assertLess(spec["bytes"], 28)
                self.assertEqual(spec["sha256"], dose.sha(tables.dest / file))


if __name__ == "__main__":
    unittest.main()
